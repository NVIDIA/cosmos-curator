# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Split adjacent episode groups and assemble terminal results inside one actor."""

import hashlib
import io
import os
import tempfile
from collections import defaultdict
from collections.abc import Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from fractions import Fraction
from functools import partial
from itertools import pairwise, product
from pathlib import Path
from typing import Any, BinaryIO, cast

import numpy as np
import pyarrow as pa

from cosmos_curator.core.utils.storage.storage_utils import is_missing_object_error
from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.recipes.multimodal_split import split
from cosmos_curator.next.recipes.multimodal_split.camera_source import (
    RangeReader,
    make_video_read_plan,
    open_range_reader,
)
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.contracts import SENSOR_OUTCOME_SCHEMA
from cosmos_curator.next.recipes.multimodal_split.cpu_video_encode import encode_frames_to_path
from cosmos_curator.next.recipes.multimodal_split.index_input import timeline_sha256
from cosmos_curator.next.recipes.multimodal_split.output_index import (
    find_output_index,
    index_descriptor,
    prepare_output_index,
    publish_prepared_output_index,
    validate_output_index,
)
from cosmos_curator.next.recipes.multimodal_split.plan import (
    EPISODES_PER_GROUP,
    can_share_camera_pass,
)
from cosmos_curator.next.recipes.multimodal_split.publication import assemble_sensor_outcomes
from cosmos_curator.next.recipes.multimodal_split.recovery import control_outcome
from cosmos_curator.next.recipes.multimodal_split.reports import InputDataError, log_failures, terminal_failure
from cosmos_curator.next.recipes.multimodal_split.setup import EpisodeSetup
from cosmos_curator.next.recipes.multimodal_split.storage import (
    retry_storage,
)
from cosmos_curator.next.recipes.multimodal_split.uris import clip_dir_uri, clip_media_uri
from cosmos_curator.next.utils.storage import is_transient_storage_error, open_reader, write_if_absent
from cosmos_curator.next.utils.uris import normalize_location
from cosmos_curator.sensors.containers.mcap.index import McapIndex
from cosmos_curator.sensors.containers.mcap.index_artifact import McapIndexArtifact
from cosmos_curator.sensors.containers.mcap.index_artifact import write_index_artifact as write_mcap_index
from cosmos_curator.sensors.containers.mcap.writer import slice_mcap_index, write_mcap_window
from cosmos_curator.sensors.containers.mp4.container import Mp4Container
from cosmos_curator.sensors.containers.mp4.decode_plan import (
    NoPrecedingKeyframeError,
    make_streaming_decode_plan,
)
from cosmos_curator.sensors.containers.mp4.errors import InvalidFrameByteRangeError
from cosmos_curator.sensors.containers.mp4.index import Mp4Index
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.camera import CameraData
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder
from cosmos_curator.sensors.sampling.camera import read_camera_windows
from cosmos_curator.sensors.sampling.window import window_positions
from cosmos_curator.sensors.sensor import Sensor


class _CameraPublicationError(Exception):
    """Publication exhausted its retries; the source retry must not transcode again."""


def _span(entry: dict[str, Any]) -> Span:
    return Span(start_ns=int(entry["start_ns"]), end_ns=int(entry["exclusive_end_ns"]))


def _failed(work: dict[str, Any], entry: dict[str, Any], error: Exception, stage: str) -> dict[str, Any]:
    source = work["source"]
    errors = [
        terminal_failure(entry["source_session_id"], source["sensor_key"], _span(entry), stage, error, entry["clip_id"])
    ]
    log_failures(errors)
    return split.sensor_outcome(
        source,
        entry,
        None,
        errors,
    )


class EpisodeSplitter:
    """Own reads, splitting, uploads, and assembly for up to four adjacent episodes."""

    def __init__(self, *, config: ResolvedMultimodalSplitConfig) -> None:
        """Reuse storage clients, immutable indexes, and a decoder thread across groups."""
        self.config = config
        self.setup = EpisodeSetup(config, storage_profile=config.execution.storage_profile)
        self.decode_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-decode")

    def __call__(self, batch: pa.Table) -> Iterator[pa.Table]:
        """Yield complete or dropped episode metadata; media stays local to this actor."""
        for group in batch.to_pylist():
            if group.get("session_control") is not None:
                if group["episode_plans"]:
                    msg = "Session expectations cannot carry episode creation work"
                    raise ValueError(msg)
                yield control_outcome(group["session_control"])
                continue
            plans = group["episode_plans"]
            if not 1 <= len(plans) <= EPISODES_PER_GROUP or any(
                not can_share_camera_pass(a, b) for a, b in pairwise(plans)
            ):
                msg = "Splitting requires one to four adjacent episodes with identical sources"
                raise ValueError(msg)
            outcomes: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for outcome in self._process_group(group):
                outcomes[outcome["episode_id"]].append(outcome)
            for rows in outcomes.values():
                yield assemble_sensor_outcomes(pa.Table.from_pylist(rows, schema=SENSOR_OUTCOME_SCHEMA))

    def _process_group(self, group: dict[str, Any]) -> Iterator[dict[str, Any]]:
        plans = group["episode_plans"]
        for plan in plans:
            outcome = split.sensor_outcome(
                {
                    "sensor_key": "",
                    "sensor_type": "expectation",
                    "sensor_uri": plan["episode"]["source_session_location"],
                },
                plan["episode"],
                None,
            )
            outcome["status"] = "expected"
            retry_storage(
                partial(split.write_episode_manifest, plan, self.config, self.setup.storage_profile, self.setup)
            )
            yield outcome
        mcap_sources: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for source in plans[0]["sources"]:
            if source["sensor_type"] == "camera":
                yield from self._camera({"episode_plans": plans, "source": source})
            else:
                mcap_sources[source["sensor_uri"]].append(source)
        for sources in mcap_sources.values():
            yield from self._mcap(plans, sources)

    def _camera(self, work: dict[str, Any]) -> Iterator[dict[str, Any]]:  # noqa: C901, PLR0915 -- shared decode pass with per-clip retries
        source_spec = work["source"]
        uri = source_spec["sensor_uri"]
        windows: Generator[CameraData] | None = None
        stop = 0
        source: RangeReader | None = None
        indexed: Mp4Index | None = None
        size = 0
        with ExitStack() as streams:
            for position, plan in enumerate(work["episode_plans"]):
                entry = plan["episode"]

                def process(position: int = position, entry: dict[str, Any] = entry) -> dict[str, Any]:  # noqa: C901 -- shared pass lifetime and retries
                    nonlocal windows, stop, source, indexed, size
                    try:
                        if source_spec["source_index_uri"] != self.config.input.mp4_index_uri:
                            msg = "camera plan uses a different mp4-index manifest"
                            raise ValueError(msg)  # noqa: TRY301 -- close the shared pass on any failure
                        if windows is None:
                            try:
                                source = streams.enter_context(
                                    open_range_reader(
                                        uri,
                                        client=self.setup.client(uri),
                                        read_buffer_bytes=self.config.execution.read_buffer_bytes,
                                    )
                                )
                            except FileNotFoundError as error:
                                raise InputDataError(str(error)) from error
                            size = source.seek(0, os.SEEK_END)
                            indexed, fingerprint = self.setup.camera(uri, source_spec["timestamp_field"], size)
                            if fingerprint != source_spec["timeline_sha256"]:
                                msg = "indexed camera timestamps changed since planning"
                                raise ValueError(msg)  # noqa: TRY301 -- close the shared pass on any failure
                        assert source is not None
                        assert indexed is not None
                        existing = self._existing(work, entry, indexed)
                        if existing is not None:
                            streams.close()
                            windows = None
                            return existing
                        if windows is None:
                            remaining = work["episode_plans"][position:]
                            try:
                                windows = self._camera_windows(source, indexed, remaining, source_spec, size)
                                stop = position + len(remaining)
                            except (InvalidFrameByteRangeError, NoPrecedingKeyframeError):
                                if len(remaining) == 1:
                                    raise
                                # Invalid later packet claims or missing shared keyframes must not discard readable
                                # episodes.
                                windows = self._camera_windows(source, indexed, remaining[:1], source_spec, size)
                                stop = position + 1
                            streams.callback(windows.close)
                        result = self._encode_camera(next(windows), entry, source_spec, indexed)
                        if position + 1 == stop:
                            streams.close()
                            windows = None
                    except BaseException:
                        windows = None
                        streams.close()
                        raise
                    else:
                        return result

                try:
                    yield retry_storage(process)
                except _CameraPublicationError as error:
                    raise cast("Exception", error.__cause__) from None
                except Exception as error:  # noqa: BLE001 -- exhausted input/encode failures affect one clip
                    yield _failed(work, entry, error, "sample_and_encode")

    def _camera_windows(
        self,
        source: RangeReader,
        indexed: Mp4Index,
        plans: list[dict[str, Any]],
        source_spec: dict[str, Any],
        size: int,
    ) -> Generator[CameraData]:
        axis = TimeAxis(source_spec["timestamp_field"], source_spec["timestamp_clock"])
        intervals = [(int(plan["episode"]["start_ns"]), int(plan["episode"]["exclusive_end_ns"])) for plan in plans]
        positions = window_positions(indexed.timestamps_ns(axis), intervals[0][0], intervals[-1][1])
        decode_plan = make_streaming_decode_plan(indexed.video.frame_index, positions)
        read_plan = make_video_read_plan(indexed.video.frame_index, decode_plan, size)
        source.set_ranges(read_plan.ranges, file_size=read_plan.file_size)

        def windows() -> Generator[CameraData]:
            with Mp4Container(cast("BinaryIO", source), index=indexed) as container:
                camera: Sensor[object, CameraData] = Sensor(
                    packets=container.packets(track_id=indexed.video.metadata.track_id),
                    decoder=CpuVideoDecoder(),
                    time_axis=axis,
                )
                yield from read_camera_windows(camera, intervals)

        return windows()

    def _existing(self, work: dict[str, Any], entry: dict[str, Any], indexed: Mp4Index) -> dict[str, Any] | None:
        destination = clip_media_uri(
            clip_dir_uri(self.config.output.path, entry["source_session_id"], entry["clip_id"]),
            entry["source_session_location"],
            work["source"]["sensor_uri"],
        )
        clip_dir = clip_dir_uri(self.config.output.path, entry["source_session_id"], entry["clip_id"])
        uri = f"{clip_dir}/{work['source']['index_relative_path']}"
        existing = find_output_index(destination, uri=uri, storage_profile=self.setup.storage_profile)
        if existing is None:
            return None
        row = existing.provenance.to_pylist()[0]
        spec = work["source"]
        axis = TimeAxis(spec["timestamp_field"], spec["timestamp_clock"])
        times = indexed.timestamps_ns(axis)
        positions = window_positions(times, entry["start_ns"], entry["exclusive_end_ns"])
        if (
            row["split_contract_digest"] != self.setup.split_contract_digest
            or row["source_frame_ids"] != indexed.observation_ids[positions].tolist()
            or row["source_timestamps_ns"] != times[positions].tolist()
            or row["timestamp_field"] != axis.field
            or row["timestamp_clock"] != axis.clock
        ):
            msg = f"Output index conflicts with the current split contract: {destination}"
            raise ValueError(msg)
        try:
            validate_output_index(
                existing, storage_profile=self.setup.storage_profile, client=self.setup.client(destination)
            )
        except (FileNotFoundError, ValueError, OSError) as error:
            if is_transient_storage_error(error):
                raise
            return None
        return split.sensor_outcome(
            work["source"],
            entry,
            {
                "clip_location": destination,
                "clip_bytes": existing.artifact.media_size_bytes,
                **index_descriptor(existing),
            },
        )

    def _encode_camera(
        self, window: CameraData, entry: dict[str, Any], source_spec: dict[str, Any], indexed: Mp4Index
    ) -> dict[str, Any]:
        if not len(window.sensor_timestamps_ns):
            msg = "Camera has no frames in the episode interval"
            raise InputDataError(msg)
        destination = clip_media_uri(
            clip_dir_uri(self.config.output.path, entry["source_session_id"], entry["clip_id"]),
            entry["source_session_location"],
            source_spec["sensor_uri"],
        )
        with tempfile.TemporaryDirectory() as staging:
            local = Path(staging) / f"{entry['clip_id']}.mp4"
            written = encode_frames_to_path(
                split.decode_window(window),
                local,
                fps=Fraction(indexed.video.metadata.avg_frame_rate_num, indexed.video.metadata.avg_frame_rate_den),
                encoder=self.config.video.encoder.video_encoder,
                bitrate=self.config.video.encoder.video_bitrate,
                gop_size=self.config.video.encoder.gop_size,
                faststart=self.config.video.encoder.faststart,
                decode_pool=self.decode_pool,
            )
            axis = TimeAxis(source_spec["timestamp_field"], source_spec["timestamp_clock"])
            times = indexed.timestamps_ns(axis)
            positions = window_positions(times, entry["start_ns"], entry["exclusive_end_ns"])
            if written != len(positions) or not np.array_equal(window.sensor_timestamps_ns, times[positions]):
                msg = "Encoded clip differs from its indexed source selection"
                raise ValueError(msg)
            clip_dir = clip_dir_uri(self.config.output.path, entry["source_session_id"], entry["clip_id"])
            index, index_artifact = prepare_output_index(
                local,
                destination=destination,
                uri=f"{clip_dir}/{source_spec['index_relative_path']}",
                source_frame_ids=indexed.observation_ids[positions],
                source_frame_index=indexed.video.frame_index,
                time_axis=axis,
                source_timestamps_ns=window.sensor_timestamps_ns,
                split_contract_digest=entry["split_contract_digest"],
                storage_profile=self.config.execution.storage_profile,
            )
            try:
                descriptor = retry_storage(
                    partial(
                        publish_prepared_output_index,
                        index,
                        media=local,
                        index_artifact=index_artifact,
                        storage_profile=self.setup.storage_profile,
                        client=self.setup.client(destination),
                    )
                )
            except Exception as error:
                raise _CameraPublicationError from error
            return split.sensor_outcome(
                source_spec,
                entry,
                {
                    "clip_location": destination,
                    "clip_bytes": local.stat().st_size,
                    **descriptor,
                },
            )

    def _mcap_index(self, sources: list[dict[str, Any]], axes: dict[int, TimeAxis]) -> McapIndex:
        source_spec = sources[0]
        uri = source_spec["sensor_uri"]
        if any(
            source["sensor_uri"] != uri
            or source["source_index_uri"] != source_spec["source_index_uri"]
            or source["index_relative_path"] != source_spec["index_relative_path"]
            for source in sources
        ):
            msg = "MCAP channel groups must identify one indexed source"
            raise ValueError(msg)
        if any(
            axes[source["channel_id"]] != TimeAxis(source["timestamp_field"], source["timestamp_clock"])
            for source in sources
        ):
            msg = "Each MCAP channel must use one time axis"
            raise ValueError(msg)
        artifact, index = retry_storage(partial(self.setup.mcap, source_spec["source_index_uri"]))
        if artifact.source_id != normalize_location(uri):
            msg = "MCAP index identifies a different source"
            raise InputDataError(msg)
        for source in sources:
            times = index.stream_indexes[source["channel_id"]].timestamps_ns(axes[source["channel_id"]])
            if timeline_sha256(times) != source["timeline_sha256"]:
                msg = "MCAP timeline changed since planning"
                raise InputDataError(msg)
        return index

    def _mcap(self, plans: list[dict[str, Any]], sources: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        source_spec = sources[0]
        uri = source_spec["sensor_uri"]
        axes = {
            source["channel_id"]: TimeAxis(source["timestamp_field"], source["timestamp_clock"]) for source in sources
        }
        try:
            index = self._mcap_index(sources, axes)
        except Exception as error:  # noqa: BLE001 -- one input defect affects every selected channel.
            for plan, source in product(plans, sources):
                yield _failed({"source": source}, plan["episode"], error, "read_sensor")
            return
        for plan in plans:
            entry = plan["episode"]

            clip_dir = clip_dir_uri(self.config.output.path, entry["source_session_id"], entry["clip_id"])
            destination = clip_media_uri(clip_dir, entry["source_session_location"], uri)
            index_uri = f"{clip_dir}/{source_spec['index_relative_path']}"

            def read(
                entry: dict[str, Any] = entry, destination: str = destination
            ) -> tuple[bytes, bytes, dict[int, int]]:
                try:
                    with (
                        open_reader(
                            uri,
                            storage_profile=self.setup.storage_profile,
                            read_buffer_bytes=self.config.execution.read_buffer_bytes,
                            client=self.setup.client(uri),
                        ) as source,
                        io.BytesIO() as sink,
                    ):
                        channels = write_mcap_window(
                            cast("BinaryIO", source),
                            sink,
                            index=index,
                            time_axes=axes,
                            start_ns=entry["start_ns"],
                            exclusive_end_ns=entry["exclusive_end_ns"],
                        )
                        sliced = slice_mcap_index(
                            sink,
                            index=index,
                            channel_ids=channels,
                            time_axes=axes,
                            start_ns=entry["start_ns"],
                            exclusive_end_ns=entry["exclusive_end_ns"],
                        )
                        artifact = McapIndexArtifact.from_index(sliced, source_id=normalize_location(destination))
                        with io.BytesIO() as index_sink:
                            write_mcap_index(artifact, index_sink)
                            return sink.getvalue(), index_sink.getvalue(), channels
                except (ValueError, OSError) as error:
                    if isinstance(error, OSError) and not is_missing_object_error(error):
                        raise
                    raise InputDataError(str(error)) from error

            stage = "split_sensor"
            try:
                data, index_data, channels = retry_storage(read)
                media_sha256 = hashlib.sha256(data).hexdigest()
                index_sha256 = hashlib.sha256(index_data).hexdigest()
                stage = "upload_sensor"
                retry_storage(partial(self._publish_mcap, destination, data, index_uri, index_data))
                for source in sources:
                    yield split.sensor_outcome(
                        source,
                        entry,
                        {
                            "clip_location": destination,
                            "clip_bytes": len(data),
                            "media_sha256": media_sha256,
                            "index_uri": index_uri,
                            "index_sha256": index_sha256,
                            "channel_id": channels[source["channel_id"]],
                        },
                    )
            except Exception as error:  # noqa: BLE001 -- a failed file retains every selected channel's outcome.
                for source in sources:
                    yield _failed({"source": source}, entry, error, stage)

    def _publish_mcap(self, media_uri: str, data: bytes, index_uri: str, index_data: bytes) -> None:
        for location, payload in ((media_uri, data), (index_uri, index_data)):
            client = self.setup.client(location)
            if not write_if_absent(location, payload, storage_profile=self.setup.storage_profile, client=client):
                with open_reader(
                    location, storage_profile=self.setup.storage_profile, client=client, read_buffer_bytes=1024**2
                ) as existing:
                    if hashlib.file_digest(existing, "sha256").hexdigest() != hashlib.sha256(payload).hexdigest():
                        msg = f"Output payload already exists with different bytes: {location}"
                        raise ValueError(msg)
