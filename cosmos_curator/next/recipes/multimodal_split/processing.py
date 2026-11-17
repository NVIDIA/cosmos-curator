# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Split adjacent episode groups and assemble terminal results inside one actor."""

import hashlib
import os
import tempfile
from collections import defaultdict
from collections.abc import Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import attrs
import numpy as np
import pyarrow as pa

from cosmos_curator.core.sensors.data.mp4 import IndexedVideo, Mp4FrameIndex
from cosmos_curator.core.sensors.data.streaming_camera_data import StreamingCameraData
from cosmos_curator.core.sensors.mp4.errors import InvalidFrameByteRangeError
from cosmos_curator.core.sensors.mp4.index_artifact import FRAME_INDEX_SCHEMA
from cosmos_curator.core.sensors.sampling.policy import NearestTimestampPolicy
from cosmos_curator.core.sensors.sampling.sampler import find_closest_indices
from cosmos_curator.core.sensors.sensors.streaming_camera_sensor import StreamingCameraSensor
from cosmos_curator.core.sensors.types.types import VideoFrameAlignmentField
from cosmos_curator.core.sensors.utils.video import make_streaming_decode_plan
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
from cosmos_curator.next.recipes.multimodal_split.grids import sampling_grid_ns
from cosmos_curator.next.recipes.multimodal_split.mcap_streams import McapSpanWriter
from cosmos_curator.next.recipes.multimodal_split.output_index import (
    find_output_index,
    index_descriptor,
    output_index_uri,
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
from cosmos_curator.next.utils.storage import is_transient_storage_error, open_reader, write_media

# shortcut: MCAP sources are buffered up to 2 GiB; use indexed streaming before supporting larger recordings.
_MAX_MCAP_BYTES = 2 * 1024**3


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
        for source in plans[0]["sources"]:
            yield from self._read({"episode_plans": plans, "source": source})

    def _read(self, work: dict[str, Any]) -> Iterator[dict[str, Any]]:
        if work["source"]["sensor_type"] == "camera":
            yield from self._camera(work)
            return

        def read() -> bytes:
            uri = work["source"]["sensor_uri"]
            try:
                with open_reader(
                    uri,
                    storage_profile=self.setup.storage_profile,
                    read_buffer_bytes=self.config.execution.read_buffer_bytes,
                    client=self.setup.client(uri),
                ) as source:
                    payload = source.read(_MAX_MCAP_BYTES + 1)
            except FileNotFoundError as error:
                raise InputDataError(str(error)) from error
            if len(payload) > _MAX_MCAP_BYTES:
                msg = "MCAP source exceeds the 2 GiB input limit"
                raise InputDataError(msg)
            return payload

        try:
            payload = retry_storage(read)
        except Exception as error:  # noqa: BLE001 -- unreadable sources retain every episode's outcome
            for plan in work["episode_plans"]:
                yield _failed(work, plan["episode"], error, "read_sensor")
            return
        yield from self._mcap(payload, work)

    def _camera(self, work: dict[str, Any]) -> Iterator[dict[str, Any]]:  # noqa: C901, PLR0915 -- shared decode pass with per-clip retries
        source_spec = work["source"]
        uri = source_spec["sensor_uri"]
        windows: Generator[StreamingCameraData] | None = None
        stop = 0
        source: RangeReader | None = None
        indexed: IndexedVideo | None = None
        sensor: StreamingCameraSensor | None = None
        size = 0
        with ExitStack() as streams:
            for position, plan in enumerate(work["episode_plans"]):
                entry = plan["episode"]

                def process(position: int = position, entry: dict[str, Any] = entry) -> dict[str, Any]:  # noqa: C901 -- shared pass lifetime and retries
                    nonlocal windows, stop, source, indexed, sensor, size
                    try:
                        if source_spec["mp4_index_uri"] != self.config.input.mp4_index_uri:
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
                            indexed, fingerprint = self.setup.camera(uri, source_spec["camera_alignment_field"], size)
                            if fingerprint != source_spec["timeline_sha256"]:
                                msg = "indexed camera timestamps changed since planning"
                                raise ValueError(msg)  # noqa: TRY301 -- close the shared pass on any failure
                            sensor = StreamingCameraSensor(
                                metadata=indexed.metadata,
                                frame_index=indexed.frame_index,
                                alignment_field=VideoFrameAlignmentField(source_spec["camera_alignment_field"]),
                            )
                        assert source is not None
                        assert indexed is not None
                        assert sensor is not None
                        existing = self._existing(work, entry, sensor)
                        if existing is not None:
                            streams.close()
                            windows = None
                            return existing
                        if windows is None:
                            remaining = work["episode_plans"][position:]
                            try:
                                windows = self._camera_windows(source, indexed, sensor, remaining, source_spec, size)
                                stop = position + len(remaining)
                            except InvalidFrameByteRangeError:
                                # Invalid later packet claims must not discard a readable prefix.
                                windows = self._camera_windows(
                                    source, indexed, sensor, remaining[:1], source_spec, size
                                )
                                stop = position + 1
                            streams.callback(windows.close)
                        result = self._encode_camera(next(windows), entry, source_spec)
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

    def _camera_windows(  # noqa: PLR0913 -- source, indexed metadata, and planned clock/grid
        self,
        source: RangeReader,
        indexed: IndexedVideo,
        sensor: StreamingCameraSensor,
        plans: list[dict[str, Any]],
        source_spec: dict[str, Any],
        size: int,
    ) -> Generator[StreamingCameraData]:
        spec = split.spec_for_spans(tuple(_span(p["episode"]) for p in plans), self.config)
        positions = find_closest_indices(sensor.timestamps_ns, spec.grid.timestamps_ns)
        decode_plan = make_streaming_decode_plan(indexed.frame_index, positions)
        read_plan = make_video_read_plan(indexed.frame_index, decode_plan, size)
        start, stop = read_plan.start_decode_index, read_plan.stop_decode_index
        frames = pa.Table.from_arrays(
            [
                pa.nulls(stop - start, type=field.type)
                if getattr(indexed.frame_index, field.name) is None
                else pa.array(getattr(indexed.frame_index, field.name)[start:stop], type=field.type)
                for field in FRAME_INDEX_SCHEMA
            ],
            schema=FRAME_INDEX_SCHEMA,
        )
        metadata = attrs.evolve(
            indexed.metadata,
            frame_count=len(frames),
            keyframe_count=int(np.count_nonzero(frames["is_keyframe"].to_numpy())),
        )
        frame_index = Mp4FrameIndex.from_frame_index_table(
            frames,
            time_base_num=metadata.time_base_num,
            time_base_den=metadata.time_base_den,
            elst_bytes=metadata.elst_bytes,
        )
        source.set_ranges(read_plan.ranges, file_size=read_plan.file_size)
        return StreamingCameraSensor(
            source,
            metadata=metadata,
            frame_index=frame_index,
            alignment_field=VideoFrameAlignmentField(source_spec["camera_alignment_field"]),
            moov_bytes=indexed.moov_bytes,
        ).sample(spec, policy=NearestTimestampPolicy(max_delta_ns=self.config.video.max_delta_ns))

    def _existing(
        self, work: dict[str, Any], entry: dict[str, Any], sensor: StreamingCameraSensor
    ) -> dict[str, Any] | None:
        destination = clip_media_uri(
            clip_dir_uri(self.config.output.path, entry["source_session_id"], entry["clip_id"]),
            work["source"]["sensor_key"],
        )
        uri = output_index_uri(destination)
        existing = find_output_index(destination, uri=uri, storage_profile=self.setup.storage_profile)
        if existing is None:
            return None
        row = existing.to_pylist()[0]
        grid = sampling_grid_ns(_span(entry), self.config)
        positions = find_closest_indices(sensor.timestamps_ns, grid)
        if (
            row["split_contract_digest"] != self.setup.split_contract_digest
            or row["alignment_timestamps_ns"] != grid.tolist()
            or row["source_timestamps_ns"] != sensor.timestamps_ns[positions].tolist()
        ):
            msg = f"Output index conflicts with the current split contract: {destination}"
            raise ValueError(msg)
        try:
            validate_output_index(
                existing, uri=uri, storage_profile=self.setup.storage_profile, client=self.setup.client(destination)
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
                "clip_bytes": row["media_size_bytes"],
                **index_descriptor(existing, uri=uri),
            },
        )

    def _encode_camera(
        self, window: StreamingCameraData, entry: dict[str, Any], source_spec: dict[str, Any]
    ) -> dict[str, Any]:
        destination = clip_media_uri(
            clip_dir_uri(self.config.output.path, entry["source_session_id"], entry["clip_id"]),
            source_spec["sensor_key"],
        )
        with tempfile.TemporaryDirectory() as staging:
            local = Path(staging) / f"{entry['clip_id']}.mp4"
            written = encode_frames_to_path(
                split.decode_window(window),
                local,
                fps=self.config.clip.sampling_fps,
                encoder=self.config.video.encoder.video_encoder,
                bitrate=self.config.video.encoder.video_bitrate,
                gop_size=self.config.video.encoder.gop_size,
                faststart=self.config.video.encoder.faststart,
                decode_pool=self.decode_pool,
            )
            if written != entry["expected_row_count"] or not np.array_equal(
                window.align_timestamps_ns, sampling_grid_ns(_span(entry), self.config)
            ):
                msg = "Encoded clip differs from its planned sampling grid"
                raise ValueError(msg)
            table, index_artifact = prepare_output_index(
                local,
                destination=destination,
                uri=output_index_uri(destination),
                session_id=entry["source_session_id"],
                camera_key=source_spec["sensor_key"],
                alignment_timestamps_ns=window.align_timestamps_ns,
                source_timestamps_ns=window.sensor_timestamps_ns,
                split_contract_digest=entry["split_contract_digest"],
                storage_profile=self.config.execution.storage_profile,
            )
            try:
                descriptor = retry_storage(
                    partial(
                        publish_prepared_output_index,
                        table,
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

    def _mcap(self, payload: bytes, work: dict[str, Any]) -> Iterator[dict[str, Any]]:
        sensor = self.config.sensors[work["source"]["sensor_key"]]
        try:
            if sensor.sensor_type == "gps":
                gps_writer, decoded = split.read_gps_payload(payload, sensor)
                cuts = None
            else:
                writer = McapSpanWriter(payload, sensor.topic)
                cuts = iter(writer.iter_spans([_span(p["episode"]) for p in work["episode_plans"]]))
        except Exception as error:  # noqa: BLE001 -- malformed source affects every planned span
            for plan in work["episode_plans"]:
                yield _failed(work, plan["episode"], error, "split_sensor")
            return
        for position, plan in enumerate(work["episode_plans"]):
            entry = plan["episode"]
            if cuts is not None:
                try:
                    cut = next(cuts)
                except Exception as error:  # noqa: BLE001 -- a failed iterator cannot advance for later spans
                    for pending in work["episode_plans"][position:]:
                        yield _failed(work, pending["episode"], error, "split_sensor")
                    return
            try:
                data = (
                    split.aligned_clip_payload(
                        gps_writer,
                        decoded,
                        split.gps_policy(sensor),
                        _span(entry),
                        sampling=str(sensor.sampling),
                        config=self.config,
                    )
                    if cuts is None
                    else split.mcap_clip_payload(writer, cut)
                )
                destination = clip_media_uri(
                    clip_dir_uri(self.config.output.path, entry["source_session_id"], entry["clip_id"]),
                    work["source"]["sensor_key"],
                    ".mcap",
                )
                outcome = split.sensor_outcome(
                    work["source"],
                    entry,
                    {
                        "clip_location": destination,
                        "clip_bytes": len(data),
                        "media_sha256": hashlib.sha256(data).hexdigest(),
                        "mp4_index_uri": None,
                        "index_sha256": None,
                    },
                )
                try:
                    retry_storage(
                        partial(
                            write_media,
                            destination,
                            data,
                            storage_profile=self.setup.storage_profile,
                            client=self.setup.client(destination, overwrite=True),
                        )
                    )
                    result = outcome
                except Exception as error:  # noqa: BLE001 -- an upload failure affects one clip
                    result = _failed(work, entry, error, "upload_sensor")
            except Exception as error:  # noqa: BLE001 -- represent per-clip failures
                result = _failed(work, entry, error, "split_sensor")
            yield result
