# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scoped, model-neutral samples of indexed cameras on one episode clock.

Encoding, prompts and publication belong to consumers. Frames are borrowed and
single-use: consume them inside the view's context, copying any retained pixels.
Episode, materialization, window and clock together identify a preparation;
playback timestamps and frame indices alone are not synchronization keys.
"""

import io
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from typing import Any

import numpy as np

from cosmos_curator.next.recipes.multimodal_split.output_index import (
    CameraIndexError,
    _camera_index_content,
    recorded_camera_index,
    require_episode_index,
)
from cosmos_curator.next.recipes.multimodal_split.records import resolve_camera_media, resolve_cameras
from cosmos_curator.next.utils.media_reader import MediaObjectError, MediaObjectReader
from cosmos_curator.sensors.clocks import ClockMapping
from cosmos_curator.sensors.containers.mp4.container import Mp4Container
from cosmos_curator.sensors.data._validation import require_strictly_increasing
from cosmos_curator.sensors.data.camera import CameraData
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder
from cosmos_curator.sensors.sampling.grid import SamplingGrid, make_ts_grid
from cosmos_curator.sensors.sampling.nearest import NearestTimestampSampler
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy
from cosmos_curator.sensors.sampling.spec import SamplingSpec
from cosmos_curator.sensors.sensor import Sensor


@contextmanager
def prepare_episode_view(  # noqa: PLR0913 -- source, sampling and explicit clock contract.
    episode: dict[str, Any],
    camera_key: str,
    *,
    media_payload: bytes,
    video_fps: float,
    max_delta_ns: int,
    storage_profile: str = "default",
    clock_mapping: ClockMapping | None = None,
    classify_content_errors: bool = False,
) -> Iterator[CameraData]:
    """Validate pre-read bytes and sample indexed source observations on a common grid.

    This entry point never fetches the MP4. It validates the exact index and
    descriptor binding, preserves inclusive tolerance and earlier-frame ties,
    and closes decode resources even when a consumer stops or raises.
    Opt-in content classification also checks query-clock support and indexed
    packet ranges before sampling; legacy callers leave those early checks disabled.
    """
    # Validate camera selection before index access.
    resolve_camera_media(episode, camera_key)
    index = require_episode_index(
        episode,
        camera_key,
        storage_profile=storage_profile,
        clock_mapping=clock_mapping,
        media_payload=media_payload,
        classify_content_errors=classify_content_errors,
    )
    with _camera_index_content(enabled=classify_content_errors):
        video_index, axis = recorded_camera_index(index)
    _, _, ticks = make_ts_grid(
        episode["start_ns"], exclusive_end_ns=episode["exclusive_end_ns"], sample_rate_hz=video_fps
    )
    if classify_content_errors:
        if clock_mapping is not None:
            low, high = clock_mapping.target_support_ns
            if np.any(ticks < low) or np.any(ticks > high):
                msg = f"Query exceeds clock mapping support [{low}, {high}] ns"
                raise CameraIndexError(msg)
        frame_index = video_index.video.frame_index
        # Subtract only after checking offsets, avoiding int64 range overflow.
        if (
            np.any(frame_index.offset < 0)
            or np.any(frame_index.offset > len(media_payload))
            or np.any(frame_index.size <= 0)
            or np.any(frame_index.size > len(media_payload) - frame_index.offset)
        ):
            msg = "Indexed packet range exceeds camera media payload"
            raise CameraIndexError(msg)
    duration = episode["exclusive_end_ns"] - episode["start_ns"]
    sampling = SamplingSpec(
        SamplingGrid(
            start_ns=episode["start_ns"],
            exclusive_end_ns=episode["exclusive_end_ns"],
            timestamps_ns=ticks,
            stride_ns=duration,
            duration_ns=duration,
        )
    )
    policy = NearestTimestampPolicy(max_delta_ns=max_delta_ns)
    with _camera_index_content(enabled=classify_content_errors):
        source_times = np.asarray(index.provenance["source_timestamps_ns"][0].as_py(), dtype=np.int64)
        mapped_times = source_times if clock_mapping is None else clock_mapping.map(source_times)
        # Keep timestamp-content errors classified here; the sensor owns selection.
        if len(ticks):
            if not len(mapped_times):
                msg = "source_timestamps_ns must be non-empty"
                raise ValueError(msg)
            require_strictly_increasing("source_timestamps_ns", mapped_times)
            require_strictly_increasing("requested_timestamps_ns", ticks)
    with io.BytesIO(media_payload) as source, Mp4Container(source, index=video_index) as container:
        sensor: Sensor[object, CameraData] = Sensor(
            packets=container.packets(track_id=video_index.video.metadata.track_id),
            decoder=CpuVideoDecoder(),
            time_axis=axis,
            clock_mapping=clock_mapping,
            sampler=NearestTimestampSampler(),
        )
        with closing(sensor.sample(sampling, policy=policy)) as batches:
            (selected,) = batches
            with closing(selected.frames()) as frames:
                # Own the frame iterator here even if the consumer never starts it.
                yield CameraData(
                    clock=selected.clock,
                    align_timestamps_ns=selected.align_timestamps_ns,
                    sensor_timestamps_ns=selected.sensor_timestamps_ns,
                    walk=frames,
                )


def prepare_episode_views(  # noqa: PLR0913 -- reader, ordered selection and clock policies.
    episode: dict[str, Any],
    camera_keys: Sequence[str],
    *,
    reader: MediaObjectReader,
    video_fps: float,
    max_delta_ns: int,
    storage_profile: str = "default",
    clock_mappings: Mapping[str, ClockMapping] | None = None,
    classify_content_errors: bool = False,
) -> Generator[CameraData]:
    """Read verified views sequentially in request order; consume each before advancing.

    Close this iterator when stopping early. A later failure invalidates the
    whole selection; callers must not publish partial success. Only one source
    MP4 and native decoder are live at a time.
    """
    cameras = resolve_cameras(episode, camera_keys)
    for camera in cameras:
        if camera["media_size_bytes"] <= 0:
            msg = "Recorded camera media size must be positive"
            raise MediaObjectError(msg)
        payload = reader.read(
            camera["media_location"],
            max_bytes=camera["media_size_bytes"],
            expected_size=camera["media_size_bytes"],
            expected_sha256=camera["media_sha256"],
        )
        with prepare_episode_view(
            episode,
            camera["camera_key"],
            media_payload=payload,
            video_fps=video_fps,
            max_delta_ns=max_delta_ns,
            storage_profile=storage_profile,
            clock_mapping=(clock_mappings or {}).get(camera["camera_key"]),
            classify_content_errors=classify_content_errors,
        ) as view:
            yield view
        del payload
