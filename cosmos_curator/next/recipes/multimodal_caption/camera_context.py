# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select caption frames from episode indexes before preparing model media."""

import base64
import io
from contextlib import closing
from fractions import Fraction

import av
import pyarrow as pa

from cosmos_curator.next.recipes.multimodal_split.output_index import recorded_camera_index, require_episode_index
from cosmos_curator.next.recipes.video_caption.inference import ContextStage
from cosmos_curator.sensors.clocks import ClockMapping
from cosmos_curator.sensors.containers.mp4.container import Mp4Container
from cosmos_curator.sensors.containers.mp4.writer import write_mp4
from cosmos_curator.sensors.data.camera import CameraData
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder
from cosmos_curator.sensors.exceptions import AlignmentError
from cosmos_curator.sensors.sampling.grid import SamplingGrid, make_ts_grid
from cosmos_curator.sensors.sampling.nearest import NearestTimestampSampler
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy
from cosmos_curator.sensors.sampling.spec import SamplingSpec
from cosmos_curator.sensors.sensor import Sensor


def prepare_camera_context_batch(  # noqa: PLR0913 -- explicit storage, sampling, and optional context.
    batch: pa.Table,
    *,
    storage_profile: str,
    attempts: int,
    camera_key: str,
    video_fps: float,
    max_delta_ns: int,
    clock_mapping: ClockMapping | None = None,
    ego_stage: ContextStage | None = None,
) -> pa.Table:
    """Sample the original indexed frame timeline, then optionally append trajectory context."""
    urls = batch["video_data_url"].to_pylist()
    error_types = batch["download_error_type"].to_pylist()
    error_messages = batch["download_error_message"].to_pylist()
    for position, row in enumerate(batch.select(["episode", "download_error_type"]).to_pylist()):
        if row["download_error_type"] is not None:
            continue
        episode = row["episode"]
        payload = base64.b64decode(urls[position].split(",", 1)[1], validate=True)
        try:
            index = require_episode_index(
                episode, camera_key, storage_profile=storage_profile, clock_mapping=clock_mapping, media_payload=payload
            )
            video_index, axis = recorded_camera_index(index)
            _, _, ticks = make_ts_grid(
                episode["start_ns"], exclusive_end_ns=episode["exclusive_end_ns"], sample_rate_hz=video_fps
            )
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
            encoded = io.BytesIO()
            with io.BytesIO(payload) as source, Mp4Container(source, index=video_index) as container:
                sensor: Sensor[object, CameraData] = Sensor(
                    packets=container.packets(track_id=video_index.video.metadata.track_id),
                    decoder=CpuVideoDecoder(),
                    time_axis=axis,
                    clock_mapping=clock_mapping,
                    sampler=NearestTimestampSampler(),
                )
                with closing(
                    sensor.sample(sampling, policy=NearestTimestampPolicy(max_delta_ns=max_delta_ns))
                ) as batches:
                    (selected,) = batches
                    with closing(selected.frames()) as frames:
                        write_mp4(
                            (pixels for _, _, pixels in frames),
                            encoded,
                            fps=Fraction(str(video_fps)),
                            encoder="h264",
                            bitrate_bps=8_000_000,
                            gop_size=30,
                        )
            urls[position] = "data:video/mp4;base64," + base64.b64encode(encoded.getvalue()).decode("ascii")
        except av.codec.codec.UnknownCodecError:
            raise
        except AlignmentError as exc:
            urls[position] = None
            error_types[position] = type(exc).__name__
            error_messages[position] = f"{exc.reason.value}: max_delta_ns={max_delta_ns}"
        except (ValueError, KeyError, av.error.FFmpegError) as exc:
            urls[position] = None
            error_types[position] = type(exc).__name__
            error_messages[position] = f"Invalid indexed camera ({type(exc).__name__})"
    for name, values in (
        ("video_data_url", urls),
        ("download_error_type", error_types),
        ("download_error_message", error_messages),
    ):
        field = batch.schema.field(name)
        batch = batch.set_column(batch.schema.get_field_index(name), field, pa.array(values, type=field.type))
    return batch if ego_stage is None else ego_stage(batch, storage_profile=storage_profile, attempts=attempts)
