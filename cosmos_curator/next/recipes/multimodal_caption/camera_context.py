# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select caption frames from episode indexes before preparing model media."""

import base64
import io
from contextlib import closing
from fractions import Fraction
from typing import TYPE_CHECKING

import av
import pyarrow as pa

from cosmos_curator.next.recipes.multimodal_split.episode_views import prepare_episode_view
from cosmos_curator.sensors.clocks import ClockMapping
from cosmos_curator.sensors.containers.mp4.writer import write_mp4
from cosmos_curator.sensors.exceptions import AlignmentError

if TYPE_CHECKING:
    from cosmos_curator.next.recipes.video_caption.inference import ContextStage


def prepare_camera_context_batch(  # noqa: PLR0913 -- explicit storage, sampling, and optional context.
    batch: pa.Table,
    *,
    storage_profile: str,
    attempts: int,
    camera_key: str,
    video_fps: float,
    max_delta_ns: int,
    clock_mapping: ClockMapping | None = None,
    ego_stage: "ContextStage | None" = None,
) -> pa.Table:
    """Sample the original indexed frame timeline, then optionally append trajectory context."""
    video_urls = batch["video_data_url"].to_pylist()
    error_types = batch["download_error_type"].to_pylist()
    error_messages = batch["download_error_message"].to_pylist()
    for position, row in enumerate(batch.select(["episode", "download_error_type"]).to_pylist()):
        if row["download_error_type"] is not None:
            continue
        episode = row["episode"]
        payload = base64.b64decode(video_urls[position].split(",", 1)[1], validate=True)
        try:
            encoded = io.BytesIO()
            with (
                prepare_episode_view(
                    episode,
                    camera_key,
                    media_payload=payload,
                    video_fps=video_fps,
                    max_delta_ns=max_delta_ns,
                    storage_profile=storage_profile,
                    clock_mapping=clock_mapping,
                ) as view,
                closing(view.frames()) as frames,
            ):
                write_mp4(
                    (pixels for _, _, pixels in frames),
                    encoded,
                    fps=Fraction(str(video_fps)),
                    encoder="h264",
                    bitrate_bps=8_000_000,
                    gop_size=30,
                )
            video_urls[position] = "data:video/mp4;base64," + base64.b64encode(encoded.getvalue()).decode("ascii")
        except av.codec.codec.UnknownCodecError:
            raise
        except AlignmentError as exc:
            video_urls[position] = None
            error_types[position] = type(exc).__name__
            error_messages[position] = f"{exc.reason.value}: max_delta_ns={max_delta_ns}"
        except (ValueError, KeyError, av.error.FFmpegError) as exc:
            video_urls[position] = None
            error_types[position] = type(exc).__name__
            error_messages[position] = f"Invalid indexed camera ({type(exc).__name__})"
    for name, values in (
        ("video_data_url", video_urls),
        ("download_error_type", error_types),
        ("download_error_message", error_messages),
    ):
        field = batch.schema.field(name)
        batch = batch.set_column(batch.schema.get_field_index(name), field, pa.array(values, type=field.type))
    return batch if ego_stage is None else ego_stage(batch, storage_profile=storage_profile, attempts=attempts)
