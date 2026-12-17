# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model-owned encoding, geometry and admission for separate camera videos."""

import copy
import io
import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Any, cast

import av
import numpy as np
import numpy.typing as npt

from cosmos_curator.next.recipes.video_caption.contracts import (
    SAMPLING_PARAMS,
    CaptionInferenceBindings,
    resolved_sampling_params,
)
from cosmos_curator.sensors.containers.mp4.writer import write_mp4

type RgbFrames = npt.NDArray[np.uint8]


class InputBudgetError(ValueError):
    """The unchanged episode/request cannot fit the adapter's input budget."""


class UnsupportedVideoShapeError(ValueError):
    """The source cannot be represented by the adapter's shrink-only geometry."""


@lru_cache(maxsize=1)
def _processor(model_dir: str) -> Any:  # noqa: ANN401 -- lazy Transformers interface.
    from transformers import AutoProcessor  # noqa: PLC0415

    return AutoProcessor.from_pretrained(model_dir, local_files_only=True)  # type: ignore[no-untyped-call]


@dataclass(frozen=True)
class MultiViewAdapter:
    """One model's multi-view encoding, admission and inference requirements.

    The request RGB budget bounds resized samples including temporal
    padding. It does not cap native codec allocations or total worker RAM.
    """

    video_fps: float
    max_pixels_per_frame: int
    spatial_multiple: int
    temporal_multiple: int
    max_model_len: int
    max_output_tokens: int
    bitrate_bps: int
    gop_size: int

    @property
    def rgb_bytes_per_visual_token(self) -> int:
        """Relate merged visual patches to effective request RGB bytes."""
        return self.temporal_multiple * self.spatial_multiple**2 * 3

    @property
    def max_request_rgb_bytes(self) -> int:
        """Bound actual resized request RGB by the full input context allowance."""
        return (self.max_model_len - self.max_output_tokens) * self.rgb_bytes_per_visual_token

    @property
    def vllm_max_media_preprocessing_bytes(self) -> int:
        """Return the engine preprocessing allowance for admitted video requests."""
        # Cover vLLM's estimate of video preprocessing storage plus its concatenation copy.
        return 2 * self.max_request_rgb_bytes

    def check_window(self, duration_ns: int, view_count: int) -> None:
        """Reject impossible row arithmetic before allocating a grid or fetching media."""
        if duration_ns <= 0:
            msg = "Episode interval must be nonempty"
            raise InputBudgetError(msg)
        # A conservative RGB lower bound, not a token estimate. Actual resized
        # dimensions and processor counts still determine admission later.
        minimum_count = max(1, int(duration_ns * self.video_fps // 1_000_000_000))
        self.check_request_rgb_bytes(
            self.effective_frame_count(minimum_count) * self.spatial_multiple**2 * 3 * view_count
        )

    def check_request_rgb_bytes(self, request_rgb_bytes: int) -> None:
        """Enforce the request RGB input budget, including effective padding."""
        if request_rgb_bytes > self.max_request_rgb_bytes:
            msg = f"Prepared RGB exceeds the adapter allowance ({self.max_request_rgb_bytes} bytes)"
            raise InputBudgetError(msg)

    def check_tokens(self, tokens: int) -> None:
        """Reserve the complete output allowance against the actual prepared request."""
        if tokens + self.max_output_tokens > self.max_model_len:
            msg = (
                f"Prepared request needs {tokens} input plus {self.max_output_tokens} output tokens; "
                f"context is {self.max_model_len}"
            )
            raise InputBudgetError(msg)

    def inference(self, view_count: int) -> CaptionInferenceBindings:
        """Derive one native video allowance for both preparation and inference."""
        limits = {"image": 0, "video": view_count}
        return CaptionInferenceBindings(
            video_fps=self.video_fps,
            prepare_model_config_kwargs={"limit_mm_per_prompt": limits.copy()},
            # Geometry is enforced before encoding. Skipping HF resize also
            # permits native temporal padding of one-frame videos.
            request_mm_processor_kwargs={"do_sample_frames": False, "do_resize": False},
            sampling_params=SAMPLING_PARAMS | {"max_tokens": self.max_output_tokens},
            engine_kwargs={
                "limit_mm_per_prompt": limits.copy(),
                "max_model_len": self.max_model_len,
                "media_io_kwargs": {"video": {"num_frames": -1, "fps": self.video_fps}},
            },
        )

    def contract(self, view_count: int) -> dict[str, Any]:
        """Expose effective result-defining values from the runtime authority."""
        inference = self.inference(view_count)
        return {
            "encoding": {"encoder": "h264", "bitrate_bps": self.bitrate_bps, "gop_size": self.gop_size},
            "geometry": {
                "resize": "shrink_only_floor_grid_bicubic_v1",
                "max_pixels_per_frame": self.max_pixels_per_frame,
                "spatial_multiple": self.spatial_multiple,
                "temporal_multiple": self.temporal_multiple,
            },
            "video_fps": self.video_fps,
            "max_model_len": self.max_model_len,
            "max_output_tokens": self.max_output_tokens,
            "max_request_rgb_bytes": self.max_request_rgb_bytes,
            "prepare_multimodal_content_format": "openai",
            "prepare_model_config_kwargs": dict(inference.prepare_model_config_kwargs),
            "request_mm_processor_kwargs": dict(inference.request_mm_processor_kwargs),
            "engine_kwargs": dict(inference.engine_kwargs),
            "chat_template_kwargs": dict(inference.chat_template_kwargs),
            "sampling_params": resolved_sampling_params(inference),
            "tokenize_in_engine": inference.tokenize_in_engine,
        }

    def dimensions(self, height: int, width: int) -> tuple[int, int]:
        """Shrink aspect-preservingly, flooring onto the model's spatial grid."""
        scale = min(1.0, math.sqrt(self.max_pixels_per_frame / (height * width)))
        multiple = self.spatial_multiple
        resized = (int(height * scale) // multiple * multiple, int(width * scale) // multiple * multiple)
        if min(resized) < multiple:
            msg = "Camera dimensions are too small for the model's spatial grid"
            raise UnsupportedVideoShapeError(msg)
        return resized

    def resize(self, pixels: RgbFrames, *, expected_dimensions: tuple[int, int] | None = None) -> RgbFrames:
        """Copy borrowed pixels into a retained, bounded RGB sample."""
        height, width = self.dimensions(*pixels.shape[:2])
        if expected_dimensions is not None and expected_dimensions != (height, width):
            msg = "Camera frame dimensions changed within the prepared video"
            raise UnsupportedVideoShapeError(msg)
        if pixels.shape[:2] == (height, width):
            return pixels.copy()
        return cast(
            "RgbFrames",
            (
                av.VideoFrame.from_ndarray(pixels, format="rgb24")
                .reformat(width=width, height=height, format="rgb24", interpolation="BICUBIC")
                .to_ndarray(format="rgb24")
            ),
        )

    def effective_frame_count(self, count: int) -> int:
        """Account for native processor temporal padding without inventing observations."""
        return count + -count % self.temporal_multiple

    def encode(self, frames: RgbFrames) -> bytes:
        """Encode already resized samples without changing their acquisition timeline."""
        output = io.BytesIO()
        write_mp4(
            iter(frames),
            output,
            fps=Fraction(str(self.video_fps)),
            encoder="h264",
            bitrate_bps=self.bitrate_bps,
            gop_size=self.gop_size,
        )
        return output.getvalue()

    def count_tokens(self, model_dir: str, messages: list[dict[str, Any]], videos: list[RgbFrames]) -> int:
        """Count the actual prepared request with the staged processor, before encoding."""
        from transformers.video_utils import VideoMetadata  # noqa: PLC0415

        processor = _processor(model_dir)
        video_processor = processor.video_processor
        if (
            video_processor.patch_size * video_processor.merge_size != self.spatial_multiple
            or video_processor.temporal_patch_size != self.temporal_multiple
        ):
            msg = "Staged processor geometry differs from the multi-view adapter"
            raise RuntimeError(msg)
        normalized = copy.deepcopy(messages)
        for message in normalized:
            if isinstance(message["content"], list):
                message["content"] = [
                    {"type": "video"} if part["type"] == "video_url" else part for part in message["content"]
                ]
        inference = self.inference(len(videos))
        text = processor.apply_chat_template(
            normalized, tokenize=False, add_generation_prompt=True, **inference.chat_template_kwargs
        )
        encoded = processor(
            text=[text],
            videos=videos,
            video_metadata=[
                VideoMetadata(total_num_frames=len(video), fps=self.video_fps, frames_indices=list(range(len(video))))
                for video in videos
            ],
            return_tensors="pt",
            **inference.request_mm_processor_kwargs,
        )
        return int(encoded["input_ids"].shape[-1])
