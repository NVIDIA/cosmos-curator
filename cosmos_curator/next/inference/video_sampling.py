# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configure frame sampling for recipes whose video policy comes from configuration."""

from typing import Any, Final, Self

from loguru import logger
from pydantic import Field, model_validator

from cosmos_curator.next.core.config import ConfigSection

# The loader hands over uint8 RGB, so one pixel costs three bytes in the payload
# the media-carrying stages queue. This is the payload format, not a tuning knob.
_BYTES_PER_DECODED_PIXEL: Final = 3

# VideoMediaIO's own ``num_frames`` default, which it hands to whichever backend
# resolves. Restated here because the payload ceiling depends on it and nothing
# in this repo would look different if a vLLM release moved it. It bounds the
# payload only for a backend that HONOURS num_frames; one deriving its count from
# fps and duration ignores it, and the derived reservation is then too small
# rather than merely imprecise. Configuring the temporal group avoids the
# question entirely, which is why taking this path warns. It is not configurable:
# an override here would size a reservation without changing the backend default.
_LOADER_DEFAULT_NUM_FRAMES: Final = 32


class VideoSamplingConfig(ConfigSection):
    """Define optional video sampling, pixel bounds, and a processor-native frame pixel cap.

    All fields are semantic: the exact mappings emitted by this class enter both
    vLLM construction and the recipe's result contract. Curator validates value
    categories and ordering only; vLLM owns processor compatibility and
    token/context admission.
    """

    fps: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Optional target frames per second. Set it together with min_frames and "
            "max_frames; null delegates temporal behavior to the selected backend."
        ),
    )
    min_frames: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional positive sampling floor. Set it together with fps and max_frames; "
            "changing it changes results and their digest."
        ),
    )
    max_frames: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional positive sampling ceiling. Set it together with fps and min_frames; "
            "changing it changes results and their digest."
        ),
    )
    min_pixels: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional processor-native pixel floor. Set it together with max_pixels; "
            "null delegates pixel behavior to the selected backend."
        ),
    )
    max_pixels: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional processor-native pixel ceiling. Set it together with min_pixels; "
            "null delegates pixel behavior to the selected backend."
        ),
    )
    max_video_tokens: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Optional processor-native token budget for the processor's frame pixel cap; setting it also passes "
            "`cap_pixels_per_frame=true`. The selected processor defines its unit (a per-frame ceiling or a "
            "whole-video budget). Null passes neither key."
        ),
    )

    @model_validator(mode="after")
    def _require_ordered_bounds(self) -> Self:
        """Require complete optional groups and ordered bounds."""
        temporal_values = (self.fps, self.min_frames, self.max_frames)
        if any(value is None for value in temporal_values) and any(value is not None for value in temporal_values):
            msg = "fps, min_frames, and max_frames must be set together or all be null"
            raise ValueError(msg)
        if self.min_frames is not None and self.max_frames is not None and self.max_frames < self.min_frames:
            msg = f"max_frames must be at least min_frames, got {self.max_frames} < {self.min_frames}"
            raise ValueError(msg)
        if (self.min_pixels is None) != (self.max_pixels is None):
            msg = "min_pixels and max_pixels must be set together or both be null"
            raise ValueError(msg)
        if self.min_pixels is not None and self.max_pixels is not None and self.max_pixels < self.min_pixels:
            msg = f"max_pixels must be at least min_pixels, got {self.max_pixels} < {self.min_pixels}"
            raise ValueError(msg)
        return self

    def media_io_kwargs(self) -> dict[str, Any]:
        """Return a complete temporal group, or delegate to the backend."""
        # ``num_frames`` is absent because it would COEXIST with fps rather than
        # refine it. vLLM does have a rule making the two exclusive, but it fires
        # only when a per-request mapping overrides a config-level one, and this
        # mapping is config-level with no per-request counterpart. Emitting both
        # would leave num_frames bound to VideoMediaIO's named parameter and fps
        # loose in its **kwargs, and which one decides sampling would then be the
        # resolved backend's business rather than this config's.
        #
        # The empty mapping below is delegation, not "no sampling": VideoMediaIO
        # applies its own num_frames default to whichever backend resolves.
        if self.fps is None:
            return {}
        return {
            "video": {
                "fps": self.fps,
                "min_frames": self.min_frames,
                "max_frames": self.max_frames,
            }
        }

    def mm_processor_kwargs(self) -> dict[str, Any]:
        """Return configured pixel bounds and frame pixel cap overrides; omit unset controls."""
        kwargs: dict[str, Any] = {}
        if self.min_pixels is not None:
            kwargs.update(min_pixels=self.min_pixels, max_pixels=self.max_pixels)
        if self.max_video_tokens is not None:
            # The processor reads the budget from its constructed instance, so this mapping must reach the engine
            # build, not a per-request copy. The flag is explicit because an unset flag defers to a processor default
            # the contract cannot see.
            kwargs.update(cap_pixels_per_frame=True, max_video_tokens=self.max_video_tokens)
        return kwargs

    def decoded_media_bytes_per_row(self, frame_pixels: int, *, frame_ceiling: int | None = None) -> int:
        """Size one decoded RGB payload from the source frame pixels and frame ceiling.

        A caller can supply a proven ceiling for its loader and input; it lowers
        the configured ceiling but never raises it. Without either, warn that
        the loader default bounds only backends that honor it.

        Raises:
            ValueError: If the caller supplies a nonpositive ceiling.

        """
        if frame_ceiling is not None and frame_ceiling <= 0:
            msg = f"frame_ceiling must be positive, got {frame_ceiling}"
            raise ValueError(msg)
        # The CEILING, not a typical row: this sizes a memory reservation, and one
        # admitting the average row is exceeded by every row above it.
        frames = min((bound for bound in (self.max_frames, frame_ceiling) if bound is not None), default=None)
        if frames is not None:
            return frames * frame_pixels * _BYTES_PER_DECODED_PIXEL

        # Warn rather than refuse: delegating temporal behavior to the backend stays
        # a supported mode, but the bound below is then read off a dependency default
        # instead of this run's own config, so an operator should see which of the
        # two produced the reservation they are being scheduled against.
        logger.warning(
            f"video.max_frames is unset, so the media reservation assumes vLLM's own "
            f"{_LOADER_DEFAULT_NUM_FRAMES}-frame default. That bounds the payload only for a backend "
            f"honoring num_frames; one sampling by fps and duration can exceed it and overrun the "
            f"reservation. Set video.fps, video.min_frames and video.max_frames to bound it here."
        )
        return _LOADER_DEFAULT_NUM_FRAMES * frame_pixels * _BYTES_PER_DECODED_PIXEL
