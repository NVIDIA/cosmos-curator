# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit model adapters; adding a registered weight alone does not qualify a profile."""

import copy
from functools import lru_cache
from typing import Any

MAX_TOKENS = 4096
MAX_MODEL_LEN = 32768
QWEN3_VL_FRAME_POLICY: dict[str, Any] = {
    "resize": "pyav_shrink_only_floor_grid_v1",
    "max_pixels_per_frame": 1_572_864,
    "multiple": 32,
    "interpolation": "bicubic",
}
QWEN3_8_27B: dict[str, Any] = {
    "prepare_multimodal_content_format": "openai",
    "max_model_len": MAX_MODEL_LEN,
    "max_tokens": MAX_TOKENS,
    "video_frame_policy": QWEN3_VL_FRAME_POLICY.copy(),
    "chat_template_kwargs": {"enable_thinking": False},
    "prepare_model_config_kwargs": {},
    "request_mm_processor_kwargs": {"do_sample_frames": False},
    "engine_kwargs": {"media_io_kwargs": {"video": {"num_frames": 16, "fps": 2}}},
}
COSMOS3_NANO: dict[str, Any] = {
    "prepare_multimodal_content_format": "openai",
    "max_model_len": MAX_MODEL_LEN,
    "max_tokens": MAX_TOKENS,
    "video_frame_policy": QWEN3_VL_FRAME_POLICY.copy(),
    "chat_template_kwargs": {},
    "assistant_prefill": "<think></think>",
    "prepare_model_config_kwargs": {"hf_overrides": {"architectures": ["Cosmos3ForConditionalGeneration"]}},
    "request_mm_processor_kwargs": {"do_sample_frames": False},
    "engine_kwargs": {
        "hf_overrides": {"architectures": ["Cosmos3ForConditionalGeneration"]},
        "dtype": "bfloat16",
        "mm_encoder_tp_mode": "data",
        "limit_mm_per_prompt": {"image": 0, "video": 1},
        "media_io_kwargs": {"video": {"num_frames": 16, "fps": 2}},
    },
}


def resolve_model_profile(key: str) -> dict[str, Any]:
    """Resolve only reviewed profiles, returning independent effective settings."""
    profiles = {
        "qwen3_8_27b_fp8": QWEN3_8_27B,
        "qwen3_8_27b": QWEN3_8_27B,
        "cosmos3_nano": COSMOS3_NANO,
    }
    if key not in profiles:
        msg = f"unsupported CoC model profile: {key}"
        raise ValueError(msg)
    return copy.deepcopy(profiles[key])


@lru_cache(maxsize=1)
def load_processor(model_dir: str) -> Any:  # noqa: ANN401 -- transformers processor interface
    """Load the explicit adapter's local processor for admission."""
    from transformers import AutoProcessor  # noqa: PLC0415

    return AutoProcessor.from_pretrained(model_dir, local_files_only=True)  # type: ignore[no-untyped-call]
