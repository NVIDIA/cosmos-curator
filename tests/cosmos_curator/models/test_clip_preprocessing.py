# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bound the CLIP resize and crop between the CPU, where the filter runs it, and the GPU, where legacy does."""

import numpy as np
import pytest
import torch

from cosmos_curator.models.clip_preprocessing import clip_resize_and_crop


@pytest.mark.env("default")
def test_cpu_and_cuda_crops_differ_only_by_rounding() -> None:
    """Keep the CPU and CUDA crops of one frame within one level of each other."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    # Noise puts many resized values near a rounding edge; the non-square frame needs both resize and crop.
    frame = torch.from_numpy(np.random.default_rng(0).integers(0, 256, size=(3, 240, 320), dtype=np.uint8))
    on_cpu = clip_resize_and_crop(frame).to(torch.int16)
    on_cuda = clip_resize_and_crop(frame.cuda()).cpu().to(torch.int16)
    # Both devices evaluate the same antialiased bicubic filter in float32 before rounding to uint8, so a value near a
    # rounding edge can land one level apart; a larger gap means the devices compute different filters.
    assert int((on_cpu - on_cuda).abs().max()) <= 1
