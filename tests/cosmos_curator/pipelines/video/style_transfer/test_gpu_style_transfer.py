# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""style-transfer environment tests for Pillow frame conversion and Cosmos3 transfer.

The generation test skips without a GPU or staged ``nvidia/Cosmos3-Nano`` weights.
The frame-conversion test does not: it is the output path ``generate`` uses when
vLLM-Omni returns Pillow frames.
"""

import io
from pathlib import Path

import numpy as np
import pytest

from cosmos_curator.core.utils.model.model_utils import get_local_dir_for_weights_name
from cosmos_curator.models.style_transfer import (
    Cosmos3OmniTransferModel,
    StyleTransferParams,
    _frame_to_hwc_uint8,
)

# Smallest Cosmos3 resolution bucket, and a 4k+1 frame count so the diffusion
# window is valid without a cookbook-length 121-frame clip.
_RESOLUTION = "256"
_NUM_FRAMES = 5
_HEIGHT = 64
_WIDTH = 64

pytestmark = pytest.mark.env("style-transfer")


def test_frame_conversion_uses_pillow_rgb() -> None:
    """Convert a Pillow image to uint8 HWC with this environment's Pillow."""
    from PIL import Image  # noqa: PLC0415

    image = Image.new("RGB", (_WIDTH, _HEIGHT), (10, 20, 30))
    converted = _frame_to_hwc_uint8(image)
    assert converted.shape == (_HEIGHT, _WIDTH, 3)
    assert converted.dtype == np.uint8
    assert converted[0, 0].tolist() == [10, 20, 30]


def test_cosmos3_nano_transfer_returns_video(tmp_path: Path) -> None:
    """Generate one edge transfer so vLLM-Omni and diffusers handle a real clip."""
    import av  # noqa: PLC0415
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        pytest.skip("style-transfer generation requires a GPU")
    weights = get_local_dir_for_weights_name("nvidia/Cosmos3-Nano")
    if not weights.exists():
        pytest.skip(f"Cosmos3-Nano weights not staged at {weights}")

    vision_frames = np.zeros((_NUM_FRAMES, _HEIGHT, _WIDTH, 3), dtype=np.uint8)
    vision_frames[:, 16:48, 16:48] = 200
    params = StyleTransferParams(
        prompt="a watercolor painting",
        negative_prompt="blurry, low quality",
        control="edge",
        control_guidance=1.5,
        guidance=3.0,
        seed=2026,
        resolution=_RESOLUTION,
        fps=8,
        num_frames=_NUM_FRAMES,
        num_video_frames_per_chunk=93,
        num_conditional_frames=1,
        edge_preset="high",
        blur_preset="low",
    )
    model = Cosmos3OmniTransferModel(variant="cosmos3_nano", num_gpus=1, guardrails=False)
    try:
        model.setup()
        result = model.generate(
            vision_frames=vision_frames,
            control_paths=None,
            params=params,
            work_dir=tmp_path,
        )
    finally:
        model.shutdown()

    assert result.num_frames > 0
    assert len(result.mp4_bytes) > 0

    with av.open(io.BytesIO(result.mp4_bytes)) as container:
        decoded = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    assert decoded
    assert decoded[0].ndim == 3
    assert decoded[0].shape[-1] == 3
    assert decoded[0].dtype == np.uint8
