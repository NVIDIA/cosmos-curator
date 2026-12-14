# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pin the CLIP vision embedder to the full CLIP model's normalized image features."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torchvision import transforms  # type: ignore[import-untyped]
from transformers import CLIPConfig, CLIPModel

from cosmos_curator.models.clip_vision import CLIPVisionEmbedder

_TINY_TOWER = {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2}


def test_vision_embedder_matches_full_clip_image_features(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    """Embed read-only crops exactly as the full model's L2-normalized image features, from a full checkpoint."""
    # The vision class sizes its projection from vision_config, so a CLIP checkpoint repeats
    # projection_dim there; leaving it out would reinitialize the projection on load.
    config = CLIPConfig(
        text_config=_TINY_TOWER,
        vision_config=_TINY_TOWER | {"image_size": 224, "patch_size": 32, "projection_dim": 8},
        projection_dim=8,
    )
    CLIPModel(config).save_pretrained(tmp_path)
    frames = np.random.default_rng(0).integers(0, 256, size=(2, 224, 224, 3), dtype=np.uint8)
    frames.flags.writeable = False
    crops = torch.tensor(frames).permute(0, 3, 1, 2)
    # The legacy CLIP adapter's preprocessing; its resize and crop leave 224 x 224 crops unchanged.
    legacy_preprocess = transforms.Compose(
        [
            transforms.ConvertImageDtype(torch.float32),
            transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
        ]
    )
    with torch.no_grad():
        features = CLIPModel.from_pretrained(tmp_path).get_image_features(pixel_values=legacy_preprocess(crops))
    expected = features.pooler_output / torch.linalg.vector_norm(features.pooler_output, dim=-1, keepdim=True)

    actual = CLIPVisionEmbedder(tmp_path, device=torch.device("cpu"))(crops)

    # Loading the vision class from a full checkpoint may print a report of the skipped text-tower
    # weights; its format belongs to transformers.
    capfd.readouterr()
    assert torch.equal(actual, expected)
