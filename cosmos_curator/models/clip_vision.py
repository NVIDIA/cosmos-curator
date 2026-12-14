# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Embed CLIP image crops with the vision tower and its projection, loaded from local files."""

from pathlib import Path

import torch
from torchvision.transforms import functional  # type: ignore[import-untyped]
from transformers import CLIPVisionModelWithProjection

from cosmos_curator.models.clip_preprocessing import CLIP_MEAN, CLIP_STD


class CLIPVisionEmbedder:
    """Embed 224 x 224 uint8 RGB crops with CLIP's vision tower and projection.

    ``model_dir`` may hold a full CLIP checkpoint; loading skips the text tower's weights.
    """

    def __init__(self, model_dir: Path, *, device: torch.device) -> None:
        """Load the vision tower from local files only and keep it on ``device`` in eval mode."""
        # Passed explicitly: without a dtype, transformers v5 takes the checkpoint config's dtype,
        # so the computation would follow the library's default rule instead of this code.
        model: torch.nn.Module = CLIPVisionModelWithProjection.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.float32
        )
        self._model = model.to(device).eval()
        self._device = device

    @property
    def device(self) -> torch.device:
        """Return the device that crops must be on."""
        return self._device

    @torch.no_grad()
    def __call__(self, crops: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized embeddings for uint8 (N, 3, 224, 224) crops on :attr:`device`."""
        pixels = functional.convert_image_dtype(crops, torch.float32)
        pixels = functional.normalize(pixels, mean=CLIP_MEAN, std=CLIP_STD)
        embeds: torch.Tensor = self._model(pixel_values=pixels).image_embeds
        return embeds / torch.linalg.vector_norm(embeds, dim=-1, keepdim=True)  # type: ignore[no-any-return]
