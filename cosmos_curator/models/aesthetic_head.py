# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the head that predicts an aesthetic score from a CLIP ViT-L/14 image embedding."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn


# Copied from the legacy `aesthetics.MLP`, which stays unchanged on purpose; change both together.
# The layer structure and attribute names fix the state-dict keys, so both load the same checkpoint.
# `test_real_aesthetic_minimum_published_to_lance` scores real weights through this path and through
# the legacy `CLIPAestheticScorer`, and fails when the two drift apart.
class MLP(nn.Module):
    """Map a 768-dimensional embedding to one aesthetic score."""

    def __init__(self) -> None:
        """Build the layers that the checkpoint's state dict fills."""
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(768, 1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 128),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.Dropout(0.1),
            nn.Linear(64, 16),
            nn.Linear(16, 1),
        )

    @torch.no_grad()
    def forward(self, embed: torch.Tensor) -> torch.Tensor:
        """Return one score per embedding, shaped (N, 1)."""
        return self.layers(embed)  # type: ignore[no-any-return]


def load_aesthetic_head(weights_path: Path, *, device: torch.device) -> MLP:
    """Load the head's safetensors file from local disk onto ``device`` in eval mode."""
    head = MLP()
    head.load_state_dict(load_file(weights_path))
    return head.to(device).eval()
