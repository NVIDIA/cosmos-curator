# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Define CLIP's spatial preprocessing and normalization constants independently of model loading."""

from typing import TYPE_CHECKING, Final, cast

if TYPE_CHECKING:
    import torch

CLIP_IMAGE_SIZE: Final = 224
# Copied from the legacy `clip.py` adapter, which stays unchanged on purpose; change both together.
# `test_real_aesthetic_minimum_published_to_lance` scores real weights through this path and through
# the legacy `CLIPAestheticScorer`, and fails when the two drift apart.
CLIP_MEAN: Final = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD: Final = (0.26862954, 0.26130258, 0.27577711)


# Copied from the resize and center crop in the legacy `clip.py` adapter, which stays unchanged on purpose; change
# both together. `test_aesthetic_preparation_matches_legacy_spatial_transform` compares it with those transforms on a
# non-square frame.
def clip_resize_and_crop(images: "torch.Tensor") -> "torch.Tensor":
    """Resize the shorter edge, then center-crop CHW or NCHW images."""
    # Keep the input geometry importable without loading the image runtime.
    from torchvision.transforms import InterpolationMode, functional  # type: ignore[import-untyped]  # noqa: PLC0415

    return cast(
        "torch.Tensor",
        functional.center_crop(
            functional.resize(images, CLIP_IMAGE_SIZE, interpolation=InterpolationMode.BICUBIC, antialias=True),
            CLIP_IMAGE_SIZE,
        ),
    )
