# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare bounded RGB crops on decode workers and score them on the model actor."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from huggingface_hub.constants import SAFETENSORS_SINGLE_FILE

from cosmos_curator.models.aesthetic_head import MLP, load_aesthetic_head
from cosmos_curator.models.clip_preprocessing import clip_resize_and_crop
from cosmos_curator.models.clip_vision import CLIPVisionEmbedder
from cosmos_curator.models.registry import resolve_registered_model, validate_model_directory
from cosmos_curator.next.filters.aesthetic.config import AESTHETIC_MODEL_KEYS, AestheticFilterConfig
from cosmos_curator.next.filters.base import FilterFrame, FrameSample
from cosmos_curator.next.filters.contracts import FilterResult


def _model_paths() -> tuple[Path, Path]:
    """Return the CLIP directory and the head file that preflight checks and load opens."""
    clip_key, aesthetic_key = AESTHETIC_MODEL_KEYS
    return (
        resolve_registered_model(clip_key).runtime_model_dir,
        resolve_registered_model(aesthetic_key).runtime_model_dir / SAFETENSORS_SINGLE_FILE,
    )


class AestheticFilter:
    """Reuse one loaded CLIP vision tower and aesthetic head for every media item in an actor."""

    def __init__(self, config: AestheticFilterConfig) -> None:
        """Bind import-light settings without loading weights."""
        self._config = config
        self._embedder: CLIPVisionEmbedder
        self._head: MLP
        self._batch_size: int

    @property
    def config(self) -> AestheticFilterConfig:
        """Return the configured score identity and sampling rule."""
        return self._config

    def preflight(self) -> None:
        """Check for CLIP's root config, a weight file anywhere under its directory, and the aesthetic head file."""
        clip_key, aesthetic_key = AESTHETIC_MODEL_KEYS
        clip_dir, head_path = _model_paths()
        validate_model_directory(clip_dir, model_key=clip_key)
        if not head_path.is_file():
            msg = (
                f"Missing {aesthetic_key} weights at {head_path}. "
                f"Run: pixi run --as-is model-download --models {aesthetic_key}"
            )
            raise FileNotFoundError(msg)

    def prepare(self, frame: FilterFrame) -> npt.NDArray[np.uint8]:
        """Return the model-sized uint8 RGB crop for Arrow transport."""
        # torch.tensor copies; torch.from_numpy and torch.as_tensor warn on the shared read-only array.
        chw = torch.tensor(frame.rgb()).permute(2, 0, 1)
        return clip_resize_and_crop(chw).permute(1, 2, 0).numpy()

    def load(self, *, batch_size: int) -> None:
        """Load CLIP and its aesthetic head in the GPU actor only."""
        if not torch.cuda.is_available():
            msg = "The aesthetic scorer requires a CUDA device"
            raise RuntimeError(msg)
        clip_dir, head_path = _model_paths()
        device = torch.device("cuda")
        self._embedder = CLIPVisionEmbedder(clip_dir, device=device)
        self._head = load_aesthetic_head(head_path, device=device)
        self._batch_size = batch_size

    def evaluate(
        self,
        prepared: Sequence[npt.NDArray[np.uint8]],
        sample: FrameSample,  # noqa: ARG002 -- grid weights do not affect a minimum
    ) -> FilterResult:
        """Return the least score across distinct samples, regardless of their weights."""
        frames = np.asarray(prepared)
        minima: list[torch.Tensor] = []
        for start in range(0, len(frames), self._batch_size):
            # torch.tensor copies; torch.from_numpy and torch.as_tensor warn on Arrow's read-only buffer.
            crops = torch.tensor(frames[start : start + self._batch_size], device=self._embedder.device)
            minima.append(self._head(self._embedder(crops.permute(0, 3, 1, 2))).min())
        score = float(torch.stack(minima).min().item())
        return FilterResult(name=self._config.name, kind=self._config.kind, passed=None, score=score)
