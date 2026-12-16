# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the artifact and frame contracts of the CLIP aesthetic filter."""

from pathlib import Path
from unittest.mock import Mock

import av
import numpy as np
import pyarrow as pa
import pytest
import torch
from torchvision import transforms  # type: ignore[import-untyped]

from cosmos_curator.core.utils import environment
from cosmos_curator.models.registry import resolve_registered_model
from cosmos_curator.next.filters.aesthetic import plugin as aesthetic_plugin
from cosmos_curator.next.filters.aesthetic.config import AestheticFilterConfig
from cosmos_curator.next.filters.base import FilterFrame
from cosmos_curator.next.filters.plugins import build_filter
from cosmos_curator.next.filters.stage import FrameFilterStage
from cosmos_curator.next.recipes.video_cut.config import ResolvedVideoCutConfig
from cosmos_curator.next.recipes.video_cut.transnetv2 import decode_sources
from tests.cosmos_curator.next.aesthetic_video import write_aesthetic_video


def test_aesthetic_preflight_requires_the_loadable_head(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that an unrelated weight file does not satisfy the head loader's exact path."""
    monkeypatch.setattr(environment, "CONTAINER_PATHS_MODEL_WEIGHT_CACHE_DIR", tmp_path)
    clip = resolve_registered_model("clip_vit").runtime_model_dir
    clip.mkdir(parents=True)
    (clip / "config.json").write_text("{}", encoding="utf-8")
    (clip / "model.safetensors").touch()
    head = resolve_registered_model("aesthetic_scorer").runtime_model_dir
    head.mkdir(parents=True)
    (head / "other.pt").touch()
    plugin = build_filter(AestheticFilterConfig(kind="aesthetic", name="quality"))

    with pytest.raises(FileNotFoundError, match=r"aesthetic_scorer.*model\.safetensors"):
        plugin.preflight()
    (head / "model.safetensors").touch()
    plugin.preflight()


def test_aesthetic_preparation_matches_legacy_spatial_transform() -> None:
    """Transport the same non-square frame crop that CLIP would make on CPU."""
    rgb = np.random.default_rng(0).integers(0, 256, size=(240, 360, 3), dtype=np.uint8)
    spatial = transforms.Compose(
        [transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224)]
    )
    expected = spatial(torch.from_numpy(rgb).permute(2, 0, 1)).permute(1, 2, 0).numpy()
    plugin = build_filter(AestheticFilterConfig(kind="aesthetic", name="quality"))
    np.testing.assert_array_equal(
        plugin.prepare(FilterFrame(av.VideoFrame.from_ndarray(rgb, format="rgb24"))), expected
    )


def test_aesthetic_plugin_accepts_video_cut_samples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Score the source-level samples that the PyAV source-cut host sends to the plugin."""
    clip_path = tmp_path / "aesthetic.mp4"
    write_aesthetic_video(clip_path)
    source = {
        "source_id": "source",
        "source_uri": "/data/source.mp4",
        "media_bytes": clip_path.read_bytes(),
        "media_error": None,
    }
    config = ResolvedVideoCutConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "video-cut",
            "input": {"uris": [str(clip_path)]},
            "output": {"media_root": str(tmp_path / "cuts")},
            "split": {"method": "transnetv2", "decoder": "pyav"},
            "source_gates": {"max_duration_s": 4.0},
            "source_filters": {"filters": [{"kind": "aesthetic", "name": "aesthetic"}]},
        }
    )
    assert config.source_filters is not None
    (aesthetic,) = config.source_filters.gpu_filters()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    embedder = Mock(side_effect=lambda crops: crops, device=torch.device("cpu"))
    monkeypatch.setattr(aesthetic_plugin, "CLIPVisionEmbedder", lambda _dir, **_kwargs: embedder)
    scores = torch.tensor([4.0, 1.0, 3.0])
    monkeypatch.setattr(aesthetic_plugin, "load_aesthetic_head", lambda _path, **_kwargs: lambda _embeds: scores)
    prepared = decode_sources(
        pa.Table.from_pylist([source]),
        execution=config.execution,
        gates=config.source_gates,
        block=config.source_filters,
    )
    assert prepared["error_stage"].null_count == 1
    scored = FrameFilterStage(filter_config=aesthetic, block=config.source_filters, batch_size=8)(prepared)
    assert scored["filter_results"].to_pylist() == [
        [{"name": "aesthetic", "kind": "aesthetic", "passed": None, "score": 1.0}]
    ]
