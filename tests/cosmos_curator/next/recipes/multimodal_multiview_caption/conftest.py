# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical synthetic episodes for joint-caption tests."""

from collections.abc import Callable
from pathlib import Path

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.multimodal_multiview_caption.config import ResolvedMultiviewCaptionConfig
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from tests.cosmos_curator.next.recipes.multimodal_caption import conftest as source_fixtures

camera = source_fixtures.camera
episode = source_fixtures.episode
sensor = source_fixtures.sensor


@pytest.fixture
def config(tmp_path: Path) -> ResolvedMultiviewCaptionConfig:
    """One independently configured joint caption result pair."""
    return ResolvedMultiviewCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "multimodal-multiview-caption",
            "input": {"episodes_lance_uri": str(tmp_path / "episodes.lance")},
            "context": {
                "variant": "video_only",
                "cameras": [{"camera_key": "front_wide"}, {"camera_key": "front_left"}],
            },
            "inference": {"prompt": {"mode": "default"}},
            "execution": {"rows_per_checkpoint": 1, "publication_memory_gib": 0.25},
        }
    )


@pytest.fixture
def multi_view_config(tmp_path: Path) -> dict:
    """Standalone camera selection."""
    return {
        "schema_version": 1,
        "kind": "multimodal-multiview-caption",
        "input": {"episodes_lance_uri": str(tmp_path / "episodes.lance")},
        "context": {"variant": "video_only", "cameras": [{"camera_key": "right"}, {"camera_key": "front"}]},
        "inference": {"prompt": {"mode": "default"}},
        "execution": {"media_batch_size": 1, "inference_batch_size": 1, "max_concurrent_batches": 1},
    }


@pytest.fixture
def episode_dataset_factory(tmp_path: Path) -> Callable:
    """Write canonical episodes without starting Ray."""

    def create(*, rows: list) -> tuple[str, lance.LanceDataset]:
        uri = str(tmp_path / "input.lance")
        ds = lance.write_dataset(pa.Table.from_pylist(rows, schema=EPISODE_SCHEMA), uri, data_storage_version="2.2")
        return uri, ds

    return create
