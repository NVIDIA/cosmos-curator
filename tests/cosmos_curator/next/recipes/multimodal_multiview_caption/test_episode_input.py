# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Episode readiness before field registration, assets or Ray startup."""

from collections.abc import Callable
from copy import deepcopy
from unittest.mock import Mock

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.enrichment import inputs
from cosmos_curator.next.enrichment.contracts import FIELD_SET_METADATA, OWNER_METADATA
from cosmos_curator.next.recipes.multimodal_multiview_caption import pipeline
from cosmos_curator.next.recipes.multimodal_multiview_caption.bindings import resolve_runtime
from cosmos_curator.next.recipes.multimodal_multiview_caption.config import ResolvedMultiviewCaptionConfig
from cosmos_curator.next.recipes.multimodal_multiview_caption.episode_input import (
    project_episode_views,
    validate_multi_view_episode_input,
)
from cosmos_curator.next.recipes.multimodal_split.episode_input import representative_s3_media
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA

from .conftest import camera, episode


@pytest.mark.parametrize("case", ["typo", "disjoint", "duplicate_selected", "duplicate_unselected"])
def test_invalid_selection_precedes_registration_and_ray(
    multi_view_config: dict,
    episode_dataset_factory: Callable,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """Reject zero complete camera sets and structural ambiguity without claiming a namespace."""
    rows = [episode(0, camera_media=[camera("right", "a"), camera("front", "b")])]
    match = "duplicate camera descriptors"
    if case == "typo":
        multi_view_config["context"]["cameras"][0]["camera_key"] = "typo"
        match = "No input episode contains every selected camera"
    elif case == "disjoint":
        rows = [episode(0, camera_media=[camera("right", "a")]), episode(1, camera_media=[camera("front", "b")])]
        match = "No input episode contains every selected camera"
    else:
        duplicate = camera("right" if case == "duplicate_selected" else "other", "c")
        rows[0]["camera_media"].extend([duplicate, deepcopy(duplicate)])
    uri, dataset = episode_dataset_factory(rows=rows)
    multi_view_config["input"]["episodes_lance_uri"] = uri
    config = ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)
    forbidden = Mock(side_effect=AssertionError("Readiness must fail first"))
    monkeypatch.setattr(inputs, "register_fields", forbidden)
    monkeypatch.setattr(pipeline, "start_ray", forbidden)
    monkeypatch.setattr(pipeline, "validate_model_directory", forbidden)
    with pytest.raises(ValueError, match=match):
        pipeline.run_config(config)
    forbidden.assert_not_called()
    latest = lance.dataset(uri)
    assert latest.version == dataset.version
    assert set(resolve_runtime(config).fields.names).isdisjoint(latest.schema.names)


def test_partial_rows_remain_episode_work(episode_dataset_factory: Callable) -> None:
    """Accept partial rows alongside a complete row and preserve each intact physical episode."""
    uri, dataset = episode_dataset_factory(
        rows=[
            episode(0, camera_media=[camera("right", "a"), camera("front", "b")]),
            episode(1, camera_media=[camera("right", "a")]),
        ]
    )
    validate_multi_view_episode_input(dataset, uri=uri, camera_keys=("right", "front"))
    source = (
        dataset.to_table().append_column("fragment_id", pa.array([0, 0])).append_column("row_offset", pa.array([0, 1]))
    )
    projected = project_episode_views(source).to_pylist()
    assert [(row["fragment_id"], row["row_offset"], row["episode_id"]) for row in projected] == [
        (0, 0, "episode-0"),
        (0, 1, "episode-1"),
    ]
    assert len(projected[1]["episode"]["camera_media"]) == 1


def test_empty_input_needs_no_assets_or_ray(multi_view_config: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve empty-input no-op behavior for the list processing plan."""
    uri = multi_view_config["input"]["episodes_lance_uri"]
    lance.write_dataset(pa.Table.from_pylist([], schema=EPISODE_SCHEMA), uri, data_storage_version="2.2")
    forbidden = Mock(side_effect=AssertionError("Empty input must not start runtime work"))
    monkeypatch.setattr(pipeline, "start_ray", forbidden)
    monkeypatch.setattr(pipeline, "validate_model_directory", forbidden)
    summary = pipeline.run_config(ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config))
    assert summary["selected_rows"] == 0
    assert summary["terminal_counts"] == {"success": 0, "truncated": 0, "error": 0}
    forbidden.assert_not_called()


def test_s3_discovery_uses_available_selected_descriptors(episode_dataset_factory: Callable) -> None:
    """Discovery skips an absent view without weakening pinned-input readiness."""
    descriptor = camera("front", "a")
    descriptor["media_location"] = "s3://example-bucket/front.mp4"
    _, dataset = episode_dataset_factory(rows=[episode(0, camera_media=[descriptor])])
    assert representative_s3_media(dataset, camera_key=("right", "front")) == ("s3://example-bucket/front.mp4",)


def test_interrupted_startup_adopts_compatible_pending_columns_after_label_change(
    multi_view_config: dict, episode_dataset_factory: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupted startup leaves empty owned columns that a new camera label can adopt."""
    uri, _ = episode_dataset_factory(rows=[episode(0, camera_media=[camera("right", "a"), camera("front", "b")])])
    multi_view_config["input"]["episodes_lance_uri"] = uri
    config = ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)
    start_ray = Mock(side_effect=InterruptedError("Stop before runtime"))
    monkeypatch.setattr(pipeline, "start_ray", start_ray)
    with pytest.raises(InterruptedError, match="Stop before runtime"):
        pipeline.run_config(config)
    dataset = lance.dataset(uri)
    fields = resolve_runtime(config).fields
    for field in fields:
        assert dataset.schema.field(field.name).metadata == {
            OWNER_METADATA: b"multimodal-multiview-caption",
            FIELD_SET_METADATA: fields.names[0].encode(),
        }
        assert dataset.to_table(columns=[field.name])[field.name].null_count == dataset.count_rows()
    multi_view_config["context"]["cameras"][0]["label"] = "Other label"
    with pytest.raises(InterruptedError, match="Stop before runtime"):
        pipeline.run_config(ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config))
    assert start_ray.call_count == 2
