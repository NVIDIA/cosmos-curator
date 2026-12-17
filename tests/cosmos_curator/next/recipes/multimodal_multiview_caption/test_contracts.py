# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Request construction, result contracts and persisted source identity."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.multimodal_multiview_caption import contracts as multi_view_contracts
from cosmos_curator.next.recipes.multimodal_multiview_caption.bindings import validate_readiness
from cosmos_curator.next.recipes.multimodal_multiview_caption.config import ResolvedMultiviewCaptionConfig
from cosmos_curator.next.recipes.multimodal_multiview_caption.contracts import MultiViewContract
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA

from .conftest import camera, episode


def _contract(value: dict) -> MultiViewContract:
    return MultiViewContract.resolve(ResolvedMultiviewCaptionConfig.resolve_data(value))


def _prepared(contract: MultiViewContract) -> dict:
    source = episode(0, camera_media=[camera("right", "a"), camera("front", "b")])
    views = contract.source_views(source)
    for view in views:
        view.update(sample_count=2, effective_frame_count=2, max_residual_ns=0)
    return {"episode": source, "fragment_id": 0, "row_offset": 0, "views": views, "prepared_token_count": 100}


@pytest.mark.parametrize("orphan_caption", [False, True])
def test_fragment_filter_skips_pending_but_keeps_orphan_captions(
    tmp_path: Path, multi_view_config: dict, *, orphan_caption: bool
) -> None:
    """Exercise the real Lance predicate, including the caption-without-metadata guard."""
    contract = _contract(multi_view_config)
    prepared = _prepared(contract)
    terminal = contract.build_terminal_row(prepared, caption="Caption", status="success")
    caption, metadata = contract.fields.names
    rows = [
        {**prepared["episode"], caption: terminal[caption], metadata: terminal[metadata]},
        {**episode(1), caption: None, metadata: None},
    ]
    if orphan_caption:
        rows.append({**episode(2), caption: "Orphan", metadata: None})
    dataset = lance.write_dataset(
        pa.Table.from_pylist(rows, schema=pa.schema([*EPISODE_SCHEMA, *contract.fields])),
        str(tmp_path / "fragments.lance"),
        data_storage_version="2.2",
    )
    fragment = dataset.get_fragments()[0]
    observed: list[str] = []

    def scan(**kwargs: Any) -> pa.Table:  # noqa: ANN401 -- observe the actual Lance scanner arguments.
        table = fragment.scanner(**kwargs).to_table()
        observed.extend(table["episode_id"].to_pylist())
        return table

    wrapped = Mock(scanner=Mock(side_effect=scan))
    if orphan_caption:
        with pytest.raises(ValueError, match="cannot have a visible caption"):
            contract.validate_fragment(wrapped)
        assert observed == ["episode-0", "episode-2"]
    else:
        contract.validate_fragment(wrapped)
        assert observed == ["episode-0"]


def test_literal_order_and_shared_time(multi_view_config: dict) -> None:
    """Preserve distinct payloads between matching camera headers and the exact caption instruction."""
    multi_view_config["inference"] = {"prompt": {"mode": "custom", "template": "Exact task.\n"}}
    multi_view_config["output"] = {"result_key": "task"}
    multi_view_config["context"]["cameras"][1]["label"] = "Forward view"
    contract = _contract(multi_view_config)
    source = _prepared(contract)["episode"]
    source["exclusive_end_ns"] = source["start_ns"] + 1_250_000_000
    content = contract.messages(source, ["right-payload", "front-payload"])[0]["content"]
    assert "[0, 1.25)" in content[0]["text"]
    assert "not consecutive time segments" in content[0]["text"]
    assert content[1]["text"] == "Camera right. Shared interval [0, 1.25) seconds."
    assert content[2] == {"type": "video_url", "video_url": {"url": "right-payload"}}
    assert content[3]["text"] == "Camera front: Forward view. Shared interval [0, 1.25) seconds."
    assert content[4]["video_url"]["url"] == "front-payload"
    assert content[5]["text"] == "Exact task.\n"


def test_readiness_rejects_published_row_from_incompatible_contract(tmp_path: Path, multi_view_config: dict) -> None:
    """Shared column metadata does not bypass per-row contract validation on real Lance data."""
    contract = _contract(multi_view_config)
    row = _prepared(contract)
    terminal = contract.build_terminal_row(row, caption="Caption", status="success")
    dataset = lance.write_dataset(
        pa.Table.from_pylist(
            [{**row["episode"], **{name: terminal[name] for name in contract.fields.names}}],
            schema=pa.schema([*EPISODE_SCHEMA, *contract.fields]),
        ),
        str(tmp_path / "published.lance"),
        data_storage_version="2.2",
    )
    multi_view_config["context"]["cameras"][0]["label"] = "Other label"
    config = ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)
    with pytest.raises(ValueError, match="contract identity differs"):
        validate_readiness(dataset, config=config, runtime=MultiViewContract.resolve(config))


def test_result_family_and_canonical_projection(multi_view_config: dict) -> None:
    """Retain nested view evidence in exactly the durable owned field pair."""
    contract = _contract(multi_view_config)
    assert contract.fields.names[0].endswith("_qwen3_8_27b_fp8_views_v1")
    row = _prepared(contract)
    terminal = contract.build_terminal_row(row, caption="The road.", status="success", generated_token_count=10)
    schema = pa.schema(
        [
            pa.field("fragment_id", pa.int64()),
            pa.field("row_offset", pa.int64()),
            pa.field("episode_id", pa.string()),
            *contract.fields,
        ]
    )
    restored = pa.Table.from_pylist([terminal], schema=schema).to_pylist()[0]
    metadata = restored[contract.fields.names[1]]
    assert [view["camera_key"] for view in metadata["views"]] == ["right", "front"]
    contract.validate_value(restored[contract.fields.names[0]], metadata, episode=row["episode"])


@pytest.mark.parametrize("change", ["order", "label", "prompt", "mapping", "tolerance"])
def test_result_defining_changes_recontract(multi_view_config: dict, change: str) -> None:
    """Bind the ordered request and every effective sampling policy to reuse identity."""
    original = _contract(multi_view_config)
    modified = deepcopy(multi_view_config)
    if change == "order":
        modified["context"]["cameras"].reverse()
    elif change == "label":
        modified["context"]["cameras"][0]["label"] = "Other label"
    elif change == "prompt":
        modified["inference"] = {"prompt": {"mode": "custom", "template": "Other task"}}
        modified["output"] = {"result_key": "other"}
    elif change == "mapping":
        modified["context"]["cameras"][0]["clock_mapping"] = "measured"
        modified["clock_mappings"] = {
            "measured": {
                "kind": "paired_values",
                "source_clock": "camera",
                "target_clock": "episode",
                "source_timestamps_ns": [0, 100],
                "target_timestamps_ns": [10, 110],
            }
        }
    else:
        modified["context"]["camera_max_delta_s"] = 0.01
    assert _contract(modified).digest != original.digest


def test_execution_only_changes_preserve_identity(multi_view_config: dict) -> None:
    """Keep scheduling separate from request identity."""
    original = _contract(multi_view_config)
    multi_view_config["execution"].update(
        media_batch_size=2, inference_batch_size=2, max_concurrent_batches=2, media_concurrency="auto"
    )
    assert _contract(multi_view_config).digest == original.digest


@pytest.mark.parametrize("change", [{"video_fps": 1.0}, {"gop_size": 15}, {"max_output_tokens": 1024}])
def test_binding_timing_encoding_and_generation_recontract(
    multi_view_config: dict, monkeypatch: pytest.MonkeyPatch, change: dict
) -> None:
    """Derive reuse identity from the same effective binding consumed by preparation and inference."""
    original = _contract(multi_view_config)
    modified = replace(original.adapter, **change)
    monkeypatch.setattr(multi_view_contracts, "MultiViewAdapter", lambda **_kwargs: modified)
    assert _contract(multi_view_config).digest != original.digest


def test_missing_source_error_keeps_absence_and_rejects_new_source(multi_view_config: dict) -> None:
    """Never silently reuse a missing-camera result after a descriptor becomes available."""
    contract = _contract(multi_view_config)
    row = _prepared(contract)
    row["episode"] = episode(0, camera_media=[camera("right", "a")])
    row["views"] = contract.source_views(row["episode"])
    row.update(
        error_type="MissingCamera",
        error_message="Required front view is absent",
        failed_camera="front",
        failed_stage="selection",
    )
    terminal = contract.build_terminal_row(row, caption=None, status="error")
    metadata = terminal[contract.fields.names[1]]
    assert metadata["views"][0]["media_sha256"] == "a" * 64
    assert metadata["views"][1]["media_sha256"] is None
    changed = deepcopy(row["episode"])
    changed["camera_media"].append(camera("front", "b"))
    with pytest.raises(ValueError, match="source bindings changed"):
        contract.validate_value(None, metadata, episode=changed)


def test_source_index_mutation_rejects_reuse(multi_view_config: dict) -> None:
    """Bind all source indexes in addition to encoded media hashes."""
    contract = _contract(multi_view_config)
    row = _prepared(contract)
    result = contract.build_terminal_row(row, caption="Caption", status="success")
    changed = deepcopy(row["episode"])
    changed["camera_media"][0]["index_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="source bindings changed"):
        contract.validate_value("Caption", result[contract.fields.names[1]], episode=changed)


def test_terminal_creation_checks_source_bindings(multi_view_config: dict) -> None:
    """Reject a misbound view before canonical projection discards the source episode."""
    contract = _contract(multi_view_config)
    row = _prepared(contract)
    row["views"][0]["media_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="source bindings changed"):
        contract.build_terminal_row(row, caption="Caption", status="success")


@pytest.mark.parametrize(
    ("count", "status"),
    [(-1, "success"), (True, "success"), (10, "truncated"), (2048, "success")],
)
def test_durable_token_and_status_invariants_remain(multi_view_config: dict, count: int, status: str) -> None:
    """Retain count validity and truncation consistency for durable results."""
    contract = _contract(multi_view_config)
    with pytest.raises(ValueError, match=r"generated_token_count|generated-token cutoff"):
        contract.build_terminal_row(_prepared(contract), caption="Caption", status=status, generated_token_count=count)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("episode_id", ""),
        ("materialization_digest", ""),
        ("caption_schema_version", True),
        ("prepared_token_count", True),
        ("prompt_token_count", 1.5),
    ],
)
def test_standalone_validation_rejects_malformed_identity_and_counts(
    multi_view_config: dict, name: str, value: object
) -> None:
    """Validate durable values even without source rows or Arrow coercion."""
    contract = _contract(multi_view_config)
    result = contract.build_terminal_row(_prepared(contract), caption="Caption", status="success")
    metadata = result[contract.fields.names[1]]
    metadata[name] = value
    with pytest.raises(ValueError, match=r"episode ID|digest|schema version|token_count"):
        contract.validate_value("Caption", metadata)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("error_type", 1),
        ("error_message", "  "),
        ("failed_stage", None),
        ("failed_camera", "absent"),
        ("prompt_token_count", 0),
        ("generated_token_count", 0),
    ],
)
def test_error_metadata_policy(multi_view_config: dict, name: str, value: object) -> None:
    """Multi-view errors keep known preparation counts but no inference counts."""
    contract = _contract(multi_view_config)
    row = _prepared(contract)
    row.update(error_type="InputBudgetError", error_message="Too many tokens", failed_stage="input_budget")
    result = contract.build_terminal_row(row, caption=None, status="error")
    metadata = result[contract.fields.names[1]]
    assert metadata["prepared_token_count"] == 100
    metadata[name] = value
    with pytest.raises(ValueError, match=r"error details|Failed camera|inference token counts"):
        contract.validate_value(None, metadata)


def test_error_rejects_incomplete_hash_pair(multi_view_config: dict) -> None:
    """Absent descriptors cannot retain just one member of their hash binding."""
    contract = _contract(multi_view_config)
    row = _prepared(contract)
    row.update(error_type="CameraIndexError", error_message="Bad index", failed_stage="index")
    metadata = contract.build_terminal_row(row, caption=None, status="error")[contract.fields.names[1]]
    metadata["views"][0]["index_sha256"] = None
    with pytest.raises(ValueError, match="hashes"):
        contract.validate_value(None, metadata)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"caption_schema_version": True, "status": "unknown"}, "Invalid caption schema version"),
        ({"status": "unknown", "prepared_token_count": True}, "Invalid multi-view terminal status"),
        ({"prepared_token_count": True, "views": []}, "Invalid prepared_token_count"),
        ({"views": []}, "Terminal metadata must retain every selected view"),
    ],
)
def test_validation_boundaries_preserve_first_failure(multi_view_config: dict, changes: dict, message: str) -> None:
    """Identity, terminal/token and view failures still precede incompatible source bindings."""
    contract = _contract(multi_view_config)
    row = _prepared(contract)
    terminal = contract.build_terminal_row(row, caption="Caption", status="success")
    metadata = terminal[contract.metadata_field_name]
    metadata.update(changes)
    changed_source = deepcopy(row["episode"])
    changed_source["episode_id"] = "changed-source"
    with pytest.raises(ValueError, match=f"^{message}$") as caught:
        contract.validate_value("Caption", metadata, episode=changed_source)
    assert type(caught.value) is ValueError
