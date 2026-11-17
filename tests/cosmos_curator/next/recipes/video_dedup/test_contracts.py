# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The owned dedup column, its result contract, and terminal-result validation."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from cosmos_curator.next.enrichment.contracts import FIELD_SET_METADATA, OWNER_METADATA
from cosmos_curator.next.recipes.video_dedup.config import ResolvedVideoDedupConfig
from cosmos_curator.next.recipes.video_dedup.contracts import (
    DEDUP_TYPE,
    DedupContract,
    dedup_array,
    resolve_contract,
    unclaimed_array,
    validate_dedup_batch,
)
from cosmos_curator.next.recipes.video_transcode.contracts import CLIP_SCHEMA
from tests.cosmos_curator.next.recipes.video_dedup.conftest import dedup_config

EPS = 0.01


@pytest.mark.parametrize("variant", ["224p", "336p", "448p"])
def test_field_is_named_after_the_embedding(tmp_path: Path, variant: str) -> None:
    """Each video-embed variant has its own dedup column, read from that variant's fields."""
    contract = resolve_contract(dedup_config(tmp_path, f"embedding.variant={variant}"))
    assert contract.field_name == f"dedup_cosmos_embed1_{variant}_v1"
    assert contract.status_column == f"embedding_cosmos_embed1_{variant}_v1_metadata.status"
    assert contract.input_fields.names == [
        "clip_id",
        f"embedding_cosmos_embed1_{variant}_v1",
        f"embedding_cosmos_embed1_{variant}_v1_metadata",
    ]
    assert contract.input_fields.field("clip_id").equals(CLIP_SCHEMA.field("clip_id"), check_metadata=True)


def test_output_field_is_one_owned_nullable_struct(contract: DedupContract) -> None:
    """Registration compares ownership metadata, so no other recipe can claim the column."""
    (field,) = contract.output_fields
    assert field.name == contract.field_name
    assert field.nullable
    assert field.type.equals(DEDUP_TYPE)
    assert field.metadata == {OWNER_METADATA: b"video-dedup", FIELD_SET_METADATA: contract.field_name.encode()}
    assert contract.spec.result_schema.names == ["fragment_id", "row_offset", "clip_id", contract.field_name]


def test_digest_covers_rules_not_resources(config: ResolvedVideoDedupConfig, contract: DedupContract) -> None:
    """Device, batching, and publication settings leave the contract; eps and clustering do not."""
    retuned = config.model_copy(
        update={
            "execution": config.execution.model_copy(
                update={"device": "cuda", "lance_read_batch_size": 7, "commit_attempts": 2}
            )
        }
    )
    assert resolve_contract(retuned).digest == contract.digest
    for changed in (
        config.model_copy(update={"dedup": config.dedup.model_copy(update={"eps": 0.02})}),
        config.model_copy(update={"clustering": config.clustering.model_copy(update={"seed": 8})}),
        config.model_copy(update={"clustering": config.clustering.model_copy(update={"mean_cluster_rows": 41})}),
    ):
        assert resolve_contract(changed).digest != contract.digest
    assert contract.result_contract["input"]["embedding_contract_digest"] == contract.embedding.digest


def _results(contract: DedupContract, structs: pa.StructArray) -> pa.RecordBatch:
    ids = pa.array([f"clip-{index}" for index in range(len(structs))])
    return pa.RecordBatch.from_arrays([ids, structs], names=["clip_id", contract.field_name])


def _valid(**updates: object) -> pa.StructArray:
    values: dict[str, object] = {
        "claimed": np.asarray([True, True, True, False]),
        "duplicate": np.asarray([False, True, False, False]),
        "nearest_similarity": np.asarray([np.nan, 0.995, 0.5, np.nan], dtype=np.float32),
        "nearest_clip_id": [None, "clip-0", "clip-0", None],
        "cluster_id": np.asarray([3, 3, 3, 0], dtype=np.int32),
        "centroid_similarity": np.asarray([0.4, 0.9, 0.8, 0.0], dtype=np.float32),
    }
    return dedup_array(**(values | updates))  # type: ignore[arg-type]


def test_valid_results_and_unclaimed_rows_pass(contract: DedupContract) -> None:
    """Claimed verdicts agree with eps, and NULL marks clips the run did not claim."""
    structs = _valid()
    assert structs.is_valid().to_pylist() == [True, True, True, False]
    assert structs.to_pylist()[0] == {
        "duplicate": False,
        "nearest_similarity": None,
        "nearest_clip_id": None,
        "cluster_id": 3,
        "centroid_similarity": pytest.approx(0.4),
    }
    validate_dedup_batch(_results(contract, structs), field_name=contract.field_name, eps=EPS)
    validate_dedup_batch(_results(contract, unclaimed_array(3)), field_name=contract.field_name, eps=EPS)


def test_unclaimed_rows_keep_non_nullable_children_filled() -> None:
    """Lance stores a NULL struct's children as written; non-nullable children must hold values."""
    structs = unclaimed_array(2)
    assert structs.null_count == 2
    for name in ("duplicate", "cluster_id", "centroid_similarity"):
        assert structs.field(name).null_count == 0


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"duplicate": np.asarray([False, False, False, False])}, "duplicate must equal"),
        ({"duplicate": np.asarray([False, True, True, False])}, "duplicate must equal"),
        ({"nearest_clip_id": [None, None, "clip-0", None]}, "NULL together"),
        ({"cluster_id": np.asarray([3, -1, 3, 0], dtype=np.int32)}, "non-negative"),
        ({"centroid_similarity": np.asarray([np.inf, 0.9, 0.8, 0.0], dtype=np.float32)}, "finite cosine"),
        ({"nearest_similarity": np.asarray([np.nan, 1.5, 0.5, np.nan], dtype=np.float32)}, "finite cosine"),
        ({"nearest_clip_id": [None, "clip-1", "clip-0", None]}, "its own nearest"),
    ],
)
def test_invalid_results_are_rejected(contract: DedupContract, updates: dict[str, object], message: str) -> None:
    """Publication refuses results that are incomplete, out of range, or inconsistent with eps."""
    with pytest.raises(ValueError, match=message):
        validate_dedup_batch(_results(contract, _valid(**updates)), field_name=contract.field_name, eps=EPS)
