# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise conformance with non-video summaries, terminal errors, and items discovered out of order."""

from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import attrs
import pyarrow as pa
import pytest

from cosmos_curator.next.append import contracts, execution
from tests.cosmos_curator.next.append.conformance import AppendConformance, RecipeUnderTest
from tests.cosmos_curator.next.append.helpers import make_bindings, make_items, make_results


@attrs.frozen
class ItemConfig:
    """A synthetic recipe's resolved config: its kind, append bindings, and discovered items."""

    kind: str
    bindings: contracts.AppendBindings
    items: pa.Table = attrs.field(eq=False)


@pytest.fixture
def config(tmp_path: Path, spec: contracts.AppendSpec) -> ItemConfig:
    """Discover four items out of ID order under the kind the spec's owner names."""
    bindings = make_bindings(str(tmp_path / "items.lance"), spec, staging_root=str(tmp_path / "staging"))
    return ItemConfig(kind="item-recipe", bindings=bindings, items=make_items(["d", "a", "c", "b"]))


@pytest.fixture
def results(spec: contracts.AppendSpec) -> pa.Table:
    """Two items append rows, one appends none, and one is a terminal error."""
    return make_results(spec, {"a": [1, 2], "b": [], "c": None, "d": [3, 4, 5]})


def _retune(config: ItemConfig) -> ItemConfig:
    execution_config = config.bindings.execution.model_copy(update={"rows_per_checkpoint": 3, "rows_per_fragment": 3})
    return attrs.evolve(config, bindings=attrs.evolve(config.bindings, execution=execution_config))


def _recontract(config: ItemConfig) -> ItemConfig:
    spec = attrs.evolve(config.bindings.spec, result_contract={"version": 2})
    return attrs.evolve(config, bindings=attrs.evolve(config.bindings, spec=spec))


@pytest.fixture
def recipe() -> RecipeUnderTest:
    """Run the shared lifecycle with no video-specific summary fields."""
    pipeline = ModuleType("item_recipe")
    pipeline.run_append = execution.run_append

    def run_config(config: ItemConfig) -> dict[str, object]:
        outcome = pipeline.run_append(
            config.bindings,
            lambda: config.items,
            start_ray=Mock(side_effect=AssertionError("Conformance must replace Ray setup")),
            process=Mock(side_effect=AssertionError("Conformance must replace processing")),
        )
        return {**outcome.summary(), "items_lance_version": int(outcome.dataset.version)}

    pipeline.run_config = run_config
    return RecipeUnderTest(
        pipeline=pipeline,
        resolve_bindings=lambda config: config.bindings,
        discover=lambda config: config.items,
        retune=_retune,
        recontract=_recontract,
    )


class TestItemConformance(AppendConformance):
    """The suite supports terminal errors and arbitrary discovery order."""


FANOUT_OUTPUT_FIELDS = pa.schema(
    [
        pa.field("item_id", pa.string(), nullable=False),
        pa.field("span_id", pa.string(), nullable=True),
        pa.field("value", pa.int64()),
        pa.field("error", pa.string()),
    ]
)
FANOUT_RESULT_FIELDS = FANOUT_OUTPUT_FIELDS.append(pa.field("total_spans", pa.int64(), nullable=False))


def _validate_fanout(batch: pa.RecordBatch) -> None:
    for row in batch.to_pylist():
        if row["error"] is not None and row["total_spans"] != 0:
            msg = f"Invalid fan-out result for {row['item_id']}"
            raise ValueError(msg)


class TestFanOutItemConformance(AppendConformance):
    """Fan-out append specs pass the shared conformance suite with flat staged rows."""

    @pytest.fixture
    def spec(self) -> contracts.AppendSpec:
        """Declare a fan-out append spec with staging-only total_spans."""
        return contracts.AppendSpec(
            owner="item-recipe",
            id_column="item_id",
            input_fields=make_items([]).schema,
            result_fields=FANOUT_RESULT_FIELDS,
            output_fields=FANOUT_OUTPUT_FIELDS,
            result_contract={"version": 1},
            validate_batch=_validate_fanout,
            error_column="error",
            fan_out=contracts.FanOutSpec(subitem_id_column="span_id", subitem_count_column="total_spans"),
        )

    @pytest.fixture
    def results(self, spec: contracts.AppendSpec) -> pa.Table:
        """Provide flat spans, an empty outcome, and a terminal error outcome."""
        return pa.Table.from_pylist(
            [
                {"item_id": "a", "span_id": "a:0", "value": 1, "error": None, "total_spans": 2},
                {"item_id": "a", "span_id": "a:1", "value": 2, "error": None, "total_spans": 2},
                {"item_id": "b", "span_id": None, "value": None, "error": None, "total_spans": 0},
                {"item_id": "c", "span_id": None, "value": None, "error": "unreadable c", "total_spans": 0},
                {"item_id": "d", "span_id": "d:0", "value": 3, "error": None, "total_spans": 3},
                {"item_id": "d", "span_id": "d:1", "value": 4, "error": None, "total_spans": 3},
                {"item_id": "d", "span_id": "d:2", "value": 5, "error": None, "total_spans": 3},
            ],
            schema=spec.result_fields,
        )
