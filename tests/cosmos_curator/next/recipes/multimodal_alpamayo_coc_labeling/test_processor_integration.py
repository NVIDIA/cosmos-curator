# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU Ray execution through the shared processor's real row and stage wrappers."""

import json
from collections import Counter
from collections.abc import AsyncIterator
from functools import partial
from pathlib import Path
from typing import Any

import lance
import pyarrow as pa
import pytest
import ray
from ray.llm._internal.batch.processor.base import Processor, ProcessorConfig
from ray.llm._internal.batch.stages.base import StatefulStage, StatefulStageUDF

from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling import pipeline, processing
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.bindings import resolve_runtime
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.config import ResolvedConfig
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.contracts import field_names
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.model_profiles import MAX_MODEL_LEN
from cosmos_curator.next.recipes.multimodal_split.aligned_records import EPISODE_SCHEMA
from tests.cosmos_curator.next.fresh_driver import run_in_fresh_driver, start_local_cluster
from tests.cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.conftest import (
    VALID,
    recording_prepare,
    synthetic_rows,
)

pytestmark = pytest.mark.integration


class BoundaryCounter:
    """Reject one prepared event per episode without model assets."""

    def __init__(self, **_kwargs: object) -> None:
        """Start a deterministic counter for one preparation task."""
        self.event_index = -1

    def __call__(self, _messages: list[dict], _frames: list) -> int:
        """Force the first event over budget before any event encoding."""
        self.event_index += 1
        return MAX_MODEL_LEN if self.event_index == 0 else 100


class CpuEngine(StatefulStageUDF):
    """Retain Ray's actual bypass implementation while replacing only inference."""

    def __init__(self, *, root: str, **kwargs: Any) -> None:  # noqa: ANN401 -- Ray's stage factory forwards kwargs
        """Bind the call log and initialize the pinned stage wrapper."""
        super().__init__(**kwargs)
        self.root = root

    async def udf(self, rows: list[dict]) -> AsyncIterator[dict]:
        """Record only rows actually admitted to the engine's UDF."""
        for row in rows:
            assert row["unit"] == "event"
            assert row["event_index"] != 0
            assert row["messages"][1]["content"]
            if (Path(self.root) / "engine-failure.flag").exists():
                msg = "InjectedEngineFailure: unavailable engine"
                raise RuntimeError(msg)
            event = json.loads(row["payload_json"])
            with (Path(self.root) / "engine-calls.jsonl").open("a") as log:
                log.write(json.dumps(event["event_id"]) + "\n")
            yield {
                self.IDX_IN_BATCH_COLUMN: row[self.IDX_IN_BATCH_COLUMN],
                "generated_text": VALID,
                "num_input_tokens": 100,
                "num_generated_tokens": 12,
            }


def assert_shared_processor_boundary(config_json: str, *, engine_failure: bool = False) -> None:
    """Check mixed bypass/success rows, or recover a real shared-stage exception on a fresh cluster."""
    from ray.data import llm  # noqa: PLC0415

    config = ResolvedConfig.model_validate_json(config_json)
    config = config.model_copy(update={"execution": config.execution.model_copy(update={"inference_batch_size": 4})})
    root = Path(config.input.episodes_lance_uri).parent
    original = pa.Table.from_pylist(synthetic_rows(root, count=1), schema=EPISODE_SCHEMA)
    lance.write_dataset(original, config.input.episodes_lance_uri)

    def factory(
        processor_config: Any,  # noqa: ANN401 -- mirrors the public Ray factory
        *,
        preprocess: Any,  # noqa: ANN401 -- mirrors the public Ray factory
        postprocess: Any,  # noqa: ANN401 -- mirrors the public Ray factory
        preprocess_map_kwargs: dict[str, Any] | None = None,
    ) -> Processor:
        processor = Processor(
            ProcessorConfig(batch_size=processor_config.batch_size),
            stages=[],
            preprocess=preprocess,
            postprocess=postprocess,
            preprocess_map_kwargs=preprocess_map_kwargs,
        )
        processor.stages["vLLMEngineStage"] = StatefulStage(
            fn=CpuEngine,
            fn_constructor_kwargs={"root": str(root)},
            map_batches_kwargs={"concurrency": 1, "num_cpus": 1, "batch_format": "numpy"},
        )
        return processor

    try:
        start_local_cluster(4)
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(llm, "build_processor", factory)
            monkeypatch.setattr(processing, "validate_model_directory", lambda *_args, **_kwargs: Path("/cpu/stand-in"))
            monkeypatch.setattr(processing, "ProcessorTokenCounter", BoundaryCounter)
            monkeypatch.setattr(processing, "prepare_episode", partial(recording_prepare, root=str(root)))
            if engine_failure:
                flag = root / "engine-failure.flag"
                flag.touch()
                with pytest.raises(Exception, match="InjectedEngineFailure"):
                    pipeline.run_config(config)
                fields = field_names(resolve_runtime(config))
                pending = lance.dataset(config.input.episodes_lance_uri).to_table(columns=list(fields))
                assert all(pending[field].null_count == len(original) for field in fields)
                ray.shutdown()
                flag.unlink()
                start_local_cluster(4)
            summary = pipeline.run_config(config)
        assert summary["alpamayo_coc"]["episodes"] == {"partial": 1}
        output = lance.dataset(config.input.episodes_lance_uri).to_table()
        assert output.select(original.column_names).equals(original)
        events, metadata = field_names(resolve_runtime(config))
        row = output.to_pylist()[0]
        rejected = [event for event in row[events] if event["error_type"] == "over_budget"]
        accepted = [event for event in row[events] if event["status"] == "success"]
        assert len(rejected) == 1
        assert accepted
        assert (accepted[0]["prompt_token_count"], rejected[0]["prompt_token_count"]) == (100, None)
        assert rejected[0]["error_message"].startswith("over_budget: prompt=32768")
        assert rejected[0]["generated_text"] is None
        assert row[metadata]["status"] == "partial"
        calls = Counter(json.loads(line) for line in (root / "engine-calls.jsonl").read_text().splitlines())
        assert calls == dict.fromkeys([event["event_id"] for event in accepted], 1)
        assert rejected[0]["event_id"] not in calls
        prepared = [json.loads(line) for line in (root / "preparation.jsonl").read_text().splitlines()]
        assert prepared == [row["episode_id"]] * (2 if engine_failure else 1)
    finally:
        ray.shutdown()


def assert_shared_processor_engine_failure(config_json: str) -> None:
    """Exercise the same processor boundary with an engine exception before any checkpoint."""
    assert_shared_processor_boundary(config_json, engine_failure=True)


@pytest.mark.parametrize("scenario", ["assert_shared_processor_boundary", "assert_shared_processor_engine_failure"])
def test_shared_processor_mixed_rows(config: ResolvedConfig, scenario: str) -> None:
    """Use the real shared graph, Ray wrappers, mixed batches and Lance with only the engine replaced."""
    run_in_fresh_driver(f"{__name__}:{scenario}", config.model_dump_json(), timeout=240)
