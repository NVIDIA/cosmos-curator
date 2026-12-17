# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared enrichment recovery behavior, run against clip fragments and both local and endpoint caption fields."""

from functools import partial
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

from cosmos_curator.next.enrichment import inputs
from cosmos_curator.next.recipes.video_caption import pipeline
from cosmos_curator.next.recipes.video_caption.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_caption.config import (
    EndpointCaptionModelConfig,
    EndpointVideoCaptionExecutionConfig,
    ResolvedVideoCaptionConfig,
)
from cosmos_curator.next.recipes.video_caption.contracts import (
    EndpointCaptionOutcome,
    build_endpoint_terminal_result_row,
    endpoint_caption_contract_digest,
    resolve_endpoint_spec,
)
from tests.cosmos_curator.next.enrichment.conformance import EnrichmentConformance, RecipeUnderTest


def _retune_endpoint(config: ResolvedVideoCaptionConfig) -> ResolvedVideoCaptionConfig:
    assert isinstance(config.execution, EndpointVideoCaptionExecutionConfig)
    execution = config.execution.model_copy(
        update={
            "endpoint_profile": "default_alt",
            "inference_batch_size": 4,
            "max_concurrent_requests": 4,
            "rows_per_checkpoint": 7,
        }
    )
    return config.model_copy(update={"execution": execution})


def _recontract_endpoint(config: ResolvedVideoCaptionConfig) -> ResolvedVideoCaptionConfig:
    assert isinstance(config.model, EndpointCaptionModelConfig)
    return config.model_copy(update={"model": config.model.model_copy(update={"name": "example/nim-vlm-v2"})})


ENDPOINT_RECIPE = RecipeUnderTest(
    pipeline=pipeline,
    resolve_bindings=resolve_bindings,
    retune=_retune_endpoint,
    recontract=_recontract_endpoint,
)


class TestCaptionConformance(EnrichmentConformance):
    """Local vLLM video-caption meets the shared checkpoint and recovery contract."""


class TestEndpointCaptionConformance(EnrichmentConformance):
    """Remote OpenAI-compatible video-caption meets the shared checkpoint and recovery contract."""

    @pytest.fixture
    def config(self, tmp_path: Path) -> ResolvedVideoCaptionConfig:
        """Use local media and an endpoint caption model with compact recovery groups."""
        return ResolvedVideoCaptionConfig.resolve_data(
            {
                "schema_version": 1,
                "kind": "video-caption",
                "backend": "endpoint",
                "input": {"media_root": str(tmp_path / "media")},
                "model": {"name": "example/nim-vlm"},
                "execution": {
                    "endpoint_profile": "default",
                    "rows_per_checkpoint": 1,
                    "lance_read_batch_size": 2,
                    "media_batch_size": 1,
                    "media_attempts": 1,
                    "inference_batch_size": 2,
                    "publication_memory_gib": 0.25,
                },
            }
        )

    @pytest.fixture
    def results(
        self,
        config: ResolvedVideoCaptionConfig,
        enrichment_input: inputs.EnrichmentInput,
        work_rows: list[dict[str, Any]],
    ) -> pa.Table:
        """Supply valid endpoint terminal rows covering success, truncation, and item error."""
        assert isinstance(config.model, EndpointCaptionModelConfig)
        spec = resolve_endpoint_spec(config.model)
        digest = endpoint_caption_contract_digest(spec)
        terminal = partial(build_endpoint_terminal_result_row, spec=spec, digest=digest)
        rows = [
            terminal(
                row,
                outcome=EndpointCaptionOutcome(
                    caption=f"endpoint caption for {row['clip_id']}",
                    status="success",
                    response_model_id="example/nim-vlm-rev",
                    finish_reason="stop",
                    prompt_token_count=10,
                    generated_token_count=20,
                ),
            )
            for row in work_rows[:-2]
        ]
        rows.append(
            terminal(
                work_rows[-2],
                outcome=EndpointCaptionOutcome(
                    caption="truncated endpoint caption",
                    status="truncated",
                    response_model_id="example/nim-vlm-rev",
                    finish_reason="length",
                    prompt_token_count=10,
                    generated_token_count=256,
                ),
            )
        )
        rows.append(
            terminal(
                work_rows[-1],
                outcome=EndpointCaptionOutcome(
                    caption=None,
                    status="error",
                    error_type="ItemMediaError",
                    error_message="MP4 object is unavailable",
                ),
            )
        )
        return pa.Table.from_pylist(rows, schema=enrichment_input.bindings.spec.result_schema)

    @pytest.fixture
    def recipe(self) -> RecipeUnderTest:
        """Drive the endpoint caption pipeline through shared enrichment conformance."""
        return ENDPOINT_RECIPE
