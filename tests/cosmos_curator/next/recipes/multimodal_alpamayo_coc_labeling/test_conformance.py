# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared publication/recovery contract for episode CoC enrichment."""

from collections import Counter

import pyarrow as pa

from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.bindings import resolve_runtime
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.config import ResolvedConfig
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.contracts import field_names
from tests.cosmos_curator.next.enrichment.conformance import EnrichmentConformance


class TestCocConformance(EnrichmentConformance):
    """Exercise the shared suite with real canonical CoC rows."""


def test_conformance_covers_all_terminal_outcomes(results: pa.Table, config: ResolvedConfig) -> None:
    """Keep every terminal shape in the shared publication and recovery checks."""
    events, metadata = field_names(resolve_runtime(config))
    assert Counter(row[metadata]["status"] for row in results.to_pylist()) == {
        "success": 2,
        "partial": 1,
        "error": 2,
        "no_eligible_events": 1,
    }
    assert sum(row[events] is None for row in results.to_pylist()) == 1
