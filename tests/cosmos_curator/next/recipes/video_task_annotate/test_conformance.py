# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the shared enrichment contract with annotation fields."""

from tests.cosmos_curator.next.enrichment.conformance import EnrichmentConformance


class TestAnnotationConformance(EnrichmentConformance):
    """Run shared publication and recovery checks against annotation clips."""
