# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared tolerance validation and integer conversion without recipe dependencies."""

import pytest
from pydantic import TypeAdapter, ValidationError

from cosmos_curator.next.recipes.multimodal_alignment import ToleranceSeconds, seconds_to_ns


@pytest.mark.parametrize(
    "value", [-1, float("nan"), float("inf"), -float("inf"), 1e300, 9.2e9, (2**63 - 1) / 1_000_000_000]
)
def test_invalid_tolerance_seconds(value: float) -> None:
    """Nonfinite, negative and unrepresentable seconds produce configuration errors."""
    with pytest.raises(ValidationError):
        TypeAdapter(ToleranceSeconds).validate_python(value)


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, 0), (0.05, 50_000_000), (0.017, 17_000_000), (0.02, 20_000_000), (0.5e-9, 0), (1.5e-9, 2)],
)
def test_tolerance_conversion(seconds: float, expected: int) -> None:
    """Execution and identity use integer nanoseconds, including ties-to-even rounding."""
    assert seconds_to_ns(TypeAdapter(ToleranceSeconds).validate_python(seconds)) == expected
