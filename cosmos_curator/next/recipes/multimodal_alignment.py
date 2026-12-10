# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared tolerance validation and conversion for indexed multimodal recipes."""

from typing import Annotated

from pydantic import Field

ToleranceSeconds = Annotated[float, Field(ge=0, lt=9.2e9, allow_inf_nan=False)]


def seconds_to_ns(seconds: float) -> int:
    """Convert validated tolerance seconds for execution and result identity."""
    return round(seconds * 1_000_000_000)
