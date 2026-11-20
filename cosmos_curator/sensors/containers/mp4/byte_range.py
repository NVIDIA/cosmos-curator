# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate media byte ranges against source boundaries."""

from collections.abc import Callable

#: A range fetcher: ``(offset, length) -> bytes`` (fewer at end of file).
type FetchRange = Callable[[int, int], bytes]
