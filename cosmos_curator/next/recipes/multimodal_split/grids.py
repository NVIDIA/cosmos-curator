# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Source-time clip intervals and indexed camera coverage."""

from decimal import Decimal

import numpy as np
import numpy.typing as npt

from cosmos_curator.next.media.spans import Span, fixed_stride_spans
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig

_NS_PER_SECOND = 1_000_000_000
# One timestamp cannot show a gap, so the period is unknowable and the exclusive
# end is the only thing that can be said.
_MIN_TIMESTAMPS_FOR_A_GAP = 2


def plan_clip_spans(*, start_ns: int, end_ns: int, duration_ns: int) -> tuple[Span, ...]:
    """Tile a source interval into consecutive full-length clips, discarding a partial tail."""
    if end_ns < start_ns:
        msg = f"end_ns must be greater than or equal to start_ns, got {start_ns=} {end_ns=}"
        raise ValueError(msg)
    relative = fixed_stride_spans(
        end_ns - start_ns,
        duration_ns=duration_ns,
        stride_ns=duration_ns,
        min_duration_ns=duration_ns,
    )
    return tuple(Span(start_ns=span.start_ns + start_ns, end_ns=span.end_ns + start_ns) for span in relative)


def timeline_end_ns(timestamps_ns: npt.NDArray[np.int64]) -> int:
    """Extend the camera timeline by its average frame period (one nanosecond for a single frame)."""
    if timestamps_ns.size < _MIN_TIMESTAMPS_FOR_A_GAP:
        return int(timestamps_ns[-1]) + 1
    # From the count over the observed rate, not by adding a period to the last
    # entry. Timestamps are whole nanoseconds, so a rounded period accumulates:
    # on a three-second 30 fps camera it lands a nanosecond short of the end,
    # which is a whole clip.
    span_ns = int(timestamps_ns[-1]) - int(timestamps_ns[0])
    period_ns = span_ns / (timestamps_ns.size - 1)
    return int(timestamps_ns[0]) + round(timestamps_ns.size * period_ns)


def clip_duration_ns(config: ResolvedMultimodalSplitConfig) -> int:
    """Convert decimal seconds to integer nanoseconds without binary floating-point drift."""
    return int(Decimal(str(config.clip.duration_s)) * _NS_PER_SECOND)
