# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Video-cut resource sizing for transient GPU-filter frame payloads."""

from cosmos_curator.next.filters.config import FilterBlockConfig


def filter_payload_bytes(block: FilterBlockConfig, max_duration_ns: int) -> int:
    """Return the decode output's prepared-frame payload bound for the duration cap.

    ``next.media.spans.validate_display_extent`` establishes the timeline
    precondition before filter sampling. ``plan`` adds this GPU-only sum to
    each decode task's Ray ``memory=`` reservation, which is a scheduling hint
    rather than a hard cap.
    """
    return sum(
        config.distinct_frame_ceiling(max_duration_ns) * config.max_prepared_bytes_per_sample
        for config in block.gpu_filters()
    )
