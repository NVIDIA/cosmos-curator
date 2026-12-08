# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blockiness plugin lifecycle, sampled values, and optional decision threshold."""

import numpy as np
import pytest

from cosmos_curator.next.filters.base import FrameSample
from cosmos_curator.next.filters.blockiness.config import BlockinessFilterConfig
from cosmos_curator.next.filters.blockiness.plugin import BlockinessFilter, frame_blockiness, normalized_blockiness
from cosmos_curator.next.filters.plugins import build_filter


def _config(*, max_score: float | None) -> BlockinessFilterConfig:
    return BlockinessFilterConfig(
        kind="blockiness",
        name="blockiness",
        sample_fps=0.2,
        max_score=max_score,
    )


@pytest.mark.parametrize(
    ("score", "expected"),
    [(0.299, True), (0.3, True), (0.301, False)],
    ids=["below", "equal", "above"],
)
def test_threshold_passes_at_or_below_the_maximum(score: float, *, expected: bool) -> None:
    """The configured maximum is inclusive."""
    result = BlockinessFilter(_config(max_score=0.3)).evaluate(
        [(score, 1280, 720)],
        FrameSample(pts_ns=np.array([0], dtype=np.int64), weights=np.array([1], dtype=np.int64)),
    )
    assert result.passed is expected


def test_score_only_filter_never_decides() -> None:
    """Without a threshold the plugin records its score and leaves ``passed`` null."""
    result = BlockinessFilter(_config(max_score=None)).evaluate(
        [(0.5, 1280, 720)],
        FrameSample(pts_ns=np.array([0], dtype=np.int64), weights=np.array([1], dtype=np.int64)),
    )
    assert (result.score, result.passed) == (0.5, None)


def test_repeated_sampled_frame_is_weighted_before_averaging() -> None:
    """A prepared frame contributes once per nearest-grid selection."""
    result = BlockinessFilter(_config(max_score=None)).evaluate(
        [(1.0, 1280, 720), (3.0, 1280, 720)],
        FrameSample(
            pts_ns=np.array([0, 1_000_000_000], dtype=np.int64),
            weights=np.array([1, 2], dtype=np.int64),
        ),
    )
    assert result.score == pytest.approx(7 / 3)


def test_registry_builds_the_cpu_plugin_with_noop_lifecycle() -> None:
    """The runtime registry owns construction while the CPU plugin stages and loads nothing."""
    plugin = build_filter(_config(max_score=None))
    assert isinstance(plugin, BlockinessFilter)
    assert plugin.preflight() is None
    assert plugin.load(batch_size=8) is None


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        (
            np.array(
                [[[220 if (row // 8 + column // 8) % 2 else 20] * 3 for column in range(32)] for row in range(32)],
                dtype=np.uint8,
            ),
            113.0,
        ),
        (
            np.random.default_rng(20261117).integers(0, 256, size=(48, 64, 3), dtype=np.uint8),
            0.9364114520720609,
        ),
    ],
    ids=["eight-pixel-blocks", "seeded-noise"],
)
def test_frame_blockiness_matches_reference_goldens(frame: np.ndarray, expected: float) -> None:
    """Match values produced once by the accepted reference implementation."""
    assert frame_blockiness(frame) == pytest.approx(expected)


def test_flat_frame_has_no_blockiness() -> None:
    """A frame without luminance differences has no block boundary signal."""
    assert frame_blockiness(np.full((32, 32, 3), 127, dtype=np.uint8)) == 0.0


def test_frames_too_small_for_the_first_scale_score_zero() -> None:
    """A scale at least half the shortest side contributes no score."""
    assert frame_blockiness(np.zeros((8, 8, 3), dtype=np.uint8)) == 0.0


def test_normalization_uses_the_reference_pixel_count() -> None:
    """A quarter-resolution frame scales its raw score by two."""
    assert normalized_blockiness(2.0, width=640, height=360) == 4.0
