# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Charge transient prepared-frame payloads only to GPU filters."""

from cosmos_curator.next.filters.blockiness.config import BlockinessFilterConfig
from cosmos_curator.next.filters.config import FilterBlockConfig
from cosmos_curator.next.filters.object_presence.config import ObjectPresenceFilterConfig
from cosmos_curator.next.recipes.video_cut.filter_resources import filter_payload_bytes
from tests.cosmos_curator.next.gpu_filter_fakes import FakeGpuFilterConfig


def _objects(name: str, *, sample_fps: float) -> ObjectPresenceFilterConfig:
    return ObjectPresenceFilterConfig(
        kind="object_presence",
        name=name,
        classes=("person",),
        sample_fps=sample_fps,
        min_score=0.5,
        min_ratio=0.4,
    )


def test_payload_bound_includes_the_grid_end_sample() -> None:
    """Reserve a full RGB input per RTMDet-m sample, including the grid end."""
    block = FilterBlockConfig(filters=(_objects("people", sample_fps=2.0),))
    assert filter_payload_bytes(block, 3_600_000_000_000) == 7_201 * 640 * 640 * 3


def test_gpu_plugin_payloads_sum() -> None:
    """Each GPU plugin owns a separate transient frame column in the decode output."""
    block = FilterBlockConfig(filters=(_objects("people", sample_fps=1.0), _objects("vehicles", sample_fps=2.0)))
    assert filter_payload_bytes(block, 10_000_000_000) == (11 + 21) * 640 * 640 * 3


def test_cpu_plugins_add_no_frame_payload_charge() -> None:
    """A CPU plugin retains reduced values rather than a transient GPU frame column."""
    block = FilterBlockConfig(filters=(BlockinessFilterConfig(kind="blockiness", name="blockiness", sample_fps=2.0),))
    assert filter_payload_bytes(block, 3_600_000_000_000) == 0


def test_gpu_plugin_adds_bounded_frame_payload_charge() -> None:
    """Multiply the GPU sample ceiling by the prepared bytes per sample."""
    gpu = FakeGpuFilterConfig(kind="blockiness", name="gpu", sample_fps=2.0)
    block = FilterBlockConfig(filters=(gpu,))

    # At 2 Hz for 1.25 s, ceil(2.5) + 1 gives 4 samples of 4 x 4 RGB bytes.
    assert filter_payload_bytes(block, 1_250_000_000) == 192
