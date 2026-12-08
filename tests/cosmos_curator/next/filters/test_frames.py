# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zero-copy transient frame transport for GPU filter plugins."""

import numpy as np
import pyarrow as pa
import pytest

from cosmos_curator.next.filters.frames import GPU_FRAMES_TYPE, GpuFrames


def _frames() -> GpuFrames:
    pixels = np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape(2, 3, 4, 3)
    return GpuFrames(
        frames=pixels,
        pts_ns=np.array([0, 500_000_000], dtype=np.int64),
        weights=np.array([1, 2**31], dtype=np.int64),
    )


def test_arrow_round_trip_preserves_sample_metadata_without_copying_pixels() -> None:
    """Packing and reading one row retain a view over the original pixel allocation."""
    source = _frames()
    packed = source.to_arrow()
    (restored,) = GpuFrames.from_arrow(pa.chunked_array([packed]))
    assert restored is not None
    np.testing.assert_array_equal(restored.frames, source.frames)
    np.testing.assert_array_equal(restored.pts_ns, source.pts_ns)
    np.testing.assert_array_equal(restored.weights, source.weights)
    assert restored.weights.dtype == np.int64
    assert np.shares_memory(restored.frames, source.frames)


def test_null_transport_row_means_the_filter_was_not_evaluated() -> None:
    """A null struct row unpacks as no GPU work for that source."""
    column = pa.chunked_array([pa.array([None], type=GPU_FRAMES_TYPE)])
    assert list(GpuFrames.from_arrow(column)) == [None]


@pytest.mark.parametrize("count", [pytest.param(1, id="fewer"), pytest.param(3, id="more")])
def test_weights_that_do_not_match_the_frame_count_are_refused(count: int) -> None:
    """Only position pairs a grid weight with its distinct frame, so each frame needs exactly one."""
    with pytest.raises(ValueError, match=rf"weights must hold one entry per frame, got {count} for 2 frames"):
        GpuFrames(
            frames=np.zeros((2, 2, 2, 3), dtype=np.uint8),
            pts_ns=np.array([0, 500_000_000], dtype=np.int64),
            weights=np.ones(count, dtype=np.int64),
        )


def test_a_null_weight_is_refused_when_its_row_is_read() -> None:
    """A null entry has no weight, so reading its row must not turn it into one."""
    *frame_fields, _ = _frames().to_arrow().flatten()
    row = pa.StructArray.from_arrays(
        [*frame_fields, pa.array([[1, None]], type=pa.list_(pa.int64()))],
        fields=list(GPU_FRAMES_TYPE),
    )
    with pytest.raises(ValueError, match=r"weights must hold no null entries, got 1 null of 2"):
        list(GpuFrames.from_arrow(pa.chunked_array([row])))
