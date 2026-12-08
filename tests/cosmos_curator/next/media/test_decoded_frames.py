# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zero-copy Arrow transport for decoded frames."""

import pickle

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pytest

from cosmos_curator.next.media.decoded_frames import DECODED_FRAMES_TYPE, DecodedFrames


def _frames() -> DecodedFrames:
    pixels = np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape(2, 3, 4, 3)
    return DecodedFrames(frames=pixels, pts_ns=np.array([0, 500_000_000], dtype=np.int64))


def test_arrow_round_trip_preserves_timestamps_without_copying_pixels() -> None:
    """Packing and reading one row retain a view over the original pixel allocation."""
    source = _frames()
    packed = source.to_arrow()
    (restored,) = DecodedFrames.from_arrow(pa.chunked_array([packed]))
    assert restored is not None
    np.testing.assert_array_equal(restored.frames, source.frames)
    np.testing.assert_array_equal(restored.pts_ns, source.pts_ns)
    assert np.shares_memory(restored.frames, source.frames)


def test_pickle_five_and_table_slice_keep_pixels_in_out_of_band_storage() -> None:
    """Ray's Arrow transport shape remains zero-copy after pickle-5 and slicing."""
    packed = _frames().to_arrow()
    rows = pa.concat_arrays([pa.array([None], type=DECODED_FRAMES_TYPE), packed])
    table = pa.table({"frames": rows}).slice(1)
    buffers: list[pickle.PickleBuffer] = []
    payload = pickle.dumps(table, protocol=5, buffer_callback=buffers.append)
    transported = pickle.loads(payload, buffers=buffers)  # noqa: S301 - round-trip of test-owned Arrow data

    (restored,) = DecodedFrames.from_arrow(transported["frames"])

    assert restored is not None
    assert any(np.shares_memory(restored.frames, np.frombuffer(buffer.raw(), dtype=np.uint8)) for buffer in buffers)


@pytest.mark.parametrize(
    "shape",
    [pytest.param((1, 0, 640, 3), id="zero-height"), pytest.param((2, 640, 0, 3), id="zero-width")],
)
def test_zero_size_frames_read_back_with_one_frame_per_timestamp(shape: tuple[int, int, int, int]) -> None:
    """Zero-size frames hold no pixel bytes, so reading a row takes their count from its timestamps."""
    source = DecodedFrames(frames=np.zeros(shape, dtype=np.uint8), pts_ns=np.arange(shape[0], dtype=np.int64))
    (restored,) = DecodedFrames.from_arrow(pa.chunked_array([source.to_arrow()]))
    assert restored is not None
    assert restored.frames.shape == shape
    np.testing.assert_array_equal(restored.pts_ns, source.pts_ns)


def test_reading_a_column_yields_its_rows_in_order_across_chunks() -> None:
    """Rows come back in column order whatever the chunking, with ``None`` for each null row."""
    values = [
        DecodedFrames(frames=np.full((1, 2, 2, 3), index, dtype=np.uint8), pts_ns=np.array([index], dtype=np.int64))
        for index in range(3)
    ]
    column = pa.chunked_array(
        [
            pa.concat_arrays([values[0].to_arrow(), pa.array([None], type=DECODED_FRAMES_TYPE), values[1].to_arrow()]),
            values[2].to_arrow(),
        ]
    )

    restored = list(DecodedFrames.from_arrow(column))

    assert [None if value is None else value.pts_ns.tolist() for value in restored] == [[0], None, [1], [2]]


@pytest.mark.parametrize(
    "frames",
    [
        pytest.param(np.zeros((1, 2, 2, 3), dtype=np.float32), id="float32"),
        pytest.param(np.zeros((1, 2, 2, 4), dtype=np.uint8), id="four-channels"),
        pytest.param(np.zeros((2, 2, 3), dtype=np.uint8), id="three-dimensional"),
    ],
)
def test_frames_the_struct_cannot_describe_are_refused(frames: npt.NDArray[np.generic]) -> None:
    """The struct records no dtype or channel count, so other layouts are refused when a value is built."""
    with pytest.raises(ValueError, match=r"frames must be uint8 with shape \(n, height, width, 3\)"):
        DecodedFrames(frames=frames, pts_ns=np.zeros(len(frames), dtype=np.int64))


@pytest.mark.parametrize("count", [pytest.param(1, id="fewer"), pytest.param(3, id="more")])
def test_timestamps_that_do_not_match_the_frame_count_are_refused(count: int) -> None:
    """Only position pairs a timestamp with its frame, so each frame needs exactly one."""
    with pytest.raises(ValueError, match=rf"pts_ns must hold one entry per frame, got {count} for 2 frames"):
        DecodedFrames(frames=np.zeros((2, 2, 2, 3), dtype=np.uint8), pts_ns=np.zeros(count, dtype=np.int64))


def test_a_null_timestamp_is_refused_when_its_row_is_read() -> None:
    """A null entry has no timestamp, so reading its row must not turn it into one."""
    height, width, frames, _ = _frames().to_arrow().flatten()
    row = pa.StructArray.from_arrays(
        [height, width, frames, pa.array([[0, None]], type=pa.list_(pa.int64()))],
        fields=list(DECODED_FRAMES_TYPE),
    )
    with pytest.raises(ValueError, match=r"pts_ns must hold no null entries, got 1 null of 2"):
        list(DecodedFrames.from_arrow(pa.chunked_array([row])))
