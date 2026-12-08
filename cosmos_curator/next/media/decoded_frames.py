# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Arrow transport for decoded frames and their display timestamps.

``DecodedFrames`` holds ``n`` frames as one ``(n, height, width, 3)`` uint8 array
and a parallel int64 ``pts_ns`` array with each frame's display timestamp in
nanoseconds. ``to_arrow`` packs one value into one ``DECODED_FRAMES_TYPE`` struct
row, copying the pixels only when they are not C-contiguous, and ``from_arrow``
reads a column's rows back, in order, as frames that view its pixel buffer.

The struct stores the pixels as raw bytes in a ``large_binary`` child and records
no dtype, channel count, or channel order. ``from_arrow`` therefore always reads
``(height, width, 3)`` uint8 frames, ``DecodedFrames`` refuses any other layout
when a value is built, and the producer and the reader must agree on the channel
order.

The struct pairs each timestamp with its frame only by position, so
``DecodedFrames`` also refuses a ``pts_ns`` that does not hold one entry per
frame, and a subclass applies ``require_one_entry_per_frame`` to each per-frame
field it adds. ``from_arrow`` builds a value, so a row whose per-frame lengths
disagree raises the same ``ValueError`` when it is read. The list type also
admits a null entry, which has no value to read, so ``from_arrow`` raises
``ValueError`` for a row whose ``pts_ns`` holds one, and a subclass reads each
int64 per-frame field it adds with ``read_per_frame_int64`` to refuse the same.
"""

from collections.abc import Iterator
from typing import Any, Self, cast

import attrs
import numpy as np
import numpy.typing as npt
import pyarrow as pa

_FRAME_NDIM = 4
_CHANNELS = 3

DECODED_FRAMES_TYPE = pa.struct(
    [
        pa.field("height", pa.int32(), nullable=False),
        pa.field("width", pa.int32(), nullable=False),
        pa.field("frames", pa.large_binary(), nullable=False),
        pa.field("pts_ns", pa.list_(pa.int64()), nullable=False),
    ]
)


def _require_three_channel_uint8_frames(
    _instance: object,
    attribute: "attrs.Attribute[Any]",
    value: npt.NDArray[np.uint8],
) -> None:
    """Refuse frames the struct cannot describe; it records no dtype or channel count."""
    if value.dtype != np.uint8 or value.ndim != _FRAME_NDIM or value.shape[-1] != _CHANNELS:
        msg = (
            f"{attribute.name} must be uint8 with shape (n, height, width, 3), "
            f"got {value.dtype} with shape {value.shape}"
        )
        raise ValueError(msg)


def require_one_entry_per_frame(
    instance: "DecodedFrames",
    attribute: "attrs.Attribute[Any]",
    value: npt.NDArray[np.generic],
) -> None:
    """Refuse a per-frame field whose length differs from the frame count.

    Attach it to every field that holds one entry per frame, a subclass's own
    fields included. attrs sets every field before it runs any validator, so
    ``instance.frames`` is already set here.
    """
    if len(value) != len(instance.frames):
        msg = f"{attribute.name} must hold one entry per frame, got {len(value)} for {len(instance.frames)} frames"
        raise ValueError(msg)


def read_per_frame_int64(chunk: pa.StructArray, name: str, row: int) -> npt.NDArray[np.int64]:
    """Return row ``row``'s ``name`` list as int64, refusing a null entry.

    Read every int64 field that holds one entry per frame with it, a subclass's
    own fields included.
    """
    values = chunk.field(name)[row].values
    # Converting a list that holds a null gives float64 with NaN in its place, and
    # the int64 cast turns NaN into an arbitrary integer that reads as a real entry.
    if values.null_count:
        msg = f"{name} must hold no null entries, got {values.null_count} null of {len(values)}"
        raise ValueError(msg)
    return cast("npt.NDArray[np.int64]", values.to_numpy(zero_copy_only=False).astype(np.int64, copy=False))


@attrs.frozen(eq=False)
class DecodedFrames:
    """Carry decoded frames and their display timestamps.

    ``frames`` is ``(n, height, width, 3)`` uint8 in the producer's channel order,
    and ``pts_ns[i]`` is the display timestamp of ``frames[i]`` in nanoseconds, so
    ``pts_ns`` holds exactly ``n`` entries. A subclass may append struct fields
    after the shared ones: it extends ``to_arrow``, reads its own fields in
    ``_from_row`` (each int64 per-frame field with ``read_per_frame_int64``),
    and validates each per-frame field with ``require_one_entry_per_frame``.
    """

    frames: npt.NDArray[np.uint8] = attrs.field(validator=_require_three_channel_uint8_frames)
    pts_ns: npt.NDArray[np.int64] = attrs.field(validator=require_one_entry_per_frame)

    def to_arrow(self) -> pa.StructArray:
        """Wrap this payload as one Arrow struct row without copying C-contiguous pixels."""
        frame_bytes = pa.py_buffer(np.ascontiguousarray(self.frames))
        offsets = pa.py_buffer(np.array([0, frame_bytes.size], dtype=np.int64))
        blob = pa.Array.from_buffers(pa.large_binary(), 1, [None, offsets, frame_bytes])
        return pa.StructArray.from_arrays(
            [
                pa.array([self.frames.shape[1]], type=pa.int32()),
                pa.array([self.frames.shape[2]], type=pa.int32()),
                blob,
                pa.array([self.pts_ns], type=pa.list_(pa.int64())),
            ],
            fields=list(DECODED_FRAMES_TYPE),
        )

    @classmethod
    def from_arrow(cls, column: pa.ChunkedArray) -> Iterator[Self | None]:
        """Yield each row in order as frames that view the column's pixel buffer, or ``None`` for a null row."""
        # Rows are read chunk by chunk: locating one row means walking the chunks before
        # it, and a column can hold one chunk per row, so reading each row on its own
        # would cost time quadratic in the row count.
        for chunk in column.chunks:
            # Indexing the struct array builds a row scalar that copies the row's pixel
            # bytes, so validity is read from the array instead.
            for row, is_valid in enumerate(chunk.is_valid().to_pylist()):
                yield cls._from_row(chunk, row) if is_valid else None

    @classmethod
    def _from_row(cls, chunk: pa.StructArray, row: int, **fields: object) -> Self:
        """Build a value from non-null row ``row`` of one chunk.

        A subclass that appends struct fields reads them here and passes them
        on to this method through ``fields``.
        """
        height = chunk.field("height")[row].as_py()
        width = chunk.field("width")[row].as_py()
        # Creating a row scalar, of the struct or of this child, copies the row's
        # bytes; as_buffer() only returns that copy. Read the child offsets and data
        # buffer directly so the returned frames stay a view after Arrow IPC or
        # pickle-5 transport, including a sliced parent array.
        blobs = chunk.field("frames")
        offsets_buffer = cast("pa.Buffer", blobs.buffers()[1])
        data_buffer = cast("pa.Buffer", blobs.buffers()[2])
        offsets = np.frombuffer(offsets_buffer, dtype=np.int64)[blobs.offset : blobs.offset + len(blobs) + 1]
        start, end = int(offsets[row]), int(offsets[row + 1])
        frames = np.frombuffer(data_buffer, dtype=np.uint8, count=end - start, offset=start)
        pts_ns = read_per_frame_int64(chunk, "pts_ns", row)
        bytes_per_frame = height * width * _CHANNELS
        # Zero-size frames hold no bytes, so the pixel bytes cannot count them and the
        # timestamps give their count. Every other row is counted from its bytes, which
        # keeps the count check able to refuse a stored row whose timestamps disagree
        # with its frames.
        frame_count = frames.size // bytes_per_frame if bytes_per_frame else len(pts_ns)
        return cls(frames=frames.reshape(frame_count, height, width, _CHANNELS), pts_ns=pts_ns, **fields)
