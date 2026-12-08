# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Arrow transport for sampled frames prepared for GPU filter plugins.

The frame part is the shared ``DecodedFrames`` contract in
``next.media.decoded_frames``. What stays here is filter policy, not a property
of the frames:

- ``weights`` counts how many sample-grid points selected each distinct frame;
- ``frames_column`` names the transient column that carries one GPU filter's frames;
- ``GPU_FRAMES_TYPE`` is the shared frame fields followed by ``weights``.

``FilterFrameCollector.gpu_frames`` builds a ``GpuFrames``. ``to_arrow`` packs it
into one column per GPU plugin, and ``from_arrow`` views that column.
"""

from typing import Self

import attrs
import numpy as np
import numpy.typing as npt
import pyarrow as pa

from cosmos_curator.next.media.decoded_frames import (
    DECODED_FRAMES_TYPE,
    DecodedFrames,
    read_per_frame_int64,
    require_one_entry_per_frame,
)

GPU_FRAMES_TYPE = pa.struct([*DECODED_FRAMES_TYPE, pa.field("weights", pa.list_(pa.int64()), nullable=False)])


def frames_column(filter_name: str) -> str:
    """Return the transient column carrying one GPU filter's frames."""
    return f"filter_frames_{filter_name}"


@attrs.frozen(eq=False)
class GpuFrames(DecodedFrames):
    """Carry one GPU filter's distinct frames, timestamps, and grid weights.

    ``frames``, ``pts_ns``, and ``weights`` are parallel: ``weights`` holds one
    entry per frame, and a value with any other count is refused. Index ``i`` is
    one distinct sampled frame, and ``weights[i]`` is how many grid points selected
    it. ``from_arrow`` yields ``None`` for a null row, which means no GPU work.
    """

    weights: npt.NDArray[np.int64] = attrs.field(validator=require_one_entry_per_frame)

    def to_arrow(self) -> pa.StructArray:
        """Wrap this payload as one ``GPU_FRAMES_TYPE`` row without copying C-contiguous pixels."""
        return pa.StructArray.from_arrays(
            [*super().to_arrow().flatten(), pa.array([self.weights], type=pa.list_(pa.int64()))],
            fields=list(GPU_FRAMES_TYPE),
        )

    @classmethod
    def _from_row(cls, chunk: pa.StructArray, row: int, **fields: object) -> Self:
        """Read ``weights`` beside the shared frame fields."""
        weights = read_per_frame_int64(chunk, "weights", row)
        return super()._from_row(chunk, row, weights=weights, **fields)
