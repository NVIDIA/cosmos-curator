# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packet batch validation preserves source order and caller ownership."""

from operator import setitem

import numpy as np
import pytest

from cosmos_curator.sensors.data.packet import PacketData


@pytest.mark.parametrize("times", [[], [10, 10, 5], [-2, -2, -3]])
def test_packet_batch_preserves_order_and_borrows_payloads(times: list[int]) -> None:
    """Duplicate and decreasing readings and empty batches need no ordering constraint."""
    timestamps = np.array(times, dtype=np.int64)
    payloads = [bytes([row]) for row in range(len(times))]
    batch = PacketData(timestamps, payloads, "recorder")

    np.testing.assert_array_equal(batch.log_time_ns, timestamps)
    assert len(batch) == len(times)
    assert batch.clock == "recorder"
    assert not batch.log_time_ns.flags.writeable
    assert timestamps.flags.writeable
    assert batch.log_time_ns.base is timestamps
    assert isinstance(batch.data, tuple)
    assert batch.data is not payloads
    assert all(a is b for a, b in zip(batch.data, payloads, strict=True))
    payloads.clear()
    assert len(batch.data) == len(times)


def test_packet_batch_reuses_immutable_payload_tuple() -> None:
    """Tuple inputs are retained without copying payloads or their row container."""
    payloads = (b"first", b"second")
    batch = PacketData(np.array([1, 2], dtype=np.int64), payloads, "recorder")
    assert batch.data is payloads
    with pytest.raises(TypeError, match="does not support item assignment"):
        setitem(batch.data, 0, b"replacement")


@pytest.mark.parametrize(
    ("field", "value", "exception", "message"),
    [
        ("log_time_ns", np.array([1], dtype=np.int32), ValueError, "dtype int64"),
        ("log_time_ns", np.array([[1]], dtype=np.int64), ValueError, "1-D"),
        ("data", [bytearray(b"packet")], TypeError, "bytes"),
        ("data", [], ValueError, "length"),
        ("clock", "", ValueError, "non-empty"),
        ("clock", None, ValueError, "string"),
    ],
)
def test_packet_batch_rejects_invalid_columns(
    field: str, value: object, exception: type[Exception], message: str
) -> None:
    """Array, payload and clock contracts are enforced during construction."""
    values = {"log_time_ns": np.array([1], dtype=np.int64), "data": [b"packet"], "clock": "recorder"}
    values[field] = value
    with pytest.raises(exception, match=message):
        PacketData(**values)
