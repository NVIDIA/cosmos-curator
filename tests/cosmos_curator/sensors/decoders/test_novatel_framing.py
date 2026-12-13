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

"""Protocol CRC golden vectors remain independent of sensor recording wrappers."""

import pytest

from cosmos_curator.sensors.decoders.novatel import crc32_novatel


def _bitwise_crc32_novatel(data: bytes) -> int:
    """Retain the original bitwise calculation as an independent test reference."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xEDB88320 if crc & 1 else crc >> 1
    return crc & 0xFFFFFFFF


@pytest.mark.parametrize(
    ("data", "expected"),
    [(b"", 0), (b"123456789", 0x2DFD2D88), (bytes(range(256)), 0x2493092B)],
)
def test_crc_matches_novatel_check_values(data: bytes, expected: int) -> None:
    """Fixed check values detect an incorrect initial value or final XOR."""
    assert crc32_novatel(data) == expected


@pytest.mark.parametrize("size", [0, 1, 2, 3, 4, 8, 12, 28, 40, 44, 72, 126, 255, 256, 257, 512, 4096, 65536])
def test_native_crc_matches_original_bitwise_implementation(size: int) -> None:
    """Native CRC preserves the old result across packet lengths and binary data."""
    data = bytes((index * 37 + 11) % 256 for index in range(size))
    assert crc32_novatel(data) == _bitwise_crc32_novatel(data)


@pytest.mark.parametrize("buffer_type", [bytearray, memoryview])
def test_crc_accepts_binary_buffer_views(buffer_type: type) -> None:
    """Packet-building callers can checksum mutable buffers before freezing packet bytes."""
    assert crc32_novatel(buffer_type(b"123456789")) == 0x2DFD2D88
