# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sequential fragment extraction preserves box bytes with bounded memory."""

import io
import math
import struct
import tracemalloc
from unittest.mock import Mock

import pytest

from cosmos_curator.sensors.containers.mp4.moof_walk import walk_moofs
from tests.cosmos_curator.sensors.containers.mp4._box_fixtures import pack_box


class _CountingReader(io.BytesIO):
    """Count reads without retaining their arguments or results."""

    read_calls = 0

    def read(self, size: int = -1) -> bytes:
        self.read_calls += 1
        return super().read(size)


@pytest.mark.parametrize("chunk_bytes", [7, 8, 10, 16, 300, 4096])
def test_fragments_survive_chunk_boundaries_without_buffering_media(chunk_bytes: int) -> None:
    """Preserve opaque fragments and skip extended-size media boxes in bounded space."""
    prefix = pack_box("ftyp", b"isom") + pack_box("moov", b"header")
    first, second = pack_box("moof", b"first"), pack_box("moof", b"second")
    payload = b"x" * (2 * 1024 * 1024 if chunk_bytes == 4096 else 50 * chunk_bytes)
    media = struct.pack(">I4sQ", 1, b"mdat", 16 + len(payload)) + payload
    data = prefix + first + media + second + b"short"
    with _CountingReader(data) as source:
        tracemalloc.start()
        try:
            actual = list(walk_moofs(len(data), source, chunk_bytes=chunk_bytes))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert actual == [(len(prefix), first), (len(prefix) + len(first) + len(media), second)]
        assert source.read_calls == math.ceil(len(data) / chunk_bytes) + 1
        assert peak < 50_000
        assert not source.closed


def test_to_end_media_does_not_expose_embedded_fragments() -> None:
    """A size-zero media box owns all remaining bytes, including fragment-shaped payloads."""
    prefix = pack_box("ftyp", b"isom")
    media = struct.pack(">I4s", 0, b"mdat") + b"payload" + pack_box("moof", b"embedded")
    with io.BytesIO(prefix + media) as source:
        assert list(walk_moofs(len(prefix + media), source, chunk_bytes=7)) == []


def test_fragment_walk_propagates_source_failure() -> None:
    """Read failures remain visible to the caller."""
    source = Mock(spec=io.BytesIO)
    source.read.side_effect = OSError("read failed")
    with pytest.raises(OSError, match="read failed"):
        list(walk_moofs(1000, source, chunk_bytes=100))
