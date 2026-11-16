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
"""Direct tests for the (session, camera) naming key, the manifest schema, and the deprecated sidecar helpers."""

import pathlib
from typing import Any, Self

import attrs
import pyarrow as pa
import pytest
import smart_open
from pyarrow import ipc

from cosmos_curator.core.sensors.data.mp4 import Mp4Metadata
from cosmos_curator.core.sensors.mp4.index_artifact import INDEX_ARTIFACT_SCHEMA, VIDEO_METADATA_SCHEMA
from cosmos_curator.next.recipes.mp4_index import contracts
from cosmos_curator.next.recipes.mp4_index.contracts import (
    SessionPath,
    UnresolvableMediaLocationError,
    derive_session_and_camera,
    make_session_camera_id,
    split_session_path,
)
from tests.cosmos_curator.next.recipes.mp4_index._record_fixtures import _FRAME_ROWS, _METADATA_ROW


def test_make_session_camera_id_is_deterministic() -> None:
    """The same (session, camera) always produces the same id."""
    first = make_session_camera_id("session-a", "camera_front")
    second = make_session_camera_id("session-a", "camera_front")

    assert first == second


def test_make_session_camera_id_differs_by_session_or_camera() -> None:
    """A different session or camera produces a different id -- no accidental collisions."""
    base = make_session_camera_id("session-a", "camera_front")

    assert make_session_camera_id("session-b", "camera_front") != base
    assert make_session_camera_id("session-a", "camera_rear") != base


def test_derive_session_and_camera_reads_depth_from_the_end() -> None:
    """source_session_id is the path component depth directories up from the file.

    camera_key is everything after that -- the remaining directory component(s) plus the
    filename stem -- not just the stem alone.
    """
    session, camera = derive_session_and_camera(
        "s3://bucket/session-a/unit-00/camera_front.mp4", session_id_path_depth=2
    )

    assert session == "session-a"
    assert camera == "unit-00/camera_front"


def test_derive_session_and_camera_supports_a_deeper_layout() -> None:
    """A deeper {session}/unit-NN/subdir/camera.mp4 layout works at depth=3."""
    session, camera = derive_session_and_camera(
        "s3://bucket/session-a/unit-10/extra/camera_front.mp4", session_id_path_depth=3
    )

    assert session == "session-a"
    assert camera == "unit-10/extra/camera_front"


def test_derive_session_and_camera_works_for_a_local_path() -> None:
    """A location with no URI scheme is handled the same way as an s3:// one."""
    session, camera = derive_session_and_camera("/data/session-a/unit-00/camera_front.mp4", session_id_path_depth=2)

    assert session == "session-a"
    assert camera == "unit-00/camera_front"


def test_derive_session_and_camera_does_not_collide_across_sibling_directories() -> None:
    """Two videos sharing a session and filename stem, differing only by the directory between them.

    Real, reproduced collision this test guards against: session_id_path_depth=2 previously
    discarded the unit-NN component entirely (neither part of source_session_id nor
    camera_key), so sess-a/unit-00/camera.mp4 and sess-a/unit-01/camera.mp4 -- two
    real, independently discovered videos -- derived the identical sidecar key and would
    silently overwrite one another's sidecars.
    """
    first = derive_session_and_camera("s3://bucket/sess-a/unit-00/camera.mp4", session_id_path_depth=2)
    second = derive_session_and_camera("s3://bucket/sess-a/unit-01/camera.mp4", session_id_path_depth=2)

    assert first != second
    assert make_session_camera_id(*first) != make_session_camera_id(*second)


def test_derive_session_and_camera_raises_when_depth_exceeds_available_components() -> None:
    """A location with fewer directories than session_id_path_depth requires fails obviously."""
    with pytest.raises(UnresolvableMediaLocationError, match="has only"):
        derive_session_and_camera("s3://bucket/camera_front.mp4", session_id_path_depth=2)


def test_derive_session_and_camera_raises_on_no_path_components() -> None:
    """A location with nothing to derive a filename from is refused, not silently mishandled."""
    with pytest.raises(UnresolvableMediaLocationError, match="no path components"):
        derive_session_and_camera("s3://bucket/", session_id_path_depth=1)


@pytest.mark.parametrize(
    ("media_location", "expected"),
    [
        (
            "s3://bucket/raw/session-a/unit-00/camera.mp4",
            SessionPath("s3://bucket/raw", "session-a", ("unit-00", "camera.mp4")),
        ),
        (
            "s3://bucket/session-a/unit-00/camera.mp4",
            SessionPath("s3://bucket", "session-a", ("unit-00", "camera.mp4")),
        ),
        ("/data/session-a/unit-00/camera.mp4", SessionPath("/data", "session-a", ("unit-00", "camera.mp4"))),
    ],
)
def test_split_session_path_keeps_the_source_root_verbatim(media_location: str, expected: SessionPath) -> None:
    """The root ahead of the session keeps a URI's scheme and authority; the rest names the camera."""
    assert split_session_path(media_location, session_id_path_depth=2) == expected


def test_manifest_carries_summaries_and_an_artifact_location_not_the_index() -> None:
    """Frames and metadata live in the artifact; the manifest's row size does not grow with duration."""
    manifest_fields = set(contracts.VIDEO_MANIFEST_SCHEMA.names)

    assert {field.name for field in attrs.fields(Mp4Metadata)} == set(VIDEO_METADATA_SCHEMA.names)
    assert manifest_fields.isdisjoint(VIDEO_METADATA_SCHEMA.names)
    assert {"metadata", "frames", "moov_location", "moof_table_location"}.isdisjoint(manifest_fields)
    assert not contracts.VIDEO_MANIFEST_SCHEMA.field("index_location").nullable


_RECORD_SCHEMA = pa.schema([INDEX_ARTIFACT_SCHEMA.field(name) for name in ("metadata", "frames")])


def test_read_video_record_handles_chunked_sliced_lists_without_copying() -> None:
    """Nonzero list offsets and chunk boundaries preserve the selected video and its buffers."""
    table = pa.Table.from_pylist([{"metadata": _METADATA_ROW, "frames": _FRAME_ROWS}] * 3, schema=_RECORD_SCHEMA)
    chunked = pa.concat_tables([table.slice(0, 1), table.slice(1, 2)]).slice(1)
    frames, metadata = contracts.read_video_record(chunked, row_index=1)
    assert frames.to_pylist() == _FRAME_ROWS
    assert metadata == _METADATA_ROW
    original = table["frames"].chunk(0).values.field("offset")
    assert frames["offset"].chunk(0).buffers()[1].address == original.buffers()[1].address


def test_read_video_record_refuses_a_mismatched_frame_count() -> None:
    """A structurally valid record with mismatched metadata must fail before decoding."""
    table = pa.Table.from_pylist([{"metadata": _METADATA_ROW, "frames": []}], schema=_RECORD_SCHEMA)
    with pytest.raises(ValueError, match="Frame count"):
        contracts.read_video_record(table)


def test_write_arrow_sidecar_is_schema_agnostic(tmp_path: pathlib.Path) -> None:
    """write_arrow_sidecar/read_arrow_sidecar round-trip any schema, not just this recipe's own ones."""
    schema = pa.schema([pa.field("session_uuid", pa.string(), nullable=False), pa.field("count", pa.int64())])
    rows: list[dict[str, object]] = [{"session_uuid": "abc", "count": 3}, {"session_uuid": "def", "count": None}]
    path = str(tmp_path / "sidecar.arrow")

    contracts.write_arrow_sidecar(rows, schema, path)

    assert contracts.read_arrow_sidecar(path).to_pylist() == rows


def test_write_bytes_sidecar_round_trips_bytes_verbatim(tmp_path: pathlib.Path) -> None:
    """No schema, no Arrow envelope -- exactly the bytes handed in, back out, with parent directories created."""
    path = str(tmp_path / "moov" / "video-1.moov")
    data = b"\x00\x00\x00\x08moov"

    contracts.write_bytes_sidecar(data, path)

    assert contracts.read_bytes_sidecar(path) == data


def test_write_bytes_sidecar_passes_transport_params_through(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """transport_params reaches smart_open.open unmodified, so a write reuses the caller's own credentials."""
    seen: dict[str, Any] = {}
    real_open = smart_open.open

    def _recording_open(path: str, mode: str, *, transport_params: dict[str, Any] | None = None) -> Any:  # noqa: ANN401
        seen["transport_params"] = transport_params
        return real_open(path, mode, transport_params=transport_params)

    monkeypatch.setattr(smart_open, "open", _recording_open)
    fake_client = object()

    contracts.write_bytes_sidecar(b"moov-bytes", str(tmp_path / "video.moov"), transport_params={"client": fake_client})

    assert seen["transport_params"] == {"client": fake_client}


def test_write_bytes_sidecar_leaves_the_prior_local_file_untouched_if_the_write_is_interrupted(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crash partway through a local write leaves the previous complete file, never a truncated one."""
    path = str(tmp_path / "moov" / "video-1.moov")
    original = b"\x00\x00\x00\x08moov"
    contracts.write_bytes_sidecar(original, path)
    real_smart_open = smart_open.open

    class _InterruptedHandle:
        def __init__(self, inner: Any) -> None:  # noqa: ANN401
            self._inner = inner

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *exc_info: object) -> bool:
            self._inner.close()
            return False

        def write(self, data: bytes) -> None:
            self._inner.write(data[: len(data) // 2])
            msg = "simulated crash mid-write"
            raise OSError(msg)

    def _fake_open(target: str, mode: str, **kwargs: Any) -> Any:  # noqa: ANN401
        handle = real_smart_open(target, mode, **kwargs)
        return _InterruptedHandle(handle) if mode == "wb" else handle

    monkeypatch.setattr(smart_open, "open", _fake_open)

    with pytest.raises(OSError, match="simulated crash mid-write"):
        contracts.write_bytes_sidecar(b"\x00\x00\x00\x08NEWDATA", path)

    assert contracts.read_bytes_sidecar(path) == original


def test_write_arrow_sidecar_leaves_the_prior_local_file_untouched_if_the_write_is_interrupted(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same atomicity contract as write_bytes_sidecar, one layer up for the Arrow IPC writer."""
    schema = pa.schema([pa.field("count", pa.int64())])
    path = str(tmp_path / "sidecar.arrow")
    contracts.write_arrow_sidecar([{"count": 1}], schema, path)

    def _raising_write_table(*_args: Any, **_kwargs: Any) -> None:  # noqa: ANN401
        msg = "simulated crash mid-write"
        raise OSError(msg)

    monkeypatch.setattr(ipc.RecordBatchFileWriter, "write_table", _raising_write_table)

    with pytest.raises(OSError, match="simulated crash mid-write"):
        contracts.write_arrow_sidecar([{"count": 2}], schema, path)

    assert contracts.read_arrow_sidecar(path).to_pylist() == [{"count": 1}]
