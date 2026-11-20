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
"""Sample complete video payloads, and manifest rows expanded with their index artifact's columns."""

import pathlib
from collections.abc import Iterable
from typing import Any

import attrs
import lance  # type: ignore[import-untyped]
import pyarrow as pa
from pyarrow import ipc

from cosmos_curator.next.recipes.mp4_index.contracts import VIDEO_MANIFEST_SCHEMA
from cosmos_curator.sensors.containers.mp4.index_artifact import artifact_schema, read_index_artifact

#: What a default nonfragmented PyAV run records in each artifact.
PYAV_CONTRACT: dict[str, object] = {
    "kind": "mp4-index",
    "format_version": 1,
    "extraction_version": 2,
    "indexer": "pyav",
    "container_kind": "nonfragmented",
}


def artifact_row(index_location: str) -> dict[str, Any]:
    """Read an index artifact's single row as Python values, without validating it."""
    with ipc.open_file(index_location) as reader:
        return reader.read_all().to_pylist()[0]


def artifact_bytes(row: dict[str, Any], *, content_contract: dict[str, object] = PYAV_CONTRACT) -> bytes:
    """Serialize *row*'s artifact columns verbatim, without validating them; moov and moofs default."""
    table = pa.Table.from_pylist(
        [{"moov_bytes": b"moov", "moofs": [], **row}], schema=artifact_schema(content_contract)
    )
    sink = pa.BufferOutputStream()
    with ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    return sink.getvalue().to_pybytes()


def write_artifact_row(row: dict[str, Any], *, content_contract: dict[str, object] = PYAV_CONTRACT) -> None:
    """Write :func:`artifact_bytes` of *row* to its local ``index_location``."""
    location = pathlib.Path(row["index_location"])
    location.parent.mkdir(parents=True, exist_ok=True)
    location.write_bytes(artifact_bytes(row, content_contract=content_contract))


def expanded_row(result: dict[str, Any]) -> dict[str, Any]:
    """Merge a successful ``process_one_video`` result with its artifact's columns."""
    manifest_row = {name: result[name] for name in VIDEO_MANIFEST_SCHEMA.names}
    return {**manifest_row, **artifact_row(result["index_location"])}


def read_index_rows(manifest_uri: str) -> list[dict[str, Any]]:
    """Read every manifest row, expanded with its artifact's columns."""
    rows = lance.dataset(manifest_uri).to_table().to_pylist()
    return [{**row, **artifact_row(row["index_location"])} for row in rows]


def write_index_rows(rows: Iterable[dict[str, Any]], manifest_uri: str, *, mode: str = "overwrite") -> None:
    """Write expanded rows' artifacts, then their manifest rows."""
    rows = list(rows)
    for row in rows:
        write_artifact_row(row)
    lance.write_dataset(pa.Table.from_pylist(rows, schema=VIDEO_MANIFEST_SCHEMA), manifest_uri, mode=mode)


def artifact_record(result: dict[str, Any]) -> tuple[pa.Table, dict[str, Any]]:
    """Return a successful result's ``(frames, metadata_row)``, read back from its artifact."""
    artifact = read_index_artifact(pathlib.Path(result["index_location"]).read_bytes())
    return artifact.frames, attrs.asdict(artifact.metadata)


_FRAME_ROWS: list[dict[str, Any]] = [
    {
        "dts_ticks": 12,
        "composition_offset_ticks": None,
        "is_keyframe": True,
        "offset": 0,
        "size": 100,
        "eof_ns": None,
        "sof_ns": None,
        "moe_ns": None,
    },
    {
        "dts_ticks": 422,
        "composition_offset_ticks": 6,
        "is_keyframe": False,
        "offset": 100,
        "size": 50,
        "eof_ns": None,
        "sof_ns": None,
        "moe_ns": None,
    },
    {
        "dts_ticks": 832,
        "composition_offset_ticks": None,
        "is_keyframe": False,
        "offset": 150,
        "size": 42,
        "eof_ns": None,
        "sof_ns": None,
        "moe_ns": None,
    },
]

_METADATA_ROW: dict[str, Any] = {
    "track_id": 1,
    "codec_name": "h264",
    "extradata": b"\x01\x64\x00\x1f",
    "time_base_num": 1,
    "time_base_den": 12288,
    "frame_count": 3,
    "keyframe_count": 1,
    "width": 640,
    "height": 480,
    "avc_profile_idc": 100,
    "avc_constraint_flags": 0,
    "avc_level_idc": 31,
    "nal_length_size": 4,
    "chroma_format_idc": 1,
    "bit_depth_luma_minus8": 0,
    "bit_depth_chroma_minus8": 0,
    "buffer_size_db": None,
    "max_bitrate_bps": None,
    "avg_bitrate_bps": None,
    "movie_creation_time": 0,
    "movie_modification_time": 0,
    "track_creation_time": 0,
    "track_modification_time": 0,
    "track_matrix": [0] * 9,
    "track_display_width": 0,
    "track_display_height": 0,
    "elst_bytes": None,
    "ftyp_bytes": None,
    "avg_frame_rate_num": 30,
    "avg_frame_rate_den": 1,
    "bit_rate_bps": 1000,
    "duration_ns": 1_000_000_000,
    "encoder_tag": None,
}
