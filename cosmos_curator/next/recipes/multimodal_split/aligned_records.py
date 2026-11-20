# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Aligned episode v3/media v6 contract consumed using MP4 playback timestamps."""

import pyarrow as pa

MEDIA_CONTRACT_VERSION = 6

RECORD_SCHEMA_VERSION = 3

CAMERA_MEDIA_STRUCT = pa.struct(
    [
        pa.field("camera_key", pa.string(), nullable=False),
        pa.field("source_media_location", pa.large_string(), nullable=False),
        pa.field("media_location", pa.large_string(), nullable=False),
        pa.field("media_size_bytes", pa.int64(), nullable=False),
        pa.field("media_sha256", pa.string(), nullable=False),
        pa.field("mp4_index_uri", pa.large_string(), nullable=False),
        pa.field("index_sha256", pa.string(), nullable=False),
    ]
)

SENSOR_MEDIA_STRUCT = pa.struct(
    [
        pa.field("sensor_key", pa.string(), nullable=False),
        pa.field("sensor_type", pa.string(), nullable=False),
        pa.field("source_media_location", pa.large_string(), nullable=False),
        pa.field("media_location", pa.large_string(), nullable=False),
        pa.field("media_size_bytes", pa.int64(), nullable=False),
        pa.field("media_sha256", pa.string(), nullable=False),
    ]
)

EPISODE_SCHEMA = pa.schema(
    [
        pa.field("record_schema_version", pa.int32(), nullable=False),
        pa.field("media_contract_version", pa.int32(), nullable=False),
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("split_clip_id", pa.string(), nullable=False),
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("source_session_id", pa.large_string(), nullable=False),
        pa.field("source_session_location", pa.large_string(), nullable=False),
        pa.field("start_ns", pa.int64(), nullable=False),
        pa.field("exclusive_end_ns", pa.int64(), nullable=False),
        pa.field("sampling_fps", pa.int32(), nullable=False),
        pa.field("row_count", pa.int64(), nullable=False),
        pa.field("timestamp_source", pa.string(), nullable=False),
        pa.field("split_contract_digest", pa.string(), nullable=False),
        pa.field("materialization_digest", pa.string(), nullable=False),
        pa.field(
            "camera_media",
            pa.large_list(pa.field("item", CAMERA_MEDIA_STRUCT, nullable=False)),
            nullable=False,
        ),
        # Empty when the config asked for no such sensor, which is a different
        # statement from a camera list being empty -- an episode with no views is
        # not an episode, while an episode with no trajectory is an ordinary one.
        pa.field(
            "sensor_media",
            pa.large_list(pa.field("item", SENSOR_MEDIA_STRUCT, nullable=False)),
            nullable=False,
        ),
    ]
)
