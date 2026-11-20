# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Terminal sensor outcomes used for local episode assembly."""

import pyarrow as pa

# Planning diagnostics omit episode facts; assembly validates ordinary outcomes.
SENSOR_OUTCOME_SCHEMA = pa.schema(
    [
        pa.field("status", pa.string(), nullable=False),
        pa.field("failures_json", pa.large_string()),
        pa.field("record_schema_version", pa.int32()),
        pa.field("media_contract_version", pa.int32()),
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("split_clip_id", pa.string()),
        pa.field("source_id", pa.string()),
        pa.field("source_session_id", pa.large_string()),
        pa.field("source_session_location", pa.large_string()),
        pa.field("start_ns", pa.int64()),
        pa.field("exclusive_end_ns", pa.int64()),
        pa.field("timestamp_clock", pa.string()),
        pa.field("timestamp_source", pa.string()),
        pa.field("split_contract_digest", pa.string()),
        pa.field(
            "planned_camera_keys",
            pa.large_list(pa.field("item", pa.string(), nullable=False)),
        ),
        pa.field(
            "planned_sensor_keys",
            pa.large_list(pa.field("item", pa.string(), nullable=False)),
        ),
        pa.field("sensor_key", pa.string()),
        pa.field("sensor_type", pa.string(), nullable=False),
        pa.field("source_media_location", pa.large_string()),
        pa.field("source_index_uri", pa.large_string()),
        pa.field("timestamp_field", pa.string()),
        pa.field("source_channel_id", pa.int64()),
        pa.field("channel_id", pa.int64()),
        pa.field("media_location", pa.large_string()),
        pa.field("media_size_bytes", pa.int64()),
        pa.field("media_sha256", pa.string()),
        pa.field("index_uri", pa.large_string()),
        pa.field("index_sha256", pa.string()),
    ]
)
