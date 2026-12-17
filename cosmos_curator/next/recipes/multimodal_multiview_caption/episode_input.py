# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ordered camera readiness and intact episode projection."""

import lance
import pyarrow as pa

from cosmos_curator.next.recipes.multimodal_split.episode_input import validate_episode_clock, validate_episode_identity
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA

EPISODE_SOURCE_COLUMNS = tuple(EPISODE_SCHEMA.names)


def validate_multi_view_episode_input(
    dataset: lance.LanceDataset,
    *,
    uri: str,
    camera_keys: tuple[str, ...],
    check_unique_ids: bool = True,
) -> None:
    """Reject structural ambiguity and empty camera intersections before registration.

    When at least one complete row exists, missing views on other rows remain
    episode-level errors. Empty tables retain the shared no-op behavior.
    """
    validate_episode_identity(dataset, uri=uri, check_unique_ids=check_unique_ids)
    row_count = 0
    complete_count = 0
    for batch in dataset.scanner(columns=["episode_id", "timestamp_clock", "camera_media"]).to_batches():
        for row in batch.to_pylist():
            row_count += 1
            validate_episode_clock(row)
            keys = [camera["camera_key"] for camera in row["camera_media"] or ()]
            if len(keys) != len(set(keys)):
                msg = f"Episode {row['episode_id']!r} has duplicate camera descriptors"
                raise ValueError(msg)
            complete_count += int(set(camera_keys) <= set(keys))
    if row_count and not complete_count:
        msg = f"No input episode contains every selected camera: {', '.join(camera_keys)}"
        raise ValueError(msg)


def project_episode_views(batch: pa.Table) -> pa.Table:
    """Wrap each intact source episode without camera fan-out or regrouping."""
    schema = pa.schema(
        [
            pa.field("episode", pa.struct(EPISODE_SCHEMA), nullable=False),
            pa.field("fragment_id", pa.int64(), nullable=False),
            pa.field("row_offset", pa.int64(), nullable=False),
            pa.field("episode_id", pa.string(), nullable=False),
        ]
    )
    return pa.Table.from_pylist(
        [
            {
                "episode": {name: row[name] for name in EPISODE_SOURCE_COLUMNS},
                "fragment_id": row["fragment_id"],
                "row_offset": row["row_offset"],
                "episode_id": row["episode_id"],
            }
            for row in batch.to_pylist()
        ],
        schema=schema,
    )
