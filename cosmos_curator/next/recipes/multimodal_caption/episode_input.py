# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical episode validation and flatten-only selected-camera projection."""

from typing import cast

import lance
import pyarrow as pa
from lance.fragment import LanceFragment

from cosmos_curator.next.recipes.multimodal_caption.contracts import (
    validate_terminal_binding,
)
from cosmos_curator.next.recipes.multimodal_split.identities import MEDIA_CONTRACT_VERSION
from cosmos_curator.next.recipes.multimodal_split.records import (
    EPISODE_SCHEMA,
    RECORD_SCHEMA_VERSION,
    resolve_camera_media,
)
from cosmos_curator.next.utils.lance_utils import LANCE_DATA_STORAGE_VERSION
from cosmos_curator.next.utils.uris import normalize_s3_uri


def representative_s3_media(
    dataset: lance.LanceDataset, *, camera_key: str, ego_sensor_key: str | None = None
) -> tuple[str, ...]:
    """Discover storage access independently of readiness proof and processing's pinned snapshot."""
    columns = ["camera_media"] if ego_sensor_key is None else ["camera_media", "sensor_media"]
    for batch in dataset.scanner(columns=columns, batch_size=1024).to_batches():
        for row in batch.to_pylist():
            descriptors = [camera for camera in row["camera_media"] or () if camera["camera_key"] == camera_key]
            descriptors.extend(
                sensor
                for sensor in row.get("sensor_media") or ()
                if sensor["sensor_key"] == ego_sensor_key and sensor["sensor_type"] == "egotrajectory"
            )
            for descriptor in descriptors:
                for name in ("media_location", "index_uri"):
                    location = str(descriptor[name])
                    if location.lower().startswith("s3://"):
                        try:
                            return (normalize_s3_uri(location),)
                        except ValueError:
                            # Discovery can see unselected rows; readiness validates the pinned input separately.
                            continue
    return ()


EPISODE_SOURCE_COLUMNS = tuple(EPISODE_SCHEMA.names)
EPISODE_SOURCE_SCHEMA = pa.schema([EPISODE_SCHEMA.field(name) for name in EPISODE_SOURCE_COLUMNS])
EPISODE_MAPPED_INPUT_SCHEMA = pa.schema(
    [
        pa.field("episode", pa.struct(EPISODE_SCHEMA), nullable=False),
        pa.field("fragment_id", pa.int64(), nullable=False),
        pa.field("row_offset", pa.int64(), nullable=False),
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("media_location", pa.large_string(), nullable=False),
        pa.field("media_size_bytes", pa.int64(), nullable=False),
        pa.field("media_sha256", pa.string(), nullable=False),
        pa.field("materialization_digest", pa.string(), nullable=False),
        pa.field("camera_key", pa.string(), nullable=False),
    ]
)
EPISODE_STAGED_BINDING_COLUMNS = (
    "episode_id",
    "materialization_digest",
    "camera_key",
    "media_location",
    "media_size_bytes",
    "media_sha256",
)
EGO_EPISODE_SOURCE_COLUMNS = EPISODE_SOURCE_COLUMNS
EGO_EPISODE_SOURCE_SCHEMA = pa.schema([EPISODE_SCHEMA.field(name) for name in EGO_EPISODE_SOURCE_COLUMNS])
EGO_EPISODE_MAPPED_INPUT_SCHEMA = pa.schema(
    [
        pa.field("episode", pa.struct(EPISODE_SCHEMA), nullable=False),
        pa.field("fragment_id", pa.int64(), nullable=False),
        pa.field("row_offset", pa.int64(), nullable=False),
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("materialization_digest", pa.string(), nullable=False),
        pa.field("timestamp_source", pa.string(), nullable=False),
        pa.field("start_ns", pa.int64(), nullable=False),
        pa.field("exclusive_end_ns", pa.int64(), nullable=False),
        pa.field("camera_key", pa.string(), nullable=False),
        pa.field("media_location", pa.large_string(), nullable=False),
        pa.field("media_size_bytes", pa.int64(), nullable=False),
        pa.field("media_sha256", pa.string(), nullable=False),
        pa.field("ego_sensor_key", pa.string(), nullable=False),
        pa.field("ego_sensor_type", pa.string(), nullable=False),
        pa.field("ego_media_location", pa.large_string(), nullable=False),
        pa.field("ego_media_size_bytes", pa.int64(), nullable=False),
        pa.field("ego_media_sha256", pa.string(), nullable=False),
    ]
)
# Bounds are transient context inputs, not staged recovery columns. The
# producer's versioned make_episode_id(source_id, span) contract commits to
# both bounds; revisit this binding if that invariant changes.
EGO_EPISODE_STAGED_BINDING_COLUMNS = (
    *EPISODE_STAGED_BINDING_COLUMNS,
    "timestamp_source",
    "ego_sensor_key",
    "ego_sensor_type",
    "ego_media_location",
    "ego_media_size_bytes",
    "ego_media_sha256",
)


def validate_episode_storage(dataset: lance.LanceDataset, *, uri: str) -> None:
    """Preserve the episode storage-format boundary independently of enrichment field layout."""
    actual = getattr(dataset, "data_storage_version", None)
    if actual != LANCE_DATA_STORAGE_VERSION:
        msg = f"Existing Lance table {uri} has data_storage_version={actual!r}; expected {LANCE_DATA_STORAGE_VERSION!r}"
        raise ValueError(msg)


def _validate_episode_identity(dataset: lance.LanceDataset, *, uri: str, check_unique_ids: bool = True) -> None:
    """Validate global episode identity and base contract versions once."""
    validate_episode_storage(dataset, uri=uri)
    uniqueness = "COUNT(DISTINCT episode_id) AS episode_ids, " if check_unique_ids else ""
    query = (
        f"SELECT COUNT(*) AS rows, {uniqueness}"  # noqa: S608 -- fixed SQL fragments only.
        "SUM(CASE WHEN episode_id IS NULL THEN 1 ELSE 0 END) AS null_episode_ids, "
        "MIN(record_schema_version) AS min_record_schema_version, "
        "MAX(record_schema_version) AS max_record_schema_version, "
        "MIN(media_contract_version) AS min_media_contract_version, "
        "MAX(media_contract_version) AS max_media_contract_version FROM dataset"
    )
    rows = [row for batch in dataset.sql(query).build().to_batch_records() for row in batch.to_pylist()]
    if len(rows) != 1:
        msg = f"Could not validate canonical episode identities in {uri}"
        raise RuntimeError(msg)
    row_count = int(rows[0]["rows"])
    distinct = int(rows[0]["episode_ids"]) if check_unique_ids else row_count
    nulls = int(rows[0]["null_episode_ids"] or 0)
    if nulls:
        msg = f"Canonical episode_id values in {uri} must all be non-null"
        raise ValueError(msg)
    if distinct != row_count:
        msg = f"Canonical episode_id values in {uri} are not globally unique ({distinct} distinct for {row_count} rows)"
        raise ValueError(msg)
    version_extrema = (
        rows[0]["min_record_schema_version"],
        rows[0]["max_record_schema_version"],
        rows[0]["min_media_contract_version"],
        rows[0]["max_media_contract_version"],
    )
    expected_versions = (
        RECORD_SCHEMA_VERSION,
        RECORD_SCHEMA_VERSION,
        MEDIA_CONTRACT_VERSION,
        MEDIA_CONTRACT_VERSION,
    )
    if row_count and version_extrema != expected_versions:
        msg = (
            f"Canonical episode contract versions in {uri} must be "
            f"record_schema_version={RECORD_SCHEMA_VERSION} and media_contract_version={MEDIA_CONTRACT_VERSION}; "
            "only unaligned episodes with standalone indexes are supported"
        )
        raise ValueError(msg)


def validate_episode_input(
    dataset: lance.LanceDataset,
    *,
    uri: str,
    camera_key: str,
    check_unique_ids: bool = True,
) -> None:
    """Validate global episode identity and exact camera resolution on one pinned snapshot."""
    _validate_episode_identity(dataset, uri=uri, check_unique_ids=check_unique_ids)

    scanner = dataset.scanner(columns=["episode_id", "timestamp_clock", "camera_media"])
    for batch in scanner.to_batches():
        for row in batch.to_pylist():
            _validate_episode_clock(row)
            resolve_camera_media(row, camera_key)


def project_episode_camera(batch: pa.Table, *, camera_key: str) -> pa.Table:
    """Flatten one selected camera descriptor while preserving physical row identity."""
    required = {"fragment_id", "row_offset", *EPISODE_SOURCE_COLUMNS}
    missing = sorted(required - set(batch.schema.names))
    if missing:
        msg = f"Lance episode caption read is missing required column(s): {', '.join(missing)}"
        raise ValueError(msg)
    rows = []
    for row in batch.select(["fragment_id", "row_offset", *EPISODE_SOURCE_COLUMNS]).to_pylist():
        selected = resolve_camera_media(row, camera_key)
        rows.append(
            {
                "episode": row,
                "fragment_id": row["fragment_id"],
                "row_offset": row["row_offset"],
                "episode_id": row["episode_id"],
                "media_location": selected["media_location"],
                "media_size_bytes": selected["media_size_bytes"],
                "media_sha256": selected["media_sha256"],
                "materialization_digest": row["materialization_digest"],
                "camera_key": selected["camera_key"],
            }
        )
    return pa.Table.from_pylist(rows, schema=EPISODE_MAPPED_INPUT_SCHEMA)


def validate_ego_episode_input(  # noqa: PLR0913 -- source selection and standalone uniqueness policy.
    dataset: lance.LanceDataset,
    *,
    uri: str,
    camera_key: str,
    sensor_key: str,
    max_episode_duration_ns: int,
    check_unique_ids: bool = True,
) -> None:
    """Validate global episode identity and camera/Ego descriptors on one pinned snapshot."""
    _validate_episode_identity(dataset, uri=uri, check_unique_ids=check_unique_ids)
    scanner = dataset.scanner(
        columns=[
            "episode_id",
            "timestamp_clock",
            "timestamp_source",
            "start_ns",
            "exclusive_end_ns",
            "camera_media",
            "sensor_media",
        ]
    )
    for batch in scanner.to_batches():
        for row in batch.to_pylist():
            # Check every row on both preregistration preflight and pinned-snapshot readiness.
            _validate_episode_clock(row)
            _validate_episode_duration(row, max_episode_duration_ns=max_episode_duration_ns)
            resolve_camera_media(row, camera_key)
            _resolve_ego_sensor(row, sensor_key)


def project_episode_camera_and_ego(
    batch: pa.Table,
    *,
    camera_key: str,
    ego_sensor_key: str,
    max_episode_duration_ns: int,
) -> pa.Table:
    """Flatten one camera and one Ego descriptor with canonical episode bounds."""
    required = {"fragment_id", "row_offset", *EGO_EPISODE_SOURCE_COLUMNS}
    missing = sorted(required - set(batch.schema.names))
    if missing:
        msg = f"Lance Ego caption read is missing required column(s): {', '.join(missing)}"
        raise ValueError(msg)
    rows = []
    for row in batch.select(["fragment_id", "row_offset", *EGO_EPISODE_SOURCE_COLUMNS]).to_pylist():
        # Projection repeats the guards against the pinned Lance snapshot used by
        # execution, which can differ from the earlier pre-registration scan.
        _validate_episode_clock(row)
        _validate_episode_duration(row, max_episode_duration_ns=max_episode_duration_ns)
        camera = resolve_camera_media(row, camera_key)
        ego = _resolve_ego_sensor(row, ego_sensor_key)
        rows.append(
            {
                "episode": row,
                "fragment_id": row["fragment_id"],
                "row_offset": row["row_offset"],
                "episode_id": row["episode_id"],
                "materialization_digest": row["materialization_digest"],
                "timestamp_source": row["timestamp_source"],
                "start_ns": row["start_ns"],
                "exclusive_end_ns": row["exclusive_end_ns"],
                "camera_key": camera["camera_key"],
                "media_location": camera["media_location"],
                "media_size_bytes": camera["media_size_bytes"],
                "media_sha256": camera["media_sha256"],
                "ego_sensor_key": ego["sensor_key"],
                "ego_sensor_type": ego["sensor_type"],
                "ego_media_location": ego["media_location"],
                "ego_media_size_bytes": ego["media_size_bytes"],
                "ego_media_sha256": ego["media_sha256"],
            }
        )
    return pa.Table.from_pylist(rows, schema=EGO_EPISODE_MAPPED_INPUT_SCHEMA)


def validate_complete_fragment(
    fragment: LanceFragment,
    *,
    camera_key: str,
    metadata_field_name: str,
    ego_sensor_key: str | None = None,
) -> None:
    """Validate terminal metadata against current selected-camera bindings."""
    columns = ["episode_id", "materialization_digest", "timestamp_clock", "camera_media", metadata_field_name]
    if ego_sensor_key is not None:
        columns.extend(["timestamp_source", "sensor_media"])
    for raw_batch in fragment.scanner(columns=columns, filter=f"{metadata_field_name} IS NOT NULL").to_batches():
        for row in raw_batch.to_pylist():
            metadata = row[metadata_field_name]
            if not isinstance(metadata, dict):
                msg = "terminal caption metadata must be a mapping"
                raise TypeError(msg)
            _validate_episode_clock(row)
            selected = resolve_camera_media(row, camera_key)
            ego_binding: dict[str, object] = {}
            if ego_sensor_key is not None:
                # Completed-fragment validation compares publication against the
                # current live row, independently of preflight and projection.
                ego = _resolve_ego_sensor(row, ego_sensor_key)
                ego_binding = {
                    "timestamp_source": row["timestamp_source"],
                    "ego_sensor_key": ego["sensor_key"],
                    "ego_sensor_type": ego["sensor_type"],
                    "ego_media_sha256": ego["media_sha256"],
                }
            validate_terminal_binding(
                metadata,
                episode_id=row["episode_id"],
                materialization_digest=row["materialization_digest"],
                camera_key=selected["camera_key"],
                media_sha256=selected["media_sha256"],
                **ego_binding,
            )


def _resolve_ego_sensor(record: dict[str, object], sensor_key: str) -> dict[str, object]:
    sensors = record.get("sensor_media")
    if not isinstance(sensors, list):
        msg = f"Episode {record.get('episode_id')!r} sensor_media must be a list"
        raise TypeError(msg)
    matches = [
        sensor
        for sensor in sensors
        if str(sensor.get("sensor_key")) == sensor_key and str(sensor.get("sensor_type")) == "egotrajectory"
    ]
    if len(matches) != 1:
        msg = f"Episode {record.get('episode_id')!r} has {len(matches)} egotrajectory descriptors for {sensor_key!r}"
        raise ValueError(msg)
    return dict(matches[0])


def _validate_episode_duration(record: dict[str, object], *, max_episode_duration_ns: int) -> None:
    duration_ns = cast("int", record["exclusive_end_ns"]) - cast("int", record["start_ns"])
    if duration_ns <= 0:
        msg = f"Episode {record.get('episode_id')!r} must have a positive duration; got {duration_ns} ns"
        raise ValueError(msg)
    if duration_ns > max_episode_duration_ns:
        msg = (
            f"Episode {record.get('episode_id')!r} duration {duration_ns} ns exceeds this Ego caption context "
            f"version's {max_episode_duration_ns} ns maximum; use multimodal-split clip.duration_s <= 10.0"
        )
        raise ValueError(msg)


def _validate_episode_clock(record: dict[str, object]) -> None:
    clock = record.get("timestamp_clock")
    if not isinstance(clock, str) or not clock.strip():
        msg = f"Episode {record.get('episode_id')!r} must declare timestamp_clock"
        raise ValueError(msg)
