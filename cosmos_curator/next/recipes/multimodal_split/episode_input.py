# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only canonical episode identity, clock and storage discovery helpers."""

import lance

from cosmos_curator.next.recipes.multimodal_split.identities import MEDIA_CONTRACT_VERSION
from cosmos_curator.next.recipes.multimodal_split.records import RECORD_SCHEMA_VERSION
from cosmos_curator.next.utils.lance_utils import LANCE_DATA_STORAGE_VERSION
from cosmos_curator.next.utils.uris import normalize_s3_uri


def representative_s3_media(
    dataset: lance.LanceDataset, *, camera_key: str | tuple[str, ...], ego_sensor_key: str | None = None
) -> tuple[str, ...]:
    """Discover storage access independently of readiness proof and processing's pinned snapshot."""
    columns = ["camera_media"] if ego_sensor_key is None else ["camera_media", "sensor_media"]
    camera_keys = {camera_key} if isinstance(camera_key, str) else set(camera_key)
    for batch in dataset.scanner(columns=columns, batch_size=1024).to_batches():
        for row in batch.to_pylist():
            descriptors = [camera for camera in row["camera_media"] or () if camera["camera_key"] in camera_keys]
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


def validate_episode_storage(dataset: lance.LanceDataset, *, uri: str) -> None:
    """Preserve the episode storage-format boundary independently of enrichment field layout."""
    actual = getattr(dataset, "data_storage_version", None)
    if actual != LANCE_DATA_STORAGE_VERSION:
        msg = f"Existing Lance table {uri} has data_storage_version={actual!r}; expected {LANCE_DATA_STORAGE_VERSION!r}"
        raise ValueError(msg)


def validate_episode_identity(dataset: lance.LanceDataset, *, uri: str, check_unique_ids: bool = True) -> None:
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


def validate_episode_clock(record: dict[str, object]) -> None:
    """Require a declared episode clock before resolving source observations."""
    clock = record.get("timestamp_clock")
    if not isinstance(clock, str) or not clock.strip():
        msg = f"Episode {record.get('episode_id')!r} must declare timestamp_clock"
        raise ValueError(msg)
