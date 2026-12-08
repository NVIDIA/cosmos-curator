# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused canonical episode fixtures for multimodal caption tests."""

from collections.abc import Callable
from pathlib import Path

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.multimodal_split.records import (
    EPISODE_SCHEMA,
    MEDIA_CONTRACT_VERSION,
    RECORD_SCHEMA_VERSION,
)
from cosmos_curator.next.utils.identity import canonical_digest
from cosmos_curator.sensors.contracts import TimestampSource


def camera(
    key: str,
    marker: str,
    *,
    location: str | None = None,
    size: int = 10,
    media_sha256: str | None = None,
) -> dict[str, object]:
    """Build one canonical camera descriptor."""
    descriptor = {
        "camera_key": key,
        "source_media_location": f"/source/{key}.mp4",
        "media_location": location or f"/output/{key}.mp4",
        "media_size_bytes": size,
        "media_sha256": marker * 64 if media_sha256 is None else media_sha256,
        "source_index_uri": f"/source/{key}.mp4.index.arrow",
        "timestamp_field": "eof_ns",
        "index_uri": f"/output/{key}.mp4.index.arrow",
        "index_sha256": "a" * 64,
    }

    if location is not None and Path(location).is_file():
        from .index_fixtures import camera_index  # noqa: PLC0415

        descriptor.update(camera_index(Path(location)))
    return descriptor


def sensor(
    key: str = "ego",
    *,
    location: str = "/output/ego.mcap",
    size: int = 10,
    media_sha256: str = "e" * 64,
) -> dict[str, object]:
    """Build one canonical EgoTrajectory descriptor."""
    descriptor = {
        "sensor_key": key,
        "sensor_type": "egotrajectory",
        "source_channel_id": 1,
        "channel_id": 1,
        "source_index_uri": "/source/ego.mcap.index.arrow",
        "timestamp_field": "sensor_timestamp_ns",
        "index_uri": location + ".index.arrow",
        "index_sha256": "a" * 64,
        "source_media_location": "/source/ego.mcap",
        "media_location": location,
        "media_size_bytes": size,
        "media_sha256": media_sha256,
    }

    if Path(location).is_file():
        from .index_fixtures import sensor_index  # noqa: PLC0415

        descriptor.update(sensor_index(Path(location)))
    return descriptor


def episode(
    index: int,
    *,
    episode_id: str | None = None,
    camera_media: list[dict[str, object]] | None = None,
    sensor_media: list[dict[str, object]] | None = None,
    start_ns: int = 0,
    exclusive_end_ns: int = 1_000_000_000,
    timestamp_source: TimestampSource = TimestampSource.SENSOR,
) -> dict[str, object]:
    """Build one canonical two-camera episode."""
    facts = {
        "episode_id": episode_id or f"episode-{index}",
        "split_clip_id": f"split-{index}",
        "source_id": f"source-{index}",
        "source_session_id": f"session-{index}",
        "source_session_location": f"/input/session-{index}",
        "start_ns": start_ns,
        "exclusive_end_ns": exclusive_end_ns,
        "timestamp_clock": "test_clock",
        "timestamp_source": timestamp_source,
        "split_contract_digest": "split-contract",
    }
    if camera_media is None:
        camera_media = [camera("front_left", "1"), camera("front_wide", "2")]
    return indexed_episode(facts, camera_media, sensor_media)


@pytest.fixture
def camera_factory() -> Callable[..., dict[str, object]]:
    """Expose the canonical camera descriptor builder."""
    return camera


@pytest.fixture
def episode_factory() -> Callable[..., dict[str, object]]:
    """Expose the canonical episode builder."""
    return episode


@pytest.fixture
def sensor_factory() -> Callable[..., dict[str, object]]:
    """Expose the canonical sensor descriptor builder."""
    return sensor


@pytest.fixture
def episode_dataset_factory(
    tmp_path: Path,
) -> Callable[..., tuple[str, lance.LanceDataset]]:
    """Create canonical local episode tables."""
    created = 0

    def create(*, rows: list[dict[str, object]] | None = None) -> tuple[str, lance.LanceDataset]:
        nonlocal created
        created += 1
        uri = str(tmp_path / f"episodes-{created}.lance")
        dataset = lance.write_dataset(
            pa.Table.from_pylist(rows or [episode(0), episode(1)], schema=EPISODE_SCHEMA),
            uri,
            data_storage_version="2.2",
            max_rows_per_file=2,
        )
        return uri, dataset

    return create


def indexed_episode(
    facts: dict[str, object], camera_media: list[dict[str, object]], sensor_media: list[dict[str, object]] | None = None
) -> dict[str, object]:
    """Construct the current unaligned indexed episode format."""
    camera_media = sorted(camera_media, key=lambda camera: camera["camera_key"])
    sensors = sorted(sensor_media or [], key=lambda sensor: sensor["sensor_key"])
    facts = {**facts, "timestamp_source": TimestampSource(facts["timestamp_source"]).value}
    return {
        **facts,
        "record_schema_version": RECORD_SCHEMA_VERSION,
        "media_contract_version": MEDIA_CONTRACT_VERSION,
        "camera_media": camera_media,
        "sensor_media": sensors,
        "materialization_digest": canonical_digest({"facts": facts, "cameras": camera_media, "sensors": sensors}),
    }


def aligned_episode(
    facts: dict[str, object], camera_media: list[dict[str, object]], sensor_media: list[dict[str, object]] | None = None
) -> dict[str, object]:
    """Build the aligned contract still consumed by the embedding recipe tests."""
    camera_media = sorted(camera_media, key=lambda camera: camera["camera_key"])
    sensors = sorted(sensor_media or [], key=lambda sensor: sensor["sensor_key"])
    facts = {**facts, "timestamp_source": TimestampSource(facts["timestamp_source"]).value}
    return {
        **facts,
        "record_schema_version": 3,
        "media_contract_version": 6,
        "camera_media": camera_media,
        "sensor_media": sensors,
        "materialization_digest": canonical_digest({"facts": facts, "cameras": camera_media, "sensors": sensors}),
    }
