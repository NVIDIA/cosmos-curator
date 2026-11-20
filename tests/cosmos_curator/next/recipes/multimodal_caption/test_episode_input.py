# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for canonical episode validation and selected-camera projection."""

from collections.abc import Callable
from functools import partial
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.legacy.caption_fragment_recovery.bindings import CaptionInputBindings
from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.recipes.multimodal_caption import episode_input
from cosmos_curator.next.recipes.multimodal_caption.contracts import (
    EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
    EGO_REQUIRED_TIMESTAMP_SOURCE,
    build_terminal_result_row,
    caption_contract_digest,
    resolve_context_definition,
    resolve_ego_identity,
    resolve_model,
    resolve_prompt_template,
    result_field_names,
    result_fields,
)
from cosmos_curator.next.recipes.multimodal_caption.episode_input import (
    EGO_EPISODE_MAPPED_INPUT_SCHEMA,
    EGO_EPISODE_SOURCE_COLUMNS,
    EGO_EPISODE_SOURCE_SCHEMA,
    EGO_EPISODE_STAGED_BINDING_COLUMNS,
    EPISODE_MAPPED_INPUT_SCHEMA,
    EPISODE_SOURCE_COLUMNS,
    EPISODE_SOURCE_SCHEMA,
    EPISODE_STAGED_BINDING_COLUMNS,
    project_episode_camera,
    project_episode_camera_and_ego,
    validate_complete_fragment,
    validate_ego_episode_input,
    validate_episode_input,
)
from cosmos_curator.next.recipes.multimodal_split.aligned_records import (
    MEDIA_CONTRACT_VERSION,
    RECORD_SCHEMA_VERSION,
)
from cosmos_curator.next.recipes.multimodal_split.identities import make_episode_id
from cosmos_curator.next.recipes.video_caption.inference import fetch_media_batch
from cosmos_curator.sensors.contracts import TimestampSource


def test_episode_fixture_digest_ignores_media_list_order(
    episode_factory: Callable[..., dict[str, object]],
    camera_factory: Callable[..., dict[str, object]],
    sensor_factory: Callable[..., dict[str, object]],
) -> None:
    """Equivalent media descriptors produce the same fixture identity in either order."""
    cameras = [camera_factory("front_wide", "2"), camera_factory("front_left", "1")]
    sensors = [sensor_factory("ego_rear"), sensor_factory("ego_front")]
    original = episode_factory(0, camera_media=cameras, sensor_media=sensors)
    reordered = episode_factory(0, camera_media=list(reversed(cameras)), sensor_media=list(reversed(sensors)))

    assert original == reordered


def test_episode_input_accepts_canonical_unique_rows_and_resolves_exact_camera(
    episode_dataset_factory: Callable[..., tuple[str, lance.LanceDataset]],
) -> None:
    """Canonical unique episodes resolve one explicitly named camera."""
    uri, dataset = episode_dataset_factory()

    assert validate_episode_input(dataset, uri=uri, camera_key="front_wide") is None
    with pytest.raises(ValueError, match="0 camera descriptors"):
        validate_episode_input(dataset, uri=uri, camera_key="missing")


def test_video_only_accepts_container_pts_episode(
    episode_dataset_factory: Callable[..., tuple[str, lance.LanceDataset]],
    episode_factory: Callable[..., dict[str, object]],
) -> None:
    """Context-free captioning retains current-main container-PTS support."""
    uri, dataset = episode_dataset_factory(rows=[episode_factory(0, timestamp_source=TimestampSource.CONTAINER_PTS)])

    assert validate_episode_input(dataset, uri=uri, camera_key="front_wide") is None


def test_episode_identity_commits_to_both_context_bounds() -> None:
    """Caption recovery relies on the producer identity committing to both context bounds."""
    source_id = "source-id"
    baseline = make_episode_id(source_id, Span(start_ns=10, end_ns=20))

    assert make_episode_id(source_id, Span(start_ns=11, end_ns=20)) != baseline
    assert make_episode_id(source_id, Span(start_ns=10, end_ns=21)) != baseline


def test_episode_input_rejects_duplicate_ids_and_ambiguous_camera(
    episode_dataset_factory: Callable[..., tuple[str, lance.LanceDataset]],
    episode_factory: Callable[..., dict[str, object]],
) -> None:
    """Duplicate episode keys and ambiguous camera keys fail preflight."""
    duplicate = [episode_factory(0, episode_id="same"), episode_factory(1, episode_id="same")]
    uri, dataset = episode_dataset_factory(rows=duplicate)
    with pytest.raises(ValueError, match="not globally unique"):
        validate_episode_input(dataset, uri=uri, camera_key="front_wide")

    ambiguous = episode_factory(2)
    cameras = list(ambiguous["camera_media"])  # type: ignore[arg-type]
    cameras.append(dict(cameras[-1]))
    ambiguous["camera_media"] = cameras
    uri, dataset = episode_dataset_factory(rows=[ambiguous])
    with pytest.raises(ValueError, match="2 camera descriptors"):
        validate_episode_input(dataset, uri=uri, camera_key="front_wide")


def test_episode_input_reports_null_id_before_uniqueness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A null publication key is reported directly rather than as a duplicate."""
    batch = pa.RecordBatch.from_pylist([{"rows": 2, "episode_ids": 1, "null_episode_ids": 1}])
    query = SimpleNamespace(build=lambda: SimpleNamespace(to_batch_records=lambda: [batch]))
    dataset = SimpleNamespace(sql=lambda _query: query)
    monkeypatch.setattr(episode_input, "validate_episode_table", lambda *_args, **_kwargs: None)

    with pytest.raises(ValueError, match="must all be non-null"):
        validate_episode_input(dataset, uri="episodes.lance", camera_key="front_wide")  # type: ignore[arg-type]


def test_episode_input_rejects_incompatible_contract_versions(
    episode_dataset_factory: Callable[..., tuple[str, lance.LanceDataset]],
    episode_factory: Callable[..., dict[str, object]],
) -> None:
    """Canonical Arrow shape cannot disguise an incompatible episode contract."""
    row = episode_factory(0)
    row["media_contract_version"] = 999
    uri, dataset = episode_dataset_factory(rows=[row])

    expected_versions = (
        f"record_schema_version={RECORD_SCHEMA_VERSION} and media_contract_version={MEDIA_CONTRACT_VERSION}"
    )
    with pytest.raises(ValueError, match=expected_versions):
        validate_episode_input(dataset, uri=uri, camera_key="front_wide")


def test_projector_flattens_only_the_selected_camera(
    episode_factory: Callable[..., dict[str, object]],
) -> None:
    """Projection emits only the selected camera and physical identity."""
    episode = episode_factory(0)
    source = pa.Table.from_pylist([episode], schema=EPISODE_SOURCE_SCHEMA).append_column(
        "_rowaddr", pa.array([(7 << 32) | 3], type=pa.uint64())
    )

    projected = project_episode_camera(source, camera_key="front_wide")
    row = projected.to_pylist()[0]

    assert projected.schema == EPISODE_MAPPED_INPUT_SCHEMA
    assert (row["fragment_id"], row["row_offset"], row["episode_id"]) == (7, 3, "episode-0")
    assert row["camera_key"] == "front_wide"
    assert row["media_location"] == "/output/front_wide.mp4"
    assert row["media_sha256"] == "2" * 64


def test_media_fetch_checks_selected_size_and_sha256(tmp_path: Path) -> None:
    """Episode media fetch verifies both recorded byte count and hash."""
    payload = b"episode-mp4"
    media = tmp_path / "front-wide.mp4"
    media.write_bytes(payload)
    input_bindings = CaptionInputBindings(
        source_columns=EPISODE_SOURCE_COLUMNS,
        source_schema=EPISODE_SOURCE_SCHEMA,
        mapped_schema=EPISODE_MAPPED_INPUT_SCHEMA,
        project_batch=partial(project_episode_camera, camera_key="front_wide"),
        row_id_column="episode_id",
        media_uri_column="media_location",
        media_size_column="media_size_bytes",
        media_sha256_column="media_sha256",
        staged_binding_columns=EPISODE_STAGED_BINDING_COLUMNS,
    )
    row = {
        "fragment_id": 0,
        "row_offset": 0,
        "episode_id": "episode",
        "media_location": str(media),
        "media_size_bytes": len(payload),
        "media_sha256": sha256(payload).hexdigest(),
        "materialization_digest": "materialization",
        "camera_key": "front_wide",
    }
    source = pa.Table.from_pylist([row], schema=EPISODE_MAPPED_INPUT_SCHEMA)

    fetched = fetch_media_batch(
        source,
        media=input_bindings.media,
        storage_profile="default",
        attempts=1,
    ).to_pylist()[0]
    assert fetched["download_error_type"] is None

    row["media_sha256"] = "0" * 64
    mismatch = fetch_media_batch(
        pa.Table.from_pylist([row], schema=EPISODE_MAPPED_INPUT_SCHEMA),
        media=input_bindings.media,
        storage_profile="default",
        attempts=1,
    ).to_pylist()[0]
    assert mismatch["download_error_type"] == "ItemMediaError"
    assert "SHA-256" in mismatch["download_error_message"]


@pytest.mark.parametrize("binding_name", ["episode_id", "materialization_digest", "camera_key", "media_sha256"])
def test_complete_fragment_rejects_incompatible_episode_binding(
    binding_name: str,
    episode_factory: Callable[..., dict[str, object]],
) -> None:
    """Complete episode fragments remain bound to their selected camera source."""
    episode = episode_factory(0)
    model = resolve_model("qwen3_8_27b_fp8")
    definition = resolve_context_definition("video_only")
    prompt = resolve_prompt_template(definition, mode="default", custom_template=None)
    digest = caption_contract_digest(model, "front_wide", definition, None, prompt, "default")
    caption_name, metadata_name = result_field_names(definition.variant, "default", model.key)
    selected = next(camera for camera in episode["camera_media"] if camera["camera_key"] == "front_wide")  # type: ignore[union-attr]
    staged = build_terminal_result_row(
        {
            "fragment_id": 0,
            "row_offset": 0,
            "episode_id": episode["episode_id"],
            "materialization_digest": episode["materialization_digest"],
            "camera_key": selected["camera_key"],
            "media_location": selected["media_location"],
            "media_size_bytes": selected["media_size_bytes"],
            "media_sha256": selected["media_sha256"],
        },
        model=model,
        definition=definition,
        ego=None,
        prompt_template=prompt,
        result_key="default",
        digest=digest,
        caption="caption",
        status="success",
        prompt_token_count=4,
        generated_token_count=8,
        error_type=None,
        error_message=None,
    )
    callback_camera_key = "front_wide"
    if binding_name == "episode_id":
        episode["episode_id"] = "different-episode"
    elif binding_name == "materialization_digest":
        episode["materialization_digest"] = "different-materialization"
    elif binding_name == "camera_key":
        callback_camera_key = "front_left"
    else:
        selected["media_sha256"] = "f" * 64
    metadata_field = result_fields(definition.variant, "default", model.key, ego=None, digest=digest).field(
        metadata_name
    )
    table = pa.Table.from_pylist(
        [{**episode, metadata_name: staged[metadata_name]}],
        schema=pa.schema([*EPISODE_SOURCE_SCHEMA, metadata_field]),
    )

    def scan(*, columns: list[str]) -> SimpleNamespace:
        assert columns == [*EPISODE_SOURCE_COLUMNS, metadata_name]
        return SimpleNamespace(to_batches=table.to_batches)

    fragment = SimpleNamespace(scanner=scan)
    with pytest.raises(ValueError, match=f"metadata {binding_name} does not match"):
        validate_complete_fragment(  # type: ignore[arg-type]
            fragment,
            camera_key=callback_camera_key,
            metadata_field_name=metadata_name,
        )
    assert staged[caption_name] == "caption"


def test_combined_ego_input_validation_resolves_camera_and_ego_once(
    episode_dataset_factory: Callable[..., tuple[str, lance.LanceDataset]],
    episode_factory: Callable[..., dict[str, object]],
    sensor_factory: Callable[..., dict[str, object]],
) -> None:
    """Ego startup validates both descriptor families and returns representatives in pinned order."""
    episode = episode_factory(
        0,
        sensor_media=[sensor_factory(location="s3://bucket/ego.mcap")],
        exclusive_end_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
    )
    cameras = list(episode["camera_media"])  # type: ignore[arg-type]
    for camera in cameras:
        if camera["camera_key"] == "front_wide":
            camera["media_location"] = "s3://bucket/front-wide.mp4"
    episode["camera_media"] = cameras
    uri, dataset = episode_dataset_factory(rows=[episode])

    assert validate_ego_episode_input(
        dataset,
        uri=uri,
        camera_key="front_wide",
        sensor_key="ego",
        max_episode_duration_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
    ) == ("s3://bucket/front-wide.mp4", "s3://bucket/ego.mcap")

    with pytest.raises(ValueError, match="0 camera descriptors"):
        validate_ego_episode_input(
            dataset,
            uri=uri,
            camera_key="missing",
            sensor_key="ego",
            max_episode_duration_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
        )


def test_ego_preflight_rejects_container_pts(
    episode_dataset_factory: Callable[..., tuple[str, lance.LanceDataset]],
    episode_factory: Callable[..., dict[str, object]],
    sensor_factory: Callable[..., dict[str, object]],
) -> None:
    """Every Ego row must use sensor timestamps before field registration."""
    row = episode_factory(
        0,
        sensor_media=[sensor_factory()],
        timestamp_source=TimestampSource.CONTAINER_PTS,
    )
    uri, dataset = episode_dataset_factory(rows=[row])
    with pytest.raises(ValueError, match="Ego caption contexts require 'sensor'"):
        validate_ego_episode_input(
            dataset,
            uri=uri,
            camera_key="front_wide",
            sensor_key="ego",
            max_episode_duration_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
        )


def test_ego_projector_repeats_sensor_source_enforcement(
    episode_factory: Callable[..., dict[str, object]],
    sensor_factory: Callable[..., dict[str, object]],
) -> None:
    """Pinned-snapshot projection cannot stage a non-sensor Ego binding."""
    row = episode_factory(
        0,
        sensor_media=[sensor_factory()],
        timestamp_source=TimestampSource.CONTAINER_PTS,
    )
    source = pa.Table.from_pylist([row], schema=EGO_EPISODE_SOURCE_SCHEMA).append_column(
        "_rowaddr", pa.array([0], type=pa.uint64())
    )
    with pytest.raises(ValueError, match="Ego caption contexts require 'sensor'"):
        project_episode_camera_and_ego(
            source,
            camera_key="front_wide",
            ego_sensor_key="ego",
            max_episode_duration_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
        )


def test_ego_projector_has_exact_source_mapped_and_staged_boundaries(
    episode_factory: Callable[..., dict[str, object]],
    sensor_factory: Callable[..., dict[str, object]],
) -> None:
    """Ego projection carries bounds transiently and stages only source identity."""
    episode = episode_factory(
        0,
        sensor_media=[sensor_factory()],
        exclusive_end_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
    )
    source = pa.Table.from_pylist([episode], schema=EGO_EPISODE_SOURCE_SCHEMA).append_column(
        "_rowaddr", pa.array([(7 << 32) | 3], type=pa.uint64())
    )
    projected = project_episode_camera_and_ego(
        source,
        camera_key="front_wide",
        ego_sensor_key="ego",
        max_episode_duration_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
    )

    assert EGO_EPISODE_SOURCE_COLUMNS == (
        "episode_id",
        "materialization_digest",
        "camera_media",
        "timestamp_source",
        "start_ns",
        "exclusive_end_ns",
        "sensor_media",
    )
    assert projected.schema == EGO_EPISODE_MAPPED_INPUT_SCHEMA
    assert (
        *EPISODE_STAGED_BINDING_COLUMNS,
        "timestamp_source",
        "ego_sensor_key",
        "ego_sensor_type",
        "ego_media_location",
        "ego_media_size_bytes",
        "ego_media_sha256",
    ) == EGO_EPISODE_STAGED_BINDING_COLUMNS
    assert "start_ns" not in EGO_EPISODE_STAGED_BINDING_COLUMNS
    assert "exclusive_end_ns" not in EGO_EPISODE_STAGED_BINDING_COLUMNS
    assert projected.to_pylist()[0]["ego_sensor_type"] == "egotrajectory"
    assert projected.to_pylist()[0]["timestamp_source"] == EGO_REQUIRED_TIMESTAMP_SOURCE


def test_ego_projector_accepts_ten_seconds_and_rejects_invalid_spans(
    episode_factory: Callable[..., dict[str, object]],
    sensor_factory: Callable[..., dict[str, object]],
) -> None:
    """The fixed v1 duration predicate accepts equality and rejects invalid spans."""
    accepted = episode_factory(
        0,
        sensor_media=[sensor_factory()],
        exclusive_end_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
    )
    project_episode_camera_and_ego(
        pa.Table.from_pylist([accepted], schema=EGO_EPISODE_SOURCE_SCHEMA).append_column(
            "_rowaddr", pa.array([0], type=pa.uint64())
        ),
        camera_key="front_wide",
        ego_sensor_key="ego",
        max_episode_duration_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
    )

    rejected = dict(accepted)
    rejected["exclusive_end_ns"] = EGO_CONTEXT_MAX_EPISODE_DURATION_NS + 1
    with pytest.raises(ValueError, match=r"use multimodal-split clip\.duration_s <= 10\.0"):
        project_episode_camera_and_ego(
            pa.Table.from_pylist([rejected], schema=EGO_EPISODE_SOURCE_SCHEMA).append_column(
                "_rowaddr", pa.array([0], type=pa.uint64())
            ),
            camera_key="front_wide",
            ego_sensor_key="ego",
            max_episode_duration_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
        )

    for invalid_end in (0, -1):
        invalid = dict(accepted)
        invalid["exclusive_end_ns"] = invalid_end
        with pytest.raises(ValueError, match="must have a positive duration"):
            project_episode_camera_and_ego(
                pa.Table.from_pylist([invalid], schema=EGO_EPISODE_SOURCE_SCHEMA).append_column(
                    "_rowaddr", pa.array([0], type=pa.uint64())
                ),
                camera_key="front_wide",
                ego_sensor_key="ego",
                max_episode_duration_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
            )


def test_ego_terminal_binding_revalidates_sensor_identity(
    episode_factory: Callable[..., dict[str, object]],
    sensor_factory: Callable[..., dict[str, object]],
) -> None:
    """Complete-fragment validation re-derives Ego identity without reading MCAP."""
    definition = resolve_context_definition("ego_trajectory_absolute_poses")
    ego = resolve_ego_identity(
        definition,
        sensor_key="ego",
        topic="/ego",
        frame="world",
    )
    assert ego is not None
    prompt = resolve_prompt_template(definition, mode="default", custom_template=None)
    episode = episode_factory(0, sensor_media=[sensor_factory()])
    camera = next(item for item in episode["camera_media"] if item["camera_key"] == "front_wide")  # type: ignore[union-attr]
    sensor = episode["sensor_media"][0]  # type: ignore[index]
    model = resolve_model("qwen3_8_27b_fp8")
    digest = caption_contract_digest(model, "front_wide", definition, ego, prompt, "default")
    _, metadata_name = result_field_names(definition.variant, "default", model.key)
    staged = build_terminal_result_row(
        {
            "fragment_id": 0,
            "row_offset": 0,
            "episode_id": episode["episode_id"],
            "materialization_digest": episode["materialization_digest"],
            "timestamp_source": episode["timestamp_source"],
            "camera_key": camera["camera_key"],
            "media_location": camera["media_location"],
            "media_size_bytes": camera["media_size_bytes"],
            "media_sha256": camera["media_sha256"],
            "ego_sensor_key": sensor["sensor_key"],
            "ego_sensor_type": sensor["sensor_type"],
            "ego_media_location": sensor["media_location"],
            "ego_media_size_bytes": sensor["media_size_bytes"],
            "ego_media_sha256": sensor["media_sha256"],
            "context_digest": "c" * 64,
        },
        model=model,
        definition=definition,
        ego=ego,
        prompt_template=prompt,
        result_key="default",
        digest=digest,
        caption="caption",
        status="success",
        prompt_token_count=4,
        generated_token_count=8,
        error_type=None,
        error_message=None,
    )
    metadata_field = result_fields(definition.variant, "default", model.key, ego=ego, digest=digest).field(
        metadata_name
    )
    table = pa.Table.from_pylist(
        [{**episode, metadata_name: staged[metadata_name]}],
        schema=pa.schema([*EGO_EPISODE_SOURCE_SCHEMA, metadata_field]),
    )
    fragment = SimpleNamespace(scanner=lambda **_kwargs: SimpleNamespace(to_batches=table.to_batches))
    validate_complete_fragment(  # type: ignore[arg-type]
        fragment,
        camera_key="front_wide",
        metadata_field_name=metadata_name,
        ego_sensor_key="ego",
    )

    episode["sensor_media"][0]["media_sha256"] = "f" * 64  # type: ignore[index]
    changed = pa.Table.from_pylist(
        [{**episode, metadata_name: staged[metadata_name]}],
        schema=pa.schema([*EGO_EPISODE_SOURCE_SCHEMA, metadata_field]),
    )
    fragment = SimpleNamespace(scanner=lambda **_kwargs: SimpleNamespace(to_batches=changed.to_batches))
    with pytest.raises(ValueError, match="ego_media_sha256 does not match"):
        validate_complete_fragment(  # type: ignore[arg-type]
            fragment,
            camera_key="front_wide",
            metadata_field_name=metadata_name,
            ego_sensor_key="ego",
        )

    episode["timestamp_source"] = "container_pts"
    non_sensor = pa.Table.from_pylist(
        [{**episode, metadata_name: staged[metadata_name]}],
        schema=pa.schema([*EGO_EPISODE_SOURCE_SCHEMA, metadata_field]),
    )
    fragment = SimpleNamespace(scanner=lambda **_kwargs: SimpleNamespace(to_batches=non_sensor.to_batches))
    with pytest.raises(ValueError, match="Ego caption contexts require 'sensor'"):
        validate_complete_fragment(  # type: ignore[arg-type]
            fragment,
            camera_key="front_wide",
            metadata_field_name=metadata_name,
            ego_sensor_key="ego",
        )


def test_source_window_contract_requires_indexed_time_support(
    episode_dataset_factory: Callable[..., tuple[str, lance.LanceDataset]],
    episode_factory: Callable[..., dict[str, object]],
) -> None:
    """Reject source windows before inference can mistake playback time for episode time."""
    row = {**episode_factory(0), "record_schema_version": 6, "media_contract_version": 9}
    uri, dataset = episode_dataset_factory(rows=[row])
    with pytest.raises(ValueError, match="source-preserving windows require indexed-time support"):
        validate_episode_input(dataset, uri=uri, camera_key="front_wide")
