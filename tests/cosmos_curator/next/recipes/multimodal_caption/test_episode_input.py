# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for canonical episode validation and selected-camera projection."""

from collections.abc import Callable
from functools import partial
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.recipes.multimodal_caption import episode_input
from cosmos_curator.next.recipes.multimodal_caption.bindings import resolve_runtime
from cosmos_curator.next.recipes.multimodal_caption.config import ResolvedMultimodalCaptionConfig
from cosmos_curator.next.recipes.multimodal_caption.contracts import (
    EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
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
    EPISODE_SOURCE_SCHEMA,
    EPISODE_STAGED_BINDING_COLUMNS,
    project_episode_camera,
    project_episode_camera_and_ego,
    validate_complete_fragment,
    validate_ego_episode_input,
    validate_episode_input,
)
from cosmos_curator.next.recipes.multimodal_split.identities import make_episode_id
from cosmos_curator.next.recipes.multimodal_split.records import (
    EPISODE_SCHEMA,
    MEDIA_CONTRACT_VERSION,
    RECORD_SCHEMA_VERSION,
)
from cosmos_curator.next.recipes.video_caption.inference import MediaColumns, fetch_media_batch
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


@pytest.mark.parametrize("ego", [False, True])
@pytest.mark.parametrize("check_unique_ids", [False, True])
def test_readiness_rejects_unsupported_storage_before_scanning(*, ego: bool, check_unique_ids: bool) -> None:
    """Standalone and shared-callback helpers retain the format guard, including CoC's Ego helper."""
    dataset = SimpleNamespace(data_storage_version="2.0")
    validator = (
        partial(validate_ego_episode_input, sensor_key="ego", max_episode_duration_ns=10_000_000_000)
        if ego
        else validate_episode_input
    )
    with pytest.raises(ValueError, match=r"data_storage_version='2\.0'; expected '2\.2'"):
        validator(dataset, uri="episodes.lance", camera_key="front_wide", check_unique_ids=check_unique_ids)


def test_episode_input_reports_null_id_before_uniqueness() -> None:
    """A null publication key is reported directly rather than as a duplicate."""
    batch = pa.RecordBatch.from_pylist([{"rows": 2, "episode_ids": 1, "null_episode_ids": 1}])
    query = SimpleNamespace(build=lambda: SimpleNamespace(to_batch_records=lambda: [batch]))
    dataset = SimpleNamespace(sql=lambda _query: query, data_storage_version="2.2")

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
    source = (
        pa.Table.from_pylist([episode], schema=EPISODE_SOURCE_SCHEMA)
        .append_column("fragment_id", pa.array([7], type=pa.int64()))
        .append_column("row_offset", pa.array([3], type=pa.int64()))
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
    media_columns = MediaColumns(uri="media_location", size="media_size_bytes", sha256="media_sha256")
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
        media=media_columns,
        storage_profile="default",
        attempts=1,
    ).to_pylist()[0]
    assert fetched["download_error_type"] is None

    row["media_sha256"] = "0" * 64
    mismatch = fetch_media_batch(
        pa.Table.from_pylist([row], schema=EPISODE_MAPPED_INPUT_SCHEMA),
        media=media_columns,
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
    digest = caption_contract_digest(
        model, "front_wide", definition, None, prompt, "default", camera_max_delta_ns=50_000_000
    )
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

    def scan(*, columns: list[str], filter: str) -> SimpleNamespace:  # noqa: A002 -- Lance scanner keyword.
        assert columns == ["episode_id", "materialization_digest", "timestamp_clock", "camera_media", metadata_name]
        assert filter == f"{metadata_name} IS NOT NULL"
        return SimpleNamespace(to_batches=table.to_batches)

    fragment = SimpleNamespace(scanner=scan)
    with pytest.raises(ValueError, match=f"metadata {binding_name} does not match"):
        validate_complete_fragment(  # type: ignore[arg-type]
            fragment,
            camera_key=callback_camera_key,
            metadata_field_name=metadata_name,
        )
    assert staged[caption_name] == "caption"


@pytest.mark.parametrize("variant", ["video_only", "ego_trajectory_summary"])
@pytest.mark.parametrize(
    "case", ["registered_null", "written_null", "valid_pending", "null_status", "camera_mismatch", "ego_mismatch"]
)
def test_complete_fragment_filters_pending_rows_and_preserves_binding_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
    case: str,
    episode_factory: Callable[..., dict[str, object]],
    sensor_factory: Callable[..., dict[str, object]],
) -> None:
    """Real Lance struct filtering skips pending rows without concealing populated or mismatched metadata."""
    if variant == "video_only" and case == "ego_mismatch":
        pytest.skip("Video-only captions have no Ego binding")
    context = {"variant": variant, "camera_key": "front_wide"}
    if variant != "video_only":
        context["ego"] = {"sensor_key": "ego", "topic": "/ego", "frame": "world", "clock": "test_clock"}
    config = ResolvedMultimodalCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "multimodal-caption",
            "input": {"episodes_lance_uri": str(tmp_path / "episodes.lance")},
            "context": context,
            "inference": {"prompt": {"mode": "default"}},
        }
    )
    runtime = resolve_runtime(config)
    base = pa.Table.from_pylist(
        [episode_factory(i, sensor_media=[sensor_factory()]) for i in range(2)], schema=EPISODE_SCHEMA
    )
    source = base.append_column("fragment_id", pa.array([0, 0], type=pa.int64())).append_column(
        "row_offset", pa.array([0, 1], type=pa.int64())
    )
    projected = runtime.project_batch(source).to_pylist()[0]
    terminal = runtime.build_terminal_row(
        {**projected, "context_digest": "a" * 64},
        caption="A vehicle moves ahead.",
        status="success",
        prompt_token_count=4,
        generated_token_count=8,
        error_type=None,
        error_message=None,
    )
    caption_name, metadata_name = runtime.fields.names
    metadata = dict(terminal[metadata_name])
    metadata_field = runtime.fields.field(metadata_name)
    if case == "null_status":
        metadata["status"] = None
        # Canonical writes reject null status; relax only this deliberately malformed fixture.
        metadata_field = metadata_field.with_type(
            pa.struct(
                [
                    field.with_nullable(nullable=True) if field.name == "status" else field
                    for field in metadata_field.type
                ]
            )
        )
    if case in {"camera_mismatch", "ego_mismatch"}:
        metadata["media_sha256" if case == "camera_mismatch" else "ego_media_sha256"] = "f" * 64
    if case == "registered_null":
        dataset = lance.write_dataset(base, config.input.episodes_lance_uri, data_storage_version="2.2")
        dataset.add_columns(runtime.fields)
        dataset = lance.dataset(dataset.uri)
    else:
        all_pending = case == "written_null"
        table = base.append_column(
            runtime.fields.field(caption_name),
            pa.array([None if all_pending else terminal[caption_name], None], type=pa.large_string()),
        ).append_column(metadata_field, pa.array([None if all_pending else metadata, None], type=metadata_field.type))
        dataset = lance.write_dataset(table, config.input.episodes_lance_uri, data_storage_version="2.2")
    fragment = dataset.get_fragment(0)
    validate_binding = Mock(wraps=episode_input.validate_terminal_binding)
    monkeypatch.setattr(episode_input, "validate_terminal_binding", validate_binding)
    if case in {"camera_mismatch", "ego_mismatch"}:
        with pytest.raises(ValueError, match="media_sha256 does not match"):
            runtime.validate_complete_fragment(fragment)
    else:
        runtime.validate_complete_fragment(fragment)
    if case in {"registered_null", "written_null"}:
        validate_binding.assert_not_called()
    else:
        validate_binding.assert_called_once()


def test_combined_ego_input_validation_resolves_camera_and_ego_once(
    episode_dataset_factory: Callable[..., tuple[str, lance.LanceDataset]],
    episode_factory: Callable[..., dict[str, object]],
    sensor_factory: Callable[..., dict[str, object]],
) -> None:
    """Ego startup validates both descriptor families, including remote media, without discovering storage."""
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

    validate_ego_episode_input(
        dataset,
        uri=uri,
        camera_key="front_wide",
        sensor_key="ego",
        max_episode_duration_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
    )

    with pytest.raises(ValueError, match="0 camera descriptors"):
        validate_ego_episode_input(
            dataset,
            uri=uri,
            camera_key="missing",
            sensor_key="ego",
            max_episode_duration_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
        )


def test_ego_preflight_rejects_missing_episode_clock(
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
    row["timestamp_clock"] = ""
    uri, dataset = episode_dataset_factory(rows=[row])
    with pytest.raises(ValueError, match="must declare timestamp_clock"):
        validate_ego_episode_input(
            dataset,
            uri=uri,
            camera_key="front_wide",
            sensor_key="ego",
            max_episode_duration_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
        )


def test_ego_projector_repeats_episode_clock_enforcement(
    episode_factory: Callable[..., dict[str, object]],
    sensor_factory: Callable[..., dict[str, object]],
) -> None:
    """Pinned-snapshot projection cannot stage a non-sensor Ego binding."""
    row = episode_factory(
        0,
        sensor_media=[sensor_factory()],
        timestamp_source=TimestampSource.CONTAINER_PTS,
    )
    row["timestamp_clock"] = ""
    source = (
        pa.Table.from_pylist([row], schema=EGO_EPISODE_SOURCE_SCHEMA)
        .append_column("fragment_id", pa.array([0], type=pa.int64()))
        .append_column("row_offset", pa.array([0], type=pa.int64()))
    )
    with pytest.raises(ValueError, match="must declare timestamp_clock"):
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
    source = (
        pa.Table.from_pylist([episode], schema=EGO_EPISODE_SOURCE_SCHEMA)
        .append_column("fragment_id", pa.array([7], type=pa.int64()))
        .append_column("row_offset", pa.array([3], type=pa.int64()))
    )
    projected = project_episode_camera_and_ego(
        source,
        camera_key="front_wide",
        ego_sensor_key="ego",
        max_episode_duration_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
    )

    assert tuple(EPISODE_SCHEMA.names) == EGO_EPISODE_SOURCE_COLUMNS
    assert projected.to_pylist()[0]["episode"] == episode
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
    assert projected.to_pylist()[0]["timestamp_source"] == "sensor"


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
        pa.Table.from_pylist([accepted], schema=EGO_EPISODE_SOURCE_SCHEMA)
        .append_column("fragment_id", pa.array([0], type=pa.int64()))
        .append_column("row_offset", pa.array([0], type=pa.int64())),
        camera_key="front_wide",
        ego_sensor_key="ego",
        max_episode_duration_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
    )

    rejected = dict(accepted)
    rejected["exclusive_end_ns"] = EGO_CONTEXT_MAX_EPISODE_DURATION_NS + 1
    with pytest.raises(ValueError, match=r"use multimodal-split clip\.duration_s <= 10\.0"):
        project_episode_camera_and_ego(
            pa.Table.from_pylist([rejected], schema=EGO_EPISODE_SOURCE_SCHEMA)
            .append_column("fragment_id", pa.array([0], type=pa.int64()))
            .append_column("row_offset", pa.array([0], type=pa.int64())),
            camera_key="front_wide",
            ego_sensor_key="ego",
            max_episode_duration_ns=EGO_CONTEXT_MAX_EPISODE_DURATION_NS,
        )

    for invalid_end in (0, -1):
        invalid = dict(accepted)
        invalid["exclusive_end_ns"] = invalid_end
        with pytest.raises(ValueError, match="must have a positive duration"):
            project_episode_camera_and_ego(
                pa.Table.from_pylist([invalid], schema=EGO_EPISODE_SOURCE_SCHEMA)
                .append_column("fragment_id", pa.array([0], type=pa.int64()))
                .append_column("row_offset", pa.array([0], type=pa.int64())),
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
        clock="test_clock",
    )
    assert ego is not None
    prompt = resolve_prompt_template(definition, mode="default", custom_template=None)
    episode = episode_factory(0, sensor_media=[sensor_factory()])
    camera = next(item for item in episode["camera_media"] if item["camera_key"] == "front_wide")  # type: ignore[union-attr]
    sensor = episode["sensor_media"][0]  # type: ignore[index]
    model = resolve_model("qwen3_8_27b_fp8")
    digest = caption_contract_digest(
        model, "front_wide", definition, ego, prompt, "default", camera_max_delta_ns=50_000_000
    )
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

    episode["timestamp_clock"] = ""
    non_sensor = pa.Table.from_pylist(
        [{**episode, metadata_name: staged[metadata_name]}],
        schema=pa.schema([*EGO_EPISODE_SOURCE_SCHEMA, metadata_field]),
    )
    fragment = SimpleNamespace(scanner=lambda **_kwargs: SimpleNamespace(to_batches=non_sensor.to_batches))
    with pytest.raises(ValueError, match="must declare timestamp_clock"):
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
    with pytest.raises(ValueError, match="only unaligned episodes with standalone indexes"):
        validate_episode_input(dataset, uri=uri, camera_key="front_wide")
