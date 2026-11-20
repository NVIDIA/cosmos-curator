# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Session completion requires compatible, durable terminal outcomes."""

import io
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import av
import lance
import pyarrow as pa
import pytest
from mcap.data_stream import RecordBuilder
from mcap.reader import make_reader
from mcap.records import Chunk
from mcap.stream_reader import StreamReader
from mcap.writer import CompressionType

from cosmos_curator.next.append.attempts import reconcile_and_select_attempt
from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.recipes.multimodal_split import identities, pipeline, processing, recovery
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.discovery import discover_candidate_sessions
from cosmos_curator.next.recipes.multimodal_split.identities import make_episode_id, make_source_id
from cosmos_curator.next.recipes.multimodal_split.plan import plan_episodes_batch
from cosmos_curator.next.recipes.multimodal_split.processing import EpisodeSplitter
from cosmos_curator.next.recipes.multimodal_split.publication import ASSEMBLY_RESULT_SCHEMA
from cosmos_curator.next.recipes.multimodal_split.reports import InputDataError, terminal_failure
from cosmos_curator.sensors.data.camera import CameraData

from .conftest import DEVICE_ORIGIN_NS, extend_source_index


@pytest.mark.parametrize("table", ["session_results", "episodes", "errors"])
def test_neighbor_inclusive_contract_cannot_resume(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    table: str,
) -> None:
    """Changed media semantics reject saved work before discovery or splitting can run."""
    config = make_config(tmp_path / "input", tmp_path / "output")
    current = pipeline.resolve_bindings(config, table=table)
    with monkeypatch.context() as patch:
        patch.setattr(identities, "MEDIA_CONTRACT_VERSION", 9)
        patch.setattr(identities, "SPLIT_CONTRACT_DIGEST_VERSION", 10)
        previous = pipeline.resolve_bindings(config, table=table)
    assert current.spec.contract_digest != previous.spec.contract_digest
    reconcile_and_select_attempt(previous, previous.spec.input_fields.empty_table)
    with pytest.raises(ValueError, match=r"contract|new output location"):
        reconcile_and_select_attempt(current, Mock(side_effect=AssertionError("Unexpected discovery")))


@pytest.mark.parametrize(
    "error",
    [ConnectionError("offline"), OSError("disk"), MemoryError("pressure"), ValueError("bug"), RuntimeError("bug")],
)
def test_unclassified_and_infrastructure_failures_propagate(error: Exception) -> None:
    """Unknown failures must remain retryable."""
    with pytest.raises(type(error), match=str(error)):
        terminal_failure("session", None, None, "read_sensor", error)


def test_explicit_data_error_is_terminal() -> None:
    """Only recognized source defects can complete as errors."""
    result = terminal_failure("session", None, None, "open_sensor", InputDataError("missing camera"))
    assert result["terminal_policy"] == "fail_clip"


@pytest.mark.parametrize(
    ("sensor_key", "sensor_path", "stage"),
    [("front", "camera/front.mp4", "sample_and_encode"), ("ego", "ego/egotrajectory.mcap", "split_sensor")],
)
def test_missing_sensor_after_planning_publishes_terminal_errors(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    sensor_key: str,
    sensor_path: str,
    stage: str,
) -> None:
    """A missing planned source completes with errors and is skipped on an unchanged rerun."""
    from tests.cosmos_curator.next.append.helpers import replace_ray  # noqa: PLC0415

    root = tmp_path / "input"
    session = make_session(root, "s")
    make_ego_mcap(session)
    config = make_config(root, tmp_path / "output", mcap_sensors={"ego": "ego/egotrajectory.mcap"})
    groups = plan_episodes_batch(discover_candidate_sessions(config.input), config=config)
    (session / sensor_path).unlink()
    result = recovery.assemble_session(pa.concat_tables(list(EpisodeSplitter(config=config)(groups))))
    parent = result.to_pylist()[0]
    assert parent["status"] == "complete"
    assert parent["episodes"] == []
    assert len(parent["expected_episode_ids"]) == len(parent["errors"]) == 3
    assert {(error["sensor_key"], error["stage"], error["category"]) for error in parent["errors"]} == {
        (sensor_key, stage, "InputDataError")
    }
    replace_ray(pipeline, monkeypatch, results=result)
    assert pipeline.run_config(config)["failures"] == 3
    assert pipeline.run_config(config)["selected_items"] == 0
    errors = lance.dataset(recovery.table_uri(config, "errors")).to_table().to_pylist()
    assert len(errors) == len({error["error_id"] for error in errors}) == 3
    assert {error["episode_id"] for error in errors} == set(parent["expected_episode_ids"])
    assert sorted(errors, key=lambda error: error["error_id"]) == parent["errors"]
    assert lance.dataset(config.output.episodes_lance_uri).count_rows() == 0
    assert stage in capfd.readouterr().err


@pytest.mark.parametrize(
    ("cut", "_category"),
    [(0, "EndOfFile"), (-1, "EndOfFile"), (-8, "RecordLengthLimitExceeded")],
    ids=["empty", "truncated_footer", "truncated_record"],
)
@pytest.mark.parametrize("after_planning", [False, True])
def test_corrupt_mcap_publishes_terminal_errors(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    cut: int,
    _category: str,
    *,
    after_planning: bool,
) -> None:
    """MCAP corruption completes with canonical errors and is skipped on an unchanged rerun."""
    from tests.cosmos_curator.next.append.helpers import replace_ray  # noqa: PLC0415

    root = tmp_path / "input"
    session = make_session(root, "s")
    source = make_ego_mcap(session)
    config = make_config(root, tmp_path / "output", mcap_sensors={"ego": "ego/egotrajectory.mcap"})
    groups = plan_episodes_batch(discover_candidate_sessions(config.input), config=config) if after_planning else None
    source.write_bytes(source.read_bytes()[:cut])
    if groups is None:
        result, _ = _local_result(config)
    else:
        result = recovery.assemble_session(pa.concat_tables(list(EpisodeSplitter(config=config)(groups))))
    parent = result.to_pylist()[0]
    count = 3
    stage = "split_sensor"
    assert parent["status"] == "complete"
    assert parent["episodes"] == []
    assert len(parent["errors"]) == count
    assert {(error["sensor_key"], error["stage"], error["category"]) for error in parent["errors"]} == {
        ("ego", stage, "InputDataError")
    }
    replace_ray(pipeline, monkeypatch, results=result)
    assert pipeline.run_config(config)["failures"] == count
    assert pipeline.run_config(config)["selected_items"] == 0
    errors = lance.dataset(recovery.table_uri(config, "errors")).to_table().to_pylist()
    assert sorted(errors, key=lambda error: error["error_id"]) == parent["errors"]
    assert lance.dataset(config.output.episodes_lance_uri).count_rows() == 0
    assert stage in capfd.readouterr().err


def _local_result(config: ResolvedMultimodalSplitConfig) -> tuple[pa.Table, pa.Table]:
    sessions = discover_candidate_sessions(config.input)
    plans = plan_episodes_batch(sessions, config=config)
    splitter = EpisodeSplitter(config=config)
    assembled = pa.concat_tables(list(splitter(plans)))
    return recovery.assemble_session(assembled), assembled


def test_corrupt_middle_mcap_chunk_preserves_success_and_completes_remaining_errors(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Corrupt indexed source windows retain earlier clips and publish terminal data errors."""
    from tests.cosmos_curator.next.append.helpers import replace_ray  # noqa: PLC0415

    root = tmp_path / "input"
    session = make_session(root, "s", frames=120, origin_ns=DEVICE_ORIGIN_NS + 500_000_000)
    source = make_ego_mcap(session, count=601, compression=CompressionType.NONE)
    config = make_config(root, tmp_path / "output", mcap_sensors={"ego": "ego/egotrajectory.mcap"})
    payload = source.read_bytes()
    summary = make_reader(io.BytesIO(payload)).get_summary()
    assert summary is not None
    assert len(summary.chunk_indexes) >= 3
    chunk_index = summary.chunk_indexes[1]
    chunk = next(
        record
        for record in StreamReader(io.BytesIO(payload), emit_chunks=True).records
        if isinstance(record, Chunk) and record.message_start_time == chunk_index.message_start_time
    )
    # Keep offsets and the summary valid; leave a message opcode without its header inside the middle chunk.
    padding_size = len(chunk.data) - 10
    chunk.data = b"\x00" + padding_size.to_bytes(8, "little") + bytes(padding_size) + b"\x05"
    chunk.uncompressed_crc = 0
    builder = RecordBuilder()
    chunk.write(builder)
    replacement = builder.end()
    assert len(replacement) == chunk_index.chunk_length
    offset = chunk_index.chunk_start_offset
    source.write_bytes(payload[:offset] + replacement + payload[offset + chunk_index.chunk_length :])

    result, _ = _local_result(config)

    parent = result.to_pylist()[0]
    assert parent["status"] == "complete"
    assert len(parent["expected_episode_ids"]) == 4
    assert len(parent["episodes"]) == 1
    assert len(parent["errors"]) == 3
    assert {error["category"] for error in parent["errors"]} == {"InputDataError"}
    assert all("indexed MCAP location" in error["message"] for error in parent["errors"])
    assert {error["sensor_key"] for error in parent["errors"]} == {"ego"}
    assert {row["episode_id"] for row in [*parent["episodes"], *parent["errors"]]} == set(
        parent["expected_episode_ids"]
    )
    replace_ray(pipeline, monkeypatch, results=result)
    assert pipeline.run_config(config)["failures"] == 3
    assert pipeline.run_config(config)["selected_items"] == 0
    assert lance.dataset(config.output.episodes_lance_uri).count_rows() == 1
    assert lance.dataset(recovery.table_uri(config, "errors")).count_rows() == 3
    diagnostics = capfd.readouterr().err
    assert "indexed MCAP location" in diagnostics
    assert "StopIteration" not in diagnostics


@pytest.mark.parametrize("error_type", [RuntimeError, MemoryError, OSError])
def test_unclassified_mcap_write_failures_propagate(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    error_type: type[Exception],
) -> None:
    """A writer's programming, resource, or infrastructure failure cannot complete the session."""
    root = tmp_path / "input"
    session = make_session(root, "s", frames=120)
    make_ego_mcap(session, count=401)
    config = make_config(root, tmp_path / "output", mcap_sensors={"ego": "ego/egotrajectory.mcap"})
    original = processing.write_mcap_window
    error = error_type("injected MCAP write failure")
    calls = 0

    def fail_after_first_window(*args: Any, **kwargs: Any) -> dict[int, int]:  # noqa: ANN401 -- writer boundary
        nonlocal calls
        calls += 1
        if calls > 1:
            raise error
        return original(*args, **kwargs)

    monkeypatch.setattr(processing, "write_mcap_window", fail_after_first_window)
    with pytest.raises(error_type) as caught:
        _local_result(config)
    assert caught.value is error
    assert list(Path(config.output.path).rglob("egotrajectory.mcap"))
    assert "Failed session" not in capfd.readouterr().err


@pytest.mark.parametrize("error_type", [MemoryError, OSError, RuntimeError, ValueError])
def test_unclassified_decoder_failures_leave_the_session_pending(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    error_type: type[Exception],
) -> None:
    """Resource failures and bugs cannot become permanent episode errors or complete a session."""
    from tests.cosmos_curator.next.append.helpers import publish_attempt  # noqa: PLC0415

    root = tmp_path / "input"
    make_session(root, "s")
    config = make_config(root, tmp_path / "output")
    items = pipeline.discover_sessions(config)
    bindings = pipeline.resolve_bindings(config)
    attempt = reconcile_and_select_attempt(bindings, lambda: items)
    error = error_type("injected decoder failure")
    with monkeypatch.context() as patch:
        patch.setattr(CameraData, "frames", Mock(side_effect=error))
        with pytest.raises(error_type) as caught:
            publish_attempt(attempt, _local_result(config)[0])
    assert caught.value is error
    assert lance.dataset(bindings.uri).count_rows() == 0

    resumed = reconcile_and_select_attempt(bindings, Mock(side_effect=AssertionError("Unexpected discovery")))
    assert resumed.selected == attempt.selected
    assert resumed.workspace == attempt.workspace
    result, _ = _local_result(config)
    parent = publish_attempt(resumed, result).dataset.to_table().to_pylist()[0]
    assert len(parent["episodes"]) == 3
    assert parent["errors"] == []
    assert reconcile_and_select_attempt(bindings, lambda: items).selection.num_rows == 0
    assert "Failed session" not in capfd.readouterr().err


def test_invalid_camera_packets_remain_terminal_data_errors(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Typed packet corruption still produces a complete session with terminal episode errors."""
    root = tmp_path / "input"
    make_session(root, "s")
    config = make_config(root, tmp_path / "output")
    monkeypatch.setattr(CameraData, "frames", Mock(side_effect=av.error.InvalidDataError(22, "bad packet")))
    result, _ = _local_result(config)
    parent = result.to_pylist()[0]
    assert parent["status"] == "complete"
    assert parent["episodes"] == []
    assert len(parent["errors"]) == 3
    assert {error["category"] for error in parent["errors"]} == {"InvalidDataError"}
    assert "Failed session" in capfd.readouterr().err


@pytest.mark.parametrize(
    ("plan_count", "refusal_keys"),
    [(2, ()), (1, ("front",)), (0, ("front", "rear"))],
    ids=["duplicate_plans", "planned_and_refused", "duplicate_refusals"],
)
def test_session_control_rejects_duplicate_episode_ids(
    tmp_path: Path,
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    plan_count: int,
    refusal_keys: tuple[str, ...],
) -> None:
    """Each interval must have exactly one planned or refused outcome."""
    root = tmp_path / "input"
    item = {"source_session_id": "s", "session_uri": str(root / "s")}
    config = make_config(root, tmp_path / "output", cameras={"front": "front.mp4", "rear": "rear.mp4"})
    span = Span(start_ns=0, end_ns=1_000_000_000)
    episode_id = make_episode_id(make_source_id(item["session_uri"]), span)
    plans = [{"episode_id": episode_id}] * plan_count
    failures = [
        terminal_failure("s", key, span, "coverage", InputDataError("missing coverage")) for key in refusal_keys
    ]
    with pytest.raises(ValueError, match="Session planning emitted duplicate episode identities"):
        recovery.session_control(item, plans, failures, config=config)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unexpected", "incompatible"])
def test_session_requires_exact_compatible_coverage(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    mutation: str,
) -> None:
    """Canonical state, rather than a checkpoint or a count, proves completion."""
    root = tmp_path / "input"
    make_session(root, "s")
    _, assembled = _local_result(make_config(root, tmp_path / "output"))
    rows = assembled.to_pylist()
    position = next(i for i, row in enumerate(rows) if row["assembly_status"] == "complete")
    if mutation == "missing":
        rows.pop(position)
    elif mutation == "duplicate":
        rows.append(rows[position])
    else:
        rows[position] = {
            **rows[position],
            "episode_id" if mutation == "unexpected" else "split_contract_digest": "wrong",
        }
    with pytest.raises(ValueError, match=r"coverage|duplicate|incompatible"):
        recovery.assemble_session(pa.Table.from_pylist(rows, schema=ASSEMBLY_RESULT_SCHEMA))


@pytest.mark.parametrize("planning_error", [False, True])
def test_empty_and_failed_planning_have_explicit_session_outcomes(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    capfd: pytest.CaptureFixture[str],
    *,
    planning_error: bool,
) -> None:
    """Both zero-episode outcomes survive grouping and publication."""
    root = tmp_path / "input"
    session = make_session(root, "s", frames=5)
    config = make_config(root, tmp_path / "output")
    if planning_error:
        (session / "camera" / "front.mp4").unlink()
    result, _ = _local_result(config)
    row = result.to_pylist()[0]
    assert row["expected_episode_ids"] == []
    assert row["status"] == ("planning_error" if planning_error else "empty")
    assert recovery.validate_session_results(result).equals(result)
    if planning_error:
        assert "Failed session" in capfd.readouterr().err


def test_recovery_contract_includes_selection_but_excludes_resource_tuning(
    tmp_path: Path, make_session: Callable[..., Path], make_config: Callable[..., ResolvedMultimodalSplitConfig]
) -> None:
    """Changing source selection invalidates completion; retuning resources does not."""
    root = tmp_path / "input"
    make_session(root, "s")
    config = make_config(root, tmp_path / "output")
    contract = pipeline.resolve_bindings(config).spec.contract_digest
    tuned = config.model_copy(update={"execution": config.execution.model_copy(update={"read_buffer_bytes": 12345})})
    assert pipeline.resolve_bindings(tuned).spec.contract_digest == contract
    for change in ({"required": False}, {"uri_pattern": "other/front.mp4"}):
        changed = config.model_copy(
            update={"sensors": {key: sensor.model_copy(update=change) for key, sensor in config.sensors.items()}}
        )
        assert pipeline.resolve_bindings(changed).spec.contract_digest != contract


def test_native_passes_key_completion_on_sessions(
    tmp_path: Path, make_session: Callable[..., Path], make_config: Callable[..., ResolvedMultimodalSplitConfig]
) -> None:
    """Session identity is the work item for all three native publication passes."""
    root = tmp_path / "input"
    make_session(root, "s")
    config = make_config(root, tmp_path / "output")
    for name in ("session_results", "episodes", "errors"):
        bindings = pipeline.resolve_bindings(config, table=name)
        assert bindings.spec.id_column == "source_id"
        assert bindings.spec.result_fields == recovery.SESSION_RESULT_SCHEMA
    assert pipeline.resolve_bindings(config).spec.error_column == "error_stage"


def test_selection_limit_bounds_only_session_work(
    tmp_path: Path, make_session: Callable[..., Path], make_config: Callable[..., ResolvedMultimodalSplitConfig]
) -> None:
    """A session limit is execution tuning; catalogs still catch up with every published session."""
    root = tmp_path / "input"
    make_session(root, "s")
    config = make_config(root, tmp_path / "output")
    limited = config.model_copy(update={"execution": config.execution.model_copy(update={"max_items": 2})})
    sessions = pipeline.resolve_bindings(limited)
    assert sessions.execution.max_items == 2
    assert sessions.spec.contract_digest == pipeline.resolve_bindings(config).spec.contract_digest
    for catalog in ("episodes", "errors"):
        assert pipeline.resolve_bindings(limited, table=catalog).execution.max_items is None


def test_canonical_parent_contains_complete_terminal_outcomes(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    capfd: pytest.CaptureFixture[str],
) -> None:
    """The parent durably contains successes, diagnostics, and exact expected identities."""
    root = tmp_path / "input"
    session = make_session(root, "s", frames=60)
    make_ego_mcap(session)
    extend_source_index(str(session.parent) + "-mp4-index/manifest.lance", frames=90)
    config = make_config(root, tmp_path / "output", mcap_sensors={"ego": "ego/egotrajectory.mcap"})
    result, _ = _local_result(config)
    bindings = pipeline.resolve_bindings(config)
    row = result.to_pylist()[0]
    assert row["episode_count"] == len(row["episodes"]) == 2
    assert row["error_count"] == len(row["errors"]) == 1
    assert row["error_stage"] is not None
    expanded = pa.concat_tables(list(bindings.spec.expand(result)))
    assert expanded.schema == bindings.spec.output_fields
    assert expanded.to_pylist()[0]["expected_episode_ids"] == row["expected_episode_ids"]
    assert expanded.to_pylist()[0]["episodes"] == row["episodes"]
    assert expanded.to_pylist()[0]["errors"] == row["errors"]
    assert "Failed session" in capfd.readouterr().err


def test_catalog_recovery_finishes_saved_selection_and_catches_up_before_discovery(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resuming old catalog work must also discover later parents before admitting new media."""
    from tests.cosmos_curator.next.append.helpers import publish_attempt, replace_ray  # noqa: PLC0415

    root = tmp_path / "input"
    for name in ("a", "b"):
        make_session(root, name)
    config = make_config(root, tmp_path / "output")
    items = pipeline.discover_sessions(config)
    results = []
    splitter = EpisodeSplitter(config=config)
    for index in range(items.num_rows):
        plans = plan_episodes_batch(items.slice(index, 1), config=config)
        results.append(recovery.assemble_session(pa.concat_tables(list(splitter(plans)))))
    results = pa.concat_tables(results)
    parent = publish_attempt(
        reconcile_and_select_attempt(pipeline.resolve_bindings(config), lambda: items), results
    ).dataset
    catalog = pipeline.resolve_bindings(config, table="episodes")
    selected = pipeline.discover_catalog(parent, table="episodes")
    saved = reconcile_and_select_attempt(catalog, lambda: selected.slice(0, 1))
    runs = replace_ray(pipeline, monkeypatch, results=results)

    def next_discovery(_config: ResolvedMultimodalSplitConfig) -> pa.Table:
        assert lance.dataset(config.output.episodes_lance_uri).count_rows() == 6
        assert lance.dataset(recovery.table_uri(config, "errors")).count_rows() == 0
        message = "new source listing unavailable"
        raise ConnectionError(message)

    monkeypatch.setattr(pipeline, "discover_sessions", next_discovery)
    with pytest.raises(ConnectionError, match="new source listing unavailable"):
        pipeline.run_config(config)
    episode_calls = [outcome for _, outcome in runs.calls if outcome.attempt.bindings.uri == catalog.uri]
    assert [outcome.attempt.selection.num_rows for outcome in episode_calls] == [1, 1]
    assert [outcome.attempt.remaining_items for outcome in episode_calls] == [None, 0]
    assert saved.workspace is not None
    assert not Path(saved.workspace.root).exists()
    assert lance.dataset(parent.uri).version == parent.version


def test_catalog_discovery_uses_the_pinned_parent_snapshot(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
) -> None:
    """Catalog selection must not move when another canonical parent is appended."""
    from tests.cosmos_curator.next.append.helpers import publish_attempt  # noqa: PLC0415

    root = tmp_path / "input"
    make_session(root, "a")
    config = make_config(root, tmp_path / "output")
    result, _ = _local_result(config)
    items = pipeline.discover_sessions(config)
    first = publish_attempt(
        reconcile_and_select_attempt(pipeline.resolve_bindings(config), lambda: items), result
    ).dataset
    make_session(root, "b")
    items = pipeline.discover_sessions(config)
    second_item = items.filter(pa.compute.equal(items["source_session_id"], "b"))
    plans = plan_episodes_batch(second_item, config=config)
    second_result = recovery.assemble_session(pa.concat_tables(list(EpisodeSplitter(config=config)(plans))))
    current = publish_attempt(
        reconcile_and_select_attempt(pipeline.resolve_bindings(config), lambda: items), second_result
    ).dataset
    assert pipeline.discover_catalog(first, table="episodes").num_rows == 1
    assert pipeline.discover_catalog(current, table="episodes").num_rows == 2
    read = recovery.read_session_results(
        pipeline.discover_catalog(first, table="episodes"),
        uri=first.uri,
        version=int(first.version),
        storage_profile="default",
    )
    assert read.equals(result)


@pytest.mark.parametrize("start_offset_ns", [3_000_000_000, 10_000_000_000])
def test_nonoverlapping_sensors_publish_a_terminal_planning_error(
    tmp_path: Path,
    make_session: Callable[..., Path],
    make_ego_mcap: Callable[..., Path],
    make_config: Callable[..., ResolvedMultimodalSplitConfig],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    start_offset_ns: int,
) -> None:
    """A known coverage defect completes once; an unchanged rerun never retries it."""
    from tests.cosmos_curator.next.append.helpers import replace_ray  # noqa: PLC0415
    from tests.cosmos_curator.next.recipes.multimodal_split.conftest import DEVICE_ORIGIN_NS  # noqa: PLC0415

    root = tmp_path / "input"
    session = make_session(root, "s")
    make_ego_mcap(session, first_ns=DEVICE_ORIGIN_NS + start_offset_ns)
    config = make_config(root, tmp_path / "output", mcap_sensors={"ego": "ego/egotrajectory.mcap"})
    result, _ = _local_result(config)
    assert result["status"].to_pylist() == ["planning_error"]
    assert result["error_stage"].to_pylist() == ["plan_spans"]
    assert "Failed session" in capfd.readouterr().err
    replace_ray(pipeline, monkeypatch, results=result)
    assert pipeline.run_config(config)["failures"] == 1
    assert pipeline.run_config(config)["selected_items"] == 0
    assert lance.dataset(recovery.table_uri(config, "errors")).count_rows() == 1
    assert lance.dataset(config.output.episodes_lance_uri).count_rows() == 0
    assert "terminal data failure" in capfd.readouterr().err
