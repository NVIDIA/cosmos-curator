# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint ownership and context isolation without executing Ray."""

import copy
import io
import pathlib
import subprocess
import sys
import textwrap
import threading
from collections.abc import Iterator
from contextlib import suppress
from unittest.mock import Mock

import numpy as np
import pyarrow as pa
import pyarrow.fs as pafs
import pytest
import ray
from ray.data.block import BlockAccessor
from ray.data.checkpoint import CheckpointConfig, CheckpointFilter, CheckpointManager
from ray.data.datasource import WriteResult

from cosmos_curator.next.core import ray_checkpoints


@pytest.fixture
def _no_installed_checkpoint() -> Iterator[None]:
    """Leave the process-global checkpoint config clear on both sides of a test."""
    ray.data.DataContext.get_current().checkpoint_config = None
    yield
    ray.data.DataContext.get_current().checkpoint_config = None


@pytest.mark.usefixtures("_no_installed_checkpoint")
def test_the_installed_checkpoint_keeps_its_progress_record_after_a_successful_execution(
    tmp_path: pathlib.Path,
) -> None:
    """Ray's default deletes the record when the DATASET succeeds, which is before publication."""
    with ray_checkpoints.installed_checkpoint(id_column="row_id", checkpoint_path=str(tmp_path)):
        active = ray.data.DataContext.get_current().checkpoint_config

        assert active is not None
        assert active.delete_checkpoint_on_success is False
        assert active.id_column == "row_id"
        assert active.checkpoint_path == str(tmp_path)


@pytest.mark.usefixtures("_no_installed_checkpoint")
def test_the_checkpoint_uses_the_configured_filesystem(tmp_path: pathlib.Path) -> None:
    """A run under a non-ambient credential profile must checkpoint through that profile.

    Without this the sink and the checkpoint resolve credentials independently, so
    a run can write results it cannot read back - surfacing as an empty resume
    rather than as an access error.
    """
    filesystem = pafs.LocalFileSystem()

    with ray_checkpoints.installed_checkpoint(
        id_column="row_id",
        checkpoint_path=str(tmp_path),
        filesystem=filesystem,
    ):
        active = ray.data.DataContext.get_current().checkpoint_config

        assert active is not None
        # Ray takes this as ``override_filesystem`` and stores it as ``filesystem``;
        # the rename is why this is asserted rather than assumed to pass through.
        assert active.filesystem is filesystem


@pytest.mark.usefixtures("_no_installed_checkpoint")
def test_interrupted_retry_invalidates_every_commit_matching_rays_cleanup_prefix(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invalidate all affected commits first, keeping pending markers intact if Ray's cleanup is interrupted."""
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    pending = {"run_100000.pending.parquet", "first_write.pending.parquet"}
    affected = {"run_100000.parquet", "run_1000000.parquet"}
    untouched = {"run_100001.parquet", "other_100000.parquet", "run_100000.txt"}
    for name in pending | affected | untouched:
        (checkpoints / name).touch()

    cleanup = Mock(side_effect=OSError("interrupted native cleanup"))
    monkeypatch.setattr(CheckpointManager, "_clean_pending_checkpoints", cleanup)
    with ray_checkpoints.installed_checkpoint(id_column="id", checkpoint_path=str(checkpoints)):
        context = ray.data.DataContext.get_current()
        config = context.checkpoint_config
        assert config is not None
        assert config.checkpoint_manager_cls is not None
        manager = config.checkpoint_manager_cls(checkpoint_config=config, data_context=context)
        for _ in range(2):
            with pytest.raises(OSError, match="interrupted native cleanup"):
                manager._clean_pending_checkpoints(str(tmp_path / "results"), config.filesystem)
            assert {path.name for path in checkpoints.iterdir()} == pending | untouched
    assert cleanup.call_count == 2


@pytest.mark.usefixtures("_no_installed_checkpoint")
def test_pending_commit_invalidation_retries_transient_os_errors(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    loguru_records: list[dict[str, object]],
) -> None:
    """Transient storage errors during pre-cleanup commit invalidation retry before delegating to Ray."""
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    (checkpoints / "run_100000.pending.parquet").touch()
    (checkpoints / "run_100000.parquet").touch()

    real_fs = pafs.LocalFileSystem()
    delete_attempts = 0

    class _FlakyDeleteFS:
        def get_file_info(self, selector: pafs.FileSelector) -> list[pafs.FileInfo]:
            return real_fs.get_file_info(selector)

        def delete_file(self, path: str) -> None:
            nonlocal delete_attempts
            delete_attempts += 1
            if delete_attempts == 1:
                msg = "transient storage error"
                raise OSError(msg)
            real_fs.delete_file(path)

    cleanup = Mock()
    monkeypatch.setattr(CheckpointManager, "_clean_pending_checkpoints", cleanup)
    monkeypatch.setattr("cosmos_curator.core.utils.misc.retry_utils.time.sleep", lambda _seconds: None)
    with ray_checkpoints.installed_checkpoint(id_column="id", checkpoint_path=str(checkpoints)):
        context = ray.data.DataContext.get_current()
        config = context.checkpoint_config
        assert config is not None
        assert config.checkpoint_manager_cls is not None
        manager = config.checkpoint_manager_cls(checkpoint_config=config, data_context=context)
        manager.filesystem = _FlakyDeleteFS()  # type: ignore[assignment]
        manager._clean_pending_checkpoints(str(tmp_path / "results"), real_fs)

    assert delete_attempts == 2
    assert {path.name for path in checkpoints.iterdir()} == {"run_100000.pending.parquet"}
    cleanup.assert_called_once_with(str(tmp_path / "results"), real_fs)
    assert any("transient storage error" in str(record["message"]) for record in loguru_records)
    capfd.readouterr()


@pytest.mark.usefixtures("_no_installed_checkpoint")
def test_an_already_installed_checkpoint_is_never_replaced(tmp_path: pathlib.Path) -> None:
    """Silently replacing another plan's config would checkpoint it under the wrong id column."""
    ray.data.DataContext.get_current().checkpoint_config = CheckpointConfig(
        id_column="someone_elses_id",
        checkpoint_path=str(tmp_path / "theirs"),
    )

    with (
        pytest.raises(RuntimeError, match="already installed"),
        ray_checkpoints.installed_checkpoint(id_column="row_id", checkpoint_path=str(tmp_path / "ours")),
    ):
        pytest.fail("the body must not run when a configuration is already installed")

    # The refusal must not clear the config it declined to replace.
    active = ray.data.DataContext.get_current().checkpoint_config
    assert active is not None
    assert active.id_column == "someone_elses_id"


@pytest.mark.usefixtures("_no_installed_checkpoint")
def test_nested_execution_cannot_replace_checkpoint_owner(tmp_path: pathlib.Path) -> None:
    """Reject nested ownership without clearing the enclosing execution's configuration."""
    context = ray.data.DataContext.get_current()
    with ray_checkpoints.installed_checkpoint(id_column="item_id", checkpoint_path=str(tmp_path)):
        checkpoint = context.checkpoint_config
        with (
            pytest.raises(RuntimeError, match="already installed"),
            ray_checkpoints.installed_checkpoint(id_column="other_id", checkpoint_path=str(tmp_path)),
        ):
            pytest.fail("Nested checkpoint scope must not run")
        assert context.checkpoint_config is checkpoint
    assert context.checkpoint_config is None


def test_concurrent_checkpoint_installation_has_exactly_one_owner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Concurrent plans cannot both pass the process-global installation guard."""

    class _RacingContext:
        """Expose the former check-then-set window deterministically."""

        def __init__(self) -> None:
            self._checkpoint_config: CheckpointConfig | None = None
            self.null_reads = threading.Barrier(2)
            self.first_null_read = threading.Event()

        @property
        def checkpoint_config(self) -> CheckpointConfig | None:
            if self._checkpoint_config is None:
                self.first_null_read.set()
                with suppress(threading.BrokenBarrierError):
                    self.null_reads.wait(timeout=0.2)
            return self._checkpoint_config

        @checkpoint_config.setter
        def checkpoint_config(self, value: CheckpointConfig | None) -> None:
            self._checkpoint_config = value

    context = _RacingContext()
    monkeypatch.setattr(ray_checkpoints.ray.data.DataContext, "get_current", lambda: context)
    first_entered = threading.Event()
    contender_done = threading.Event()
    outcomes: list[str] = []

    def install(name: str) -> None:
        try:
            with ray_checkpoints.installed_checkpoint(
                id_column=name,
                checkpoint_path=str(tmp_path / name),
            ):
                outcomes.append(f"{name}:entered")
                if name == "first":
                    first_entered.set()
                    assert contender_done.wait(timeout=2)
        except RuntimeError:
            outcomes.append(f"{name}:refused")
        finally:
            if name == "second":
                contender_done.set()

    first = threading.Thread(target=install, args=("first",))
    second = threading.Thread(target=install, args=("second",))
    first.start()
    assert context.first_null_read.wait(timeout=2)
    second.start()
    assert first_entered.wait(timeout=2)
    first.join(timeout=2)
    second.join(timeout=2)

    assert not first.is_alive()
    assert not second.is_alive()
    assert sorted(outcomes) == ["first:entered", "second:refused"]
    assert context.checkpoint_config is None


@pytest.mark.usefixtures("_no_installed_checkpoint")
def test_a_checkpoint_that_does_not_become_active_refuses_to_run_the_phase(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Installing onto a context the execution does not use is a silent no-op.

    Asserted rather than assumed because the cost of discovering it later is a
    full re-run of a GPU phase that recorded no progress.
    """
    context = ray.data.DataContext.get_current()

    class _SwallowsTheAssignment:
        """A context that reports no config and silently discards the one written to it.

        This is what installing onto a context the execution does not use looks
        like from inside the helper: the guard sees nothing installed, the write
        appears to succeed, and the read back afterwards still finds nothing.
        """

        checkpoint_config: CheckpointConfig | None = None

        def __setattr__(self, name: str, value: object) -> None:
            """Discard every assignment, including ``checkpoint_config``."""

    monkeypatch.setattr(ray_checkpoints.ray.data.DataContext, "get_current", _SwallowsTheAssignment)

    with (
        pytest.raises(RuntimeError, match="not the one just installed"),
        ray_checkpoints.installed_checkpoint(id_column="row_id", checkpoint_path=str(tmp_path / "ours")),
    ):
        pytest.fail("the body must not run when the installed configuration is not the active one")

    monkeypatch.undo()
    assert context.checkpoint_config is None


@pytest.mark.usefixtures("_no_installed_checkpoint")
def test_the_checkpoint_is_cleared_when_the_enclosed_plan_raises(tmp_path: pathlib.Path) -> None:
    """A leaked config would checkpoint the next plan in this process under this id column."""

    def install_and_fail() -> None:
        with ray_checkpoints.installed_checkpoint(id_column="row_id", checkpoint_path=str(tmp_path)):
            msg = "phase failed"
            raise ValueError(msg)

    with pytest.raises(ValueError, match="phase failed"):
        install_and_fail()

    assert ray.data.DataContext.get_current().checkpoint_config is None


def test_ray_checkpoints_imports_without_recipe_or_engine_dependencies(repo_root: pathlib.Path) -> None:
    """Checkpoint installation works without recipe, workspace, or engine dependencies."""
    probe = textwrap.dedent(
        """
        import sys

        import cosmos_curator.next.core.ray_checkpoints  # noqa: F401

        forbidden = sorted(
            name
            for name in sys.modules
            if name.split(".")[0] in {"vllm", "lance", "transformers"}
            or name.startswith(("cosmos_curator.next.recipes", "cosmos_curator.next.enrichment"))
            or name == "cosmos_curator.next.utils.arrow_utils"
        )
        print(",".join(forbidden))
        """
    )
    completed = subprocess.run(  # noqa: S603 -- fixed probe run under the test interpreter
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        cwd=repo_root,
    )

    assert completed.stdout.strip() == ""


def test_staged_tables_read_back_with_their_canonical_types(tmp_path: pathlib.Path) -> None:
    """Nested and fixed-size lists with nulls, ``date64``, and all metadata stage without conversion."""
    poses = pa.list_(pa.list_(pa.float32(), 3))
    schema = pa.schema(
        [
            pa.field("id", pa.string(), nullable=False, metadata={b"owner": b"recipe"}),
            pa.field("vector", pa.list_(pa.float32(), 4)),
            pa.field("cameras", pa.list_(pa.struct([("key", pa.string()), ("poses", poses)]))),
            pa.field("ragged", pa.large_list(pa.list_(pa.int32()))),
            pa.field("day", pa.date64()),
        ],
        metadata={b"table": b"binding"},
    )
    table = pa.table(
        {
            "id": ["a", "b"],
            "vector": [[1, 2, 3, 4], None],
            "cameras": [[{"key": "front", "poses": [[1, 2, 3], None]}, {"key": "rear", "poses": None}], None],
            "ragged": [[[1], None, []], None],
            "day": [1_700_000_000_000, None],
        },
        schema=schema,
    )
    path = str(tmp_path / f"staged.{ray_checkpoints.STAGED_FILE_EXTENSION}")
    ray_checkpoints.write_staged_table(table, path)

    restored = ray_checkpoints.read_staged_table(path)
    assert restored.schema.equals(schema, check_metadata=True)
    assert restored.equals(table)


@pytest.mark.parametrize("columns", [None, ("id",), ("value", "id")])
def test_an_open_staged_file_is_fetched_with_one_read(tmp_path: pathlib.Path, columns: tuple[str, ...] | None) -> None:
    """Full reads and projections in caller order each cost one object-storage read."""
    path = tmp_path / f"staged.{ray_checkpoints.STAGED_FILE_EXTENSION}"
    table = pa.table({"id": ["a", "b"], "payload": [[1, 2], None], "value": [1, 2]})
    ray_checkpoints.write_staged_table(table, str(path))
    reads: list[int | None] = []

    class CountingFile(io.FileIO):
        def read(self, size: int | None = -1, /) -> bytes:
            reads.append(size)
            return super().read(size)

    with CountingFile(path) as file:
        restored = ray_checkpoints.read_staged_table(pa.PythonFile(file, mode="r"), columns=columns)
    assert restored.equals(table if columns is None else table.select(columns), check_metadata=True)
    assert reads == [path.stat().st_size]


def test_the_staged_datasink_writes_a_checkpoint_group_as_one_file(tmp_path: pathlib.Path) -> None:
    """A write task's chunks may carry different dictionaries; its one staged file holds one batch sharing one."""
    labels = pa.dictionary(pa.int32(), pa.string())
    block = pa.table({"label": pa.chunked_array([pa.array(["x", "y"]).cast(labels), pa.array(["z"]).cast(labels)])})
    datasink = ray_checkpoints.StagedResultsDatasink(
        str(tmp_path), filesystem=pafs.LocalFileSystem(), rows_per_file=5, result_schema=block.schema
    )
    assert datasink.min_rows_per_write == 5
    assert datasink.file_format == ray_checkpoints.STAGED_FILE_EXTENSION
    path = tmp_path / f"group.{ray_checkpoints.STAGED_FILE_EXTENSION}"
    with pa.OSFile(str(path), "wb") as file:
        datasink.write_block_to_file(BlockAccessor.for_block(block), file)

    assert ray_checkpoints.read_staged_table(str(path))["label"].to_pylist() == ["x", "y", "z"]
    assert pa.ipc.open_file(str(path)).num_record_batches == 1


def test_the_staged_datasink_counts_the_rows_its_write_staged(tmp_path: pathlib.Path) -> None:
    """Ray reports every write task's rows once on the driver; a sink that never completes counts none."""
    datasink = ray_checkpoints.StagedResultsDatasink(
        str(tmp_path),
        filesystem=pafs.LocalFileSystem(),
        rows_per_file=5,
        result_schema=pa.schema([("id", pa.string())]),
    )
    assert datasink.staged_rows == 0
    # Ray sums each task's count with pandas, so the total arrives as a NumPy integer.
    datasink.on_write_complete(WriteResult(num_rows=np.int64(12), size_bytes=96, write_returns=[None, None, None]))
    assert datasink.staged_rows == 12
    assert type(datasink.staged_rows) is int
    assert tmp_path.exists()


@pytest.mark.usefixtures("_no_installed_checkpoint")
def test_installed_checkpoint_wires_custom_manager_and_filter_classes(tmp_path: pathlib.Path) -> None:
    """Custom manager and filter hooks pass through to Ray's CheckpointConfig and are verified on install."""

    class _Manager(CheckpointManager):
        pass

    class _Filter(CheckpointFilter):
        def filter_rows_for_block(self, block: object) -> object:
            return block

    with ray_checkpoints.installed_checkpoint(
        id_column="row_id",
        checkpoint_path=str(tmp_path),
        checkpoint_manager_cls=_Manager,
        checkpoint_filter_cls=_Filter,
    ):
        active = ray.data.DataContext.get_current().checkpoint_config
        assert active is not None
        assert active.checkpoint_manager_cls is _Manager
        assert active.checkpoint_filter_cls is _Filter


@pytest.mark.usefixtures("_no_installed_checkpoint")
@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="identical-copy"),
        pytest.param({"filesystem": pafs.LocalFileSystem()}, id="different-filesystem"),
        pytest.param({"checkpoint_manager_cls": None, "checkpoint_filter_cls": None}, id="missing-hooks"),
        pytest.param({"delete_checkpoint_on_success": True}, id="auto-delete"),
    ],
)
def test_installed_checkpoint_rejects_replacement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, overrides: dict[str, object]
) -> None:
    """The active context must retain the installed object even when a substitute has matching settings."""

    class _Manager(CheckpointManager):
        pass

    class _Filter(CheckpointFilter):
        def filter_rows_for_block(self, block: object) -> object:
            return block

    class _ReplacingContext:
        checkpoint_config: CheckpointConfig | None = None

        def __setattr__(self, name: str, value: object) -> None:
            if isinstance(value, CheckpointConfig):
                value = copy.copy(value)
                for field, replacement in overrides.items():
                    setattr(value, field, replacement)
            object.__setattr__(self, name, value)

    context = _ReplacingContext()
    monkeypatch.setattr(ray_checkpoints.ray.data.DataContext, "get_current", lambda: context)

    with (
        pytest.raises(RuntimeError, match="not the one just installed"),
        ray_checkpoints.installed_checkpoint(
            id_column="row_id",
            checkpoint_path=str(tmp_path),
            filesystem=pafs.LocalFileSystem(),
            checkpoint_manager_cls=_Manager,
            checkpoint_filter_cls=_Filter,
        ),
    ):
        pytest.fail("the body must not run with a replacement checkpoint")

    assert context.checkpoint_config is None


def test_the_staged_datasink_projects_only_canonical_result_columns(tmp_path: pathlib.Path) -> None:
    """The result schema controls order and excludes checkpoint-only columns without naming them."""
    results = pa.table({"id": ["a", "b"], "value": [1, 2]}, metadata={b"table": b"binding"})
    datasink = ray_checkpoints.StagedResultsDatasink(
        str(tmp_path),
        filesystem=pafs.LocalFileSystem(),
        rows_per_file=5,
        result_schema=results.schema,
    )
    block = results.select(["value", "id"]).append_column("__internal_key", pa.array(["k1", "k2"]))
    path = tmp_path / f"group.{ray_checkpoints.STAGED_FILE_EXTENSION}"
    with pa.OSFile(str(path), "wb") as file:
        datasink.write_block_to_file(BlockAccessor.for_block(block), file)

    assert ray_checkpoints.read_staged_table(str(path)).equals(results, check_metadata=True)
