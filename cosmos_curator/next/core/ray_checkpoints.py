# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Own the Ray Data checkpoint configuration for one complete processing plan, and the rows it stages.

Staged rows are Arrow IPC files. They keep every canonical Arrow type, including
null fixed-size lists, list child names, and metadata, so publication reads back
exactly the rows processing validated. Ray's two-phase checkpointed write covers
file sinks, so a staged file and its checkpointed IDs stay consistent.
"""

import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import cast

import pyarrow as pa
import pyarrow.fs as pafs
import ray
from loguru import logger
from ray.data.block import BlockAccessor
from ray.data.checkpoint import CheckpointConfig, CheckpointFilter, CheckpointManager, IdColumnCheckpointManager
from ray.data.checkpoint.checkpoint_writer import PENDING_CHECKPOINT_SUFFIX
from ray.data.checkpoint.util import build_pending_checkpoint_trie
from ray.data.datasource import BlockBasedFileDatasink, FileBasedDatasource, WriteResult

from cosmos_curator.core.utils.misc.retry_utils import do_with_retries

_CHECKPOINT_CONFIG_LOCK = threading.Lock()
# Terminal-value validation reads staged or published results in Arrow batches of at most this many rows.
VALIDATION_BATCH_SIZE = 1_024
# Staged files are zstd-compressed Arrow IPC files.
STAGED_FILE_EXTENSION = "arrow"
_STAGED_WRITE_OPTIONS = pa.ipc.IpcWriteOptions(compression="zstd")


class FileCheckpointManager(IdColumnCheckpointManager):
    """Roll back interrupted file-write retries before Ray loads committed IDs."""

    def _clean_pending_checkpoints(
        self, data_file_dir: str | None, data_file_filesystem: pafs.FileSystem | None = None
    ) -> None:
        if not data_file_dir:
            return
        pending_suffix = f"{PENDING_CHECKPOINT_SUFFIX}.parquet"
        selector = pafs.FileSelector(self.checkpoint_path_unwrapped, allow_not_found=True)

        def invalidate_matching_commits() -> bool:
            files = [
                entry
                for entry in self.filesystem.get_file_info(selector)
                if entry.type == pafs.FileType.File and entry.path.endswith(".parquet")
            ]
            pending = [entry for entry in files if entry.path.endswith(pending_suffix)]
            if not pending:
                return False
            # Ray deletes by prefix: task 100000 can also match 1000000. Invalidate every
            # affected commit before Ray removes data or markers, even if cleanup is interrupted.
            prefixes = build_pending_checkpoint_trie(pending, pending_suffix)
            for entry in files:
                if entry.path.endswith(pending_suffix):
                    continue
                if prefixes.has_prefix_of(entry.base_name.removesuffix(".parquet")):
                    self.filesystem.delete_file(entry.path)
            return True

        has_pending = do_with_retries(
            invalidate_matching_commits,
            exceptions_to_retry=(OSError,),
            max_attempts=3,
            max_wait_time_s=8.0,
            name="invalidate_pending_checkpoint_commits",
        )
        if not has_pending:
            return
        super()._clean_pending_checkpoints(data_file_dir, data_file_filesystem)


@contextmanager
def installed_checkpoint(
    *,
    id_column: str,
    checkpoint_path: str,
    filesystem: pafs.FileSystem | None = None,
    checkpoint_manager_cls: type[CheckpointManager] | None = None,
    checkpoint_filter_cls: type[CheckpointFilter] | None = None,
) -> Iterator[None]:
    """Install one Ray Data job checkpoint for the enclosed plan and always clear it.

    Callers must serialize construction and execution of plans sharing the driver's
    ``DataContext``. The lock makes competing installations fail without replacing
    an active owner; it does not support concurrent plans within one driver.
    Ray workers within a single plan may still execute in parallel.

    On resume, the default filter matches ``id_column`` on the output of
    ``Read``. A custom filter can match a different column, as fan-out does
    with the original item ID.

    End the plan with a write. Ray reads ``id_column`` from each block before
    the file sink writes it. Fan-out builds its composite key just before the
    write and omits it from staged results. Ending with ``materialize()``
    disables checkpointing.

    Args:
        id_column: Column holding each result row's checkpoint key at write time.
        checkpoint_path: Cluster-accessible directory - object storage or a
            network-mounted path. A node-local path gives each worker a
            checkpoint no other worker can read.
        filesystem: Filesystem the checkpoint is read and written through. Pass
            the same one the sink uses, or a run under a non-ambient credential
            profile writes results it cannot read back.
        checkpoint_manager_cls: Optional Ray Data ``CheckpointManager`` subclass
            used to load and reconcile committed checkpoints on resume. Defaults
            to ``FileCheckpointManager`` for interrupted file-write retries.
        checkpoint_filter_cls: Optional Ray Data ``CheckpointFilter`` subclass
            used to skip or annotate rows at the ``Read`` boundary on resume.

    Yields:
        Nothing; the context is the installation.

    Raises:
        RuntimeError: If a configuration is already installed, or if the active
            one is not the one installed here.

    """
    installed = CheckpointConfig(
        id_column=id_column,
        checkpoint_path=checkpoint_path,
        # Ray finishes the write before publication, which may still need a retry.
        delete_checkpoint_on_success=False,
        override_filesystem=filesystem,
        checkpoint_manager_cls=checkpoint_manager_cls or FileCheckpointManager,
        checkpoint_filter_cls=checkpoint_filter_cls,
    )
    with _CHECKPOINT_CONFIG_LOCK:
        context = ray.data.DataContext.get_current()
        # Process-global ambient state, so the guard and installation are one
        # operation: otherwise two threads can both observe None and replace
        # each other's checkpoint before either plan starts.
        if context.checkpoint_config is not None:
            msg = (
                f"a Ray Data checkpoint configuration is already installed "
                f"(id column {context.checkpoint_config.id_column!r}); refusing to replace it"
            )
            raise RuntimeError(msg)
        context.checkpoint_config = installed
        # Ray stores the config by reference. Verify it on the context the plan will use.
        if ray.data.DataContext.get_current().checkpoint_config is not installed:
            context.checkpoint_config = None
            msg = (
                "the active Ray Data checkpoint configuration is not the one just installed "
                f"for ID column {id_column!r} at {checkpoint_path!r}"
            )
            raise RuntimeError(msg)
    try:
        logger.info(f"Installed Ray Data job checkpoint on {id_column!r} at {checkpoint_path}")
        yield
    finally:
        with _CHECKPOINT_CONFIG_LOCK:
            context.checkpoint_config = None


def write_staged_table(table: pa.Table, sink: str | pa.NativeFile) -> None:
    """Write staged rows as one file that reads back with the same schema and values."""
    # An IPC file holds one dictionary per field, so every chunk must share it. Each
    # chunk would also become its own record batch, which readers fetch with a
    # separate request; a checkpoint group joins one chunk per processing block.
    table = table.unify_dictionaries().combine_chunks()
    with pa.ipc.new_file(sink, table.schema, options=_STAGED_WRITE_OPTIONS) as writer:
        writer.write_table(table)


def read_staged_table(source: str | pa.NativeFile, *, columns: Sequence[str] | None = None) -> pa.Table:
    """Read one file written by ``write_staged_table``.

    An open file must be random access; it is fetched whole with one read. A
    staged file holds one checkpoint group, and object storage charges a round
    trip for each of the footer, metadata, and body reads the IPC reader issues.
    Requesting only coverage columns avoids decompressing the remaining payload.
    """
    if isinstance(source, pa.NativeFile):
        source = pa.BufferReader(source.read_buffer())
    reader = pa.ipc.open_file(source)
    if columns is None:
        return reader.read_all()
    # IPC takes field indices, not names. Resolve them from the file's own schema
    # before reopening the same buffer, so a malformed file cannot shift the projection.
    indices = [reader.schema.get_field_index(name) for name in columns]
    if -1 in indices:
        missing = [name for name, index in zip(columns, indices, strict=True) if index == -1]
        msg = f"Staged results do not match the result schema (missing or ambiguous columns: {missing})"
        raise ValueError(msg)
    options = pa.ipc.IpcReadOptions(included_fields=indices)
    return pa.ipc.open_file(source, options=options).read_all().select(columns)


class StagedResultsDatasink(BlockBasedFileDatasink):
    """Write each write task's checkpoint group to one staged file.

    Ray applies its two-phase checkpoint to file sinks: a pending checkpoint names
    the file before it is written, and recovery deletes files whose checkpoints
    never committed. After the write completes, ``staged_rows`` counts the rows
    it staged; rows that earlier runs checkpointed never reach it.

    Ray consumes the checkpoint key before the sink projects the canonical result
    columns, so checkpoint-only columns never enter staged IPC files.
    """

    def __init__(
        self,
        path: str,
        *,
        filesystem: pafs.FileSystem,
        rows_per_file: int,
        result_schema: pa.Schema,
    ) -> None:
        """Stage at least ``rows_per_file`` rows per file; a strict upstream repartition makes it exact."""
        super().__init__(
            path, filesystem=filesystem, min_rows_per_file=rows_per_file, file_format=STAGED_FILE_EXTENSION
        )
        self._result_columns = result_schema.names
        self.staged_rows = 0

    def write_block_to_file(self, block: BlockAccessor, file: pa.NativeFile) -> None:
        """Write the task's combined block in result-schema order."""
        write_staged_table(block.to_arrow().select(self._result_columns), file)

    def on_write_complete(self, write_result: WriteResult[None]) -> None:
        """Record the rows every write task staged; Ray calls this once on the driver."""
        # Ray sums the count with pandas, so convert its NumPy integer for JSON run summaries.
        self.staged_rows = int(write_result.num_rows)
        super().on_write_complete(write_result)


class StagedResultsDatasource(FileBasedDatasource):
    """Read staged files with Ray Data, one block per file."""

    def _open_input_source(self, filesystem: pafs.FileSystem, path: str, **open_args: object) -> pa.NativeFile:
        # A random-access file knows its size, so it is read in one request; Ray opens sequential streams by default.
        del open_args
        return filesystem.open_input_file(path)

    def _read_stream(self, f: pa.NativeFile, path: str) -> Iterator[pa.Table]:
        del path
        yield read_staged_table(f)


def read_staged_results(paths: str | list[str], *, filesystem: pafs.FileSystem) -> ray.data.Dataset:
    """Read staged files, or a directory of them, with Ray Data."""
    return cast(
        "ray.data.Dataset",
        ray.data.read_datasource(
            StagedResultsDatasource(paths, filesystem=filesystem, file_extensions=[STAGED_FILE_EXTENSION])
        ),
    )
