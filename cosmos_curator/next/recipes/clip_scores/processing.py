# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sample one decoded clip for all scorers and build its terminal score groups."""

from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any, cast

import av
import numpy as np  # noqa: TC002 -- The frame collector already imports NumPy at runtime.
import numpy.typing as npt  # noqa: TC002 -- NumPy is already loaded at runtime, so its typing module costs nothing.
import pyarrow as pa
from loguru import logger

from cosmos_curator.next.core.lance_datasource import ROW_ADDRESS_FIELDS
from cosmos_curator.next.filters.collector import FilterFrameCollector
from cosmos_curator.next.filters.config import FilterBlockConfig
from cosmos_curator.next.filters.contracts import FILTER_RESULTS_FIELD, FilterResult
from cosmos_curator.next.filters.frames import GPU_FRAMES_TYPE, frames_column
from cosmos_curator.next.filters.plugins import build_filter
from cosmos_curator.next.media.failures import InvalidMediaError, MediaError
from cosmos_curator.next.media.packet_index import filter_index
from cosmos_curator.next.recipes.clip_scores.config import ClipScoresExecutionConfig
from cosmos_curator.next.recipes.clip_scores.contracts import ScoreError, ScoreStatus, score_field_name
from cosmos_curator.next.utils.media_reader import MediaObjectError, MediaObjectReader, MediaObjectReaderReport

_ERROR_COLUMN = "clip_score_error"
_IDENTITY_COLUMNS = ("clip_id", *(field.name for field in ROW_ADDRESS_FIELDS))


@cache
def _clip_reader_report(storage_profile: str, max_attempts: int) -> MediaObjectReaderReport:
    """Reuse one reader and its report across the calls one worker process handles."""
    reader = MediaObjectReader(storage_profile=storage_profile, max_attempts=max_attempts)
    return MediaObjectReaderReport(reader=reader, label="Clip scores")


def decode_clip(path: Path, collector: FilterFrameCollector) -> None:
    """Offer native RGB frames at selected stream timestamps in one PyAV decode pass."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        # One Ray CPU is reserved for the entire scoring task, including decode.
        stream.codec_context.thread_count = 1
        for frame in container.decode(stream):
            pts = frame.pts
            if pts is None:
                msg = "Decoded clip frame has no presentation timestamp"
                raise InvalidMediaError(msg)
            if collector.wants(pts):
                collector.offer(pts, cast("npt.NDArray[np.uint8]", frame.to_ndarray(format="rgb24")))
    collector.finish()


class _ClipDecoder:
    """Reuse plugins across a worker batch and the worker process's media reader; each clip gets its own collector."""

    def __init__(self, block: FilterBlockConfig, *, reader: MediaObjectReader) -> None:
        self._plugins = [build_filter(config) for config in block.filters]
        self._reader = reader

    def collect(self, row: Mapping[str, Any]) -> tuple[FilterFrameCollector | None, ScoreError | None]:
        """Collect frames for every scorer in one decode, or identify a terminal clip fault."""
        uri = row["clip_uri"]
        duration_ns = row["clip_duration_ns"]
        try:
            with self._reader.local_path(uri) as path:
                index, _ = filter_index(path)
                collector = FilterFrameCollector(self._plugins, index, duration_ns)
                decode_clip(path, collector)
        except MediaObjectError as exc:
            logger.warning("Cannot read clip {}: {}", row["clip_id"], exc)
            return None, ScoreError.MEDIA_OBJECT
        except (MediaError, av.error.InvalidDataError) as exc:
            logger.warning("Cannot decode clip {}: {}", row["clip_id"], exc)
            return None, ScoreError.INVALID_MEDIA
        return collector, None


def _score_row(
    row: Mapping[str, Any],
    results: Sequence[FilterResult],
    error: ScoreError | None,
    contracts: Mapping[str, str],
) -> dict[str, Any]:
    """Return the result at the clip's original row address, with every group populated."""
    scores = {score_field_name(result.name): result.score for result in results}
    return {
        "clip_id": row["clip_id"],
        **{field.name: row[field.name] for field in ROW_ADDRESS_FIELDS},
        **{
            name: {
                "score": scores[name] if error is None else None,
                "status": ScoreStatus.OK if error is None else ScoreStatus.MEDIA_ERROR,
                "contract_id": contract_id,
                "error_type": error,
            }
            for name, contract_id in contracts.items()
        },
    }


def score_batch(
    batch: pa.Table,
    *,
    block: FilterBlockConfig,
    contracts: Mapping[str, str],
    execution: ClipScoresExecutionConfig,
    result_schema: pa.Schema,
) -> pa.Table:
    """Score clips entirely on the CPU; systemic failures leave work retryable."""
    # The report and its reader are cached per worker process, which runs one task at a time.
    report = _clip_reader_report(execution.storage_profile, execution.media_attempts)
    with report.record_call(rows=batch.num_rows):
        decoder = _ClipDecoder(block, reader=report.reader)
        rows = []
        for row in batch.to_pylist():
            collector, error = decoder.collect(row)
            # Unexpected plugin failures propagate.
            results = [] if collector is None else collector.cpu_results(block)
            rows.append(_score_row(row, results, error, contracts))
        return pa.Table.from_pylist(rows, schema=result_schema)


def prepare_gpu_batch(batch: pa.Table, *, block: FilterBlockConfig, execution: ClipScoresExecutionConfig) -> pa.Table:
    """Score on CPU and emit each GPU scorer's samples from the same clip decode."""
    report = _clip_reader_report(execution.storage_profile, execution.media_attempts)
    with report.record_call(rows=batch.num_rows):
        decoder = _ClipDecoder(block, reader=report.reader)
        frame_columns: dict[str, list[pa.Array]] = {config.name: [] for config in block.gpu_filters()}
        result_entries = []
        errors = []
        for row in batch.to_pylist():
            collector, error = decoder.collect(row)
            # Unexpected plugin failures propagate.
            results = [] if collector is None else collector.cpu_results(block)
            gpu_frames = {} if collector is None else collector.gpu_frames(results, block)
            result_entries.append(FilterResult.to_column(results))
            errors.append(error)
            for name, chunks in frame_columns.items():
                frames = gpu_frames.get(name)
                chunks.append(pa.nulls(1, GPU_FRAMES_TYPE) if frames is None else frames.to_arrow())

        # This transient filter_results field belongs to the clip. The input projection
        # never reads the source measurement with the same name.
        output = batch.select(_IDENTITY_COLUMNS).append_column(
            FILTER_RESULTS_FIELD,
            pa.array(result_entries, type=FILTER_RESULTS_FIELD.type),
        )
        output = output.append_column(_ERROR_COLUMN, pa.array(errors, type=pa.string()))
        for name, chunks in frame_columns.items():
            output = output.append_column(frames_column(name), pa.chunked_array(chunks, type=GPU_FRAMES_TYPE))
    return output


def finish_gpu_batch(batch: pa.Table, *, contracts: Mapping[str, str], result_schema: pa.Schema) -> pa.Table:
    """Convert the clip-local CPU/GPU results to the recipe's terminal groups."""
    rows = []
    for row in batch.to_pylist():
        error = None if row[_ERROR_COLUMN] is None else ScoreError(row[_ERROR_COLUMN])
        results = FilterResult.from_column(row[FILTER_RESULTS_FIELD.name])
        rows.append(_score_row(row, results, error, contracts))
    return pa.Table.from_pylist(rows, schema=result_schema)
