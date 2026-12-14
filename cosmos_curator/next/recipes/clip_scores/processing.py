# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sample one decoded clip for all CPU scorers and emit its terminal score groups."""

from collections.abc import Mapping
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
from cosmos_curator.next.filters.plugins import build_filter
from cosmos_curator.next.media.failures import InvalidMediaError, MediaError
from cosmos_curator.next.media.packet_index import filter_index
from cosmos_curator.next.recipes.clip_scores.config import ClipScoresExecutionConfig
from cosmos_curator.next.recipes.clip_scores.contracts import ScoreError, ScoreStatus, score_field_name
from cosmos_curator.next.utils.media_reader import MediaObjectError, MediaObjectReader, MediaObjectReaderReport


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


class _ClipScorer:
    """Reuse plugins across a worker batch and the worker process's media reader; each clip gets its own collector."""

    def __init__(self, block: FilterBlockConfig, *, reader: MediaObjectReader, contracts: Mapping[str, str]) -> None:
        self._block = block
        self._plugins = [build_filter(config) for config in block.filters]
        self._reader = reader
        self._contracts = contracts

    def _evaluate(self, row: Mapping[str, Any]) -> tuple[dict[str, float | None], ScoreError | None]:
        uri = row["clip_uri"]
        duration_ns = row["clip_duration_ns"]
        try:
            with self._reader.local_path(uri) as path:
                index, _ = filter_index(path)
                collector = FilterFrameCollector(self._plugins, index, duration_ns)
                decode_clip(path, collector)
        except MediaObjectError as exc:
            logger.warning("Cannot read clip {}: {}", row["clip_id"], exc)
            return {}, ScoreError.MEDIA_OBJECT
        except (MediaError, av.error.InvalidDataError) as exc:
            logger.warning("Cannot decode clip {}: {}", row["clip_id"], exc)
            return {}, ScoreError.INVALID_MEDIA

        # These evaluated results are local to this clip, not the source
        # filter_results column. Unexpected plugin failures propagate.
        return {score_field_name(result.name): result.score for result in collector.cpu_results(self._block)}, None

    def score_row(self, row: Mapping[str, Any]) -> dict[str, Any]:
        """Return the result at the clip's original row address, with every group populated."""
        scores, error = self._evaluate(row)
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
                for name, contract_id in self._contracts.items()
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
    """Score each clip in a batch; systemic failures leave work retryable."""
    # The report and its reader are cached per worker process, which runs one task at a time.
    report = _clip_reader_report(execution.storage_profile, execution.media_attempts)
    with report.record_call(rows=batch.num_rows):
        scorer = _ClipScorer(block, reader=report.reader, contracts=contracts)
        return pa.Table.from_pylist([scorer.score_row(row) for row in batch.to_pylist()], schema=result_schema)
