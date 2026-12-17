# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-stride cutting: probe each source's timeline and tile it into spans.

For S3, each task first probes a presigned URL with FFprobe, using HTTP ranges
where possible. If that is inconclusive, the same task streams the source to a
temporary file and probes it locally before planning. Local sources are probed
in place without copying. The CPU reservation bounds task concurrency; source
bytes stay out of Ray and no download actor pool is needed. Sources with a
probed frame count stay probe-only; an unknown count (missing, or discarded by
the probe when it falls short of the stream duration) triggers a full-demux
packet scan that caps the source timeline at its final frame.

Duration, stride, and minimum duration are times, not frame counts.
``seconds_to_nanoseconds`` converts them with half-even rounding, so a span edge
may fall between frame starts. Consumers apply the half-open frame-start
selection contract in ``contracts``.
"""

from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyarrow as pa
import ray
from botocore.exceptions import BotoCoreError, ClientError

from cosmos_curator.core.utils.storage.s3_client import S3Prefix
from cosmos_curator.next.core.fanout_checkpoints import FANOUT_RESUME_COLUMN, FANOUT_RESUME_FIELD
from cosmos_curator.next.media.failures import InvalidMediaError, MediaError, ProbeError
from cosmos_curator.next.media.ffmpeg import VideoMetadata, probe_video_path, probe_video_source
from cosmos_curator.next.media.packet_index import filter_index
from cosmos_curator.next.media.spans import (
    fixed_stride_spans,
    last_frame_end_ns,
    round_pts_to_ns,
    seconds_to_nanoseconds,
)
from cosmos_curator.next.recipes.video_cut.config import ExecutionConfig, FixedStrideConfig, ResolvedVideoCutConfig
from cosmos_curator.next.recipes.video_cut.contracts import (
    SOURCE_SCHEMA,
    error_result,
    media_fields,
    source_result,
)
from cosmos_curator.next.utils.local_uri import uri_scheme
from cosmos_curator.next.utils.media_reader import (
    MediaObjectError,
    MediaObjectReader,
    MediaSizeLimitError,
    classify_media_error,
)
from cosmos_curator.next.utils.storage import s3_client


class _RemoteProbeInconclusiveError(ProbeError):
    """Signal that a presigned probe needs local verification."""


@contextmanager
def _local_probe_source(
    uri: str,
    *,
    execution: ExecutionConfig,
) -> Iterator[tuple[VideoMetadata, int, Path]]:
    """Probe a local or staged source while its path remains available."""
    timeout = execution.probe_timeout_s
    remote = uri_scheme(uri) == "s3"
    reader = MediaObjectReader(storage_profile=execution.storage_profile, max_attempts=execution.media_attempts)
    with reader.local_path(uri, max_bytes=execution.source_max_bytes if remote else None) as path:
        yield probe_video_path(path, timeout_s=timeout), path.stat().st_size, path


def probe_source(uri: str, *, execution: ExecutionConfig) -> tuple[VideoMetadata, int]:
    """Probe local files in place or S3 through a presigned URL.

    Raises:
        _RemoteProbeInconclusiveError: The presigned probe failed. That does not
            show the source is bad, so the caller verifies it with a local probe.

    """
    timeout = execution.probe_timeout_s
    remote = uri_scheme(uri) == "s3"
    if remote:
        client = s3_client(execution.storage_profile)
        prefix = S3Prefix(uri)
        try:
            size = int(client.s3.head_object(Bucket=prefix.bucket, Key=prefix.prefix)["ContentLength"])
        except (BotoCoreError, ClientError, OSError) as exc:
            raise classify_media_error(uri, exc, storage_profile=execution.storage_profile) from exc
        signed = client.s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": prefix.bucket, "Key": prefix.prefix},
            ExpiresIn=max(900, timeout * 2),
        )
        try:
            return probe_video_source(signed, timeout_s=timeout), size
        except (MediaError, ProbeError) as exc:
            raise _RemoteProbeInconclusiveError(str(exc)) from exc
    with _local_probe_source(uri, execution=execution) as (metadata, size, _path):
        return metadata, size


@contextmanager
def _probe_source_for_planning(
    uri: str,
    *,
    execution: ExecutionConfig,
) -> Iterator[tuple[VideoMetadata, int, Path | None]]:
    """Keep a remote fallback staged through all planning reads."""
    try:
        metadata, size_bytes = probe_source(uri, execution=execution)
    except _RemoteProbeInconclusiveError:
        # A remote failure cannot establish whether the source itself is bad.
        with _local_probe_source(uri, execution=execution) as local_probe:
            yield local_probe
    else:
        yield metadata, size_bytes, None


def planned_source(
    source: Mapping[str, Any],
    split: FixedStrideConfig,
    *,
    extent_ns: int | None = None,
) -> dict[str, Any]:
    """Tile a source's effective extent into fixed-stride spans, including a successful empty plan."""
    spans = fixed_stride_spans(
        source["source_duration_ns"] if extent_ns is None else extent_ns,
        duration_ns=seconds_to_nanoseconds(split.duration_s),
        stride_ns=seconds_to_nanoseconds(split.stride_s),
        min_duration_ns=seconds_to_nanoseconds(split.min_duration_s),
    )
    return source_result(source, spans)


def _source_extent_ns(
    uri: str,
    metadata: VideoMetadata,
    execution: ExecutionConfig,
    *,
    path: Path | None = None,
) -> int:
    """Return the probed extent, capped by packet timing when the probe has no frame count."""
    # A full-demux packet scan reads the whole source, so only a source whose
    # probe leaves frame_count unknown pays that cost. A classic MP4 whose moov
    # lists every sample keeps its probed count, and its duration covers those
    # frames. A fragmented MP4 without a count, or a hybrid whose moov lists
    # only its first fragment (discarded by the probe as short of the stream's
    # duration), has frame_count=None; its duration can count from container
    # zero or extend one frame past packets, so full demux finds its final frame.
    if metadata.frame_count is not None:
        return metadata.duration_ns

    with ExitStack() as stack:
        if path is None:
            reader = MediaObjectReader(
                storage_profile=execution.storage_profile,
                max_attempts=execution.media_attempts,
            )
            remote = uri_scheme(uri) == "s3"
            path = stack.enter_context(reader.local_path(uri, max_bytes=execution.source_max_bytes if remote else None))
        index, _video_bit_rate = filter_index(path, metadata.duration_ns)
    # Display views exclude packets decoded but not displayed. Stream ticks are
    # rounded as decoders do, because the index's floored nanoseconds can place
    # the same frame on the other side of the probed duration. The first
    # displayed packet stands in for the first decoded frame, the timeline origin.
    first_ns = round_pts_to_ns(int(index.display_pts_stream[0]), index.time_base)
    timestamps_ns = np.array(
        [round_pts_to_ns(int(pts), index.time_base) - first_ns for pts in index.display_pts_stream],
        dtype=np.int64,
    )
    # last_frame_end_ns owns the final-frame boundary because only the packet
    # timeline says where this fragmented source can still display a frame.
    return last_frame_end_ns(
        timestamps_ns,
        duration_ns=metadata.duration_ns,
        source_frame_rate=metadata.frame_rate,
    )


def plan_sources(batch: pa.Table, *, split: FixedStrideConfig, execution: ExecutionConfig) -> pa.Table:
    """Probe and plan each source within one task; only terminal outcomes reach checkpoints."""
    has_resume = FANOUT_RESUME_COLUMN in batch.schema.names
    metadata_batch = batch.drop_columns([FANOUT_RESUME_COLUMN]) if has_resume else batch
    results = []
    for source in metadata_batch.to_pylist():
        uri = source["source_uri"]
        probed = source
        try:
            with _probe_source_for_planning(uri, execution=execution) as (metadata, size_bytes, path):
                probed = source | media_fields(metadata, size_bytes)
                try:
                    extent_ns = _source_extent_ns(uri, metadata, execution, path=path)
                except InvalidMediaError as exc:
                    results.append(error_result(probed, error_stage="source-decode", error_message=str(exc)))
                else:
                    results.append(planned_source(probed, split, extent_ns=extent_ns))
        except MediaSizeLimitError:
            raise  # Raising the download cap can resume this source.
        except MediaObjectError as exc:
            results.append(error_result(probed, error_stage="source-read", error_message=str(exc)))
        except MediaError as exc:
            # Inconclusive ProbeErrors propagate; only a complete local probe settles bad media.
            results.append(error_result(source, error_stage="source-probe", error_message=str(exc)))
    table = pa.Table.from_pylist(results, schema=SOURCE_SCHEMA)
    if has_resume:
        resume = batch[FANOUT_RESUME_COLUMN]
        if not resume.type.equals(FANOUT_RESUME_FIELD.type):
            resume = resume.cast(FANOUT_RESUME_FIELD.type)
        table = table.append_column(FANOUT_RESUME_FIELD, resume)
    return table


def plan(sources: ray.data.Dataset, config: ResolvedVideoCutConfig) -> ray.data.Dataset:
    """Probe and plan on task workers, with each source's local fallback inside the same task.

    The task sets no remote args besides ``num_cpus``, so a read reserving the
    same CPUs fuses into it. Inconclusive probes retry through the map retries
    that ``configure_ray_data_stability`` enables.
    """
    assert isinstance(config.split, FixedStrideConfig)
    return sources.map_batches(
        cast("Any", plan_sources),
        batch_size=None,
        batch_format="pyarrow",
        fn_kwargs={"split": config.split, "execution": config.execution},
        num_cpus=config.execution.fixed_stride.probe_cpus,
    )
