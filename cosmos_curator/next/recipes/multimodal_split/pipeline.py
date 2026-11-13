# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""Ray Data entry point for the Curator Next ``multimodal-split`` recipe.

Usage::

    python -m cosmos_curator.next.recipes.multimodal_split.pipeline config.yaml
"""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path
from time import monotonic
from typing import Any, NamedTuple, cast

import pyarrow as pa
import ray
from loguru import logger
from ray.data.aggregate import Sum
from ray.data.expressions import col

from cosmos_curator.next.core.ray_runtime import (
    configure_ray_data_eager_actor_autoscaling,
    configure_ray_data_progress,
    configure_ray_data_stability,
    ensure_ray_initialized,
)
from cosmos_curator.next.recipes.mp4_index.index_lookup import Mp4IndexLookup
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig, resolve_config
from cosmos_curator.next.recipes.multimodal_split.discovery import discover_candidate_sessions
from cosmos_curator.next.recipes.multimodal_split.lance_sink import (
    append_episode_fragment,
    open_or_create_episode_table,
)
from cosmos_curator.next.recipes.multimodal_split.plan import plan_episodes_batch
from cosmos_curator.next.recipes.multimodal_split.preflight import check_readable, check_writable
from cosmos_curator.next.recipes.multimodal_split.processing import EpisodeSplitter
from cosmos_curator.next.recipes.multimodal_split.publication import (
    PublicationSummary,
    stage_episode_batch,
    write_episode_reports,
)
from cosmos_curator.next.recipes.multimodal_split.storage import (
    retry_storage,
)


def run_config(config: ResolvedMultimodalSplitConfig) -> dict[str, Any]:
    """Plan sessions, create complete episodes independently, and publish canonical rows."""
    started_at = monotonic()
    Mp4IndexLookup.open_required(config.input.mp4_index_uri, storage_profile=config.execution.storage_profile)
    sessions = discover_candidate_sessions(config.input, storage_profile=config.execution.storage_profile)
    if sessions.num_rows == 0:
        msg = (
            f"Discovery realized 0 candidate sessions under {config.input.input_path_prefix}; "
            f"refusing to write to {config.output.path}"
        )
        raise ValueError(msg)
    logger.info("Discovered {} candidate session(s)", sessions.num_rows)

    # After discovery, because when discovery lists the input prefix it already
    # reports a missing one in terms of the config field it came from, and its
    # wording is better than anything this could add. It is the other mode that
    # needs this: reading session IDs from a file never touches the input
    # prefix, so a credential that cannot reach it surfaces once per session
    # inside Ray -- a thousand identical failures and a run that writes nothing
    # and exits successfully. Nothing checks the output at all until a clip is
    # ready to be written, by which point the run has decoded a session.
    #
    # Still before Ray: both of these answer in one request.
    check_readable(config.input.input_path_prefix, storage_profile=config.execution.storage_profile)
    check_writable(config.output.path, storage_profile=config.execution.storage_profile)

    episode_dataset = open_or_create_episode_table(
        uri=config.output.episodes_lance_uri,
        storage_profile=config.execution.storage_profile,
    )
    if episode_dataset.count_rows():
        msg = f"Episode table {config.output.episodes_lance_uri} is populated; use a fresh output path"
        raise ValueError(msg)

    ensure_ray_initialized()
    configure_ray_data_progress(progress=config.execution.progress)
    configure_ray_data_eager_actor_autoscaling()
    configure_ray_data_stability(disable_high_memory_detector=True)

    plans = plan_dataset(sessions, config)
    # One streaming execution lets creation backpressure planning. Materialize only
    # terminal results so accounting and publication cannot replay artifact writes.
    assembled = clip_dataset(plans, config).materialize()
    episodes_planned = assembled.filter(expr=col("assembly_status") != "planning_failure").count()
    if assembled.count():
        publication = publish_assembled_episodes(assembled, config=config)
    else:
        publication = PublicationSummary(
            episodes_newly_published=0,
            episodes_dropped=0,
            camera_clips_written=0,
            clip_bytes=0,
            episodes_lance_version=int(episode_dataset.version),
        )
    validate_episode_accounting(
        episodes_planned=episodes_planned,
        episodes_newly_published=publication.episodes_newly_published,
        episodes_dropped=publication.episodes_dropped,
    )
    final_lance_version = publication.episodes_lance_version or int(episode_dataset.version)

    failures = summarize_failures(assembled)
    # A sample, not the set. One warning per failure buries the shape of a bad
    # run: a thousand lines say nothing about whether they are one cause or
    # twenty, and a run where every span was refused would print one line per
    # span. The counts say it; a few examples make it actionable.
    for entry in failures.examples:
        logger.warning(
            "Failed for {} episode {} sensor {} at {}: {} ({})",
            entry["source_session_id"],
            entry.get("clip_id"),
            entry["sensor_key"],
            entry["start_ns"],
            entry["message"],
            entry["category"],
        )
    if failures.total > len(failures.examples):
        logger.warning("...and {} more failure(s)", failures.total - len(failures.examples))
    errors_by_category = failures.by_category
    elapsed_seconds = monotonic() - started_at
    summary: dict[str, Any] = {
        "sessions": sessions.num_rows,
        "camera_clips_written": publication.camera_clips_written,
        "sensor_clips_written": publication.sensor_clips_written,
        "sensor_clip_bytes": publication.sensor_clip_bytes,
        "episodes_planned": episodes_planned,
        "episodes_newly_published": publication.episodes_newly_published,
        "episodes_dropped": publication.episodes_dropped,
        "failures": failures.total,
        "failures_by_category": errors_by_category,
        "clip_bytes": publication.clip_bytes,
        "elapsed_seconds": elapsed_seconds,
        "output_path": config.output.path,
        "episodes_lance_uri": config.output.episodes_lance_uri,
        "episodes_lance_version": final_lance_version,
    }
    logger.info(
        "Wrote {} camera clip(s) ({}) from {} session(s) to {}",
        publication.camera_clips_written,
        _format_bytes(publication.clip_bytes),
        sessions.num_rows,
        config.output.path,
    )
    # Every report under errors/, planning's and splitting's alike, so a run that
    # lost clips to a bad camera no longer summarises as clean.
    logger.info("Recorded {} failure(s) under {}/errors/", failures.total, config.output.path)
    if errors_by_category:
        logger.info(
            "Failures by category: {}",
            ", ".join(f"{category}={count}" for category, count in sorted(errors_by_category.items())),
        )
    logger.info(
        "Canonical episodes at {} v{}: planned={}, newly_published={}, dropped={}",
        config.output.episodes_lance_uri,
        final_lance_version,
        episodes_planned,
        publication.episodes_newly_published,
        publication.episodes_dropped,
    )
    logger.info("Multimodal split finished: elapsed={}", _format_elapsed(elapsed_seconds))
    return summary


def _format_elapsed(elapsed_seconds: float) -> str:
    """Format a monotonic duration with explicit, compact time units."""
    total_tenths = max(0, round(elapsed_seconds * 10))
    hours, remaining_tenths = divmod(total_tenths, 36_000)
    minutes, remaining_tenths = divmod(remaining_tenths, 600)
    seconds, tenths = divmod(remaining_tenths, 10)
    seconds_text = f"{seconds}.{tenths}s" if tenths else f"{seconds}s"
    if hours:
        return f"{hours}h {minutes}m {seconds_text}"
    if minutes:
        return f"{minutes}m {seconds_text}"
    return seconds_text


def _format_bytes(total: int) -> str:
    """Format a byte count in the largest unit that keeps it readable."""
    size = float(total)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":  # noqa: PLR2004 -- the base of the unit ladder
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GiB"


def validate_episode_accounting(
    *,
    episodes_planned: int,
    episodes_newly_published: int,
    episodes_dropped: int,
) -> None:
    """Require every independently planned episode to reach one terminal state."""
    accounted = episodes_newly_published + episodes_dropped
    if episodes_planned != accounted:
        msg = (
            f"Episode accounting mismatch: planned={episodes_planned}, "
            f"newly_published={episodes_newly_published}, dropped={episodes_dropped}"
        )
        raise RuntimeError(msg)


# Bytes per gibibyte, so the config's ``memory_gb`` maps to Ray's
# ``memory=`` (bytes) without a magic ``1024**3`` at the call site. This matches
# how the embeddings recipe converts its own per-worker reservation.
_BYTES_PER_GIB = 1024**3
# Enough to see whether a bad run is one cause or twenty, without printing a
# line per refused span.
_FAILURE_EXAMPLES = 5


def plan_dataset(
    session_table: pa.Table,
    config: ResolvedMultimodalSplitConfig,
) -> ray.data.Dataset:
    """Return a lazy Ray Data plan with one planning task per session."""
    sessions: ray.data.Dataset = ray.data.from_arrow(session_table, override_num_blocks=session_table.num_rows)
    return sessions.map_batches(
        cast("Any", plan_episodes_batch),
        batch_format="pyarrow",
        batch_size=None,
        fn_kwargs={
            "config": config,
            "storage_profile": config.execution.storage_profile,
        },
        # Measured over S3: a planning task keeps 0.13 of a core busy, spending
        # 96% of its wall clock waiting on storage -- 0.29 on a local disk, which
        # is why SpanPlannerResources makes this a setting rather than a constant. Asking for a whole CPU overstates
        # it eightfold and is what holds concurrency down -- Ray also scales its
        # default memory reservation by this, so one figure sets both.
        num_cpus=config.execution.span_planner.num_cpus,
    )


def clip_dataset(plans: ray.data.Dataset, config: ResolvedMultimodalSplitConfig) -> ray.data.Dataset:
    """Stream four-episode groups into actors that return assembled metadata."""
    resources = config.execution.create_episode
    return plans.repartition(target_num_rows_per_block=1, strict=True).map_batches(
        EpisodeSplitter,
        batch_format="pyarrow",
        batch_size=1,
        fn_constructor_kwargs={"config": config},
        compute=ray.data.ActorPoolStrategy(
            min_size=1, max_tasks_in_flight_per_actor=1, max_concurrent_calls_per_actor=1
        ),
        num_cpus=resources.num_cpus,
        memory=(None if resources.memory_gb is None else int(resources.memory_gb * _BYTES_PER_GIB)),
    )


# Reuse robot_action_split's private 8,000-row publish-batch default.
# Tune independently when multimodal episode fragment measurements exist.
_EPISODES_PER_PUBLICATION_BLOCK = 8_000
_APPEND_ATTEMPTS = 3


def publish_assembled_episodes(
    assembled: ray.data.Dataset,
    *,
    config: ResolvedMultimodalSplitConfig,
) -> PublicationSummary:
    """Stage complete rows on workers, commit serially, and total terminal accounting."""
    assembled = assembled.map_batches(
        cast("Any", write_episode_reports),
        batch_format="pyarrow",
        batch_size=64,
        fn_kwargs={"output_path": config.output.path, "storage_profile": config.execution.storage_profile},
    ).materialize()
    totals = assembled.aggregate(
        Sum("camera_clips_written"),
        Sum("camera_clip_bytes"),
        Sum("sensor_clips_written"),
        Sum("sensor_clip_bytes"),
    )
    camera_clips_written = int(totals["sum(camera_clips_written)"] or 0)
    clip_bytes = int(totals["sum(camera_clip_bytes)"] or 0)
    sensor_clips_written = int(totals["sum(sensor_clips_written)"] or 0)
    sensor_clip_bytes = int(totals["sum(sensor_clip_bytes)"] or 0)
    dropped = assembled.filter(expr=col("assembly_status") == "dropped").count()
    complete = assembled.filter(expr=col("assembly_status") == "complete")
    complete_count = complete.count()
    if complete_count == 0:
        return PublicationSummary(0, dropped, camera_clips_written, clip_bytes, sensor_clips_written, sensor_clip_bytes)

    batches = complete.repartition(target_num_rows_per_block=_EPISODES_PER_PUBLICATION_BLOCK, strict=True)
    staged = batches.map_batches(
        cast("Any", stage_episode_batch),
        batch_format="pyarrow",
        batch_size=None,
        fn_kwargs={
            "uri": config.output.episodes_lance_uri,
            "storage_profile": config.execution.storage_profile,
        },
    )
    published = 0
    version = 0
    for batch in staged.iter_batches(prefetch_batches=0, batch_size=None, batch_format="pyarrow"):
        for result in cast("pa.Table", batch).to_pylist():
            version = retry_storage(
                partial(
                    append_episode_fragment,
                    str(result["candidate_json"]),
                    uri=config.output.episodes_lance_uri,
                    storage_profile=config.execution.storage_profile,
                    attempts=_APPEND_ATTEMPTS,
                ),
                attempts=None,
            )
            published += int(result["episode_count"])
    return PublicationSummary(
        published, dropped, camera_clips_written, clip_bytes, sensor_clips_written, sensor_clip_bytes, version
    )


class FailureSummary(NamedTuple):
    """Failure count, category counts, and a bounded sample of diagnostic records."""

    total: int
    by_category: dict[str, int]
    examples: tuple[dict[str, Any], ...]


def summarize_failures(assembled: ray.data.Dataset) -> FailureSummary:
    """Count current-run diagnostics from materialized outcomes, retaining five examples."""
    counted: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    total = 0
    for row in assembled.select_columns(["failures_json"]).iter_rows():
        for entry in json.loads(row["failures_json"] or "[]"):
            total += 1
            counted[str(entry["category"])] += 1
            if len(examples) < _FAILURE_EXAMPLES:
                examples.append(entry)
    return FailureSummary(total=total, by_category=dict(counted), examples=tuple(examples))


def main() -> None:
    """Run ``multimodal-split`` from a config file."""
    parser = argparse.ArgumentParser(description="Plan AV sessions and create complete multimodal episodes.")
    parser.add_argument("config", type=Path, help="Path to a multimodal-split config YAML file.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Dotted config override.")
    args = parser.parse_args()
    summary = run_config(resolve_config(args.config, overrides=args.overrides))
    print(json.dumps(summary, indent=2))  # noqa: T201 -- this is the command's output


if __name__ == "__main__":
    main()
