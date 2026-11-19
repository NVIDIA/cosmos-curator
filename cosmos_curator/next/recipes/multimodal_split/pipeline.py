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
from typing import Any, cast

import attrs
import lance
import pyarrow as pa
import ray
from loguru import logger
from ray.data.context import ShuffleStrategy

from cosmos_curator.core.utils.storage.storage_utils import get_lance_storage_options
from cosmos_curator.next.append.config import AppendExecutionConfig
from cosmos_curator.next.append.contracts import AppendBindings, AppendSpec
from cosmos_curator.next.append.execution import AppendOutcome, ProcessingScope, run_append
from cosmos_curator.next.core.ray_runtime import (
    configure_ray_data_eager_actor_autoscaling,
    configure_ray_data_progress,
    configure_ray_data_stability,
    ensure_ray_initialized,
)
from cosmos_curator.next.recipes.mp4_index.index_lookup import Mp4IndexLookup
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.discovery import discover_candidate_sessions
from cosmos_curator.next.recipes.multimodal_split.identities import make_source_id, make_split_contract_digest
from cosmos_curator.next.recipes.multimodal_split.plan import plan_episodes_batch
from cosmos_curator.next.recipes.multimodal_split.preflight import check_readable, check_writable
from cosmos_curator.next.recipes.multimodal_split.processing import EpisodeSplitter
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from cosmos_curator.next.recipes.multimodal_split.recovery import (
    CATALOG_BATCH_SIZE,
    ERROR_SCHEMA,
    SELECTION_SCHEMA,
    SESSION_RESULT_SCHEMA,
    assemble_session,
    expand_results,
    read_session_results,
    table_uri,
    validate_results,
)
from cosmos_curator.next.utils.lance_utils import open_dataset


def resolve_bindings(config: ResolvedMultimodalSplitConfig, *, table: str = "session_results") -> AppendBindings:
    """Bind session work and each derived catalog to native append publication."""
    schema = {"session_results": SESSION_RESULT_SCHEMA, "episodes": EPISODE_SCHEMA, "errors": ERROR_SCHEMA}[table]
    spec = AppendSpec(
        owner=config.kind,
        id_column="source_id",
        input_fields=SELECTION_SCHEMA
        if table == "session_results"
        else pa.schema([SELECTION_SCHEMA.field("source_id")]),
        result_fields=SESSION_RESULT_SCHEMA,
        output_fields=schema,
        result_contract={
            "recovery_version": 2,
            "split_contract_digest": make_split_contract_digest(config),
            "table": table,
        },
        validate_batch=partial(validate_results, split_contract_digest=make_split_contract_digest(config), table=table),
        expand=partial(expand_results, table=table),
        error_column="error_stage" if table == "session_results" else None,
    )
    execution = AppendExecutionConfig(
        **config.execution.model_dump(
            include={"storage_profile", "rows_per_checkpoint", "commit_attempts", "progress"}
        ),
        # Bound only session work; each run's catalog passes catch up with every published session.
        max_items=config.execution.max_items if table == "session_results" else None,
        # A parent can contain thousands of episode records; catalogs contain individual records.
        rows_per_fragment=1 if table == "session_results" else CATALOG_BATCH_SIZE,
    )
    return AppendBindings(
        uri=table_uri(config, table),
        spec=spec,
        staging_root=config.output.episodes_lance_uri.removesuffix("episodes.lance") + ".recovery",
        execution=execution,
    )


def discover_sessions(config: ResolvedMultimodalSplitConfig) -> pa.Table:
    """Discover stable session work items only when no saved selection remains."""
    Mp4IndexLookup.open_required(config.input.mp4_index_uri, storage_profile=config.execution.storage_profile)
    check_readable(config.input.input_path_prefix, storage_profile=config.execution.storage_profile)
    candidates = discover_candidate_sessions(config.input, storage_profile=config.execution.storage_profile)
    if candidates.num_rows == 0:
        msg = f"Discovery realized 0 candidate sessions under {config.input.input_path_prefix}"
        raise ValueError(msg)
    check_writable(config.output.path, storage_profile=config.execution.storage_profile)
    return pa.Table.from_pylist(
        [{"source_id": make_source_id(row["session_uri"]), **row} for row in candidates.to_pylist()],
        schema=SELECTION_SCHEMA,
    )


def start_ray(bindings: AppendBindings, config: ResolvedMultimodalSplitConfig) -> None:
    """Start the recipe runtime for processing or metadata-only publication."""
    ensure_ray_initialized(
        runtime_env_vars=bindings.storage_env_vars(config.input.input_path_prefix, config.input.mp4_index_uri)
    )
    configure_ray_data_progress(progress=config.execution.progress)
    configure_ray_data_eager_actor_autoscaling()
    configure_ray_data_stability(disable_high_memory_detector=True)


def process_sessions(scope: ProcessingScope, config: ResolvedMultimodalSplitConfig) -> None:
    """Checkpoint complete sessions after independently splitting their episode groups."""
    sessions = scope.read(num_cpus=config.execution.span_planner.num_cpus)
    outcomes = clip_dataset(plan_dataset(sessions, config), config)
    outcomes.context.shuffle_strategy = ShuffleStrategy.HASH_SHUFFLE
    results = outcomes.groupby("source_id").map_groups(assemble_session, batch_format="pyarrow")
    scope.write(results)


def discover_catalog(parent: lance.LanceDataset | None, *, table: str) -> pa.Table:
    """Select only sessions that owe at least one row to this catalog."""
    if parent is None:
        return pa.schema([SELECTION_SCHEMA.field("source_id")]).empty_table()
    count = {"episodes": "episode_count", "errors": "error_count"}[table]
    return parent.to_table(columns=["source_id"], filter=f"{count} > 0")


def process_catalog(
    scope: ProcessingScope, config: ResolvedMultimodalSplitConfig, *, parent: lance.LanceDataset | None
) -> None:
    """Checkpoint immutable parent metadata from a pinned canonical snapshot."""
    if parent is None:
        msg = "Catalog recovery requires canonical session results"
        raise ValueError(msg)
    results = scope.read().map_batches(
        cast("Any", read_session_results),
        batch_format="pyarrow",
        batch_size=None,
        fn_kwargs={
            "uri": parent.uri,
            "version": int(parent.version),
            "storage_profile": config.execution.storage_profile,
        },
    )
    scope.write(results)


def sync_catalogs(parent: lance.LanceDataset | None, config: ResolvedMultimodalSplitConfig) -> dict[str, AppendOutcome]:
    """Drain saved selections and catch both catalogs up to the pinned parent snapshot."""
    outcomes = {}
    for table in ("episodes", "errors"):
        appended = 0
        while True:
            outcome = run_append(
                resolve_bindings(config, table=table),
                partial(discover_catalog, parent, table=table),
                start_ray=partial(start_ray, config=config),
                process=partial(process_catalog, parent=parent, config=config),
            )
            appended += outcome.appended_rows
            # Resuming a saved selection defers discovery and reports an unknown remaining count.
            if outcome.attempt.remaining_items == 0:
                break
        outcomes[table] = attrs.evolve(outcome, appended_rows=appended)
    return outcomes


def session_summary(outcome: AppendOutcome) -> dict[str, Any]:
    """Summarize only the newly appended parent fragments."""
    summary = dict.fromkeys(
        (
            "episodes_planned",
            "episodes_dropped",
            "failures",
            "camera_clips_written",
            "clip_bytes",
            "sensor_clips_written",
            "sensor_clip_bytes",
        ),
        0,
    )
    before = {fragment.fragment_id for fragment in outcome.attempt.dataset.get_fragments()}
    appended = [fragment for fragment in outcome.dataset.get_fragments() if fragment.fragment_id not in before]
    categories: Counter[str] = Counter()
    if appended:
        columns = [
            "expected_episode_ids",
            "errors",
            "camera_clips_written",
            "camera_clip_bytes",
            "sensor_clips_written",
            "sensor_clip_bytes",
        ]
        for batch in outcome.dataset.scanner(columns=columns, fragments=appended).to_batches():
            for row in batch.to_pylist():
                summary["episodes_planned"] += len(row["expected_episode_ids"])
                summary["episodes_dropped"] += len(
                    {e["episode_id"] for e in row["errors"] if e["episode_id"] is not None}
                )
                summary["failures"] += len(row["errors"])
                categories.update(error["category"] for error in row["errors"])
                for key in ("camera_clips_written", "sensor_clips_written", "sensor_clip_bytes"):
                    summary[key] += row[key]
                summary["clip_bytes"] += row["camera_clip_bytes"]
    return {**summary, "failures_by_category": dict(categories)}


def run_config(config: ResolvedMultimodalSplitConfig) -> dict[str, Any]:
    """Publish canonical session results, then catch up their append-only catalogs."""
    started_at = monotonic()
    uri = table_uri(config, "session_results")
    parent = open_dataset(
        uri, storage_options=get_lance_storage_options(uri, profile_name=config.execution.storage_profile)
    )
    recovered = sync_catalogs(parent, config)
    outcome = run_append(
        resolve_bindings(config),
        partial(discover_sessions, config),
        start_ray=partial(start_ray, config=config),
        process=partial(process_sessions, config=config),
    )
    catalogs = sync_catalogs(outcome.dataset, config)
    summary = {
        **outcome.summary(),
        **session_summary(outcome),
        "cleanup_complete": outcome.cleanup_complete
        and all(result.cleanup_complete for result in (*recovered.values(), *catalogs.values())),
        "sessions": outcome.attempt.selection.num_rows,
        "sessions_completed": outcome.appended_rows,
        **{
            f"{name}_newly_published": catalogs[name].appended_rows + recovered[name].appended_rows for name in catalogs
        },
        "output_path": config.output.path,
        "episodes_lance_uri": config.output.episodes_lance_uri,
        "episodes_lance_version": int(catalogs["episodes"].dataset.version),
        "session_results_lance_uri": uri,
        "session_results_lance_version": int(outcome.dataset.version),
        "elapsed_seconds": monotonic() - started_at,
    }
    if summary["failures"]:
        logger.warning("Recorded {} terminal data failure(s) in errors.lance", summary["failures"])
    logger.info(
        "Multimodal split finished: elapsed={}, camera_bytes={}, summary={}",
        _format_elapsed(summary["elapsed_seconds"]),
        _format_bytes(summary["clip_bytes"]),
        json.dumps(summary, sort_keys=True),
    )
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


# Bytes per gibibyte, so the config's ``memory_gb`` maps to Ray's
# ``memory=`` (bytes) without a magic ``1024**3`` at the call site. This matches
# how the embeddings recipe converts its own per-worker reservation.
_BYTES_PER_GIB = 1024**3


def plan_dataset(
    session_table: pa.Table | ray.data.Dataset,
    config: ResolvedMultimodalSplitConfig,
) -> ray.data.Dataset:
    """Return a lazy Ray Data plan with one planning task per session."""
    sessions = (
        ray.data.from_arrow(session_table, override_num_blocks=session_table.num_rows)
        if isinstance(session_table, pa.Table)
        else session_table
    )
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
    """Stream episode groups into splitter actors that return assembled metadata."""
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


def main() -> None:
    """Run ``multimodal-split`` from a config file."""
    parser = argparse.ArgumentParser(description="Plan AV sessions and create complete multimodal episodes.")
    parser.add_argument("config", type=Path, help="Path to a multimodal-split config YAML file.")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Dotted config override.")
    args = parser.parse_args()
    summary = run_config(ResolvedMultimodalSplitConfig.resolve(args.config, overrides=args.overrides))
    print(json.dumps(summary, indent=2))  # noqa: T201 -- this is the command's output


if __name__ == "__main__":
    main()
