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

r"""Ray Data entry point for the Curator Next ``data-integrity`` recipe.

The only module in the recipe that imports Ray, so
``python -m cosmos_curator.next.recipes.data_integrity.session_cli --help`` stays Ray-free.

One stage, one commit. Each task takes one session, lists it and measures every
sensor in it, and every Lance write stays on the driver -- concurrent ``append_rows``
from many workers would race on create-or-append, which is a problem worth not
having.

Nothing a session hits fails the run before the commit. A session that could not be
listed or measured through comes back as an INCOMPLETE ``session.lance`` row saying
why; the driver commits what was measured and only then raises
:class:`IncompleteRunError`, so short coverage costs the run its exit status but not
its rows.

Usage::

    python -m cosmos_curator.next.recipes.data_integrity.pipeline config.yaml
"""

import argparse
import datetime
import pickle
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, cast

import ray
from loguru import logger
from ray.data import TaskPoolStrategy

if TYPE_CHECKING:
    import pyarrow as pa

from cosmos_curator.core.utils.storage_cli import get_lance_storage_options
from cosmos_curator.next.core.ray_runtime import (
    configure_ray_data_progress,
    configure_ray_data_stability,
    ensure_ray_initialized,
)
from cosmos_curator.next.recipes.data_integrity import processing, store, store_schema
from cosmos_curator.next.recipes.data_integrity.config import TOOL_NAME, DataIntegrityPipelineConfig
from cosmos_curator.next.recipes.data_integrity.sessions import expand_sessions, nested_sessions


class IncompleteRunError(RuntimeError):
    """A run committed everything it measured but did not cover all it was asked to.

    Raised *after* the commit, which is the whole point of it being an exception of its
    own: the measurements are durable and readable, and the nonzero exit says only that
    the coverage is short of the input. Re-running fills the gap.

    Its message has to stand alone, because ``pipeline_runtime`` replaces the run's JSON
    payload with the exception's text when a run raises.
    """


#: How many unmeasured session paths to name in that message before summarising the
#: rest. Enough to act on, few enough not to bury the counts above them.
_PATHS_NAMED: int = 5


def run_config(config: DataIntegrityPipelineConfig) -> dict[str, object]:
    """Measure every stream of every configured session and commit one run.

    Args:
        config: the resolved config.

    Returns:
        The run summary: ``run_id``, the session and sensor-input counts, how many
        sessions could not be listed or were not measured through, how many per-sensor
        and cross-sensor verdicts failed, and the store root.

    Raises:
        ValueError: if a configured ``container.index_uri`` cannot be opened, if
            the input expands to no sessions, or if nothing at all was measured. The
            first two are mistakes in the config, caught before anything is measured.
            The last means the run has no answer to record, and is only knowable once
            every session has been listed, so it is raised after the appends and
            before the commit -- leaving rows that no reader believes, which is the
            same outcome as any other run that does not reach its commit.
        IncompleteRunError: if some sessions could not be listed or measured through,
            while others were measured. Raised after the commit, so the measurements
            survive the nonzero exit.

    """
    root = config.output.store_root

    # Opened here only to fail early; the lookup is discarded because each worker opens
    # its own. Without this, the first worker to hit an unusable index raises mid-run,
    # and past the first batch that discards every session already measured.
    processing.open_mp4_indexes(config)

    sessions = expand_sessions(config.input, execution=config.execution)
    logger.info("data-integrity: {} session(s) to check", len(sessions))

    run_id = store.new_run_id()
    created_at = datetime.datetime.now(datetime.UTC)
    thresholds = config.checks.thresholds.to_thresholds()
    storage_options = get_lance_storage_options(
        root,
        s3_profile_name=config.execution.s3_profile_name,
        endpoint_url=config.execution.endpoint_url,
    )

    ensure_ray_initialized()
    configure_ray_data_progress(progress=config.execution.progress)
    # Widened past Ray's 30 minutes, and configurable, because the window has to fit
    # the slowest session an operator points this at rather than the slowest one seen
    # so far: a session's streams are measured in sequence, and neither how many it
    # holds nor how large they are is bounded. Losing the run to it is expensive --
    # the commit comes last, so a timeout discards every session already measured.
    configure_ray_data_stability(no_progress_timeout_s=config.execution.no_progress_timeout_s)

    num_sensor_inputs = 0
    failed_metrics = 0
    failed_session_metrics = 0
    unlisted: list[str] = []
    incomplete: list[str] = []
    for batch in _measured_batches(sessions, config, run_id=run_id, created_at=created_at):
        pending: dict[str, list[dict[str, object]]] = {}
        for record in batch:
            session_path = str(record["session_path"])
            # Not untrusted input: the payload was pickled by this run's own workers,
            # a few lines of Ray plumbing away. See processing.check_session for why the
            # rows cannot travel as typed Arrow columns.
            for dataset, rows in pickle.loads(record["rows"]).items():  # noqa: S301
                pending.setdefault(dataset, []).extend(rows)
            # Already logged in the worker, where the cause was live.
            if record["listing_failed"]:
                unlisted.append(session_path)
            elif record["incomplete"]:
                incomplete.append(session_path)
            measured = int(record["measured_sensor_inputs"])
            num_sensor_inputs += measured
            failed_metrics += int(record["failed_metrics"])
            failed_session_metrics += int(record["failed_session_metrics"])
            logger.info("session {}: {}/{} sensor input(s)", session_path, measured, record["expected_sensor_inputs"])
        for dataset, rows in pending.items():
            store.append_rows(rows, store.join(root, dataset), store_schema.DATASET_SCHEMAS[dataset], storage_options)
        logger.info("appended {} session(s), {} sensor input(s) so far", len(batch), num_sensor_inputs)

    if not num_sensor_inputs:
        raise ValueError(_nothing_measured(len(sessions), unlisted=len(unlisted), incomplete=len(incomplete)))

    # Last, and deliberately so: nothing appended above is visible to a reader until
    # this row lands. session_path is null because this run describes many sessions --
    # the per-sensor rows keep their own.
    store.commit_run(
        root,
        run_id=run_id,
        created_at=created_at,
        tool=TOOL_NAME,
        session_path=None,
        thresholds=thresholds,
        num_streams=num_sensor_inputs,
        storage_options=storage_options,
    )
    store.write_manifest(
        root,
        run_id=run_id,
        created_at=created_at,
        session_path=None,
        thresholds=thresholds,
        tool=TOOL_NAME,
        num_streams=num_sensor_inputs,
        s3_profile_name=config.execution.s3_profile_name,
        endpoint_url=config.execution.endpoint_url,
    )

    summary: dict[str, object] = {
        "run_id": run_id,
        "sessions": len(sessions),
        "sensor_inputs": num_sensor_inputs,
        "unlisted_sessions": len(unlisted),
        "incomplete_sessions": len(incomplete),
        "failed_metrics": failed_metrics,
        "failed_session_metrics": failed_session_metrics,
        "store_root": root,
    }
    logger.info(
        "committed run {} over {} sensor input(s) in {} session(s): {} incomplete, "
        "{} failed metric(s), {} failed session metric(s)",
        run_id,
        num_sensor_inputs,
        len(sessions),
        len(unlisted) + len(incomplete),
        failed_metrics,
        failed_session_metrics,
    )
    if unlisted or incomplete:
        raise IncompleteRunError(
            _incomplete_run(run_id, root, sensor_inputs=num_sensor_inputs, unlisted=unlisted, incomplete=incomplete)
        )
    return summary


def _nothing_measured(num_sessions: int, *, unlisted: int, incomplete: int) -> str:
    """Explain a run that reached its commit with nothing to commit.

    Every cause it hit, not the first one found: each asks a different thing of an
    operator, and this message is the whole diagnosis, since the run raises before its
    commit. The session rows say why each session was incomplete.
    """
    parts = [f"nothing measured across {num_sessions} session(s)"]
    if unlisted:
        parts.append(f"{unlisted} session(s) could not be listed (check the session paths and credentials)")
    if incomplete:
        parts.append(
            f"{incomplete} session(s) were incomplete: a sensor matched no file or several, or a read failed "
            "(check the source globs, credentials and endpoint)"
        )
    return "; ".join(parts)


def _named(paths: list[str]) -> str:
    named = ", ".join(paths[:_PATHS_NAMED])
    rest = f" (+{len(paths) - _PATHS_NAMED} more)" if len(paths) > _PATHS_NAMED else ""
    return named + rest


def _incomplete_run(run_id: str, root: str, *, sensor_inputs: int, unlisted: list[str], incomplete: list[str]) -> str:
    """Say what the run did record, and what it was asked for and did not."""
    parts = [f"run {run_id} committed {sensor_inputs} sensor input(s) to {root} but did not cover its whole input"]
    if unlisted:
        parts.append(f"{len(unlisted)} session(s) could not be listed: {_named(unlisted)}")
    if incomplete:
        parts.append(f"{len(incomplete)} session(s) were not measured through: {_named(incomplete)}")
    parts.append("the committed rows stand, and each session row says why; re-run to cover the rest")
    return "; ".join(parts)


def _measured_batches(
    sessions: tuple[str, ...],
    config: DataIntegrityPipelineConfig,
    *,
    run_id: str,
    created_at: datetime.datetime,
) -> Iterator[list[dict[str, Any]]]:
    """Measure every session, yielding finished ones to the driver a batch at a time.

    Batching bounds what the driver holds: row payloads cross it a batch at a time
    rather than a run at a time. Each task takes Ray's default single CPU, since the
    engine decodes one stream at a time and a session's streams are measured in
    sequence, and ``session_concurrency`` caps how many sessions are in flight.

    One task per session rather than per stream, because a whole session in one worker is
    what a cross-sensor check needs and what a per-stream task cannot offer. Load stays
    even without a finer record: a rig carries the same sensor suite between sessions, so
    stream counts are similar, and Ray hands the next session to whichever worker frees up.
    """
    # Dicts because from_items on bare strings names the column "item"; from_items also
    # spreads the sessions across blocks on its own. Each carries the run's sessions
    # nested under it, whose files it leaves to them.
    nested = nested_sessions(sessions)
    records = [{"session_path": path, "nested": list(nested.get(path, ()))} for path in sessions]
    measured: ray.data.Dataset = ray.data.from_items(records).map(
        cast("Any", processing.check_session),
        fn_kwargs={"config": config, "run_id": run_id, "created_at": created_at},
        compute=TaskPoolStrategy(size=config.execution.session_concurrency),
    )
    for batch in measured.iter_batches(
        batch_size=config.execution.append_batch_size,
        batch_format="pyarrow",
    ):
        # ``batch_format="pyarrow"`` yields tables; the annotation Ray gives
        # ``iter_batches`` is the union of every format it can produce.
        yield cast("pa.Table", batch).to_pylist()


def main(argv: Sequence[str] | None = None) -> int:
    """Run from a JSON/YAML config path.

    Mirrors ``pipeline_runtime``'s exit contract rather than the ``di`` tool's: findings
    never reach the exit status, so a run that covered its input exits 0 however many
    streams failed their thresholds. Nonzero means the run either could not do its job
    or could not finish it, both of which surface here as an exception.
    """
    parser = argparse.ArgumentParser(description="Curator Next data-integrity pipeline")
    parser.add_argument("config", help="Path to a JSON/YAML data-integrity config.")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="Small resolved-config override in dotted PATH=VALUE form.",
    )
    args = parser.parse_args(argv)
    run_config(DataIntegrityPipelineConfig.resolve(args.config, overrides=args.overrides))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
