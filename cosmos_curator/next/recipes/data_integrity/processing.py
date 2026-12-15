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

"""What the Ray Data stage runs: measure one whole session.

Deliberately Ray-free -- :func:`check_session` takes and returns plain dicts, so it
is testable by calling it, and :mod:`.pipeline` is the only module that knows about
Ray.

The session is the unit because a session is what a check is about: the cross-sensor
metrics need every sensor of a session in one worker.

Nothing here raises over a session. A session that could not be listed, had a sensor
with no file or two, or kept failing to read is recorded as an INCOMPLETE
``session.lance`` row saying why, and the driver commits what *was* measured before
reporting the gap. Transient transport failures are retried, a whole session at a time,
by :func:`~.session_runner.measure_session` before that verdict is reached.

The one failure that does raise is a configured ``container.index_uri`` that cannot be
opened (:func:`open_mp4_indexes`), because it says something about the run rather than
about any session. :func:`~.pipeline.run_config` opens the manifests on the driver before
any session is listed, so a run that names an unusable one fails before it measures
anything.
"""

import datetime
import functools
import pickle
from collections.abc import Mapping
from typing import cast

from loguru import logger

from cosmos_curator.core.utils.storage.storage_client import StorageStat
from cosmos_curator.next.recipes.data_integrity import store
from cosmos_curator.next.recipes.data_integrity.config import ResolvedDataIntegrityConfig
from cosmos_curator.next.recipes.data_integrity.session_runner import (
    SessionInputs,
    SessionResult,
    measure_session,
    plan_session,
    sensor_selector,
)
from cosmos_curator.next.recipes.mp4_index.index_lookup import Mp4IndexLookup
from cosmos_curator.sensors.data_integrity.evaluation import EvaluationStatus


def result_rows(
    result: SessionResult,
    *,
    config: ResolvedDataIntegrityConfig,
    run_id: str,
    created_at: datetime.datetime,
    storage_stats: Mapping[str, StorageStat] | None = None,
) -> dict[str, list[dict[str, object]]]:
    """Turn one session's result into its store rows, by store-relative dataset name.

    Built in the worker rather than on the driver: the provenance ``HEAD`` belongs where
    the file is already being opened, and rows that arrive already stamped leave the
    driver a plain appender.
    """
    return store.session_rows(
        result.session_path,
        files=result.inputs.files,
        selectors={name: sensor_selector(config, name) for name in result.inputs.files},
        num_expected_sensor_inputs=result.num_expected_sensor_inputs,
        unresolved=result.inputs.unresolved,
        measurements=result.measurements,
        judgment=result.judgment,
        error=result.error,
        thresholds=config.checks.thresholds.to_thresholds(),
        run_id=run_id,
        created_at=created_at,
        storage_stats=storage_stats,
        s3_profile_name=config.execution.s3_profile_name,
        endpoint_url=config.execution.endpoint_url,
    )


@functools.cache
def _mp4_lookup_index_open(
    manifest_uri: str,
    *,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> Mp4IndexLookup | None:
    return Mp4IndexLookup.open(manifest_uri, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)


def open_mp4_indexes(config: ResolvedDataIntegrityConfig) -> dict[str, Mp4IndexLookup]:
    """Open every mp4-index manifest the sensors name, keyed by ``container.index_uri``.

    The one place the driver and the workers both open them, so the two cannot disagree
    about which manifests are usable.

    Raises:
        ValueError: if a configured manifest holds no dataset or cannot be read. An index
            is optional to configure and not optional to honour: falling back would leave
            one run holding streams timed two ways.

    """
    lookups: dict[str, Mp4IndexLookup] = {}
    for uri in config.index_uris():
        try:
            lookup = _mp4_lookup_index_open(
                uri,
                s3_profile_name=config.execution.s3_profile_name,
                endpoint_url=config.execution.endpoint_url,
            )
        # Wide because a manifest fails to open in more ways than are worth enumerating;
        # re-raised so the message names the setting that caused it.
        except Exception as exc:
            logger.opt(exception=True).debug("data-integrity mp4 index unusable at {}", uri)
            msg = f"container.index_uri {uri} could not be read: {exc}"
            raise ValueError(msg) from exc
        if lookup is None:
            msg = (
                f"container.index_uri {uri} holds no mp4-index manifest; build it with the "
                f"mp4-index recipe, or unset container.index_uri and add edited_pts_ns to "
                f"container.timestamp_fields to read the videos directly"
            )
            raise ValueError(msg)
        lookups[uri] = lookup
    return lookups


def check_session(
    record: dict[str, object],
    *,
    config: ResolvedDataIntegrityConfig,
    run_id: str,
    created_at: datetime.datetime,
) -> dict[str, object]:
    """List one session and measure it, in one task.

    Nothing the session itself can do raises: it always produces a record, whether it
    could not be listed, was not measured through, or was.

    Args:
        record: ``{"session_path": ..., "nested": [...]}``, as the driver seeded it;
            ``nested`` names the run's other sessions that lie under this one.
        config: the resolved config.
        run_id: the id every row of this invocation shares.
        created_at: the timestamp every row of this invocation shares.

    Raises:
        ValueError: if a configured ``container.index_uri`` cannot be opened -- the only
            thing this function raises. See :func:`open_mp4_indexes`.

    Returns:
        The session's flat columns -- its path, how many sensor inputs it needed and how
        many were measured, why it is incomplete (empty when it is not), whether it could
        not be listed, and how many per-sensor and cross-sensor verdicts failed -- plus
        ``rows``, the pickled dataset-name-to-rows mapping for the whole session.
        ``rows`` is opaque because the store keeps one Lance dataset per metric, each
        with its own schema, so the rows do not share an Arrow type.

    """
    session_path = str(record["session_path"])
    # Opened before the listing, since an unusable index ends the run and a listing
    # done first would be wasted.
    index_lookups = open_mp4_indexes(config)
    try:
        inputs = plan_session(
            session_path,
            config,
            endpoint_url=config.execution.endpoint_url,
            nested=tuple(cast("list[str]", record.get("nested") or [])),
        )
    # Wide on purpose. A listing fails as a stale path, a missing bucket, a denied
    # prefix or an expired token, and here they all mean one thing: this session went
    # unmeasured. Raising instead would abort the whole dataset.
    except Exception as exc:  # noqa: BLE001 - see above
        logger.opt(exception=True).debug("data-integrity listing failed for {}", session_path)
        logger.warning("session {} could not be listed: {}", session_path, exc)
        result = SessionResult(
            session_path=session_path,
            inputs=SessionInputs(files={}),
            num_expected_sensor_inputs=len(config.sensors),
            error=f"could not be listed: {exc}",
        )
        rows = result_rows(result, config=config, run_id=run_id, created_at=created_at)
        return _session_record(result, listing_failed=True, rows=rows)

    result = measure_session(
        session_path,
        inputs,
        config,
        endpoint_url=config.execution.endpoint_url,
        index_lookups=index_lookups,
    )
    if result.error is not None:
        logger.warning("session {} is incomplete: {}", session_path, result.error)
    return _session_record(result, rows=result_rows(result, config=config, run_id=run_id, created_at=created_at))


def _session_record(
    result: SessionResult,
    *,
    rows: dict[str, list[dict[str, object]]],
    listing_failed: bool = False,
) -> dict[str, object]:
    """Build the record :func:`check_session` returns, with every column always present.

    One constructor because every column has to hold one Arrow type across every block:
    the driver's ``iter_batches`` concatenates blocks, and a column that is null in one
    and a string in another has no common type. Hence ``incomplete`` defaulting to ``""``.
    """
    judgment = result.judgment
    failed = (
        0
        if judgment is None
        else sum(
            verdict.status is EvaluationStatus.FAIL
            for by_metric in judgment.sensors.values()
            for verdict in by_metric.values()
        )
    )
    failed_session = (
        0
        if judgment is None
        else sum(
            verdict.status is EvaluationStatus.FAIL
            for by_metric in judgment.groups.values()
            for verdict in by_metric.values()
        )
    )
    return {
        "session_path": result.session_path,
        "expected_sensor_inputs": result.num_expected_sensor_inputs,
        "measured_sensor_inputs": result.num_measured_sensor_inputs,
        "incomplete": result.error or "",
        "listing_failed": listing_failed,
        "failed_metrics": failed,
        "failed_session_metrics": failed_session,
        "rows": pickle.dumps(rows),
    }
