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

"""Durable Lance store for data-integrity measurements and evaluations.

Writes what a run learned so it never has to be learned again: the facts go into
per-metric datasets, the verdicts into ``evaluation.lance``, every measured sensor
input into ``stream.lance``, and every session -- including one that could not be
measured through, with why -- into ``session.lance``. Tightening a threshold later
re-judges the stored facts (see :mod:`.reevaluate`) instead of re-reading a single
byte of source data.

Datasets are **append-only**. A re-run adds rows rather than replacing them, so the
history stays auditable; readers that want current state ask for the newest row per
key, which every ``read_*`` function here does by default. The keys are
``stream_id`` for streams and metrics, and ``(stream_id, metric_name, policy_id)``
for evaluations, ordered by ``created_at`` then ``run_id`` -- the tie-break matters
because every row one invocation writes shares a timestamp, so timestamps alone
give no total order.

A run spans several datasets, so it needs a commit point: ``run.lance`` gets its row
only once every other write has landed, and readers ignore rows from runs that never
got that far. A write killed halfway therefore leaves rows that are present but not
believed, instead of a half-finished run passing itself off as the newest state.

The full schema rationale lives in
``docs/curator/design/data-integrity-store-schema.md``.

Imported lazily, only when ``output.store_root`` is set, so a run that persists nothing
never pays for ``lance`` / ``pyarrow``.
"""

import collections
import datetime
import hashlib
import json
import pathlib
import uuid
from collections.abc import Mapping
from typing import Any, cast

import attrs
import lance  # type: ignore[import-untyped]
import pyarrow as pa  # type: ignore[import-untyped]

from cosmos_curator.core.utils.storage.s3_client import is_s3path
from cosmos_curator.core.utils.storage.storage_client import StorageStat
from cosmos_curator.core.utils.storage.storage_utils import is_remote_path
from cosmos_curator.core.utils.storage_cli import get_lance_storage_options
from cosmos_curator.next.recipes.data_integrity import storage_io, store_schema
from cosmos_curator.sensors.data_integrity import identity
from cosmos_curator.sensors.data_integrity.evaluation import EvaluationResult, EvaluationStatus
from cosmos_curator.sensors.data_integrity.instruments import (
    INSTRUMENTS,
    SESSION_INSTRUMENTS,
    InstrumentSpec,
    Thresholds,
    instrument,
    instrument_versions,
)
from cosmos_curator.sensors.data_integrity.results import (
    GroupMeasurements,
    NotMeasured,
    Outcome,
    OverallStatus,
    SensorMeasurements,
    SessionJudgment,
    SessionMeasurements,
    SessionTimestampSource,
)

#: Newest-first ordering applied before de-duplication. ``run_id`` is a UUID so its
#: descending order is arbitrary -- but it is deterministic, which is the point: two
#: readers resolving the same data must land on the same row.
_ORDER_COLUMNS = ("created_at", "run_id")


@attrs.define(frozen=True)
class ContentIdentity:
    """What the bytes behind a source looked like when we measured them.

    The staleness signal neither ``instrument_version`` nor the dataset schema can
    see: unchanged code, replaced data. See
    :class:`~cosmos_curator.core.utils.storage.storage_client.StorageStat` for why the
    ETag is a change token rather than a checksum.
    """

    etag: str | None = None
    size_bytes: int | None = None
    last_modified: datetime.datetime | None = None


def new_run_id() -> str:
    """Mint the id shared by every row one invocation writes."""
    return uuid.uuid4().hex


def thresholds_json(thresholds: Thresholds) -> str:
    """Serialise a policy so a stored verdict explains itself without a lookup."""
    return json.dumps(attrs.asdict(thresholds), sort_keys=True)


def policy_id(thresholds: Thresholds) -> str:
    """Derive a stable id for one policy: identical thresholds collide on purpose.

    Re-running under the same policy should land on the same ``policy_id`` so the
    rows supersede each other, while a genuinely different policy opens a new
    generation of verdicts alongside the old ones.
    """
    digest = hashlib.sha256(thresholds_json(thresholds).encode()).hexdigest()
    return f"p_{digest[:16]}"


def join(root: str, name: str) -> str:
    """Join a store-relative name onto the root, for local paths and URIs alike."""
    return f"{root.rstrip('/')}/{name}"


def utc_now() -> datetime.datetime:
    """Return the current UTC time, for stamping a run's rows."""
    return datetime.datetime.now(datetime.UTC)


def content_identity(
    source: str,
    *,
    stat: StorageStat | None = None,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> ContentIdentity:
    """Resolve the content identity of one source, best-effort.

    Cloud sources go through the same single ``HEAD`` that the progress display
    issues; local files through one ``stat``. Anything unreadable yields an empty
    identity rather than raising -- a store write must not fail over provenance.

    ``stat`` short-circuits the remote lookup with a response the caller already has,
    which is how the session CLI keeps the total at one ``HEAD`` per stream. ``None``
    is not such a response -- it is what a failed lookup returns -- so it falls through
    to a fresh attempt rather than being recorded as fact.
    """
    if is_remote_path(source):
        resolved = (
            stat
            if stat is not None
            else storage_io.object_stat(
                source,
                s3_profile_name=s3_profile_name,
                endpoint_url=endpoint_url,
            )
        )
        if resolved is None:
            return ContentIdentity()
        return ContentIdentity(etag=resolved.etag, size_bytes=resolved.size_bytes, last_modified=resolved.last_modified)
    try:
        info = pathlib.Path(source).stat()
    except OSError:
        return ContentIdentity()
    return ContentIdentity(
        size_bytes=info.st_size,
        last_modified=datetime.datetime.fromtimestamp(info.st_mtime, tz=datetime.UTC),
    )


def stream_key(source: str, *, selector_type: str, selector_value: str, sensor_name: str | None) -> str:
    """Derive the dedup key of one sensor input: its file, the stream inside it, and the sensor it was read as.

    One function so the ``stream.lance`` row and the metric / evaluation rows that
    reference it cannot disagree about what the key is.
    """
    return identity.stream_id(
        source, selector_type=selector_type, selector_value=selector_value, sensor_name=sensor_name
    )


def session_key(session_path: str) -> str:
    """Derive the dedup key of one session.

    :func:`identity.session_id` is optional-valued only to carry the "there is no
    session" case; given a path there is always an id, and every caller here has one.
    """
    return cast("str", identity.session_id(session_path))


def stream_row(  # noqa: PLR0913 -- one argument per fact the row records
    sensor: SensorMeasurements,
    *,
    source: str,
    selector: tuple[str, str],
    stream_id: str,
    run_id: str,
    created_at: datetime.datetime,
    session_path: str | None,
    content: ContentIdentity,
) -> dict[str, object]:
    """Build the ``stream.lance`` row for one measured sensor input."""
    return {
        "stream_id": stream_id,
        "run_id": run_id,
        "created_at": created_at,
        "session_id": identity.session_id(session_path),
        "session_path": session_path,
        "locator_namespace": identity.locator_namespace(source),
        "source": source,
        "relative_key": identity.relative_key(session_path, source),
        "selector_type": selector[0],
        "selector_value": selector[1],
        "sensor_name": sensor.sensor_name,
        "content_etag": content.etag,
        "content_size_bytes": content.size_bytes,
        "content_last_modified": content.last_modified,
        "codec_name": sensor.codec_name,
        "has_bframes": sensor.has_bframes,
        "num_samples": sensor.num_samples,
        "start_ns": sensor.start_ns,
        "end_ns": sensor.end_ns,
        "expected_hz": sensor.expected_hz,
        "expected_hz_source": sensor.expected_hz_source.value,
        "timestamp_source": sensor.timestamp_source.value,
        "timestamp_field": sensor.time_axis.field,
        "clock": sensor.clock,
        "compared_clock": sensor.compared_clock,
        "compared_start_ns": sensor.compared_start_ns,
        "compared_end_ns": sensor.compared_end_ns,
    }


def _metric_columns(spec: InstrumentSpec, outcome: Outcome) -> dict[str, object]:
    """Project an outcome onto a metric row: ``is_defined`` and the measured fields, all null when not measured.

    A metric that did not run is stored as ``is_defined = null`` with every metric
    column null -- deliberately a row rather than an absence, so "we considered this
    metric and it could not run" stays distinguishable from "this metric was not part of
    the run".
    """
    if isinstance(outcome, NotMeasured):
        return {"is_defined": None, **dict.fromkeys(spec.field_names)}
    return {"is_defined": outcome.is_defined, **spec.to_row(outcome)}


def measurement_row(  # noqa: PLR0913 -- a metric row is its identity prefix, all independent
    spec: InstrumentSpec,
    outcome: Outcome,
    *,
    stream_id: str,
    source: str,
    run_id: str,
    created_at: datetime.datetime,
    session_path: str | None,
) -> dict[str, object]:
    """Build one metric dataset's row, including the "never ran" shape."""
    return {
        "stream_id": stream_id,
        "run_id": run_id,
        "created_at": created_at,
        "session_path": session_path,
        "source": source,
        "instrument_version": spec.version,
        **_metric_columns(spec, outcome),
    }


def _verdict_columns(  # noqa: PLR0913 -- a verdict row is many independent provenance fields
    spec: InstrumentSpec,
    verdict: EvaluationResult[Any],
    *,
    run_id: str,
    measurement_run_id: str,
    created_at: datetime.datetime,
    session_path: str | None,
    thresholds: Thresholds,
    instrument_version: int | None,
) -> dict[str, object]:
    """Build every column a verdict row carries apart from what it is a verdict *about*.

    ``margin`` and ``threshold`` are null together on a SKIPPED verdict, which is what
    makes it structurally impossible to store a verdict for something never judged.
    """
    return {
        "run_id": run_id,
        "measurement_run_id": measurement_run_id,
        "policy_id": policy_id(thresholds),
        "thresholds_json": thresholds_json(thresholds),
        "created_at": created_at,
        "session_path": session_path,
        "metric_name": spec.name,
        "check_status": verdict.status.value,
        "margin": None if verdict.margin is None else float(verdict.margin),
        "threshold": None if verdict.threshold is None else float(verdict.threshold),
        "reason": verdict.reason,
        "instrument_version": spec.version if instrument_version is None else instrument_version,
    }


def build_evaluation_row(  # noqa: PLR0913 -- a verdict row is many independent provenance fields
    spec: InstrumentSpec,
    verdict: EvaluationResult[Any],
    *,
    stream_id: str,
    source: str,
    run_id: str,
    measurement_run_id: str,
    created_at: datetime.datetime,
    session_path: str | None,
    thresholds: Thresholds,
    instrument_version: int | None = None,
) -> dict[str, object]:
    """Build one ``evaluation.lance`` row.

    ``instrument_version`` records which measuring code produced the *input*, so
    re-evaluation must pass the version off the stored measurement rather than let it
    default to the registry's current one -- a re-judge does not re-measure.
    """
    return {
        "stream_id": stream_id,
        "source": source,
        **_verdict_columns(
            spec,
            verdict,
            run_id=run_id,
            measurement_run_id=measurement_run_id,
            created_at=created_at,
            session_path=session_path,
            thresholds=thresholds,
            instrument_version=instrument_version,
        ),
    }


def session_row(  # noqa: PLR0913 -- one argument per fact the row records
    *,
    session_id: str,
    run_id: str,
    created_at: datetime.datetime,
    session_path: str,
    num_expected_sensor_inputs: int,
    num_measured_sensor_inputs: int,
    unresolved: Mapping[str, str] | None = None,
    timestamp_source: SessionTimestampSource | None = None,
    error: str | None = None,
) -> dict[str, object]:
    """Build the ``session.lance`` row for one session, measured through or not.

    ``error`` set says why the session was not measured: it could not be listed, a sensor
    was unresolved, or a read failed. It then has no rows in any other dataset, but is
    still a row, because one bad session in a large manifest is a finding about the input.
    """
    unresolved = unresolved or {}
    return {
        "session_id": session_id,
        "run_id": run_id,
        "created_at": created_at,
        "session_path": session_path,
        "locator_namespace": identity.locator_namespace(session_path),
        "num_expected_sensor_inputs": num_expected_sensor_inputs,
        "num_measured_sensor_inputs": num_measured_sensor_inputs,
        "unresolved_sensor_names": list(unresolved),
        "unresolved_reasons": list(unresolved.values()),
        "timestamp_source": None if timestamp_source is None else timestamp_source.value,
        "error": error,
    }


def session_measurement_row(  # noqa: PLR0913 -- a metric row is its identity prefix, all independent
    spec: InstrumentSpec,
    outcome: Outcome,
    *,
    group: GroupMeasurements,
    session_id: str,
    run_id: str,
    created_at: datetime.datetime,
    session_path: str,
) -> dict[str, object]:
    """Build one session-grain metric dataset's row for one cross-sensor group.

    The same "never ran" shape as :func:`measurement_row`. Both session metrics reach it
    whenever their sensors were not all on one sensor clock, and the null columns are the
    point: a stored zero spread would be re-judged into a pass. ``timestamp_source`` says
    which cause it was.
    """
    return {
        "session_id": session_id,
        "run_id": run_id,
        "created_at": created_at,
        "session_path": session_path,
        "group_name": group.name,
        "sensor_names": list(group.sensors),
        "timestamp_source": None if group.timestamp_source is None else group.timestamp_source.value,
        "clock": group.clock,
        "instrument_version": spec.version,
        **_metric_columns(spec, outcome),
    }


def build_session_evaluation_row(  # noqa: PLR0913 -- a verdict row is many independent provenance fields
    spec: InstrumentSpec,
    verdict: EvaluationResult[Any],
    *,
    group_name: str,
    session_id: str,
    run_id: str,
    measurement_run_id: str,
    created_at: datetime.datetime,
    session_path: str,
    thresholds: Thresholds,
    instrument_version: int | None = None,
) -> dict[str, object]:
    """Build one ``session_evaluation.lance`` row: :func:`build_evaluation_row` keyed by session and group."""
    return {
        "session_id": session_id,
        "group_name": group_name,
        **_verdict_columns(
            spec,
            verdict,
            run_id=run_id,
            measurement_run_id=measurement_run_id,
            created_at=created_at,
            session_path=session_path,
            thresholds=thresholds,
            instrument_version=instrument_version,
        ),
    }


def session_rows(  # noqa: PLR0913 -- a session's rows need its outcome and its provenance, all independent
    session_path: str,
    *,
    files: Mapping[str, str],
    selectors: Mapping[str, tuple[str, str]],
    num_expected_sensor_inputs: int,
    unresolved: Mapping[str, str],
    measurements: SessionMeasurements | None,
    judgment: SessionJudgment | None,
    error: str | None,
    thresholds: Thresholds,
    run_id: str,
    created_at: datetime.datetime,
    storage_stats: Mapping[str, StorageStat] | None = None,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> dict[str, list[dict[str, object]]]:
    """Turn one session's outcome into every store row it produces, by store-relative dataset name.

    The one row builder both executors use, so ``di`` and the pipeline write identical rows.

    Args:
        session_path: the session.
        files: by sensor name, the file each measured sensor read.
        selectors: by sensor name, ``(selector_type, selector_value)`` naming the stream inside its file.
        num_expected_sensor_inputs: how many sensors the plan needs.
        unresolved: by sensor name, why a sensor had no file.
        measurements: what was measured; ``None`` when the session was not measured through.
        judgment: the verdicts over ``measurements``.
        error: why ``measurements`` is ``None``.
        thresholds: the policy ``judgment`` was produced under.
        run_id: the id every row of this invocation shares.
        created_at: the timestamp every row of this invocation shares.
        storage_stats: ``HEAD`` responses the caller already has, by source.
        s3_profile_name: AWS profile for resolving content identity.
        endpoint_url: S3 endpoint override.

    """
    key = session_key(session_path)
    rows: dict[str, list[dict[str, object]]] = collections.defaultdict(list)
    rows[store_schema.SESSION_DATASET].append(
        session_row(
            session_id=key,
            run_id=run_id,
            created_at=created_at,
            session_path=session_path,
            num_expected_sensor_inputs=num_expected_sensor_inputs,
            num_measured_sensor_inputs=0 if measurements is None else len(measurements.sensors),
            unresolved=unresolved,
            timestamp_source=None if measurements is None else measurements.timestamp_source,
            error=error,
        )
    )
    if measurements is None or judgment is None:
        return dict(rows)
    known = dict(storage_stats or {})
    for name, sensor in measurements.sensors.items():
        source = files[name]
        stream_id = stream_key(
            source, selector_type=selectors[name][0], selector_value=selectors[name][1], sensor_name=name
        )
        content = content_identity(
            source, stat=known.get(source), s3_profile_name=s3_profile_name, endpoint_url=endpoint_url
        )
        rows[store_schema.STREAM_DATASET].append(
            stream_row(
                sensor,
                source=source,
                selector=selectors[name],
                stream_id=stream_id,
                run_id=run_id,
                created_at=created_at,
                session_path=session_path,
                content=content,
            )
        )
        identity_columns = {"stream_id": stream_id, "source": source, "run_id": run_id, "created_at": created_at}
        for metric, outcome in sensor.outcomes.items():
            spec = instrument(metric)
            rows[store_schema.metric_dataset_path(metric)].append(
                measurement_row(spec, outcome, session_path=session_path, **identity_columns)  # type: ignore[arg-type]
            )
            rows[store_schema.EVALUATION_DATASET].append(
                build_evaluation_row(
                    spec,
                    judgment.sensors[name][metric],
                    measurement_run_id=run_id,
                    session_path=session_path,
                    thresholds=thresholds,
                    **identity_columns,  # type: ignore[arg-type]
                )
            )
    for group in measurements.groups.values():
        for metric, outcome in group.outcomes.items():
            spec = instrument(metric)
            rows[store_schema.session_metric_dataset_path(metric)].append(
                session_measurement_row(
                    spec,
                    outcome,
                    group=group,
                    session_id=key,
                    run_id=run_id,
                    created_at=created_at,
                    session_path=session_path,
                )
            )
            rows[store_schema.SESSION_EVALUATION_DATASET].append(
                build_session_evaluation_row(
                    spec,
                    judgment.groups[group.name][metric],
                    group_name=group.name,
                    session_id=key,
                    run_id=run_id,
                    measurement_run_id=run_id,
                    created_at=created_at,
                    session_path=session_path,
                    thresholds=thresholds,
                )
            )
    return dict(rows)


def _ensure_local_parent(uri: str) -> None:
    """Create the parent directory of a local dataset path; a no-op for remote URIs."""
    if not is_remote_path(uri):
        pathlib.Path(uri).parent.mkdir(parents=True, exist_ok=True)


def _dataset_exists(uri: str, storage_options: dict[str, str] | None) -> bool:
    try:
        lance.dataset(uri, storage_options=storage_options)
    except (ValueError, FileNotFoundError):
        return False
    return True


def append_rows(
    rows: list[dict[str, object]], uri: str, schema: pa.Schema, storage_options: dict[str, str] | None
) -> None:
    """Append ``rows`` to a Lance dataset, creating it on first write.

    The mode is chosen rather than always passing ``append`` because Lance logs a
    warning when asked to append to a dataset that does not exist yet -- true of
    every first run, which is not something to warn about.
    """
    if not rows:
        return
    _ensure_local_parent(uri)
    table = pa.Table.from_pylist(rows, schema=schema)
    mode = "append" if _dataset_exists(uri, storage_options) else "create"
    lance.write_dataset(table, uri, mode=mode, storage_options=storage_options)


def commit_run(  # noqa: PLR0913 -- a commit records the run it closes, which is many facts
    root: str,
    *,
    run_id: str,
    created_at: datetime.datetime,
    tool: str,
    session_path: str | None,
    thresholds: Thresholds,
    num_streams: int | None,
    storage_options: dict[str, str] | None,
) -> None:
    """Mark ``run_id`` finished by appending its row to ``run.lance``.

    The store's commit point, and the reason it has one: a write touches several
    datasets in sequence, so a process that dies partway through leaves a newer
    ``run_id`` that "latest per key" would otherwise hand back as current state.
    Every ``read_*`` here ignores rows whose run never reached this function, which
    turns a torn write into rows that are merely present rather than believed.

    Must therefore be the last write of a run.
    """
    row: dict[str, object] = {
        "run_id": run_id,
        "created_at": created_at,
        "committed_at": utc_now(),
        "tool": tool,
        "session_path": session_path,
        "policy_id": policy_id(thresholds),
        "num_streams": num_streams,
        "store_schema_version": store_schema.STORE_SCHEMA_VERSION,
    }
    append_rows([row], join(root, store_schema.RUN_DATASET), store_schema.RUN_SCHEMA, storage_options)


def completed_runs(
    root: str,
    *,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
    storage_options: dict[str, str] | None = None,
) -> frozenset[str]:
    """Read the ids of every run that finished writing.

    A store with no ``run.lance`` has no finished runs, so it reads as empty rather
    than as "assume everything is fine": the case that produces it is a first run
    that died mid-write, which is exactly the state this is here to catch.
    """
    if storage_options is None:
        storage_options = get_lance_storage_options(root, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)
    uri = join(root, store_schema.RUN_DATASET)
    if not _dataset_exists(uri, storage_options):
        return frozenset()
    table = lance.dataset(uri, storage_options=storage_options).to_table(columns=["run_id"])
    return frozenset(str(value) for value in table.column("run_id").to_pylist())


def write_run(  # noqa: PLR0913 -- a run's provenance is genuinely many independent facts
    root: str,
    rows: Mapping[str, list[dict[str, object]]],
    *,
    session_path: str | None,
    thresholds: Thresholds,
    tool: str,
    run_id: str,
    created_at: datetime.datetime,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> str:
    """Append one run's rows, from :func:`session_rows`, to the store at ``root``, then commit it.

    The datasets are written first and the run is committed to ``run.lance`` last, so
    a write that dies partway through leaves rows that no reader will believe (see
    :func:`commit_run`). ``manifest.json`` follows the commit: it is a convenience for
    a human reading the directory, not part of the contract.

    Args:
        root: local directory or ``s3://`` prefix holding the store. Created on first write.
        rows: store-relative dataset name to rows, every one stamped with ``run_id``.
        session_path: the session the rows describe, or ``None`` for a run over many.
        thresholds: the policy the verdicts were produced under.
        tool: which entry point wrote this run, recorded in the manifest.
        run_id: id shared by every row in ``rows``.
        created_at: timestamp shared by every row in ``rows``.
        s3_profile_name: AWS profile for an ``s3://`` store.
        endpoint_url: S3 endpoint override for S3-compatible stores.

    Returns:
        The ``run_id`` every row was written under.

    """
    storage_options = get_lance_storage_options(root, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)
    for dataset, dataset_rows in rows.items():
        append_rows(dataset_rows, join(root, dataset), store_schema.DATASET_SCHEMAS[dataset], storage_options)
    num_streams = len(rows.get(store_schema.STREAM_DATASET, []))
    # Last, and deliberately so: until this lands, nothing written above is visible to
    # a reader. See commit_run.
    commit_run(
        root,
        run_id=run_id,
        created_at=created_at,
        tool=tool,
        session_path=session_path,
        thresholds=thresholds,
        num_streams=num_streams,
        storage_options=storage_options,
    )
    write_manifest(
        root,
        run_id=run_id,
        created_at=created_at,
        session_path=session_path,
        thresholds=thresholds,
        tool=tool,
        num_streams=num_streams,
        s3_profile_name=s3_profile_name,
        endpoint_url=endpoint_url,
    )
    return run_id


def write_manifest(  # noqa: PLR0913 -- a manifest records many provenance fields
    root: str,
    *,
    run_id: str,
    created_at: datetime.datetime,
    session_path: str | None,
    thresholds: Thresholds,
    tool: str,
    num_streams: int,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> dict[str, object]:
    """Write ``manifest.json`` for the run that just finished, and return it.

    Unlike the datasets, the manifest is a single overwritten document: it describes
    the *most recent* run, and per-run provenance lives in the rows themselves
    (``run_id`` on every one of them).

    Two kinds of field, and the difference matters to a reader:

    * ``run_id``, ``created_at``, ``tool``, ``session_path``, ``num_streams`` and the
      policy fields describe **this run**.
    * ``store_schema_version``, ``datasets`` and ``instruments`` describe **the layout
      and registry of the build that wrote it** -- every dataset this store's schema
      defines and every metric it knows, not the subset whose rows this run happened
      to produce. A run whose only stream failed to open writes no measurement rows at
      all, and still lists ``measurements``; a ``di-reevaluate`` run writes no stream
      rows at all, and still lists ``stream.lance``.

    That is the useful way round, because the manifest is overwritten rather than
    appended: a store that one build filled and an older build then wrote to would
    otherwise end up with a manifest denying the ``session.lance`` sitting beside it.
    A reader asking what a *particular* run wrote has ``run_id`` and the rows.
    """
    manifest: dict[str, object] = {
        "store_schema_version": store_schema.STORE_SCHEMA_VERSION,
        "run_id": run_id,
        "created_at": created_at.isoformat(),
        "tool": tool,
        "session_path": session_path,
        "num_streams": num_streams,
        "policy_id": policy_id(thresholds),
        "thresholds_json": thresholds_json(thresholds),
        "instruments": instrument_versions(),
        "datasets": {
            "stream": store_schema.STREAM_DATASET,
            "evaluation": store_schema.EVALUATION_DATASET,
            "run": store_schema.RUN_DATASET,
            "measurements": {spec.name: store_schema.metric_dataset_path(spec.name) for spec in INSTRUMENTS},
            "session": store_schema.SESSION_DATASET,
            "session_evaluation": store_schema.SESSION_EVALUATION_DATASET,
            "session_measurements": {
                spec.name: store_schema.session_metric_dataset_path(spec.name) for spec in SESSION_INSTRUMENTS
            },
        },
    }
    uri = join(root, store_schema.MANIFEST_NAME)
    payload = json.dumps(manifest, indent=2, sort_keys=True)
    if is_s3path(uri):
        storage_io.write_text(uri, payload, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)
    else:
        path = pathlib.Path(uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload)
    return manifest


def read_manifest(
    root: str,
    *,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> dict[str, object]:
    """Read ``manifest.json`` from the store at ``root``."""
    uri = join(root, store_schema.MANIFEST_NAME)
    if is_s3path(uri):
        payload = storage_io.read_text(uri, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)
    else:
        payload = pathlib.Path(uri).read_text()
    loaded: dict[str, object] = json.loads(payload)
    return loaded


def _latest_per_key(rows: list[dict[str, object]], key: tuple[str, ...]) -> list[dict[str, object]]:
    """Keep the newest row per ``key``, newest decided by ``created_at`` then ``run_id``.

    Output order follows first appearance of each key in the newest-first sort, so
    the result is deterministic for a given set of rows.
    """
    # Sorted on the raw values, not their reprs: each position holds one type across
    # all rows (a datetime, then a str), so the tuple comparison is well-defined.
    ordered = sorted(rows, key=lambda row: tuple(row[name] for name in _ORDER_COLUMNS), reverse=True)  # type: ignore[arg-type,return-value]
    seen: dict[tuple[object, ...], dict[str, object]] = {}
    for row in ordered:
        seen.setdefault(tuple(row[name] for name in key), row)
    return list(seen.values())


#: ``stream.lance``'s dedup key.
_STREAM_KEY: tuple[str, ...] = ("stream_id",)

#: ``session_evaluation.lance``'s dedup key, named because :func:`session_rollup`
#: resolves that dataset's history itself, per session row.
_STREAM_EVALUATION_KEY: tuple[str, ...] = ("stream_id", "metric_name", "policy_id")
_SESSION_EVALUATION_KEY: tuple[str, ...] = ("session_id", "group_name", "metric_name", "policy_id")


def _read(  # noqa: PLR0913 -- a read is its dataset, its key, and how to resolve it
    root: str,
    uri: str,
    *,
    key: tuple[str, ...],
    latest: bool,
    include_incomplete: bool,
    completed: frozenset[str] | None,
    storage_options: dict[str, str] | None,
) -> list[dict[str, object]]:
    """Read one dataset as row dicts, optionally resolved to the newest row per key.

    A dataset that does not exist reads as no rows: a metric that has never been
    written is indistinguishable from one written with nothing to say, and neither is
    an error for a reader.

    Rows from uncommitted runs are dropped *before* the newest-per-key pass, not
    after. The other order would let a torn write hide the good row underneath it:
    the partial row would win the sort, then be filtered out, and the key would come
    back empty.
    """
    if not _dataset_exists(uri, storage_options):
        return []
    rows: list[dict[str, object]] = lance.dataset(uri, storage_options=storage_options).to_table().to_pylist()
    if not include_incomplete:
        if completed is None:
            completed = completed_runs(root, storage_options=storage_options)
        rows = [row for row in rows if str(row["run_id"]) in completed]
    return _latest_per_key(rows, key) if latest else rows


def read_streams(  # noqa: PLR0913 -- read options plus credentials, all independent
    root: str,
    *,
    latest: bool = True,
    include_incomplete: bool = False,
    completed: frozenset[str] | None = None,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> list[dict[str, object]]:
    """Read ``stream.lance``, newest row per ``stream_id`` unless ``latest`` is False.

    Args:
        root: the store root.
        latest: resolve to the newest row per key; ``False`` returns the full history.
        include_incomplete: also return rows from runs that never committed. Off by
            default -- those rows describe a write that died partway through (see
            :func:`commit_run`) -- and available for looking into one.
        completed: the set from :func:`completed_runs`, to save re-reading the ledger
            when several reads happen back to back.
        s3_profile_name: AWS profile for an ``s3://`` store.
        endpoint_url: S3 endpoint override.

    """
    storage_options = get_lance_storage_options(root, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)
    return _read(
        root,
        join(root, store_schema.STREAM_DATASET),
        key=_STREAM_KEY,
        latest=latest,
        include_incomplete=include_incomplete,
        completed=completed,
        storage_options=storage_options,
    )


def _check_grain(metric_name: str, grain: str, known: Mapping[str, pa.Schema]) -> None:
    """Reject a metric name of the wrong grain before it can become a dataset path.

    :func:`instrument` spans both registries on purpose -- a caller holding a stored
    metric name wants the spec, not a prior answer about which grain produced it -- so
    it accepts ``rate`` and ``multi_sensor_spread`` alike. A reader cannot afford to:
    the grains live in separate directories, so a name from the wrong one resolves to a
    dataset that does not exist and reads back as no rows, which is indistinguishable
    from a metric nobody has measured yet. The grain question belongs here, in the
    module that turns a name into a path.

    Raises:
        KeyError: if ``metric_name`` is not a metric of this grain, naming the ones
            that are -- the alternatives being the point, as for :func:`instrument`.

    """
    if metric_name not in known:
        msg = f"unknown {grain} metric {metric_name!r}; known {grain} metrics: {', '.join(sorted(known))}"
        raise KeyError(msg)


def read_measurements(  # noqa: PLR0913 -- read options plus credentials, all independent
    root: str,
    metric_name: str,
    *,
    latest: bool = True,
    include_incomplete: bool = False,
    completed: frozenset[str] | None = None,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> list[dict[str, object]]:
    """Read one metric's dataset, newest row per ``stream_id`` unless ``latest`` is False.

    See :func:`read_streams` for the shared arguments.

    Raises:
        KeyError: if ``metric_name`` is not a *per-stream* metric. A session-grain one
            belongs to :func:`read_session_measurements`; see :func:`_check_grain`.

    """
    _check_grain(metric_name, "per-stream", store_schema.MEASUREMENT_SCHEMAS)
    storage_options = get_lance_storage_options(root, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)
    return _read(
        root,
        join(root, store_schema.metric_dataset_path(metric_name)),
        key=("stream_id",),
        latest=latest,
        include_incomplete=include_incomplete,
        completed=completed,
        storage_options=storage_options,
    )


def read_runs(
    root: str,
    *,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> list[dict[str, object]]:
    """Read ``run.lance``: one row per finished run, oldest first.

    No newest-per-key resolution, because a run is written once and never superseded.
    This is the store's history, which ``manifest.json`` cannot be -- that file is
    overwritten and only ever describes the latest run.
    """
    storage_options = get_lance_storage_options(root, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)
    uri = join(root, store_schema.RUN_DATASET)
    if not _dataset_exists(uri, storage_options):
        return []
    rows: list[dict[str, object]] = lance.dataset(uri, storage_options=storage_options).to_table().to_pylist()
    return sorted(rows, key=lambda row: (row["committed_at"], row["run_id"]))  # type: ignore[arg-type,return-value]


def read_evaluations(  # noqa: PLR0913 -- read options plus credentials, all independent
    root: str,
    *,
    latest: bool = True,
    include_incomplete: bool = False,
    completed: frozenset[str] | None = None,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> list[dict[str, object]]:
    """Read ``evaluation.lance``, newest row per ``(stream_id, metric_name, policy_id)``.

    Keying on ``policy_id`` is what keeps every generation of verdicts readable: a
    re-judge under a tightened policy adds rows beside the originals rather than
    superseding them.

    See :func:`read_streams` for the shared arguments.
    """
    storage_options = get_lance_storage_options(root, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)
    return _read(
        root,
        join(root, store_schema.EVALUATION_DATASET),
        key=_STREAM_EVALUATION_KEY,
        latest=latest,
        include_incomplete=include_incomplete,
        completed=completed,
        storage_options=storage_options,
    )


def read_sessions(  # noqa: PLR0913 -- read options plus credentials, all independent
    root: str,
    *,
    latest: bool = True,
    include_incomplete: bool = False,
    completed: frozenset[str] | None = None,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> list[dict[str, object]]:
    """Read ``session.lance``, newest row per ``session_id`` unless ``latest`` is False.

    See :func:`read_streams` for the shared arguments.
    """
    storage_options = get_lance_storage_options(root, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)
    return _read(
        root,
        join(root, store_schema.SESSION_DATASET),
        key=("session_id",),
        latest=latest,
        include_incomplete=include_incomplete,
        completed=completed,
        storage_options=storage_options,
    )


def read_session_measurements(  # noqa: PLR0913 -- read options plus credentials, all independent
    root: str,
    metric_name: str,
    *,
    latest: bool = True,
    include_incomplete: bool = False,
    completed: frozenset[str] | None = None,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> list[dict[str, object]]:
    """Read one session-grain metric's dataset, newest row per ``session_id`` and group.

    See :func:`read_streams` for the shared arguments.

    Raises:
        KeyError: if ``metric_name`` is not a *session-grain* metric. A per-stream one
            belongs to :func:`read_measurements`; see :func:`_check_grain`.

    """
    _check_grain(metric_name, "session-grain", store_schema.SESSION_MEASUREMENT_SCHEMAS)
    storage_options = get_lance_storage_options(root, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)
    return _read(
        root,
        join(root, store_schema.session_metric_dataset_path(metric_name)),
        key=("session_id", "group_name"),
        latest=latest,
        include_incomplete=include_incomplete,
        completed=completed,
        storage_options=storage_options,
    )


def read_session_evaluations(  # noqa: PLR0913 -- read options plus credentials, all independent
    root: str,
    *,
    latest: bool = True,
    include_incomplete: bool = False,
    completed: frozenset[str] | None = None,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> list[dict[str, object]]:
    """Read ``session_evaluation.lance``, newest row per ``(session_id, group_name, metric_name, policy_id)``.

    Keyed on ``policy_id`` for the same reason :func:`read_evaluations` is: a re-judge
    under a tightened policy adds a generation of verdicts beside the originals.

    See :func:`read_streams` for the shared arguments.
    """
    storage_options = get_lance_storage_options(root, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)
    return _read(
        root,
        join(root, store_schema.SESSION_EVALUATION_DATASET),
        key=_SESSION_EVALUATION_KEY,
        latest=latest,
        include_incomplete=include_incomplete,
        completed=completed,
        storage_options=storage_options,
    )


def stale_reasons(
    metric_name: str,
    measurement_row: Mapping[str, object],
    *,
    stream_row: Mapping[str, object] | None = None,
    content: ContentIdentity | None = None,
) -> list[str]:
    """Why a stored measurement no longer reflects what we'd measure today.

    Two of the three staleness signals are checkable here: ``instrument_version``
    against the registry, and the recorded content identity against the source as it
    is now. The third -- the dataset schema -- is enforced by Lance at write time and
    so cannot silently disagree.

    The ETag comparison is skipped when either side lacks one (a local file has no
    ETag), falling back to size, which is weaker but still catches a replacement that
    changed length.

    Args:
        metric_name: which metric's row this is.
        measurement_row: a row from :func:`read_measurements`.
        stream_row: the matching row from :func:`read_streams`, which is where the
            recorded content identity lives. Required for the content check.
        content: the source's identity *now*, from :func:`content_identity`. Pass
            ``None`` to skip the content check.

    Returns:
        Zero or more reasons; empty means the measurement still stands.

    """
    reasons: list[str] = []
    spec = instrument(metric_name)
    stored_version = measurement_row.get("instrument_version")
    if stored_version != spec.version:
        reasons.append(f"instrument_version {stored_version} != {spec.version}")
    if content is None or stream_row is None:
        return reasons

    recorded_etag = stream_row.get("content_etag")
    recorded_size = stream_row.get("content_size_bytes")
    if recorded_etag is not None and content.etag is not None:
        if recorded_etag != content.etag:
            reasons.append("content_etag changed")
    elif recorded_size is not None and content.size_bytes != recorded_size:
        reasons.append("content_size_bytes changed")
    return reasons


def _stream_statuses(
    streams: list[dict[str, object]],
    evaluations: list[dict[str, object]],
    sessions: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Reduce each stored stream and its verdicts to one status, sorted by source.

    Like :func:`_session_statuses`, only the run that wrote a session's newest row counts:
    streams that run did not write (a sensor since renamed or dropped) are left out, and
    a stream's verdicts are those judging that run's measurement, newest per metric and
    policy, so a metric since removed from the config no longer fails it.
    """
    newest_run = {row["session_id"]: row["run_id"] for row in sessions}
    by_stream: dict[object, list[dict[str, object]]] = collections.defaultdict(list)
    for evaluation in evaluations:
        by_stream[evaluation["stream_id"]].append(evaluation)
    per_stream: list[dict[str, object]] = []
    for row in sorted(streams, key=lambda item: str(item["source"])):
        if newest_run.get(row["session_id"], row["run_id"]) != row["run_id"]:
            continue
        verdicts = _latest_per_key(
            [
                evaluation
                for evaluation in by_stream.get(row["stream_id"], [])
                if evaluation["measurement_run_id"] == row["run_id"]
            ],
            _STREAM_EVALUATION_KEY,
        )
        if any(verdict["check_status"] == EvaluationStatus.FAIL.value for verdict in verdicts):
            status = OverallStatus.FAIL
        elif not verdicts:
            # Every metric a run considered writes a verdict row, SKIPPED ones included, so
            # none means the policy asked for was not applied to this measurement.
            status = OverallStatus.INCOMPLETE
        else:
            status = OverallStatus.PASS
        per_stream.append({"stream_id": row["stream_id"], "source": row["source"], "status": status.value})
    return per_stream


def _session_statuses(
    sessions: list[dict[str, object]],
    evaluations: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Reduce each stored session and its own verdicts to one status, sorted by path.

    ``sessions`` is the newest row per session, and coverage is read off that row alone:
    a session whose run measured fewer sensors than its plan needs, or none, is
    ``INCOMPLETE``, and no re-judge can complete it. Coverage is deliberately not pieced
    together across runs, since a cross-sensor verdict describes the sensors it was
    computed from.

    Verdicts are read only from the run that wrote the newest row: only those whose
    ``measurement_run_id`` is that row's ``run_id`` count, newest per group, metric and
    policy. A session some run judged under the policy asked for, but not the run that
    wrote its newest row, is ``INCOMPLETE``: those verdicts describe a different
    measurement.
    """
    by_session: dict[object, list[dict[str, object]]] = collections.defaultdict(list)
    for evaluation in evaluations:
        by_session[evaluation["session_id"]].append(evaluation)
    per_session: list[dict[str, object]] = []
    for row in sorted(sessions, key=lambda item: str(item["session_path"])):
        measured = cast("int", row["num_measured_sensor_inputs"])
        expected = cast("int", row["num_expected_sensor_inputs"])
        verdicts = _latest_per_key(
            [
                evaluation
                for evaluation in by_session.get(row["session_id"], [])
                if evaluation["measurement_run_id"] == row["run_id"]
            ],
            _SESSION_EVALUATION_KEY,
        )
        if row["error"] is not None or measured == 0 or measured < expected:
            # Not measured through, so beyond a re-judge's reach.
            status = OverallStatus.INCOMPLETE
        elif not verdicts and by_session.get(row["session_id"]):
            # Judged, but only by runs other than the one that measured it last.
            status = OverallStatus.INCOMPLETE
        elif any(verdict["check_status"] == EvaluationStatus.FAIL.value for verdict in verdicts):
            status = OverallStatus.FAIL
        else:
            status = OverallStatus.PASS
        per_session.append(
            {"session_id": row["session_id"], "session_path": row["session_path"], "status": status.value}
        )
    return per_session


def _status_counts(entries: list[dict[str, object]]) -> dict[str, int]:
    """Tally one rollup pass's statuses, with every status present even at zero."""
    counts = {status.value: 0 for status in OverallStatus}
    for entry in entries:
        counts[str(entry["status"])] += 1
    return counts


def session_rollup(
    root: str,
    *,
    policy: str | None = None,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> dict[str, object]:
    """Roll the stored rows back up into a verdict, by the live report's precedence.

    ``INCOMPLETE`` outranks ``FAIL``: a session not measured through can only be read
    again, while a ``FAIL`` can be re-judged. An empty store is ``INCOMPLETE``, and so is
    a sensor with no verdict under the requested ``policy``. ``SKIPPED`` never fails.

    Args:
        root: the store root.
        policy: restrict verdicts to one ``policy_id``; ``None`` uses every stored
            verdict, which is what you want for a store holding a single policy.
        s3_profile_name: AWS profile for an ``s3://`` store.
        endpoint_url: S3 endpoint override.

    Raises:
        ValueError: if the store's session rows predate store schema 6; such a store
            needs a fresh root.

    """
    # One ledger read shared by every pass below, so they cannot disagree about which
    # runs are committed even if one lands mid-write.
    finished = completed_runs(root, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)
    streams = read_streams(root, completed=finished, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)
    # Every committed verdict: _stream_statuses pairs them with the run that wrote each stream.
    evaluations = read_evaluations(
        root, latest=False, completed=finished, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url
    )
    sessions = read_sessions(root, completed=finished, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)
    if sessions and "num_measured_sensor_inputs" not in sessions[0]:
        # A session row from before store schema 6, which counted streams rather than
        # sensor inputs. Refused rather than guessed at.
        msg = (
            f"store at {root} holds session.lance rows from store schema 5 or earlier; "
            f"session rollups need schema {store_schema.STORE_SCHEMA_VERSION}, so re-measure into a fresh store root"
        )
        raise ValueError(msg)
    # Every committed verdict, not the newest per key: which ones count depends on the
    # session row they are paired with, so _session_statuses resolves them per row.
    session_evaluations = read_session_evaluations(
        root, latest=False, completed=finished, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url
    )
    if policy is not None:
        evaluations = [row for row in evaluations if row["policy_id"] == policy]
        session_evaluations = [row for row in session_evaluations if row["policy_id"] == policy]

    per_stream = _stream_statuses(streams, evaluations, sessions)
    per_session = _session_statuses(sessions, session_evaluations)
    counts = _status_counts(per_stream)
    session_counts = _status_counts(per_session)

    if not per_stream or counts[OverallStatus.INCOMPLETE.value] or session_counts[OverallStatus.INCOMPLETE.value]:
        overall = OverallStatus.INCOMPLETE
    elif counts[OverallStatus.FAIL.value] or session_counts[OverallStatus.FAIL.value]:
        overall = OverallStatus.FAIL
    else:
        overall = OverallStatus.PASS

    return {
        "status": overall.value,
        "num_streams": len(per_stream),
        "stream_status_counts": counts,
        "streams": per_stream,
        # Empty for a store written before the session datasets existed, and for one
        # written by a run over a lone video, which has no session to key a row on.
        "num_sessions": len(per_session),
        "session_status_counts": session_counts,
        "sessions": per_session,
    }
