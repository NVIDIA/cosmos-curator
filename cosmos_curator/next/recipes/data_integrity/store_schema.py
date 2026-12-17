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

"""Arrow schemas for the data-integrity store.

Four kinds of dataset, described in full in
``docs/curator/design/data-integrity-store-schema.md``:

* ``stream.lance`` -- one row per sensor input a run measured: which file, which
  stream inside it, and its bounds on its own clock and on the compared one.
* ``measurements/<metric>.lance`` -- one row per sensor input, one dataset per metric,
  with the measured fields as native typed columns.
* ``evaluation.lance`` -- one row per policy x stream x metric. The one tall
  dataset, because verdicts have a uniform shape whatever produced them.
* ``run.lance`` -- one row per *finished* run. Written last, so it is what makes a
  run's rows visible; see :func:`~.store.commit_run`.

Each of the first three has a session-grain twin -- ``session.lance``,
``session_measurements/<metric>.lance`` and ``session_evaluation.lance`` -- carrying
``session_id`` where its per-stream original carries ``stream_id``. Parallel datasets
rather than a widened identity prefix, because ``stream_id`` being ``nullable=False``
is what spares every existing reader from having to ask which grain a row is. The
two grains also key differently, so one dataset would carry two rules for resolving
its newest row.

Measurement columns are typed rather than packed into a JSON payload so that
``NaN`` needs no encoding: JSON cannot represent it, but Arrow stores it natively
as a float64 bit pattern and keeps null in a separate validity bitmap. That gives
three distinct states for free -- null (the metric never ran), ``NaN`` (it ran and
the value is undefined), and a real value -- where a JSON payload would need a
hand-written sentinel contract and would quietly degrade the middle one into the
first.

Every metric column is nullable regardless of whether the measurement itself can
produce a null, because a "never ran" row carries the identity columns and nothing
else. ``InstrumentSpec.fields`` is what records whether a null is a value the
metric can legitimately produce.
"""

import pyarrow as pa  # type: ignore[import-untyped]

from cosmos_curator.sensors.data_integrity.instruments import (
    INSTRUMENTS,
    SESSION_INSTRUMENTS,
    FieldKind,
    FieldSpec,
    InstrumentSpec,
)

#: Bumped when the layout of the store as a whole changes (a dataset added, moved,
#: or renamed). Per-metric schema changes are visible in the dataset's own schema,
#: which Lance records, so they do not need a number here.
#:
#: 2 added the three session-grain datasets. Additive: a version-1 store is read by
#: this code unchanged, since a dataset that was never written reads as no rows.
#:
#: 3 added ``timestamp_source`` to :data:`STREAM_SCHEMA` and to :data:`SESSION_SCHEMA`
#: -- one clock per stream, and the roll-up of them per session. Unlike 2, this one is *not*
#: additive: :func:`~.store.append_rows` appends with a plain
#: ``lance.write_dataset(..., mode="append")``, which requires the incoming schema to
#: match the dataset's, so a store written at version 1 or 2 cannot take new rows and
#: needs a fresh root. Deliberate rather than mitigated -- migration machinery for a
#: store whose only readers are this recipe's entry points and the rollup would cost more than
#: re-measuring, and re-measuring is cheap because the sources are unchanged.
#:
#: Version 3 rows may contain historical ``timestamp_source="capture"`` or the
#: canonical ``"sensor"`` value. Current enum readers normalize ``"capture"`` to
#: ``"sensor"``, and writers emit only ``"sensor"``. This vocabulary migration
#: does not change Arrow layout, so it deliberately does not bump this version.
#:
#: ``stream.lance.timestamp_source`` also gained ``"container_dts"``, for a stream read
#: from an ``mp4-index`` manifest instead of from the media. ``session.lance`` keeps its
#: three values: a ``"container_dts"`` stream counts as ``"container_pts"`` there.
#: Current writers no longer emit it -- an indexed stream is measured on the clock
#: ``container.timestamp_fields`` selects, which is ``"sensor"`` for EOF/SOF/MOE and
#: ``"container_pts"`` for PTS -- but readers still accept it for rows already stored.
#:
#: 4 added ``num_unreachable`` to :data:`SESSION_SCHEMA`, so a session row says how
#: many of the streams it found its own run could not reach. Not additive, for the
#: same reason 3 was not: a store written at version 3 or earlier needs a fresh root.
#:
#: 5 was never released; its changes ship as part of 6. It added the declared sensor names:
#: ``sensor_name`` to :data:`STREAM_SCHEMA` and
#: ``sensor_names`` and ``unmeasured_sensor_names`` to every session-grain metric dataset, beside that metric's own
#: ``timestamp_source``; and the named clocks: ``timestamp_field`` and ``clock`` to
#: :data:`STREAM_SCHEMA`, ``clock`` to every session-grain metric dataset. Not additive either: a store
#: written at version 4 or earlier needs a fresh root.
#:
#: 6 records sensor inputs rather than streams. :data:`STREAM_SCHEMA` loses ``error`` (a
#: sensor that cannot be read now leaves its session INCOMPLETE instead of a row) and gains
#: the compared bounds. :data:`SESSION_SCHEMA` replaces its stream counts with
#: ``num_expected_sensor_inputs``, ``num_measured_sensor_inputs`` and the unresolved
#: sensors. Every session-grain metric and verdict row gains ``group_name``, which joins
#: their keys so one metric can run in several groups. Not additive: a fresh root.
#:
#: 7 added the two GPS position datasets, ``gps_invalid_position`` and ``gps_max_speed``.
#: Additive, like 2: a version-6 store is read and appended to unchanged. Their two
#: thresholds do change every ``policy_id``, so the same limits open a new verdict
#: generation in such a store.
STORE_SCHEMA_VERSION = 7

STREAM_DATASET = "stream.lance"
EVALUATION_DATASET = "evaluation.lance"
RUN_DATASET = "run.lance"
MEASUREMENTS_DIR = "measurements"
SESSION_DATASET = "session.lance"
SESSION_EVALUATION_DATASET = "session_evaluation.lance"
SESSION_MEASUREMENTS_DIR = "session_measurements"
MANIFEST_NAME = "manifest.json"

# Microseconds, not nanoseconds: this is wall-clock provenance ("when did we write
# this row"), not the sample timeline, which stays int64 ns in its own columns.
_TIMESTAMP = pa.timestamp("us", tz="UTC")

_ARROW_TYPES = {
    FieldKind.INT: pa.int64(),
    FieldKind.FLOAT: pa.float64(),
    FieldKind.BOOL: pa.bool_(),
}


def metric_dataset_path(metric_name: str) -> str:
    """Build the store-relative path of one per-stream metric's dataset."""
    return f"{MEASUREMENTS_DIR}/{metric_name}.lance"


def session_metric_dataset_path(metric_name: str) -> str:
    """Build the store-relative path of one session-grain metric's dataset.

    A separate directory rather than a suffix inside ``measurements/``, so the two
    grains cannot collide on a name and so listing either one is a directory read.
    """
    return f"{SESSION_MEASUREMENTS_DIR}/{metric_name}.lance"


STREAM_SCHEMA: pa.Schema = pa.schema(
    [
        # Identity. stream_id is the dedup key; source is the readable form of the
        # same thing and is deliberately not a key (see identity.py).
        pa.field("stream_id", pa.string(), nullable=False),
        pa.field("run_id", pa.string(), nullable=False),
        pa.field("created_at", _TIMESTAMP, nullable=False),
        # Session context. Null for a run over a lone video rather than a recording,
        # which is the only structural difference between the two.
        pa.field("session_id", pa.string()),
        pa.field("session_path", pa.string()),
        pa.field("locator_namespace", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("relative_key", pa.string()),
        pa.field("selector_type", pa.string(), nullable=False),
        pa.field("selector_value", pa.string(), nullable=False),
        # The declared sensor this stream was read as; null for a stream measured outside one.
        pa.field("sensor_name", pa.string()),
        # Content identity, for the staleness question the other signals cannot see:
        # the code is unchanged but the bytes behind the path were replaced. Free --
        # the HEAD that fills these is already issued for the progress display.
        pa.field("content_etag", pa.string()),
        pa.field("content_size_bytes", pa.int64()),
        pa.field("content_last_modified", _TIMESTAMP),
        # Sensor-level facts. Nullable both because an errored stream has none and
        # because they are video-shaped: an IMU or GPS stream has no codec.
        pa.field("codec_name", pa.string()),
        pa.field("has_bframes", pa.bool_()),
        pa.field("num_samples", pa.int64()),
        pa.field("start_ns", pa.int64()),
        pa.field("end_ns", pa.int64()),
        pa.field("expected_hz", pa.float64()),
        pa.field("expected_hz_source", pa.string()),
        # Which clock every timing column above was measured on. Persisted rather than
        # derived at read time because it cannot be recovered later: the row keeps the
        # numbers, not the source clock that explains them. A query for streams whose
        # cadence is real has to filter on this.
        pa.field("timestamp_source", pa.string()),
        # The timestamp field read and the named clock it is on. Container PTS is on the
        # video's own media timeline, named after the file.
        pa.field("timestamp_field", pa.string()),
        pa.field("clock", pa.string()),
        # The bounds the cross-sensor metrics compared, after the sensor's clock mapping;
        # null outside a cross-sensor group or when no common clock was found.
        pa.field("compared_clock", pa.string()),
        pa.field("compared_start_ns", pa.int64()),
        pa.field("compared_end_ns", pa.int64()),
    ]
)

#: What a verdict row records about its own provenance, shared by both grains' verdict
#: schemas. Factored out for the reason :data:`MEASUREMENT_IDENTITY_FIELDS` is, and with
#: one more: :func:`~.store._verdict_columns` already fills these columns from a single
#: place, so two hand-written field lists could drift from each other while each still
#: matched the builder.
_VERDICT_PROVENANCE_FIELDS: list[pa.Field] = [
    # run_id is who wrote this verdict; measurement_run_id is whose facts were
    # judged. Equal on the first pass, different after a re-judge, so
    # "run_id <> measurement_run_id" isolates re-evaluated rows.
    pa.field("run_id", pa.string(), nullable=False),
    pa.field("measurement_run_id", pa.string(), nullable=False),
    pa.field("policy_id", pa.string(), nullable=False),
    pa.field("thresholds_json", pa.string(), nullable=False),
    pa.field("created_at", _TIMESTAMP, nullable=False),
]

#: The verdict itself, on the same terms: identical whether the subject is a stream or
#: a session, because the evaluation path that produces it is the same one.
_VERDICT_OUTCOME_FIELDS: list[pa.Field] = [
    pa.field("metric_name", pa.string(), nullable=False),
    # The single verdict column: an EvaluationResult's status, SKIPPED included.
    pa.field("check_status", pa.string(), nullable=False),
    # Null together when nothing was judged, which is what makes it structurally
    # impossible to store a verdict for a measurement that was never taken.
    pa.field("margin", pa.float64()),
    pa.field("threshold", pa.float64()),
    pa.field("reason", pa.string()),
    pa.field("instrument_version", pa.int32(), nullable=False),
]

EVALUATION_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("stream_id", pa.string(), nullable=False),
        *_VERDICT_PROVENANCE_FIELDS,
        # Nullable, unlike its session-grain twin: a run over a lone video judges a
        # stream that belongs to no session.
        pa.field("session_path", pa.string()),
        pa.field("source", pa.string(), nullable=False),
        *_VERDICT_OUTCOME_FIELDS,
    ]
)

RUN_SCHEMA: pa.Schema = pa.schema(
    [
        # The presence of a row *is* the statement: a run whose rows are all written
        # commits itself here, and one that died partway through never gets a row, so
        # readers can tell a finished run from an abandoned one without a status flag.
        pa.field("run_id", pa.string(), nullable=False),
        # When the run's rows are stamped, versus when it finished. The gap between
        # them is how long the run took to write.
        pa.field("created_at", _TIMESTAMP, nullable=False),
        pa.field("committed_at", _TIMESTAMP, nullable=False),
        # Which entry point wrote it: "di" for the single-session tool, "di-reevaluate",
        # or "data-integrity" for the Ray Data pipeline, which writes many sessions per
        # run. Write-only and unvalidated, so a row carrying any other value -- one
        # written by an entry point this version does not have -- is read unchanged.
        pa.field("tool", pa.string(), nullable=False),
        pa.field("session_path", pa.string()),
        pa.field("policy_id", pa.string(), nullable=False),
        # Null for a re-evaluation, which writes verdicts without touching a stream.
        pa.field("num_streams", pa.int64()),
        pa.field("store_schema_version", pa.int32(), nullable=False),
    ]
)

#: Carried by every metric dataset ahead of that metric's own columns. Named
#: explicitly (rather than reusing a slice of STREAM_SCHEMA) because these are the
#: columns a metric row needs to stand on its own: the dedup key, the run that wrote
#: it, and the version of the code that produced the numbers.
MEASUREMENT_IDENTITY_FIELDS: list[pa.Field] = [
    pa.field("stream_id", pa.string(), nullable=False),
    pa.field("run_id", pa.string(), nullable=False),
    pa.field("created_at", _TIMESTAMP, nullable=False),
    pa.field("session_path", pa.string()),
    pa.field("source", pa.string(), nullable=False),
    pa.field("instrument_version", pa.int32(), nullable=False),
    # Three states, not two: true / false = the metric ran and its result is
    # defined / undefined; null = the metric never ran (no usable expected rate), in
    # which case every metric column below is null too.
    pa.field("is_defined", pa.bool_()),
]

MEASUREMENT_IDENTITY_NAMES: tuple[str, ...] = tuple(field.name for field in MEASUREMENT_IDENTITY_FIELDS)


def _metric_field(spec: FieldSpec) -> pa.Field:
    """Translate one declared measurement field into an Arrow field."""
    return pa.field(spec.name, _ARROW_TYPES[spec.kind])


def measurement_schema(spec: InstrumentSpec) -> pa.Schema:
    """Build one metric's Arrow schema: the shared identity prefix plus its own fields."""
    return pa.schema([*MEASUREMENT_IDENTITY_FIELDS, *(_metric_field(field) for field in spec.fields)])


#: Every metric's schema, by metric name.
MEASUREMENT_SCHEMAS: dict[str, pa.Schema] = {spec.name: measurement_schema(spec) for spec in INSTRUMENTS}


SESSION_SCHEMA: pa.Schema = pa.schema(
    [
        # session_id is the dedup key; session_path is the readable form of the same
        # thing, on the same terms stream_id and source are (see identity.py).
        pa.field("session_id", pa.string(), nullable=False),
        pa.field("run_id", pa.string(), nullable=False),
        pa.field("created_at", _TIMESTAMP, nullable=False),
        pa.field("session_path", pa.string(), nullable=False),
        pa.field("locator_namespace", pa.string(), nullable=False),
        # Coverage: the sensors the plan needs, and how many were measured. Fewer measured
        # than expected means the session is INCOMPLETE, and its verdicts are absent.
        pa.field("num_expected_sensor_inputs", pa.int64(), nullable=False),
        pa.field("num_measured_sensor_inputs", pa.int64(), nullable=False),
        # Sensors whose source matched no file or several, with why, pairwise.
        pa.field("unresolved_sensor_names", pa.list_(pa.string()), nullable=False),
        pa.field("unresolved_reasons", pa.list_(pa.string()), nullable=False),
        # Which clock this session's streams were measured on, rolled up by
        # :func:`~cosmos_curator.sensors.data_integrity.results.session_timestamp_source`:
        # ``sensor`` only when every contributing stream had one, else ``container_pts``
        # or ``mixed``. Null means no stream contributed bounds -- an unlisted or empty
        # session has no clock rather than a bad one. This is what makes a never-ran
        # session-grain measurement legible: the metric row says only that it did not
        # run, and this column says why.
        pa.field("timestamp_source", pa.string()),
        # Non-null means the session was not measured through: it could not be listed,
        # a sensor was unresolved, or a read failed. It then has no rows in any other
        # dataset, and one bad session in a large manifest costs a row rather than the run.
        pa.field("error", pa.string()),
    ]
)

#: Carried by every session-grain metric dataset, ahead of that metric's own columns.
#: :data:`MEASUREMENT_IDENTITY_FIELDS` with ``session_id`` where ``stream_id`` sits and
#: no ``source``: a session's readable name *is* its ``session_path``, which is already
#: here, and there is no one source to name -- picking one of the session's streams
#: would credit it for a measurement over all of them.
SESSION_MEASUREMENT_IDENTITY_FIELDS: list[pa.Field] = [
    pa.field("session_id", pa.string(), nullable=False),
    pa.field("run_id", pa.string(), nullable=False),
    pa.field("created_at", _TIMESTAMP, nullable=False),
    pa.field("session_path", pa.string(), nullable=False),
    # The cross-sensor group, part of the key: one metric may run in several groups.
    pa.field("group_name", pa.string(), nullable=False),
    # The declared sensors the group compared, and the kind of clock they shared.
    pa.field("sensor_names", pa.list_(pa.string()), nullable=False),
    pa.field("timestamp_source", pa.string()),
    # The clock the bounds were compared on, after each sensor's clock mapping; null when
    # the metric did not run.
    pa.field("clock", pa.string()),
    pa.field("instrument_version", pa.int32(), nullable=False),
    # Three states, as in MEASUREMENT_IDENTITY_FIELDS. Here false is the common one:
    # a session of a single sensor has nothing to compare, which is measured and
    # undefined rather than never measured.
    pa.field("is_defined", pa.bool_()),
]


def session_measurement_schema(spec: InstrumentSpec) -> pa.Schema:
    """Build one session-grain metric's Arrow schema."""
    return pa.schema([*SESSION_MEASUREMENT_IDENTITY_FIELDS, *(_metric_field(field) for field in spec.fields)])


#: Every session-grain metric's schema, by metric name.
SESSION_MEASUREMENT_SCHEMAS: dict[str, pa.Schema] = {
    spec.name: session_measurement_schema(spec) for spec in SESSION_INSTRUMENTS
}

#: :data:`EVALUATION_SCHEMA` column for column, with ``session_id`` for ``stream_id``
#: and no ``source``. Everything section 4 of the schema doc says about a verdict row
#: holds here unchanged, including ``margin`` and ``threshold`` being null together on
#: a SKIPPED row.
SESSION_EVALUATION_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("session_id", pa.string(), nullable=False),
        pa.field("group_name", pa.string(), nullable=False),
        *_VERDICT_PROVENANCE_FIELDS,
        # Not nullable, unlike its per-stream twin: a session verdict is keyed on the
        # session it judges, so there is always a path.
        pa.field("session_path", pa.string(), nullable=False),
        *_VERDICT_OUTCOME_FIELDS,
    ]
)

#: Every dataset one run can append to, keyed by its store-relative name.
DATASET_SCHEMAS: dict[str, pa.Schema] = {
    STREAM_DATASET: STREAM_SCHEMA,
    EVALUATION_DATASET: EVALUATION_SCHEMA,
    **{metric_dataset_path(name): schema for name, schema in MEASUREMENT_SCHEMAS.items()},
    SESSION_DATASET: SESSION_SCHEMA,
    SESSION_EVALUATION_DATASET: SESSION_EVALUATION_SCHEMA,
    **{session_metric_dataset_path(name): schema for name, schema in SESSION_MEASUREMENT_SCHEMAS.items()},
}
