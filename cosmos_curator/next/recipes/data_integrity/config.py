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

"""Strict config and deterministic resolution for Curator Next ``data-integrity``.

* ``input`` -- which sessions the run covers.
* ``sources`` -- session-relative globs naming files; one source can feed several sensors.
* ``sensors`` -- how each source is read: its type, container and expected rate.
* ``metrics`` -- which metrics run, each group on one ``sensor`` or across ``sensors``.
  Nothing runs unless it is declared here.
* ``checks`` -- the pass/fail policy and batch size.
* ``output`` -- where the rows land.
* ``execution`` -- credentials and concurrency; nothing here changes a verdict.

Ray-free: the CLI, ``pipeline template`` and ``pipeline validate`` all resolve a
config without starting a cluster.
"""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, field_validator, model_validator

from cosmos_curator.next.core.config import ConfigSection, RecipeConfig
from cosmos_curator.next.recipes.mp4_index.timestamp_field_selection import CameraAlignmentField
from cosmos_curator.next.utils.uris import normalize_location
from cosmos_curator.sensors.clock_config import (
    ClockMappingConfig,
    build_clock_mappings,
    validate_clock_mappings,
    validate_sensor_clock_mapping,
)
from cosmos_curator.sensors.clocks import ClockMapping
from cosmos_curator.sensors.data.camera import CameraData
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.data_integrity.engine import (
    CrossSensorGroup,
    MetricPlan,
    SensorMetrics,
    validate_group_sensors,
)
from cosmos_curator.sensors.data_integrity.instruments import MAX_PERCENT, InstrumentSpec, Thresholds, instrument

SchemaVersion = Literal[2]
#: The kind name, hyphenated, which is also the registered name and the CLI's kind
#: argument. The underscored spelling is a different kind and is not accepted.
DataIntegrityKind = Literal["data-integrity"]

#: What the store's ``run.lance`` row and ``manifest.json`` record as the writer,
#: alongside ``di`` / ``di-reevaluate``: the kind name.
TOOL_NAME = "data-integrity"

#: The value Ray Data reads as "do not watch for progress at all", and so the one
#: non-positive ``no_progress_timeout_s`` this config accepts.
_NO_PROGRESS_TIMEOUT_DISABLED: float = -1.0


class DataIntegrityInputConfig(ConfigSection):
    """Which sessions the run covers, as any combination of three forms.

    Combinable rather than exclusive because they answer different questions -- a
    dataset root plus a handful of extra sessions is a normal thing to want, and the
    union is deduplicated anyway (see :func:`.sessions.expand_sessions`).
    """

    sessions: tuple[str, ...] = Field(
        default=(),
        description="Explicit session paths: local directories or s3:// prefixes.",
        examples=[["s3://example-bucket/clips/0a1b2c/"]],
    )
    session_list_uri: str | None = Field(
        default=None,
        min_length=1,
        description="File of session paths, one per line or as a JSON array: a local path or an s3:// object.",
        examples=["s3://example-bucket/manifests/sessions.txt"],
    )
    session_roots: tuple[str, ...] = Field(
        default=(),
        description=(
            "Dataset roots whose child prefixes name sessions: local directories or s3:// prefixes, "
            "since an az:// root cannot be expanded."
        ),
        examples=[["s3://example-bucket/clips/"]],
    )
    session_depth: int = Field(
        default=1,
        ge=1,
        le=1,
        description="Prefix levels below each root that name a session. Only 1 is supported today.",
    )

    @field_validator("sessions", "session_roots", mode="before")
    @classmethod
    def _coerce_sequence(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value

    @field_validator("sessions", "session_roots")
    @classmethod
    def _reject_blank_entries(cls, paths: tuple[str, ...]) -> tuple[str, ...]:
        if any(not path.strip() for path in paths):
            msg = "session paths and roots must be non-empty"
            raise ValueError(msg)
        return paths

    @model_validator(mode="after")
    def _reject_azure(self) -> Self:
        named = [
            *self.sessions,
            *self.session_roots,
            *(() if self.session_list_uri is None else (self.session_list_uri,)),
        ]
        azure = [path for path in named if path.startswith("az://")]
        if azure:
            msg = f"data-integrity reads local paths and s3:// only; az:// is not supported: {azure[0]!r}"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _at_least_one_form(self) -> Self:
        if not self.sessions and self.session_list_uri is None and not self.session_roots:
            msg = "input must set at least one of 'sessions', 'session_list_uri' or 'session_roots'"
            raise ValueError(msg)
        return self


class ThresholdsConfig(ConfigSection):
    """The pass/fail policy, mirroring the kernel's :class:`Thresholds` defaults.

    Restated as a Pydantic model rather than reused because ``Thresholds`` is an attrs
    class: this gives the config block strictness and a JSON schema, and
    :meth:`to_thresholds` converts. The defaults are the kernel's, so an omitted block
    is the kernel's policy.
    """

    max_strict_violations: int = Field(
        default=0,
        ge=0,
        description="Max backward or duplicate timestamp steps per stream; 0 means strictly increasing.",
    )
    max_rate_deviation_percent: float = Field(
        default=5.0,
        ge=0.0,
        allow_inf_nan=False,
        description="Max deviation of a stream's mean sample period from the expected period, in percent.",
    )
    max_gaps: int = Field(
        default=0,
        ge=0,
        description="Max inferred gaps per stream; an interval of 1.5 expected periods or more is a gap.",
    )
    max_jitter_percent: float = Field(
        default=10.0,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Max sample-interval jitter per stream: the intervals' standard deviation, in percent of the "
            "expected period."
        ),
    )
    allow_frame_reordering: bool = Field(
        default=False,
        description="Pass streams flagged for frame reordering (B-frames); false fails frame_reordering_present.",
    )
    max_invalid_position_percent: float = Field(
        default=0.0,
        ge=0.0,
        le=MAX_PERCENT,
        allow_inf_nan=False,
        description=(
            "Max percent of a GPS stream's fixes with no usable position: marked invalid, not finite, out of "
            "range, or exactly (0, 0). Altitude counts, so a recording of 2D fixes fails at the default."
        ),
    )
    max_gps_speed_m_s: float = Field(
        default=70.0,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "Max speed consecutive usable GPS fixes may imply, in metres per second; faster is a jump. The "
            "default assumes a road vehicle; set it for anything faster."
        ),
    )
    # Session-grain, judging the rig rather than one stream. Here rather than only on the
    # single-session tool because a pipeline run measures sessions too, and a policy it
    # cannot state is a policy it is stuck with.
    max_sensor_spread_ns: int = Field(
        default=1_000_000_000,
        ge=0,
        description=(
            "Session grain: max nanoseconds between the session's sensors starting, or stopping, whichever is "
            "worse. The default is a placeholder; set it from what the rigs actually do."
        ),
    )
    max_non_overlap_percent: float = Field(
        default=5.0,
        ge=0.0,
        le=MAX_PERCENT,
        allow_inf_nan=False,
        description="Session grain: max percent of the session during which some sensor was not recording.",
    )

    def to_thresholds(self) -> Thresholds:
        """Convert to the kernel policy object the instruments and store take."""
        return Thresholds(
            max_strict_violations=self.max_strict_violations,
            max_rate_deviation_percent=self.max_rate_deviation_percent,
            max_gaps=self.max_gaps,
            max_jitter_percent=self.max_jitter_percent,
            allow_frame_reordering=self.allow_frame_reordering,
            max_invalid_position_percent=self.max_invalid_position_percent,
            max_gps_speed_m_s=self.max_gps_speed_m_s,
            max_sensor_spread_ns=self.max_sensor_spread_ns,
            max_non_overlap_percent=self.max_non_overlap_percent,
        )


class DataIntegrityChecksConfig(ConfigSection):
    """How declared metrics are fed and judged."""

    batch_size: int = Field(
        default=0,
        ge=0,
        description=(
            "Samples per metric update; 0 takes each reader's default (the whole timeline for an mp4, "
            "4096 messages for an MCAP topic)."
        ),
    )
    thresholds: ThresholdsConfig = Field(
        default_factory=ThresholdsConfig,
        description="Pass/fail limits; a measurement at or below its limit passes.",
    )


def _coerce_tuple(value: object) -> object:
    return tuple(value) if isinstance(value, list) else value


def _reject_blank(name: str, values: tuple[str, ...]) -> tuple[str, ...]:
    if any(not value.strip() for value in values):
        msg = f"{name} entries must be non-empty"
        raise ValueError(msg)
    return values


class SourceConfig(ConfigSection):
    """Files of each session, by session-relative glob."""

    glob: tuple[str, ...] = Field(
        min_length=1,
        description=(
            "Globs relative to each session; '*' does not cross '/', '**' spans subdirectories. "
            "Together they must match exactly one file per session: no match is reported as missing, "
            "two or more as ambiguous, and either leaves the session INCOMPLETE."
        ),
        examples=[["recorder-*/gps.mcap"]],
    )
    exclude_glob: tuple[str, ...] = Field(
        default=(),
        description="Globs, relative to each session, dropped from the matches.",
        examples=[["derived/*"]],
    )

    @field_validator("glob", "exclude_glob", mode="before")
    @classmethod
    def _coerce_globs(cls, value: object) -> object:
        return _coerce_tuple(value)

    @field_validator("glob", "exclude_glob")
    @classmethod
    def _reject_blank_globs(cls, globs: tuple[str, ...]) -> tuple[str, ...]:
        return _reject_blank("source globs", globs)


class McapContainerConfig(ConfigSection):
    """An MCAP file, read one topic at a time in recorded order."""

    kind: Literal["mcap"]
    topic: str = Field(min_length=1, description="MCAP topic holding the sensor's messages.", examples=["/gps"])


#: Camera clocks the video itself supplies, without an mp4-index row.
CONTAINER_TIMESTAMP_FIELDS: tuple[str, ...] = ("pts_ns", "edited_pts_ns")


class Mp4ContainerConfig(ConfigSection):
    """An MP4 video; only its timestamps are read, never its pixels."""

    kind: Literal["mp4"]
    index_uri: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "An mp4-index manifest.lance. A covered stream is measured from its index row alone and the "
            "video is never opened. A manifest that cannot be read fails the run."
        ),
        examples=["s3://example-bucket/mp4-index/manifest.lance"],
    )
    timestamp_fields: tuple[CameraAlignmentField, ...] = Field(
        default=("eof_ns",),
        min_length=1,
        description=(
            "Timestamp preference order; each stream is measured on the first one available to it, and a "
            "stream with none is an error. eof_ns, sof_ns and moe_ns need index_uri; pts_ns and "
            "edited_pts_ns can also be read from the video, and without index_uri one of them is required."
        ),
        examples=[["eof_ns"], ["eof_ns", "edited_pts_ns"]],
    )

    @field_validator("index_uri")
    @classmethod
    def _normalize_index_uri(cls, uri: str | None) -> str | None:
        return None if uri is None else normalize_location(uri)

    @field_validator("timestamp_fields", mode="before")
    @classmethod
    def _coerce_fields(cls, value: object) -> object:
        return _coerce_tuple(value)

    @field_validator("timestamp_fields")
    @classmethod
    def _reject_repeated_fields(cls, fields: tuple[CameraAlignmentField, ...]) -> tuple[CameraAlignmentField, ...]:
        if len(set(fields)) != len(fields):
            msg = f"timestamp_fields lists a field more than once: {list(fields)}"
            raise ValueError(msg)
        return fields

    @model_validator(mode="after")
    def _readable_without_an_index(self) -> Self:
        if self.index_uri is None and not set(self.timestamp_fields) & set(CONTAINER_TIMESTAMP_FIELDS):
            msg = (
                f"timestamp_fields {list(self.timestamp_fields)} need container.index_uri; without an index, "
                f"list one of {list(CONTAINER_TIMESTAMP_FIELDS)} to measure the video's own timestamps"
            )
            raise ValueError(msg)
        return self


ContainerConfig = Annotated[McapContainerConfig | Mp4ContainerConfig, Field(discriminator="kind")]

SensorType = Literal["camera", "gps", "imu"]

#: The sensor-data class each sensor type's batches are.
SENSOR_DATA_TYPES: dict[str, type] = {"camera": CameraData, "gps": GpsData, "imu": ImuData}

#: The container kind each sensor type is read from.
_SENSOR_CONTAINERS: dict[str, str] = {"camera": "mp4", "gps": "mcap", "imu": "mcap"}

#: Sensor types this build can read.
_READABLE_SENSOR_TYPES = frozenset({"camera", "gps"})


class SensorConfig(ConfigSection):
    """One sensor: which source it reads and how."""

    type: SensorType = Field(description="Sensor modality; decides the batch data class.")
    source: str = Field(min_length=1, description="Name of the source, under sources, this sensor reads.")
    container: ContainerConfig = Field(description="Container kind and its options.")
    expected_hz: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Expected sample rate the rate, gap and jitter metrics judge against. Null takes the "
            "container's nominal rate; an mcap container declares none, so it must be set there "
            "for those metrics."
        ),
    )
    clock: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Name of the clock the sensor's timestamps are on. Cross-sensor metrics compare sensors only "
            "on one clock, and only sensors that declare one. Null names the clock after the sensor. "
            "Container PTS is on each video's own timeline, whatever this says."
        ),
        examples=["vehicle"],
    )
    clock_mapping: str | None = Field(
        default=None,
        min_length=1,
        description="Name of a clock_mappings entry that maps this sensor's clock onto the clock it is compared on.",
    )

    @model_validator(mode="after")
    def _check_type(self) -> Self:
        if self.type not in _READABLE_SENSOR_TYPES:
            msg = f"{self.type} sensors are not supported yet"
            raise ValueError(msg)
        if self.container.kind != _SENSOR_CONTAINERS[self.type]:
            expected = _SENSOR_CONTAINERS[self.type]
            msg = f"a {self.type} sensor is read from an {expected} container, not {self.container.kind}"
            raise ValueError(msg)
        return self


class MetricGroupConfig(ConfigSection):
    """Metrics run on one sensor (``sensor``) or across several (``sensors``)."""

    sensor: str | None = Field(
        default=None, min_length=1, description="The sensor every per-stream metric here runs on."
    )
    sensors: tuple[str, ...] | None = Field(
        default=None, min_length=1, description="The sensors every cross-sensor metric here compares."
    )
    metrics: tuple[str, ...] = Field(min_length=1, description="Metric names, in report order.")

    @field_validator("sensors", "metrics", mode="before")
    @classmethod
    def _coerce_names(cls, value: object) -> object:
        return _coerce_tuple(value)

    @model_validator(mode="after")
    def _one_subject(self) -> Self:
        if (self.sensor is None) == (self.sensors is None):
            msg = "a metric group sets exactly one of 'sensor' (per-stream metrics) or 'sensors' (cross-sensor)"
            raise ValueError(msg)
        if len(set(self.metrics)) != len(self.metrics):
            msg = f"a metric group lists a metric more than once: {list(self.metrics)}"
            raise ValueError(msg)
        if self.sensors is not None and len(set(self.sensors)) != len(self.sensors):
            msg = f"a metric group lists a sensor more than once: {list(self.sensors)}"
            raise ValueError(msg)
        return self


class DataIntegrityOutputConfig(ConfigSection):
    """Where the run's rows land, or nothing at all.

    ``store_root`` is optional because the Ray-free ``di`` tool prints a report and may
    persist nothing: ``store_cli.persist_run`` defers its ``lance`` / ``pyarrow`` import
    so a run that asked for no store never loads either, which is what keeps that tool
    usable without them. A pipeline run has no such option -- the store is its only
    durable output -- so :class:`DataIntegrityPipelineOutputConfig` requires it.
    """

    store_root: str | None = Field(
        default=None,
        description=(
            "Local directory or s3:// prefix the run's rows are written to; az:// is not supported. "
            "Null persists nothing: the di tool then only prints its report."
        ),
        examples=["s3://example-bucket/di_store/"],
    )

    @field_validator("store_root")
    @classmethod
    def _validate_store_root(cls, store_root: str | None) -> str | None:
        # Only the shape is checked here. Whether a null is *allowed* depends on the
        # executor, so the pipeline's subclass requires the root by its type instead.
        if store_root is None:
            return None
        # The store is written last, so a root that cannot be written must fail before
        # any stream is read rather than after all of them.
        value = store_root.strip()
        if not value:
            msg = "output.store_root is empty; give a local directory or an s3:// prefix"
            raise ValueError(msg)
        if value.startswith("az://"):
            # get_lance_storage_options raises on az:// rather than write an unauthenticated store.
            msg = f"the data-integrity store does not support az:// yet: {value!r}; use a local path or s3://"
            raise ValueError(msg)
        if value.startswith("s3://"):
            if not value.removeprefix("s3://").strip(" /"):
                msg = f"output.store_root {value!r} names no bucket; use s3://bucket/prefix"
                raise ValueError(msg)
            return value
        if "://" in value:
            # Anything else carrying a scheme would be taken for a local path and
            # quietly create a directory named after it, so refuse rather than guess.
            msg = f"unsupported output.store_root {value!r}; use a local path or an s3:// prefix"
            raise ValueError(msg)
        return str(Path(value).expanduser())


class DataIntegrityExecutionConfig(ConfigSection):
    """Credentials and concurrency: nothing here changes a stored verdict.

    The credential fields are named individually rather than folded into one
    ``storage_profile`` because the listing and storage helpers this recipe calls
    already take them that way. ``s3_profile_name`` is an AWS named profile, which is not the same thing
    as the Curator profile that ``storage_profile`` selects elsewhere.

    There is one concurrency knob rather than two because there is one stage: a task
    lists its session and then measures it, so listing is not separately schedulable.
    """

    s3_profile_name: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "AWS named profile for every s3:// read and the store; null uses boto3's default credential "
            "chain. An AWS profile, not a Curator storage profile."
        ),
    )
    endpoint_url: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "S3 endpoint override for S3-compatible storage; null falls back to AWS_ENDPOINT_URL_S3 or "
            "AWS_ENDPOINT_URL, then the AWS default."
        ),
    )
    # One task per session, each decoding its streams in sequence on one CPU, so this
    # is how many sessions are in flight at once. A plain default rather than one
    # derived from the live cluster: the helpers that would size it are private to the
    # legacy Ray Data tree, which next/AGENTS.md forbids importing from here.
    session_concurrency: int = Field(
        default=8,
        ge=1,
        description="Concurrent session-measurement tasks. Pipeline runs only.",
    )
    # The other axis: streams in flight *within* one session. The Ray path leaves this
    # at 1 and parallelises across sessions instead, because a session is its unit of
    # work; the single-session tool has no sessions to spread over and raises it to
    # overlap the per-stream waits, which dominate on cloud sources.
    stream_concurrency: int = Field(
        default=1,
        ge=1,
        description=(
            "Streams the di tool measures concurrently within its session; 1 keeps them on the calling "
            "thread. A pipeline run measures each session's streams in sequence and runs sessions "
            "concurrently instead."
        ),
    )
    # Retried in the worker rather than by Ray: nothing escapes the map function, so Ray's
    # own map retry never sees a failure here. Honoured by both executors.
    session_attempts: int = Field(
        default=3,
        ge=1,
        description=(
            "Attempts per session when a read fails with a transient transport error, such as a timeout or "
            "a reset connection; each attempt reopens every source. Other failures are not retried. A "
            "session still failing after the last attempt is reported INCOMPLETE."
        ),
    )
    append_batch_size: int = Field(
        default=512,
        ge=1,
        description=(
            "Sessions per driver-side store append, bounding the row payload the driver holds at once and "
            "the Lance fragments a run leaves behind. Pipeline runs only."
        ),
    )
    progress: bool = Field(
        default=False,
        description="Show Ray Data progress bars. Pipeline runs only; di has its own --progress flag.",
    )
    no_progress_timeout_s: float = Field(
        default=2 * 60 * 60,
        description=(
            "Seconds one session may go without finishing before Ray Data calls the execution "
            "wedged; -1 disables the check. The default is well past Ray's own 30 minutes, "
            "because a session is not a short task here: its streams are measured in sequence "
            "on one CPU, and a recorder holding several multi-gigabyte videos that need a full "
            "packet scan takes over an hour of cloud reads. Raise it for sessions larger than "
            "that -- neither the stream count nor the stream size is bounded -- since the run "
            "commits last, so the timeout costs every session already measured."
        ),
    )

    @field_validator("no_progress_timeout_s")
    @classmethod
    def _reject_a_timeout_that_is_neither_a_window_nor_off(cls, timeout_s: float) -> float:
        # ``-1`` is Ray's own spelling of "no check"; anything else at or below zero
        # would be a window no session can meet, failing the run on its first task
        # rather than doing what whoever typed it meant.
        if timeout_s != _NO_PROGRESS_TIMEOUT_DISABLED and timeout_s <= 0:
            msg = (
                f"execution.no_progress_timeout_s must be positive, or {_NO_PROGRESS_TIMEOUT_DISABLED} "
                f"to disable the check; got {timeout_s}"
            )
            raise ValueError(msg)
        return timeout_s


class ResolvedDataIntegrityConfig(RecipeConfig):
    """Canonical v2 contract for Curator Next ``data-integrity``, as the Ray-free ``di`` tool reads it.

    The pipeline reads the same files through :class:`DataIntegrityPipelineConfig`,
    which differs only in requiring a store.
    """

    schema_version: SchemaVersion
    kind: DataIntegrityKind
    input: DataIntegrityInputConfig = Field(
        description=(
            "Sessions to check: any combination of sessions, session_list_uri and session_roots, at least "
            "one of them non-empty. Their union is deduplicated, a session nested inside another is "
            "measured on its own and its files are left out of the enclosing session, and an expansion "
            "yielding zero sessions is an error. The single-session di tool takes only sessions, with exactly "
            "one entry."
        ),
    )
    checks: DataIntegrityChecksConfig = Field(default_factory=DataIntegrityChecksConfig)
    # Defaulted now that ``store_root`` is optional, so a ``di`` config that only wants a
    # report on stdout need not carry an ``output`` block at all. A pipeline config still
    # must name a store, which DataIntegrityPipelineConfig requires.
    output: DataIntegrityOutputConfig = Field(default_factory=DataIntegrityOutputConfig)
    execution: DataIntegrityExecutionConfig = Field(default_factory=DataIntegrityExecutionConfig)
    sources: dict[str, SourceConfig] = Field(min_length=1, description="Files of each session, by name.")
    sensors: dict[str, SensorConfig] = Field(min_length=1, description="How each source is read, by sensor name.")
    metrics: dict[str, MetricGroupConfig] = Field(
        min_length=1, description="Declared metric groups, by name; only these run."
    )
    clock_mappings: dict[str, ClockMappingConfig] = Field(
        default_factory=dict,
        description=(
            "Named measured clock correspondences (paired_values) and chains of them, referenced by a "
            "sensor's clock_mapping."
        ),
    )

    @model_validator(mode="after")
    def _check_references(self) -> Self:
        for name, sensor in self.sensors.items():
            if sensor.source not in self.sources:
                msg = f"sensor {name!r} reads unknown source {sensor.source!r}"
                raise ValueError(msg)
        # The store keys a sensor's rows by metric, so a per-sensor metric may be declared once per
        # sensor. A cross-sensor metric is keyed by its group too, so it may run in several groups.
        declared: set[tuple[str, str]] = set()
        for group_name, group in self.metrics.items():
            subjects = (group.sensor,) if group.sensor is not None else group.sensors or ()
            # The kernel's own rule, so a config resolves exactly when its plan would build.
            validate_group_sensors(group_name, subjects, self.sensors)
            for metric in group.metrics:
                spec = self._check_metric(group_name, metric, subjects, cross_sensor=group.sensors is not None)
                if spec.cross_sensor:
                    continue
                if (metric, subjects[0]) in declared:
                    msg = f"metric {metric!r} is declared more than once for sensor {subjects[0]!r}"
                    raise ValueError(msg)
                declared.add((metric, subjects[0]))
        # A declared sensor is read in every session; one no group measures would only cost reads and
        # fail sessions that lack its source.
        referenced = {
            subject
            for group in self.metrics.values()
            for subject in ((group.sensor,) if group.sensor is not None else group.sensors or ())
        }
        unused = [name for name in self.sensors if name not in referenced]
        if unused:
            msg = f"sensor {unused[0]!r} is declared but no metric group measures it"
            raise ValueError(msg)
        self._check_clocks()
        return self

    def _check_clocks(self) -> None:
        """Refuse a cross-sensor group whose sensors cannot land on one clock."""
        validate_clock_mappings(self.clock_mappings, supported_kinds={"paired_values", "chain"})
        effective = {
            name: validate_sensor_clock_mapping(
                self.clock_mappings, sensor.clock_mapping, sensor_clock=self.sensor_clock(name), sensor_id=name
            )
            for name, sensor in self.sensors.items()
        }
        for group_name, group in self.metrics.items():
            # An undeclared clock defaults to the sensor's own name, which no other sensor shares.
            undeclared = [sensor for sensor in group.sensors or () if self.sensors[sensor].clock is None]
            if undeclared:
                msg = (
                    f"metric group {group_name!r} compares sensor {undeclared[0]!r}, which declares no clock; "
                    "declare the clock its files are recorded on"
                )
                raise ValueError(msg)
            clocks = {sensor: effective[sensor] for sensor in group.sensors or ()}
            if len(set(clocks.values())) > 1:
                msg = (
                    f"metric group {group_name!r} compares sensors on different clocks {clocks}; declare one "
                    "clock for them, or a clock_mapping from each onto a common clock"
                )
                raise ValueError(msg)

    def sensor_clock(self, sensor: str) -> str:
        """Return the clock ``sensor``'s timestamps are on: its declared ``clock``, else its own name."""
        return self.sensors[sensor].clock or sensor

    def _check_metric(
        self, group_name: str, metric: str, subjects: tuple[str, ...], *, cross_sensor: bool
    ) -> InstrumentSpec:
        spec = _known_metric(group_name, metric)
        if spec.cross_sensor != cross_sensor:
            key, kind = ("sensors", "cross-sensor") if spec.cross_sensor else ("sensor", "per-stream")
            msg = f"metric group {group_name!r}: {metric!r} is a {kind} metric; declare it under {key!r}"
            raise ValueError(msg)
        for subject in subjects:
            data_type = SENSOR_DATA_TYPES[self.sensors[subject].type]
            if not spec.accepts(data_type):
                msg = (
                    f"metric group {group_name!r}: {metric!r} reads {spec.input_type.__name__} batches, "
                    f"but sensor {subject!r} yields {data_type.__name__}"
                )
                raise ValueError(msg)
            sensor = self.sensors[subject]
            if (
                spec.requires_expected_hz
                and sensor.expected_hz is None
                and isinstance(sensor.container, McapContainerConfig)
            ):
                msg = (
                    f"metric group {group_name!r}: {metric!r} needs an expected rate, but sensor {subject!r} "
                    "sets no expected_hz and an mcap container declares none"
                )
                raise ValueError(msg)
        return spec

    def stream_specs(self, sensor: str) -> tuple[InstrumentSpec, ...]:
        """Return the per-stream metrics declared for ``sensor``, in declaration order."""
        return tuple(
            instrument(metric) for group in self.metrics.values() if group.sensor == sensor for metric in group.metrics
        )

    def cross_sensor_groups(self) -> tuple[CrossSensorGroup, ...]:
        """Return the declared cross-sensor groups, in declaration order."""
        return tuple(
            CrossSensorGroup(name=name, sensors=group.sensors, specs=tuple(instrument(m) for m in group.metrics))
            for name, group in self.metrics.items()
            if group.sensors is not None
        )

    def metric_plan(self) -> MetricPlan:
        """Return the declared metrics as the kernel's plan for one session."""
        return MetricPlan(
            sensors={
                name: SensorMetrics(sensor.type, self.stream_specs(name), expected_hz=sensor.expected_hz)
                for name, sensor in self.sensors.items()
            },
            groups=self.cross_sensor_groups(),
            thresholds=self.checks.thresholds.to_thresholds(),
            clock_mappings=self._sensor_clock_mappings(),
        )

    def _sensor_clock_mappings(self) -> dict[str, ClockMapping]:
        """Build each sensor's declared clock mapping, by sensor name."""
        if not any(sensor.clock_mapping for sensor in self.sensors.values()):
            return {}
        built = build_clock_mappings(self.clock_mappings)
        return {
            name: built[sensor.clock_mapping]
            for name, sensor in self.sensors.items()
            if sensor.clock_mapping is not None
        }

    def index_uris(self) -> tuple[str, ...]:
        """Return the distinct mp4-index manifests the sensors name, in declaration order."""
        uris = (
            sensor.container.index_uri
            for sensor in self.sensors.values()
            if isinstance(sensor.container, Mp4ContainerConfig) and sensor.container.index_uri is not None
        )
        return tuple(dict.fromkeys(uris))


def _known_metric(group_name: str, metric: str) -> InstrumentSpec:
    try:
        return instrument(metric)
    except KeyError as exc:
        msg = f"metric group {group_name!r}: {exc.args[0]}"
        raise ValueError(msg) from None


class DataIntegrityPipelineOutputConfig(DataIntegrityOutputConfig):
    """The pipeline's output, whose store is required: the committed rows are a run's whole output."""

    store_root: str = Field(
        description=(
            "Local directory or s3:// prefix the run's rows are written to; az:// is not supported. "
            "Required, since the store is the only thing a pipeline run leaves behind."
        ),
        examples=["s3://example-bucket/di_store/"],
    )


class DataIntegrityPipelineConfig(ResolvedDataIntegrityConfig):
    """The ``data-integrity`` pipeline's config: the shared contract with a required store.

    Both executors share one ``kind``, so the store requirement cannot key on a
    discriminator; the pipeline resolves its configs with this model instead. A null
    store would measure a whole dataset and record none of it, so the schema,
    ``pipeline validate``, ``pipeline render``, and the run all refuse one, while the
    ``di`` tool still accepts the same file through ``ResolvedDataIntegrityConfig``.
    """

    output: DataIntegrityPipelineOutputConfig
