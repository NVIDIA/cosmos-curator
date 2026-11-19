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

Four blocks, split by what they decide rather than by what they configure, plus one
optional block per non-camera sensor:

* ``input`` -- which sessions the run covers.
* ``checks`` -- what the verdicts mean. Every field here reaches a measurement or a
  threshold, so changing one changes what the stored rows say.
* ``gps`` -- whether each session's GPS recording is checked too, and how to find and
  judge it. Absent means cameras only, as before.
* ``output`` -- where the rows land.
* ``execution`` -- credentials and concurrency. Nothing here changes a verdict, which
  is why ``session_concurrency`` sits beside ``s3_profile_name`` rather than in
  ``checks``.

Deliberately Ray-free: the CLI, ``pipeline template`` and ``pipeline validate`` all
resolve a config without starting a cluster.
"""

from pathlib import Path
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from cosmos_curator.core.sensors.data_integrity.instruments import MAX_PERCENT, Thresholds
from cosmos_curator.next.core.config import ConfigSection, RecipeConfig
from cosmos_curator.next.recipes.mp4_index.timestamp_field_selection import CameraAlignmentField
from cosmos_curator.next.utils.uris import normalize_location

SchemaVersion = Literal[1]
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
        description="Explicit session paths: local directories, or s3:// / az:// prefixes.",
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
    limit: int | None = Field(
        default=None,
        ge=1,
        description="Max streams per session; null means no cap. Caps streams, never sessions.",
    )
    stream_globs: tuple[str, ...] = Field(
        default=(),
        description=(
            "Keep only streams whose path below the session matches one of these globs; "
            "empty (default) keeps every video found. '*' does not cross '/', '**' spans "
            "subdirectories. Set it where a session prefix also holds copies of its own cameras."
        ),
        examples=[["recorder-*/*"]],
    )
    mp4_index_uri: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "An mp4-index manifest.lance. Read each covered stream's timeline from the "
            "manifest instead of opening the video, using checks.camera_alignment_fields; "
            "check the rest as usual. Sessions are "
            "still discovered by listing, so a partly indexed dataset is fine. A manifest named "
            "here that cannot be read fails the run rather than falling back to the videos: the "
            "two paths report different timestamp_source values, so a run that fell back would "
            "measure some of its streams one way and the rest another."
        ),
        examples=["s3://example-bucket/mp4-index/manifest.lance"],
    )

    @field_validator("sessions", "session_roots", "stream_globs", mode="before")
    @classmethod
    def _coerce_sequence(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value

    @field_validator("mp4_index_uri")
    @classmethod
    def _normalize_manifest_uri(cls, uri: str | None) -> str | None:
        return None if uri is None else normalize_location(uri)

    @field_validator("sessions", "session_roots", "stream_globs")
    @classmethod
    def _reject_blank_entries(cls, paths: tuple[str, ...]) -> tuple[str, ...]:
        if any(not path.strip() for path in paths):
            msg = "session paths, roots and stream globs must be non-empty"
            raise ValueError(msg)
        return paths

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
            max_sensor_spread_ns=self.max_sensor_spread_ns,
            max_non_overlap_percent=self.max_non_overlap_percent,
        )


class DataIntegrityChecksConfig(ConfigSection):
    """What the metrics measure and how their results are judged.

    Only the knobs ``run_checks`` already takes. This is not the check-declaration
    format that ``data-integrity-design.md`` leaves open, and the name should not be
    read as a position on it.
    """

    expected_hz: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            "Expected sample rate for every camera stream. Null takes each stream's own nominal rate, "
            "which is the right default across a heterogeneous dataset; where a container reports "
            "none, the rate, gap and jitter metrics come back undefined for that stream. GPS streams "
            "use gps.expected_hz instead."
        ),
    )
    batch_size: int = Field(
        default=0,
        ge=0,
        description="Timestamps per metric update; 0 feeds the whole array at once.",
    )
    camera_alignment_fields: tuple[CameraAlignmentField, ...] = Field(
        default=("eof_ns",),
        min_length=1,
        description=(
            "Camera timestamp preference order; each stream is measured on the first one available to it, "
            "and a stream with none of them is recorded as an error. An indexed stream reads only its "
            "mp4-index record. EOF/SOF/MOE require mp4-index; other streams can read pts_ns / "
            "edited_pts_ns from their container. Under the default [eof_ns], a stream with no recorder EOF "
            "clock (no usable mp4-index row with eof_ns) is an error; use [eof_ns, edited_pts_ns] to measure "
            "such streams on container PTS instead."
        ),
        examples=[["eof_ns"], ["eof_ns", "edited_pts_ns"]],
    )
    thresholds: ThresholdsConfig = Field(
        default_factory=ThresholdsConfig,
        description="Pass/fail limits; a measurement at or below its limit passes.",
    )

    @field_validator("camera_alignment_fields", mode="before")
    @classmethod
    def _coerce_alignment_fields(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value

    @field_validator("camera_alignment_fields")
    @classmethod
    def _reject_repeated_alignment_fields(
        cls, fields: tuple[CameraAlignmentField, ...]
    ) -> tuple[CameraAlignmentField, ...]:
        if len(set(fields)) != len(fields):
            msg = f"camera_alignment_fields lists a field more than once: {list(fields)}"
            raise ValueError(msg)
        return fields


class GpsConfig(ConfigSection):
    """Check each session's GPS recording (an MCAP topic of ``foxglove.LocationFix``) alongside its cameras."""

    globs: tuple[str, ...] = Field(
        min_length=1,
        description=(
            "Globs, relative to each session, naming its GPS MCAP files. Matched independently of "
            "input.stream_globs and not counted toward input.limit. A session with cameras needs at "
            "least one match; with none it gets an errored GPS stream and reports ERROR."
        ),
        examples=[["recorder-*/gps.mcap"]],
    )
    topic: str = Field(
        default="/gps",
        min_length=1,
        description="MCAP topic holding the GPS messages.",
    )
    expected_hz: float = Field(
        default=1.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Expected GPS fix rate, which the rate, gap and jitter metrics are judged against.",
    )

    @field_validator("globs", mode="before")
    @classmethod
    def _coerce_globs(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value

    @field_validator("globs")
    @classmethod
    def _reject_blank_globs(cls, globs: tuple[str, ...]) -> tuple[str, ...]:
        if any(not glob.strip() for glob in globs):
            msg = "gps.globs entries must be non-empty"
            raise ValueError(msg)
        return globs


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
            # get_lance_storage_options raises on az:// rather than write an
            # unauthenticated store. Reading *sessions* from az:// is unaffected.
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

    The three credential fields are named individually rather than folded into one
    ``storage_profile`` because ``run_checks``, ``discover_streams`` and
    ``content_identity`` already take them that way and this recipe passes them
    through. ``s3_profile_name`` is an AWS named profile, which is not the same thing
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
    azure_profile_name: str = Field(
        default="default",
        min_length=1,
        description=(
            "Profile in the Azure credentials file (COSMOS_AZURE_PROFILE_PATH, default "
            "/dev/shm/azure_creds_file) for az:// sessions and streams."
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
    # own map retry never sees a failure here. Honoured by both executors, so one config
    # cannot mean three attempts under Ray and one under `di`; what exhausting them
    # *means* does differ, because only a pipeline run asks for unreachable streams to be
    # raised rather than reported -- see session_runner.InfrastructureError.
    stream_attempts: int = Field(
        default=3,
        ge=1,
        description=(
            "Attempts per stream when a read fails with a transient transport error, such as a timeout or "
            "a reset connection; other failures are not retried."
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
    """Canonical v1 contract for Curator Next ``data-integrity``, as the Ray-free ``di`` tool reads it.

    The pipeline reads the same files through :class:`DataIntegrityPipelineConfig`,
    which differs only in requiring a store.
    """

    schema_version: SchemaVersion
    kind: DataIntegrityKind
    input: DataIntegrityInputConfig = Field(
        description=(
            "Sessions to check: any combination of sessions, session_list_uri and session_roots, at least "
            "one of them non-empty. Their union is deduplicated, a session nested inside another is measured "
            "as part of it, and an expansion yielding zero sessions is an error. The single-session di tool "
            "takes only sessions, with exactly one entry."
        ),
    )
    checks: DataIntegrityChecksConfig = Field(default_factory=DataIntegrityChecksConfig)
    # Defaulted now that ``store_root`` is optional, so a ``di`` config that only wants a
    # report on stdout need not carry an ``output`` block at all. A pipeline config still
    # must name a store, which DataIntegrityPipelineConfig requires.
    output: DataIntegrityOutputConfig = Field(default_factory=DataIntegrityOutputConfig)
    execution: DataIntegrityExecutionConfig = Field(default_factory=DataIntegrityExecutionConfig)
    gps: GpsConfig | None = Field(
        default=None,
        description=(
            "Also check each session's GPS recording; null checks cameras only. To check GPS, set e.g. "
            "gps: {globs: [recorder-*/gps.mcap]}, or --set 'gps={globs: [recorder-*/gps.mcap]}'. A session "
            "with cameras but no matching GPS file errors."
        ),
    )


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
