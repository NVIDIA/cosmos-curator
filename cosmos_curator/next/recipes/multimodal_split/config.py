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

"""Typed config and resolution for Curator Next ``multimodal-split``."""

import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, Self
from urllib.parse import unquote, urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cosmos_curator.core.utils.storage.s3_validation import validate_configured_s3_location
from cosmos_curator.next.core.config import CheckpointedExecutionConfig, apply_dotted_overrides
from cosmos_curator.next.recipes.mp4_index.timestamp_field_selection import CameraAlignmentField

_MODEL_CONFIG = ConfigDict(frozen=True, strict=True, extra="forbid")
_NS_PER_SECOND = 1_000_000_000
_SENSOR_KEY_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")

# Both defaults separate a fix that arrived late from one that never arrived.
#
# A 1 Hz receiver does not tick at exactly 1 Hz: measured across real sessions,
# consecutive fixes land within about +/-15 us of the nominal second. A dropped
# fix instead leaves a gap near two seconds. So the useful bound sits well above
# the jitter and well below a drop, and anything set at the nominal interval
# itself refuses healthy data -- which is what an interval of 1000.002 ms did.
#
# Half the gap bound, because the furthest a grid point can sit from the nearer
# of two fixes is half the distance between them.
_DEFAULT_MAX_DELTA_MS = 750.0
_DEFAULT_MAX_GAP_MS = 1500.0
_BITRATE_SUFFIXES = frozenset({"K", "M"})
_BITRATE_PATTERN = r"^[1-9][0-9]*(?:\.[0-9]+)?[KkMm]$"
_SUPPORTED_SCHEMES = frozenset({"s3", "file"})
_YAML_SUFFIXES = frozenset({".yaml", ".yml"})
_PARENT_SEGMENT = ".."
_RESERVED_PATH_SEGMENTS = frozenset({".", _PARENT_SEGMENT})
# ``urlsplit`` deletes these from a URI outright rather than rejecting it, which
# WHATWG requires and RFC 3986 does not. All three are legal in POSIX filenames
# and S3 keys.
_URI_STRIPPED_WHITESPACE = ("\t", "\n", "\r")

SchemaVersion = Literal[1]
MultimodalSplitKind = Literal["multimodal-split"]
# One member today. Supporting another encoder is adding it here and nowhere else.
MultimodalSplitVideoEncoder = Literal["libopenh264"]

# Widened as each kind lands. A config naming a kind the recipe cannot process
# yet is refused at load, rather than discovering it after a listing pass.
MultimodalSplitSensorType = Literal["camera", "egotrajectory", "gps", "imu"]

#: How a sensor's samples are placed on the clip's grid.
#:
#: ``nearest_neighbor`` selects the closest recorded sample for each grid point
#: and invents nothing, so a row is a measurement that really happened, carrying
#: whatever staleness the gap to it implies. ``interpolate`` derives a value
#: between the two fixes bracketing the grid point, which reads more smoothly
#: and is a value no instrument reported.
#:
#: Which is right depends on the source and on what a consumer does with it,
#: which is why it is configured rather than decided here.
MultimodalSplitSampling = Literal["nearest_neighbor", "interpolate"]

SENSOR_TYPE_CAMERA = "camera"

#: Kinds whose source artifact is an MCAP, so planning takes their bounds from a
#: topic rather than from a camera index. Says nothing about how they are cut.
MCAP_SENSOR_TYPES: frozenset[str] = frozenset({"egotrajectory", "gps", "imu"})

#: Kinds cut by copying records at the rate they were recorded. With
#: ``ALIGNED_SENSOR_TYPES`` this partitions ``MCAP_SENSOR_TYPES``, and the
#: splitter refuses a kind in neither rather than guessing how to cut it.
#:
#: An egotrajectory is recorded at 100 Hz and consumed at that rate -- lidar
#: motion compensation wants a pose at each point's own instant, not at a video
#: frame's. Resampling onto the clip grid would throw away two thirds of it
#: before any consumer saw it, so the clip carries what the sensor recorded and
#: ``core.sensors.alignment.ego_trajectory`` derives poses from that when a
#: consumer wants them on a grid.
#:
#: IMU is here for a sharper version of the same reason: at ~100-200 Hz,
#: nearest/interpolate (``ALIGNED_SENSOR_TYPES``'s two policies) would each
#: throw away all but one or two samples per grid interval, and neither
#: recovers what a consumer actually wants from an inertial stream -- a pose
#: delta integrated over the interval, not a point sample of one. That
#: integration is ``core.sensors.sensors.preintegrated_imu_sensor``'s job,
#: deliberately deferred to whenever a consumer needs it against whatever grid
#: it needs it on, rather than frozen into this clip against this one.
COPIED_SENSOR_TYPES: frozenset[str] = frozenset({"egotrajectory", "imu"})

#: Kinds cut by placing samples on the clip's grid, the same grid the cameras
#: are resampled onto.
#:
#: The opposite situation from a copied sensor: GPS arrives at 1 Hz against a
#: 30 Hz grid, so the grid is denser than the source and this is upsampling, not
#: discarding. Sharing the cameras' grid is what makes row *i* of the video and
#: row *i* of the position the same instant, which is the whole reason an
#: episode has one timeline.
ALIGNED_SENSOR_TYPES: frozenset[str] = frozenset({"gps"})


class MultimodalSplitInputConfig(BaseModel):
    """Select session IDs from immediate prefix children or a session ID list file.

    List-file IDs are joined to ``input_path_prefix``. Selection runs on the driver.
    """

    model_config = _MODEL_CONFIG

    input_path_prefix: str = Field(
        min_length=1,
        description="Local directory or s3:// prefix holding one child per recording session.",
        examples=["s3://example-bucket/recordings"],
    )
    session_id_list_path: str | None = Field(
        default=None,
        description="Optional newline-delimited UTF-8 file of session IDs to join to input_path_prefix.",
        examples=["s3://example-bucket/sessions.txt"],
    )
    mp4_index_uri: str = Field(
        min_length=1,
        description="Required manifest.lance URI produced by mp4-index. Each camera must have a current, usable record "
        "supplying its configured indexed clock and decode metadata.",
        examples=["s3://example-bucket/mp4-index/manifest.lance"],
    )
    limit: int | None = Field(
        default=None,
        ge=1,
        description="Optional cap applied after session ID normalization, deduplication, and sorting.",
    )

    @field_validator("input_path_prefix")
    @classmethod
    def _validate_input_path_prefix(cls, prefix: str) -> str:
        return _validate_location(prefix, strip_trailing_slash=True)

    @field_validator("session_id_list_path", "mp4_index_uri")
    @classmethod
    def _validate_session_id_list_path(cls, path: str | None) -> str | None:
        if path is None:
            return None
        return _validate_location(path, strip_trailing_slash=False)


class MultimodalSplitClipConfig(BaseModel):
    """Configure episode duration and the shared camera/GPS sampling grid.

    Fixed-duration episodes are contiguous and non-overlapping; shorter tails are
    dropped. Copied MCAP sensors retain their recorded sampling rate.
    """

    model_config = _MODEL_CONFIG

    duration_s: float = Field(
        default=10.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Duration of one clip in seconds.",
    )
    sampling_fps: int = Field(
        default=30,
        ge=1,
        description="Rate the episode timeline is sampled at; every sensor is sampled or derived against it.",
    )
    whole_session: bool = Field(
        default=False,
        description="Treat the entire session as one clip instead of tiling it into duration_s spans. "
        "duration_s is unused in this mode. Requires exactly one camera and no other sensors.",
    )

    @model_validator(mode="after")
    def _validate_clip_geometry(self) -> Self:
        """Reject fractional frame counts unless whole-session mode is enabled.

        Raises:
            ValueError: If ``duration_s * sampling_fps`` is not an integer.

        """
        if self.whole_session:
            return self
        frames_per_clip = Decimal(str(self.duration_s)) * self.sampling_fps
        if frames_per_clip % 1 != 0:
            msg = (
                f"clip.duration_s ({self.duration_s}) at clip.sampling_fps ({self.sampling_fps}) is "
                f"{format(frames_per_clip.normalize(), 'f')} frames, which is not a whole number. A clip is a "
                f"whole number of sampled frames, so adjust the duration or the rate"
            )
            raise ValueError(msg)
        return self


class EncoderOpenH264Config(BaseModel):
    """Configure bitrate-controlled H.264 encoding without audio.

    ``libopenh264`` does not support constant-quality rate control.
    """

    model_config = _MODEL_CONFIG

    video_encoder: MultimodalSplitVideoEncoder = "libopenh264"
    video_bitrate: str = Field(
        default="4M",
        pattern=_BITRATE_PATTERN,
        description="Target video bitrate as a magnitude and a K or M suffix, such as 4M or 800K.",
    )
    gop_size: int = Field(
        default=30,
        ge=1,
        description="Number of frames from one keyframe to the next, so 30 at 30 fps is a keyframe each "
        "second. Smaller seeks more precisely and costs size: measured on 4K footage a clip is roughly "
        "twice the nominal bitrate at 5, and one per second at 30.",
    )
    faststart: bool = Field(
        default=True,
        description="Write the MP4 index ahead of the media, so a reader finds it without a second fetch.",
    )

    @field_validator("video_bitrate", mode="before")
    @classmethod
    def _canonicalize_bitrate(cls, value: object) -> object:
        """Normalize valid bitrate spellings; leave invalid input for field validation."""
        if not isinstance(value, str):
            return value
        magnitude, suffix = value[:-1], value[-1:]
        if not magnitude or suffix.upper() not in _BITRATE_SUFFIXES:
            return value
        try:
            parsed = Decimal(magnitude)
        except ArithmeticError:
            return value
        return f"{format(parsed.normalize(), 'f')}{suffix.upper()}"


class MultimodalSplitVideoConfig(BaseModel):
    """Configure camera encoding and the rig-wide nearest-frame tolerance.

    ``max_delta_s`` bounds each selected frame's distance from its grid timestamp.
    """

    model_config = _MODEL_CONFIG

    max_delta_s: float = Field(
        default=0.05,
        gt=0.0,
        allow_inf_nan=False,
        description="How far in seconds a source frame may sit from a grid timestamp and still be selected.",
    )
    encoder: EncoderOpenH264Config = Field(default_factory=EncoderOpenH264Config)

    @property
    def max_delta_ns(self) -> int:
        """Return the frame-alignment tolerance rounded to integer nanoseconds."""
        return round(self.max_delta_s * _NS_PER_SECOND)


class MultimodalSplitSensorConfig(BaseModel):
    """Configure one camera, GPS, IMU, or egotrajectory source within a session.

    ``uri_pattern`` must be relative, contain no ``..`` segments, and use ``*``
    only as a whole path segment. Sampling policies apply only to GPS; topics
    apply only to MCAP sensors.
    """

    model_config = _MODEL_CONFIG

    sensor_type: MultimodalSplitSensorType = Field(
        description="What kind of sensor this is, which decides how it is cut.",
    )
    uri_pattern: str = Field(
        min_length=1,
        description="Path to the artifact relative to a session URI, such as */camera_front.mp4.",
    )
    topic: str | None = Field(
        default=None,
        min_length=1,
        description="MCAP topic to cut. Defaults to the file's only topic, and is required when it has several.",
    )
    required: bool = Field(
        default=True,
        description="Whether a session missing this sensor is refused, or produces episodes without it.",
    )
    camera_alignment_fields: list[CameraAlignmentField] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Camera-only timestamp preference order; use the first complete column for the entire video. "
            "Defaults to [eof_ns] for cameras. Container PTS requires explicit inclusion; SOF/MOE require mp4-index."
        ),
    )
    sampling: MultimodalSplitSampling | None = Field(
        default=None,
        description=(
            "How samples are placed on the clip grid. Required for a sensor that is aligned rather than copied."
        ),
    )
    max_delta_ms: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            f"How stale a nearest-neighbour row may be before the clip is refused. Defaults to "
            f"{_DEFAULT_MAX_DELTA_MS:g}."
        ),
    )
    max_gap_ms: float | None = Field(
        default=None,
        gt=0.0,
        allow_inf_nan=False,
        description=(
            f"How far apart the two fixes bracketing an interpolated row may be before the clip is refused. "
            f"Defaults to {_DEFAULT_MAX_GAP_MS:g}."
        ),
    )

    @property
    def max_delta_ns(self) -> int:
        """Return the nearest-neighbor tolerance rounded to integer nanoseconds."""
        return round((self.max_delta_ms if self.max_delta_ms is not None else _DEFAULT_MAX_DELTA_MS) * 1_000_000)

    @property
    def max_gap_ns(self) -> int:
        """Return the interpolation gap bound rounded to integer nanoseconds."""
        return round((self.max_gap_ms if self.max_gap_ms is not None else _DEFAULT_MAX_GAP_MS) * 1_000_000)

    @property
    def sampling_bound_ns(self) -> int | None:
        """Return the active sampling policy's bound in nanoseconds, or None."""
        if self.sampling == "nearest_neighbor":
            return self.max_delta_ns
        if self.sampling == "interpolate":
            return self.max_gap_ns
        return None

    @model_validator(mode="after")
    def _validate_sampling_applies(self) -> Self:
        """Require GPS sampling and reject policies or bounds that do not apply."""
        aligned = self.sensor_type in ALIGNED_SENSOR_TYPES
        if aligned and self.sampling is None:
            msg = f"sensor_type {self.sensor_type!r} is placed on the clip grid, so sampling must be set"
            raise ValueError(msg)
        if not aligned and self.sampling is not None:
            msg = f"sensor_type {self.sensor_type!r} is not placed on the clip grid, so sampling cannot be set"
            raise ValueError(msg)

        # Each bound belongs to one policy. Accepting the other one silently
        # would let a config state a tolerance the run never applies.
        bound_for = {"nearest_neighbor": "max_delta_ms", "interpolate": "max_gap_ms"}
        for policy, field in bound_for.items():
            unused = self.sampling != policy and getattr(self, field) is not None
            if unused:
                applies = f"sampling {policy!r}" if self.sampling is not None else "an aligned sensor"
                msg = f"{field} applies to {applies}, so it cannot be set here"
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _validate_topic_applies(self) -> Self:
        """Reject configured topics on non-MCAP sensors."""
        if self.topic is not None and self.sensor_type not in MCAP_SENSOR_TYPES:
            msg = f"sensor_type {self.sensor_type!r} carries no topics, so topic cannot be set"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _validate_camera_alignment_fields(self) -> Self:
        """Resolve camera defaults and reject camera clocks on other modalities."""
        if self.sensor_type == SENSOR_TYPE_CAMERA:
            if self.camera_alignment_fields is None:
                object.__setattr__(self, "camera_alignment_fields", ["eof_ns"])
        elif self.camera_alignment_fields is not None:
            msg = f"camera_alignment_fields applies only to cameras, not {self.sensor_type!r}"
            raise ValueError(msg)
        return self

    @field_validator("uri_pattern")
    @classmethod
    def _validate_uri_pattern(cls, pattern: str) -> str:
        if pattern != pattern.strip():
            msg = "sensor uri_pattern cannot have leading or trailing whitespace"
            raise ValueError(msg)
        if "://" in pattern or pattern.startswith("/"):
            msg = (
                f"sensor uri_pattern {pattern!r} must be relative to a session, so it can be joined "
                f"onto any session URI. Drop the scheme or the leading slash"
            )
            raise ValueError(msg)
        _reject_parent_segments(pattern, pattern)
        for segment in pattern.split("/"):
            # A whole segment may be a wildcard, so a config need not know which
            # recorder holds a sensor. Part of one may not: that matches on file
            # names rather than on layout, and resolves differently as names change.
            if "*" in segment and segment != "*":
                msg = (
                    f"sensor uri_pattern {pattern!r} may use * as a whole path segment, not inside one. "
                    f"Write */name.mp4 rather than rec*/name.mp4"
                )
                raise ValueError(msg)
        return pattern


class MultimodalSplitOutputConfig(BaseModel):
    """Output root for camera artifacts, diagnostics, and canonical episodes."""

    model_config = _MODEL_CONFIG

    path: str = Field(
        min_length=1,
        description="Local directory or s3:// prefix containing sessions/, errors/, and episodes.lance.",
    )

    # Publication deliberately remains in schema v1: it is unconditional,
    # derives episodes.lance from output.path, and adds no setting or opt-out.
    @property
    def episodes_lance_uri(self) -> str:
        """Return the fixed canonical episode-table location beneath the output root."""
        if "://" not in self.path:
            return f"{self.path.rstrip('/')}/episodes.lance"
        # Preserve URI root separators: stripping the whole ``file:///`` string
        # would turn the filesystem root into the relative-looking ``file:``.
        parsed = urlsplit(self.path)
        return parsed._replace(path=f"{parsed.path.rstrip('/')}/episodes.lance").geturl()

    @field_validator("path")
    @classmethod
    def _validate_path(cls, path: str) -> str:
        return _validate_location(path, strip_trailing_slash=True)


class SpanPlannerResources(BaseModel):
    """Configure the CPU reservation per session-planning task."""

    model_config = _MODEL_CONFIG

    num_cpus: float = Field(
        default=0.125,
        gt=0.0,
        le=1.0,
        description="CPU one planning task reserves; measured at 0.13 over S3.",
    )


class CreateEpisodeResources(BaseModel):
    """CPU and heap reserved by one processing actor."""

    model_config = _MODEL_CONFIG

    num_cpus: float = Field(default=1.0, gt=0.0, description="CPU reserved by one processing actor.")
    memory_gb: float | None = Field(
        default=None,
        gt=0.0,
        description="Heap reserved per actor in GiB, or null for Ray's default; this is not a memory cap.",
    )


class MultimodalSplitExecutionConfig(CheckpointedExecutionConfig):
    """Configure resources, storage access, and progress reporting.

    Execution settings are excluded from output identities and contract digests.
    """

    model_config = _MODEL_CONFIG

    progress: bool = Field(
        default=False,
        description="Draw Ray Data progress bars. Off by default: a batch run writes to a log.",
    )
    storage_profile: str = Field(
        default="default",
        min_length=1,
        description="Profile name used to build storage clients for reads and writes.",
    )
    read_buffer_bytes: int | None = Field(
        default=None,
        ge=1,
        description="Read buffer bytes; null uses 8 MiB for planned camera ranges and smart_open's 128 KiB for MCAP.",
    )
    rows_per_checkpoint: int = Field(default=1, ge=1)
    span_planner: SpanPlannerResources = Field(default_factory=SpanPlannerResources)
    create_episode: CreateEpisodeResources = Field(default_factory=CreateEpisodeResources)


class ResolvedMultimodalSplitConfig(BaseModel):
    """Validate and resolve a versioned ``multimodal-split`` configuration.

    Requires input, sensors, and output. Clip, video, and execution settings have
    defaults. At least one camera is required.
    """

    model_config = _MODEL_CONFIG

    schema_version: SchemaVersion
    kind: MultimodalSplitKind
    input: MultimodalSplitInputConfig
    sensors: dict[str, MultimodalSplitSensorConfig] = Field(
        min_length=1,
        description="Sensor key to artifact. Every entry is written for every clip.",
    )

    @model_validator(mode="after")
    def _validate_a_camera_is_configured(self) -> Self:
        """Reject configurations without a camera."""
        if not self.cameras:
            kinds = ", ".join(sorted({sensor.sensor_type for sensor in self.sensors.values()})) or "none"
            msg = f"sensors must include at least one camera, which defines the episode timeline; got {kinds}"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _validate_whole_session_is_a_single_camera(self) -> Self:
        """Require exactly one camera and no other sensors in whole-session mode."""
        if not self.clip.whole_session:
            return self
        if len(self.cameras) != 1 or self.mcap_sensors:
            msg = (
                f"clip.whole_session requires exactly one camera and no other sensors, got "
                f"{len(self.cameras)} camera(s) and {len(self.mcap_sensors)} other sensor(s)"
            )
            raise ValueError(msg)
        return self

    output: MultimodalSplitOutputConfig
    clip: MultimodalSplitClipConfig = Field(default_factory=MultimodalSplitClipConfig)
    video: MultimodalSplitVideoConfig = Field(default_factory=MultimodalSplitVideoConfig)
    execution: MultimodalSplitExecutionConfig = Field(default_factory=MultimodalSplitExecutionConfig)

    @property
    def cameras(self) -> dict[str, MultimodalSplitSensorConfig]:
        """Return camera configurations keyed by sensor name."""
        return {key: sensor for key, sensor in self.sensors.items() if sensor.sensor_type == SENSOR_TYPE_CAMERA}

    @property
    def mcap_sensors(self) -> dict[str, MultimodalSplitSensorConfig]:
        """Return MCAP sensor configurations keyed by sensor name."""
        return {key: sensor for key, sensor in self.sensors.items() if sensor.sensor_type in MCAP_SENSOR_TYPES}

    @field_validator("sensors")
    @classmethod
    def _validate_sensor_keys(
        cls, sensors: dict[str, MultimodalSplitSensorConfig]
    ) -> dict[str, MultimodalSplitSensorConfig]:
        for key in sensors:
            # "." and "." * 2 match the character class but name a directory rather than sit in one.
            if not _SENSOR_KEY_PATTERN.fullmatch(key) or key in _RESERVED_PATH_SEGMENTS:
                msg = (
                    f"sensor key {key!r} is written into output paths, so it must be a single path "
                    f"segment of letters, digits, dots, dashes, or underscores"
                )
                raise ValueError(msg)
        return sensors


_TEMPLATE_BASE: dict[str, Any] = {
    "schema_version": 1,
    "kind": "multimodal-split",
    "input": {
        "input_path_prefix": "s3://example-bucket/recordings",
        "mp4_index_uri": "s3://example-bucket/mp4-index/manifest.lance",
    },
    "sensors": {"front": {"sensor_type": "camera", "uri_pattern": "*/camera_front.mp4"}},
    "output": {"path": "s3://example-bucket/media"},
}
# Settings that default to null are dumped away by ``exclude_none``, so the ones
# an operator would otherwise never discover are named here instead.
_TEMPLATE_PREAMBLE = """\
# Every setting with a non-null default is shown; unchanged settings may be removed.
# These default to null, so they are omitted above and are named here instead:
#   input.session_id_list_path  read session IDs from a file instead of listing the prefix
#   input.limit                 cap how many sessions are kept
#   execution.create_episode.memory_gb  heap reserved per episode creation actor, in GiB
#   sensors.<key>.topic         which topic to cut from an MCAP carrying more than one
#   sensors.<key>.sampling      nearest_neighbor or interpolate; required for a gps sensor
#   sensors.<key>.max_delta_ms  how stale a nearest_neighbor row may be
#   sensors.<key>.max_gap_ms    how far apart the fixes bracketing an interpolated row may be
"""


def config_template() -> dict[str, Any]:
    """Return a fresh editable config template containing all non-null defaults."""
    return ResolvedMultimodalSplitConfig.model_validate(_TEMPLATE_BASE).model_dump(mode="json", exclude_none=True)


def config_template_yaml() -> str:
    """Render the template as YAML for ``cosmos-curator pipeline template``."""
    return _TEMPLATE_PREAMBLE + yaml.safe_dump(config_template(), sort_keys=False)


def load_config(config_path: str | Path) -> ResolvedMultimodalSplitConfig:
    """Load and validate a ``multimodal-split`` config file."""
    return resolve_config(config_path)


def resolve_config(
    config_path: str | Path,
    overrides: tuple[str, ...] | list[str] = (),
) -> ResolvedMultimodalSplitConfig:
    """Load YAML or JSON, apply dotted overrides, and validate the configuration.

    Overrides use ``path.to.key=value`` with YAML scalar parsing. An empty value
    assigns an empty string; ``null`` or ``~`` assigns None.
    """
    path = Path(config_path)
    if not path.exists():
        msg = f"Config file not found: {path}"
        raise FileNotFoundError(msg)
    with path.open(encoding="utf-8") as handle:
        loaded: object = yaml.safe_load(handle) if path.suffix.lower() in _YAML_SUFFIXES else json.load(handle)
    if not isinstance(loaded, dict):
        msg = f"Config file must contain a mapping at the top level, got {type(loaded).__name__}: {path}"
        raise TypeError(msg)

    raw: dict[str, object] = loaded
    apply_dotted_overrides(raw, overrides)
    return ResolvedMultimodalSplitConfig.model_validate(raw)


def _validate_location(location: str, *, strip_trailing_slash: bool) -> str:
    """Canonicalize a local path, ``file://`` URI, or ``s3://`` URI.

    ``strip_trailing_slash`` applies to prefixes, whose trailing slashes are not
    meaningful, but never to object names such as the session ID list file.
    """
    if not location or not location.strip():
        msg = "Storage locations cannot be empty"
        raise ValueError(msg)
    if location != location.strip():
        msg = "Storage locations cannot have leading or trailing whitespace"
        raise ValueError(msg)

    if "://" not in location:
        _reject_parent_segments(location, location)
        return _strip_trailing_slash(location) if strip_trailing_slash else location

    raw_scheme, remainder = location.split("://", maxsplit=1)
    scheme = raw_scheme.lower()
    if scheme not in _SUPPORTED_SCHEMES:
        msg = f"Unsupported storage scheme in {location!r}; expected local paths, file:// URIs, or s3:// URIs"
        raise ValueError(msg)

    normalized = f"{scheme}://{remainder}"
    if any(character in normalized for character in _URI_STRIPPED_WHITESPACE):
        # Unlike '?' and '#', these do not truncate: they vanish, leaving a
        # location that names a different directory and looks entirely ordinary.
        # ``file:///data/rec\tord`` canonicalizes to ``file:///data/record``.
        msg = (
            f"Storage location {location!r} contains a tab, carriage return, or newline, which URI parsing "
            f"deletes as whitespace. Percent-encode them as %09, %0D, and %0A, or pass the location as a "
            f"plain path instead of a URI"
        )
        raise ValueError(msg)

    parsed = urlsplit(normalized)
    if parsed.query or parsed.fragment:
        # ``?`` and ``#`` are URI delimiters, so ``urlsplit`` drops everything from
        # the first one onwards out of ``path``. Both are legal in POSIX directory
        # names and S3 keys, so an unencoded one does not fail: it silently names a
        # shorter location than the author wrote. ``file:///data/my#dir`` reads
        # ``/data/my``. Rejecting is the only option that cannot lose data, since a
        # bare local path and a percent-encoded URI both express the real name.
        msg = (
            f"Storage location {location!r} contains an unencoded '?' or '#'. "
            f"Percent-encode them as %3F and %23, or pass the location as a plain path instead of a URI"
        )
        raise ValueError(msg)
    if scheme == "file":
        if parsed.netloc not in {"", "localhost"} or not parsed.path:
            msg = f"Unsupported local file URI: {location}"
            raise ValueError(msg)
        _reject_parent_segments(location, unquote(parsed.path))
    else:
        _reject_parent_segments(location, parsed.path)

    canonical = _strip_trailing_slash(normalized) if strip_trailing_slash else normalized
    if scheme == "s3":
        _validate_s3_location(canonical)
    return canonical


def _validate_s3_location(location: str) -> str:
    """Run the storage layer's own bucket and key validation at config time.

    Checking here moves failures from the middle of a run to
    ``cosmos-curator pipeline validate``. The shared helper also adds the
    config-only rejection of ``*`` and ``?``; ``S3Prefix`` must accept those
    characters because listings can return real object keys containing them.
    """
    validate_configured_s3_location(location)
    return location


def _reject_parent_segments(location: str, path: str) -> None:
    """Reject ``..`` segments, which no reader here can agree on how to resolve.

    Locally, ``..`` after a symlink means two different directories at once: the
    kernel resolves the link first, so ``os.scandir`` lists the link target's
    parent, while ``os.path.abspath`` cancels the segment lexically and names the
    link's own parent. Discovery needs both -- it lists with one and builds
    ``session_uri`` with the other -- so a prefix like ``/data/latest/..`` would
    emit URIs under a directory whose children were never listed.

    In S3 there is no divergence but no meaning either: keys are opaque, so
    ``..`` is a literal name component rather than a parent reference.

    Neither reading is worth guessing at, and an absolute path always says what
    was meant, so ``..`` is rejected before any listing happens.
    """
    if _PARENT_SEGMENT in path.split("/"):
        msg = (
            f"Storage location {location!r} contains a '..' segment. "
            f"Write the location it resolves to instead: '..' names one directory before a symlink "
            f"and another after it, and is a literal key component in S3"
        )
        raise ValueError(msg)


def _strip_trailing_slash(location: str) -> str:
    """Drop trailing slashes from the location itself, never from its scheme.

    Stripping the whole string would turn ``s3://`` into ``s3:`` and ``file:///``
    into ``file:``. Neither is recognized as a remote path afterwards, so both
    would silently degrade into a path relative to the driver's working
    directory instead of failing.
    """
    scheme, separator, _ = location.partition("://")
    if not separator:
        return location.rstrip("/") or "/"

    parsed = urlsplit(location)
    if scheme != "file" and not parsed.netloc:
        msg = f"Storage location {location!r} names a scheme but no location"
        raise ValueError(msg)

    # Strip the path only. Stripping the whole string drops the authority too, so
    # ``file://localhost/`` would become ``file://localhost``, which has no path
    # and is rejected later by the very code meant to read it.
    stripped_path = parsed.path.rstrip("/")
    if scheme == "file" and not stripped_path:
        stripped_path = "/"
    return parsed._replace(path=stripped_path).geturl()
