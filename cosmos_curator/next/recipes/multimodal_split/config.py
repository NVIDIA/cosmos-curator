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

"""Typed config for Curator Next ``multimodal-split``."""

import re
from decimal import Decimal
from typing import Literal, Self
from urllib.parse import unquote, urlsplit

from pydantic import Field, field_validator, model_validator

from cosmos_curator.core.utils.storage.s3_validation import validate_configured_s3_location
from cosmos_curator.next.core.config import CheckpointedExecutionConfig, ConfigSection, RecipeConfig
from cosmos_curator.next.utils.uris import join_location

_NS_PER_SECOND = 1_000_000_000
_SENSOR_KEY_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


_BITRATE_SUFFIXES = frozenset({"K", "M"})
_BITRATE_PATTERN = r"^[1-9][0-9]*(?:\.[0-9]+)?[KkMm]$"
_SUPPORTED_SCHEMES = frozenset({"s3", "file"})
_PARENT_SEGMENT = ".."
_RESERVED_PATH_SEGMENTS = frozenset({".", _PARENT_SEGMENT})
# ``urlsplit`` deletes these from a URI outright rather than rejecting it, which
# WHATWG requires and RFC 3986 does not. All three are legal in POSIX filenames
# and S3 keys.
_URI_STRIPPED_WHITESPACE = ("\t", "\n", "\r")

SchemaVersion = Literal[2]
MultimodalSplitKind = Literal["multimodal-split"]
# One member today. Supporting another encoder is adding it here and nowhere else.
MultimodalSplitVideoEncoder = Literal["libopenh264"]

# Widened as each kind lands. A config naming a kind the recipe cannot process
# yet is refused at load, rather than discovering it after a listing pass.
MultimodalSplitSensorType = Literal["camera", "egotrajectory", "gps", "imu"]

SENSOR_TYPE_CAMERA = "camera"
MCAP_SENSOR_TYPES: frozenset[str] = frozenset({"egotrajectory", "gps", "imu"})


class MultimodalSplitInputConfig(ConfigSection):
    """Select session IDs from immediate prefix children or a session ID list file.

    List-file IDs are joined to ``input_path_prefix``. Selection runs on the driver.
    """

    input_path_prefix: str = Field(
        min_length=1,
        description="Local directory or s3:// prefix holding one child per recording session.",
        examples=["s3://example-bucket/recordings"],
    )
    session_id_list_path: str | None = Field(
        default=None,
        description=(
            "Optional newline-delimited UTF-8 file of session IDs to join to input_path_prefix, read instead of "
            "listing the prefix."
        ),
        examples=["s3://example-bucket/sessions.txt"],
    )
    mp4_index_uri: str = Field(
        min_length=1,
        description="Required manifest.lance URI produced by mp4-index. Each camera must have a current, usable record "
        "supplying its configured indexed clock and decode metadata.",
        examples=["s3://example-bucket/mp4-index/manifest.lance"],
    )
    mcap_index_uri: str | None = Field(
        default=None,
        min_length=1,
        description="Manifest produced by mcap-index; required when MCAP sensors are configured.",
    )
    limit: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional cap on how many sessions are kept, applied after session ID normalization, deduplication, "
            "and sorting."
        ),
    )

    @field_validator("input_path_prefix")
    @classmethod
    def _validate_input_path_prefix(cls, prefix: str) -> str:
        return _validate_location(prefix, strip_trailing_slash=True)

    @field_validator("session_id_list_path", "mp4_index_uri", "mcap_index_uri")
    @classmethod
    def _validate_session_id_list_path(cls, path: str | None) -> str | None:
        if path is None:
            return None
        return _validate_location(path, strip_trailing_slash=False)


class MultimodalSplitClipConfig(ConfigSection):
    """Tile common source coverage into consecutive episode intervals."""

    duration_s: float = Field(default=10.0, gt=0.0, allow_inf_nan=False, description="Duration of one clip in seconds.")
    whole_session: bool = Field(
        default=False,
        description="Use common coverage as one interval; requires one camera and no MCAP sensors.",
    )


class EncoderOpenH264Config(ConfigSection):
    """Configure bitrate-controlled H.264 encoding without audio.

    ``libopenh264`` does not support constant-quality rate control.
    """

    video_encoder: MultimodalSplitVideoEncoder = Field(
        default="libopenh264",
        description="H.264 encoder; libopenh264 is the only one supported, and it has no constant-quality mode.",
    )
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


class MultimodalSplitVideoConfig(ConfigSection):
    """Encode source frames at each camera's nominal playback rate."""

    encoder: EncoderOpenH264Config = Field(
        default_factory=EncoderOpenH264Config, description="Encoding for every camera clip."
    )


class SensorTimeAxis(ConfigSection):
    """Select a complete indexed timestamp field and its declared clock."""

    field: str = Field(min_length=1, description="Indexed timestamp column used to select observations.")
    clock: str = Field(min_length=1, description="Clock domain declared by the source index.")


class MultimodalSplitSensorConfig(ConfigSection):
    """Select one indexed source stream and its measurement clock."""

    sensor_type: MultimodalSplitSensorType = Field(description="Sensor modality recorded in clip metadata.")
    uri_pattern: str = Field(min_length=1, description="Session-relative artifact pattern; * matches one path segment.")
    time_axis: SensorTimeAxis = Field(description="Complete indexed timestamps and their source clock.")
    topic: str | None = Field(
        default=None,
        min_length=1,
        description="MCAP topic selector; required when several channels match and channel_id is unset.",
    )
    channel_id: int | None = Field(
        default=None, ge=0, description="Native MCAP channel ID, as an alternative to topic."
    )
    required: bool = Field(default=True, description="Refuse sessions missing this source.")

    @model_validator(mode="after")
    def _validate_stream_selection(self) -> Self:
        if self.sensor_type == SENSOR_TYPE_CAMERA and (self.topic is not None or self.channel_id is not None):
            msg = "topic and channel_id apply only to MCAP sources"
            raise ValueError(msg)
        if self.topic is not None and self.channel_id is not None:
            msg = "choose an MCAP channel by topic or channel_id, not both"
            raise ValueError(msg)
        if self.sensor_type == SENSOR_TYPE_CAMERA and self.time_axis.field not in {
            "eof_ns",
            "sof_ns",
            "moe_ns",
            "pts_ns",
            "edited_pts_ns",
        }:
            msg = "camera time_axis.field must select an indexed acquisition or presentation timestamp"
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


class MultimodalSplitOutputConfig(ConfigSection):
    """Output root for sensor artifacts, diagnostics, and canonical episodes."""

    path: str = Field(
        min_length=1,
        description="Local directory or s3:// prefix containing sessions/, errors/, and episodes.lance.",
    )

    # Publication deliberately remains in schema v1: it is unconditional,
    # derives episodes.lance from output.path, and adds no setting or opt-out.
    @property
    def episodes_lance_uri(self) -> str:
        """Return the fixed canonical episode-table location beneath the output root."""
        return join_location(self.path, "episodes.lance")

    @field_validator("path")
    @classmethod
    def _validate_path(cls, path: str) -> str:
        return _validate_location(path, strip_trailing_slash=True)


class SpanPlannerResources(ConfigSection):
    """Configure the CPU reservation per session-planning task."""

    num_cpus: float = Field(
        default=0.125,
        gt=0.0,
        le=1.0,
        description="CPU one planning task reserves; measured at 0.13 over S3.",
    )


class CreateEpisodeResources(ConfigSection):
    """CPU and heap reserved by one processing actor."""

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

    progress: bool = Field(
        default=False,
        description="Draw Ray Data progress bars. Off by default: a batch run writes to a log.",
    )
    storage_profile: str = Field(
        default="default",
        min_length=1,
        description="Profile name used to build storage clients for reads and writes.",
    )
    max_items: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Maximum sessions in a new selection; saved selections resume unchanged and catalogs still catch up with "
            "every published session. None selects every pending session."
        ),
    )
    read_buffer_bytes: int | None = Field(
        default=None,
        ge=1,
        description="Read buffer bytes; null uses 8 MiB for planned camera ranges and smart_open's 128 KiB for MCAP.",
    )
    rows_per_checkpoint: int = Field(
        default=1, ge=1, description="Session results per checkpoint group, each written as one staged file."
    )
    span_planner: SpanPlannerResources = Field(
        default_factory=SpanPlannerResources, description="Resources one session-planning task reserves."
    )
    create_episode: CreateEpisodeResources = Field(
        default_factory=CreateEpisodeResources, description="Resources one episode-creation actor reserves."
    )


class ResolvedMultimodalSplitConfig(RecipeConfig):
    """Validate and resolve a versioned ``multimodal-split`` configuration.

    Requires input, sensors, and output. Clip, video, and execution settings have
    defaults. At least one camera is required.
    """

    schema_version: SchemaVersion
    kind: MultimodalSplitKind
    input: MultimodalSplitInputConfig = Field(
        description=(
            "Candidate sessions, selected on the driver: the immediate children of input_path_prefix, or the IDs "
            "in session_id_list_path joined to it."
        ),
    )
    sensors: dict[str, MultimodalSplitSensorConfig] = Field(
        min_length=1,
        description=(
            "Sensor key to artifact. Each sensor a session has is written for every one of its clips. At least one "
            "camera is required. Keys identify sensors in clip metadata, so "
            "each must be a single path segment of letters, digits, dots, dashes, or underscores."
        ),
    )

    @model_validator(mode="after")
    def _validate_source_contract(self) -> Self:
        if len({sensor.time_axis.clock for sensor in self.sensors.values()}) != 1:
            msg = "all sensors must declare one common source clock"
            raise ValueError(msg)
        if self.mcap_sensors and self.input.mcap_index_uri is None:
            msg = "input.mcap_index_uri is required for MCAP sensors"
            raise ValueError(msg)
        return self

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
    clip: MultimodalSplitClipConfig = Field(
        default_factory=MultimodalSplitClipConfig,
        description=("Consecutive source intervals over common coverage; partial tails are dropped."),
    )
    video: MultimodalSplitVideoConfig = Field(
        default_factory=MultimodalSplitVideoConfig,
        description="Camera encoding settings; source observations retain their recorded timestamps.",
    )
    execution: MultimodalSplitExecutionConfig = Field(
        default_factory=MultimodalSplitExecutionConfig,
        description=(
            "Resources, storage access, checkpointing, and progress; excluded from output identities and contract "
            "digests."
        ),
    )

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


def _validate_location(location: str, *, strip_trailing_slash: bool) -> str:
    """Validate a local path or file:// or s3:// URI and normalize URI schemes.

    Optionally strip trailing path slashes for prefixes; preserve object names otherwise.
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

    if "?" in normalized or "#" in normalized:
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
    parsed = urlsplit(normalized)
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
    """Validate the configured S3 bucket and key, rejecting wildcard locations."""
    validate_configured_s3_location(location)
    return location


def _reject_parent_segments(location: str, path: str) -> None:
    """Reject storage locations containing .. path segments."""
    if _PARENT_SEGMENT in path.split("/"):
        msg = (
            f"Storage location {location!r} contains a '..' segment. "
            f"Write the location it resolves to instead: '..' names one directory before a symlink "
            f"and another after it, and is a literal key component in S3"
        )
        raise ValueError(msg)


def _strip_trailing_slash(location: str) -> str:
    """Strip trailing path slashes while preserving URI authorities and filesystem roots."""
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
