# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration for encoding pending fragments of an append-only video-cut table."""

import copy
import enum
from collections.abc import Mapping
from decimal import Decimal
from types import MappingProxyType
from typing import Annotated, Final, Literal, Self, cast

import attrs
from pydantic import Field, Strict, field_validator, model_validator

from cosmos_curator.next.core.config import Concurrency, ConfigSection, RecipeConfig
from cosmos_curator.next.enrichment.config import EnrichmentExecutionConfig
from cosmos_curator.next.media.spans import nearest_integer_frame_rate
from cosmos_curator.next.utils.identity import canonical_digest
from cosmos_curator.next.utils.uris import normalize_location


class VideoBitrateBasis(enum.StrEnum):
    """Name the rule that chose a source's target video bit rate; logged with it, not stored per clip."""

    # Configured video_bitrate when source_relative_bitrate is unset.
    FIXED = "fixed"
    # Measured source video rate multiplied by its codec factor.
    SCALED_SOURCE_RATE = "scaled_source_rate"
    # Configured video_bitrate for an unlisted codec or an absent or zero source rate under source_relative_bitrate.
    FIXED_FALLBACK = "fixed_fallback"


class UnsupportedFrameRateError(ValueError):
    """For integer retiming, a valid positive source rate rounds to zero or outside its displayed frames' rate range."""


@attrs.define(frozen=True)
class SourceTranscodeSettings:
    """Per-source FFmpeg media settings resolved once before encoding a source's spans."""

    video_encoder: str
    video_bitrate: str
    video_bitrate_basis: VideoBitrateBasis
    audio_mode: str
    frame_rate: int | None


class InputConfig(ConfigSection):
    """Latest span table, enriched one full fragment at a time."""

    media_root: str = Field(
        min_length=1,
        description=(
            "Video-cut media root; clips are written under <media_root>/clips. input.spans_lance_uri defaults to "
            "<media_root>/lance and output.staging_root_uri to <media_root>/staging/video-transcode; set either to "
            "override it."
        ),
    )
    spans_lance_uri: str = Field(default="", description="Defaults to <media_root>/lance.")

    @field_validator("media_root", "spans_lance_uri")
    @classmethod
    def _location(cls, value: str) -> str:
        return normalize_location(value)


class OutputConfig(ConfigSection):
    """Temporary checkpoint storage, derived from the input media root by default."""

    staging_root_uri: str = Field(default="", description="Defaults to <input.media_root>/staging/video-transcode.")

    @field_validator("staging_root_uri")
    @classmethod
    def _location(cls, value: str) -> str:
        return normalize_location(value)


class SourceVideoCodec(enum.StrEnum):
    """Name the canonical source video codecs accepted in a bit-rate policy."""

    H264 = "h264"
    HEVC = "hevc"
    VP9 = "vp9"
    AV1 = "av1"


# Accept string keys from config files; lax mode applies to this key type only.
SourceVideoCodecKey = Annotated[SourceVideoCodec, Strict(strict=False)]
CodecScale = Annotated[float, Field(gt=0, allow_inf_nan=False)]

# Target video bit rate is the source's own video rate times a per-codec factor. VP9 and AV1
# reach a given quality with fewer bits than H.264, so re-encoding them to H.264 at the bit
# rate the source spent loses quality; the factor gives H.264 the extra bits it needs.
# H.264 sources anchor the map at 1.0, and each other default is the smallest of 1, 1.5, 2,
# 3, 4 at which that codec's output matches the anchor's fidelity.
# The defaults assume libopenh264; another output encoder needs its own map,
# which is why codec_scales is configurable. An unlisted codec or an absent
# or zero source rate uses video_bitrate.
DEFAULT_CODEC_SCALES: Final[Mapping[SourceVideoCodec, float]] = MappingProxyType(
    {SourceVideoCodec.H264: 1.0, SourceVideoCodec.VP9: 1.5, SourceVideoCodec.AV1: 2.0}
)


class SourceRelativeBitrate(ConfigSection):
    """Target video bit rate as a per-codec multiple of each source's measured video bit rate."""

    codec_scales: dict[SourceVideoCodecKey, CodecScale] = Field(
        default=dict(DEFAULT_CODEC_SCALES),
        min_length=1,
        description=(
            f"Factor per source codec, keyed by its canonical codec name ({', '.join(SourceVideoCodec)}). "
            "A configured map replaces the default map. A source whose codec is not listed, or "
            "whose indexed video bit rate is absent or zero, is encoded at video_bitrate. Default factors are for "
            "libopenh264; another encoder needs its own factors."
        ),
    )


class TranscodeConfig(ConfigSection):
    """Result-defining encoding choices, independent of cutting and scheduling."""

    video_encoder: Literal["libopenh264", "libx264"] = Field(default="libopenh264", description="FFmpeg H.264 encoder.")
    video_bitrate: str = Field(
        default="4M",
        pattern=r"^[1-9][0-9]*(?:\.[0-9]+)?[KkMm]$",
        description=(
            "Target video bitrate with a K or M suffix, such as 4M. Source-relative encoding falls back "
            "to this value when the source codec is unlisted or its indexed video bit rate is absent or zero."
        ),
    )
    audio_mode: Literal["copy", "aac"] = Field(
        default="copy", description="copy keeps the source's first audio stream, if any, unchanged; aac re-encodes it."
    )
    integer_frame_rate: bool = Field(
        default=False,
        description=(
            "Retime each kept frame once to the source's rounded integer frame rate; this does not resample frames. "
            "Audio stays on source time and can drift. Requires a positive recorded source rate. If rounding gives "
            "zero or disagrees with the indexed display timeline, spans finish as unsupported_frame_rate without "
            "clips. To keep only chosen rates, use video-cut's source_gates.frame_rates (same rounding)."
        ),
    )
    source_relative_bitrate: SourceRelativeBitrate | None = Field(
        default=None,
        description=(
            "When set, target round(measured source video bit rate x codec factor) bits per second. "
            "Set it to {} to use the default codec factors; leave it unset to encode every source at video_bitrate."
        ),
    )

    @field_validator("video_bitrate", mode="before")
    @classmethod
    def _bitrate(cls, value: object) -> object:
        if not isinstance(value, str) or not value[:-1]:
            return value
        try:
            number = Decimal(value[:-1])
        except ArithmeticError:
            return value
        return f"{format(number.normalize(), 'f')}{value[-1].upper()}"

    def resolve_for_source(
        self,
        *,
        source_frame_rate: float | None,
        source_video_codec: str | None,
        source_video_bit_rate: int | None,
    ) -> SourceTranscodeSettings:
        """Resolve one source's FFmpeg media settings from measured source metadata.

        Raises:
            UnsupportedFrameRateError: Integer retiming rounds the source rate to zero (terminal refusal).
            ValueError: A required rate is missing or the scaled bit rate is below one bit/s (fails the attempt).

        """
        frame_rate: int | None = None
        if self.integer_frame_rate:
            if source_frame_rate is None:
                msg = "integer_frame_rate requires source_frame_rate on every span of the source"
                raise ValueError(msg)
            # source_frame_rate is the source's probed average rate (r_frame_rate only when no
            # average is reported). Variable spacing alone does not disqualify a source: when
            # the rounded average R is positive, the retime writes frames 1/R apart, closing
            # the gaps between them. Processing still refuses R outside the displayed-frame rate range.
            frame_rate = nearest_integer_frame_rate(source_frame_rate)
        policy = self.source_relative_bitrate
        # When source_relative_bitrate is unset, video_bitrate is an intentional fixed target.
        # Under source_relative_bitrate, an unlisted codec or an absent or zero rate falls back
        # to video_bitrate rather than a factor nobody measured. The factor scales the source's
        # average, so a span busier than that average gets fewer bits than the source spent on it.
        video_bitrate_basis: VideoBitrateBasis
        if policy is None:
            video_bitrate = self.video_bitrate
            video_bitrate_basis = VideoBitrateBasis.FIXED
        else:
            # StrEnum keys compare and hash as their string values, so the probe's canonical codec string
            # finds its member key.
            scales = cast("Mapping[str, float]", policy.codec_scales)
            scale = None if source_video_codec is None else scales.get(source_video_codec)
            if scale is None or source_video_bit_rate is None or source_video_bit_rate == 0:
                video_bitrate = self.video_bitrate
                video_bitrate_basis = VideoBitrateBasis.FIXED_FALLBACK
            else:
                scaled_bitrate = round(source_video_bit_rate * scale)
                if scaled_bitrate < 1:
                    msg = (
                        f"Scaled video bitrate must be at least 1 bit/s, got {scaled_bitrate} "
                        f"from source_video_bit_rate={source_video_bit_rate} and codec_scale={scale}"
                    )
                    raise ValueError(msg)
                video_bitrate = str(scaled_bitrate)
                video_bitrate_basis = VideoBitrateBasis.SCALED_SOURCE_RATE
        # Only classify an otherwise usable source: a bitrate resolution failure must still propagate.
        if frame_rate == 0:
            msg = f"Source rate {source_frame_rate} fps rounds to 0; the integer output rate must be at least 1 fps"
            raise UnsupportedFrameRateError(msg)
        return SourceTranscodeSettings(
            video_encoder=self.video_encoder,
            video_bitrate=video_bitrate,
            video_bitrate_basis=video_bitrate_basis,
            audio_mode=self.audio_mode,
            frame_rate=frame_rate,
        )

    @property
    def contract_id(self) -> str:
        """Identify compatible clip bytes and metadata."""
        # behavior_version names what the code does with these same settings. Bump it whenever a
        # change alters the clips or which spans publish terminal rows. next.media.packet_index
        # controls packet indexing, including the measured video bit rate and the display timeline used
        # for no_frames and unsupported_frame_rate decisions. IndexedSpanTimeline.holds_frame
        # decides no_frames rows, and source-probe InvalidMediaError classification decides invalid_source rows.
        # nearest_integer_frame_rate, the rounds-to-zero rule, and _validate_integer_frame_rate decide
        # unsupported_frame_rate rows. Codec canonicalization affects -b:v under source_relative_bitrate.
        # The digest does not pin the FFmpeg or PyAV build.
        # The new contract_id gives every clip a new clip_id and destination, and fragments completed
        # under the old one are rejected as incompatible instead of mixed with new ones.
        # 2: each clip holds exactly its span's frames on the first-decoded-frame timeline, each
        # written once at k/R with an integer frame rate, otherwise at its source time from the
        # first source tick whose rounded nanosecond time reaches the span start, with that
        # tick's exact time floored to a whole microsecond.
        return canonical_digest({"behavior_version": 2, "encoding": self.model_dump(mode="json")})


class ExecutionConfig(EnrichmentExecutionConfig):
    """Resource and checkpoint tuning excluded from clip identity."""

    transcode_cpus: float = Field(
        default=5.0,
        gt=0,
        allow_inf_nan=False,
        description="Ray CPU reservation per transcode task, not an FFmpeg thread limit.",
    )
    transcode_memory_gib: float = Field(
        default=4.0,
        gt=0,
        allow_inf_nan=False,
        description="Memory reserved per transcode task in GiB, including the Python worker and FFmpeg subprocess.",
    )
    ffmpeg_batch_size: int = Field(default=16, ge=1, description="Clips encoded per FFmpeg invocation.")
    encoder_threads: int = Field(default=1, ge=1, description="Threads per output encoder.")
    transcode_timeout_s: int = Field(
        default=600, ge=1, description="Seconds allowed for each FFmpeg invocation, which may encode a batch of clips."
    )
    probe_timeout_s: int = Field(default=120, ge=1, description="Seconds allowed for each encoded clip's probe.")
    media_concurrency: Concurrency = Field(
        default="auto",
        description="Maximum concurrent source download actors across the job. Auto follows live curator_io slots.",
    )
    storage_attempts: int = Field(
        default=3, ge=1, description="Attempts per source download and per clip upload for transient storage faults."
    )
    transcode_attempts: int = Field(
        default=3,
        ge=1,
        description=(
            "Attempts per FFmpeg invocation. When a multi-clip invocation exhausts them, each of its clips is "
            "encoded alone with the same number of attempts."
        ),
    )
    probe_attempts: int = Field(default=3, ge=1, description="Attempts per encoded clip's probe.")
    source_partitions: int = Field(
        default=256,
        ge=1,
        description=(
            "Target read block count for span metadata, which sets the partitions for grouping spans by source "
            "and sorting sources by size."
        ),
    )


class ResolvedVideoTranscodeConfig(RecipeConfig):
    """One encoding contract applied to pending fragments of a growing cut table."""

    schema_version: Literal[1]
    kind: Literal["video-transcode"]
    input: InputConfig
    output: OutputConfig = Field(default_factory=OutputConfig)
    transcode: TranscodeConfig = Field(
        default_factory=TranscodeConfig,
        description="Encoding settings, which define each clip's transcode_contract_id and clip_id.",
    )
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)

    @model_validator(mode="before")
    @classmethod
    def _locations(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        result = copy.deepcopy(dict(value))
        source = result.get("input")
        if not isinstance(source, Mapping) or not isinstance(source.get("media_root"), str):
            return result
        source = dict(source)
        root = source["media_root"].rstrip("/")
        source.setdefault("spans_lance_uri", f"{root}/lance")
        result["input"] = source
        output = result.get("output", {})
        if isinstance(output, Mapping):
            output = dict(output)
            output.setdefault("staging_root_uri", f"{root}/staging/video-transcode")
            result["output"] = output
        return result

    @model_validator(mode="after")
    def _separate(self) -> Self:
        locations = [self.input.spans_lance_uri, self.output.staging_root_uri, f"{self.input.media_root}/clips"]
        for index, left in enumerate(locations):
            for right in locations[index + 1 :]:
                if left == right or left.startswith(right + "/") or right.startswith(left + "/"):
                    msg = "Lance, staging, and clip locations must be separate directories"
                    raise ValueError(msg)
        return self
