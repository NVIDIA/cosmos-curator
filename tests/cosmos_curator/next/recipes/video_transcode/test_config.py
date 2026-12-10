# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed defaults, identities, and the derived pipeline kind."""

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from cosmos_curator.next.recipes.video_transcode import pipeline
from cosmos_curator.next.recipes.video_transcode.config import (
    ResolvedVideoTranscodeConfig,
    SourceRelativeBitrate,
    TranscodeConfig,
    UnsupportedFrameRateError,
    VideoBitrateBasis,
)
from cosmos_curator.next.recipes.video_transcode.contracts import make_clip_id
from cosmos_curator.next.recipes.video_transcode.pipeline_kind import PIPELINE_KIND


def test_defaults_and_cli_template() -> None:
    """Changing the template's media root updates derived paths and preserves execution defaults."""
    from cosmos_curator.pipelines.builtin_pipeline_kinds import BUILTIN_PIPELINE_KINDS  # noqa: PLC0415

    kind = BUILTIN_PIPELINE_KINDS.get("video-transcode")
    assert kind is PIPELINE_KIND
    template = kind.template_yaml()
    template_config = PIPELINE_KIND.template_config()
    assert yaml.safe_load(template) == template_config
    assert "spans_lance_uri" not in template_config["input"]
    assert "output" not in template_config
    config = ResolvedVideoTranscodeConfig.resolve_data(
        template_config, overrides=["input.media_root=s3://test-bucket/actual-videos"]
    )
    assert config.execution.media_concurrency == "auto"
    assert config.execution.rows_per_checkpoint == 1_000
    assert config.execution.transcode_memory_gib == 4.0
    assert config.execution.publication_memory_gib == 8.0
    assert config.input.spans_lance_uri == f"{config.input.media_root}/lance"
    assert config.output.staging_root_uri == f"{config.input.media_root}/staging/video-transcode"
    assert "spans_per_fragment" not in type(config.execution).model_fields
    assert json.loads(kind.schema_json())["properties"]["kind"]["const"] == "video-transcode"


def test_render_and_prepared_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Render shows the derived locations; a prepared run receives the resolved config and reports its summary."""
    path = tmp_path / "transcode.yaml"
    path.write_text(PIPELINE_KIND.template_yaml(), encoding="utf-8")
    assert PIPELINE_KIND.validate(path, ()) == {"ok": True}
    rendered = json.loads(PIPELINE_KIND.render(path, ("input.media_root=s3://test-bucket/other",)))
    assert list(rendered) == list(ResolvedVideoTranscodeConfig.model_fields)
    assert rendered["input"]["spans_lance_uri"] == "s3://test-bucket/other/lance"
    assert rendered["output"]["staging_root_uri"] == "s3://test-bucket/other/staging/video-transcode"
    seen: list[ResolvedVideoTranscodeConfig] = []

    def run_config(config: ResolvedVideoTranscodeConfig) -> dict[str, object]:
        seen.append(config)
        return {"input_rows": 4, "selected_rows": 3, "errors": 0, "remaining_fragments": 1}

    monkeypatch.setattr(pipeline, "run_config", run_config)
    output = PIPELINE_KIND.prepare_run(path, set_overrides=["execution.ffmpeg_batch_size=3"])()
    assert seen[0].execution.ffmpeg_batch_size == 3
    assert output.json_payload == {"input_rows": 4, "selected_rows": 3, "errors": 0, "remaining_fragments": 1}
    assert output.message == (
        "video-transcode: published results for 3 of 4 input row(s) with 0 terminal error(s); 1 fragment(s) pending"
    )


def test_resolve_for_source_rounds_frame_rate() -> None:
    """Integer CFR follows the cut table's per-source frame rate."""
    config = TranscodeConfig(integer_frame_rate=True)
    settings = config.resolve_for_source(
        source_frame_rate=29.97,
        source_video_codec="h264",
        source_video_bit_rate=4_000_000,
    )
    assert settings.frame_rate == 30
    settings_24 = config.resolve_for_source(
        source_frame_rate=23.976,
        source_video_codec="h264",
        source_video_bit_rate=8_000_000,
    )
    assert settings_24.frame_rate == 24


def test_source_relative_bitrate_has_codec_defaults() -> None:
    """Use the default codec factors when no map is configured."""
    assert SourceRelativeBitrate().codec_scales == {"h264": 1.0, "vp9": 1.5, "av1": 2.0}


def test_listed_codec_scales_measured_video_rate() -> None:
    """A listed codec scales the packet-index video rate."""
    config = TranscodeConfig(source_relative_bitrate=SourceRelativeBitrate())
    settings = config.resolve_for_source(
        source_frame_rate=None,
        source_video_codec="av1",
        source_video_bit_rate=1_000_000,
    )
    assert settings.video_bitrate == "2000000"
    assert settings.video_bitrate_basis is VideoBitrateBasis.SCALED_SOURCE_RATE


def test_fixed_mode_reports_fixed_bitrate_basis() -> None:
    """Fixed bitrate mode logs FIXED rather than FIXED_FALLBACK."""
    config = TranscodeConfig(video_bitrate="7M")
    settings = config.resolve_for_source(
        source_frame_rate=None,
        source_video_codec="h264",
        source_video_bit_rate=1_000_000,
    )
    assert settings.video_bitrate == "7M"
    assert settings.video_bitrate_basis is VideoBitrateBasis.FIXED


def test_unlisted_codec_uses_fixed_bitrate() -> None:
    """An unlisted canonical codec uses the configured fixed target."""
    config = TranscodeConfig(
        video_bitrate="7M",
        source_relative_bitrate=SourceRelativeBitrate(codec_scales={"h264": 1.0}),
    )
    settings = config.resolve_for_source(
        source_frame_rate=None,
        source_video_codec="vp9",
        source_video_bit_rate=1_000_000,
    )
    assert settings.video_bitrate == "7M"
    assert settings.video_bitrate_basis is VideoBitrateBasis.FIXED_FALLBACK


@pytest.mark.parametrize("source_video_bit_rate", [None, 0])
def test_unmeasured_video_rate_uses_fixed_bitrate(source_video_bit_rate: int | None) -> None:
    """A missing or zero packet-index rate uses the configured fixed target."""
    config = TranscodeConfig(video_bitrate="7M", source_relative_bitrate=SourceRelativeBitrate())
    settings = config.resolve_for_source(
        source_frame_rate=None,
        source_video_codec="h264",
        source_video_bit_rate=source_video_bit_rate,
    )
    assert settings.video_bitrate == "7M"
    assert settings.video_bitrate_basis is VideoBitrateBasis.FIXED_FALLBACK


@pytest.mark.parametrize("source_frame_rate", [None, 0.5])
def test_scaled_bitrate_below_one_raises(source_frame_rate: float | None) -> None:
    """A bad scaled bitrate is rejected even when integer retiming also cannot represent the source."""
    config = TranscodeConfig(
        integer_frame_rate=source_frame_rate is not None,
        source_relative_bitrate=SourceRelativeBitrate(codec_scales={"h264": 0.1}),
    )
    with pytest.raises(ValueError, match="Scaled video bitrate must be at least 1"):
        config.resolve_for_source(
            source_frame_rate=source_frame_rate,
            source_video_codec="h264",
            source_video_bit_rate=1,
        )


@pytest.mark.parametrize("codec_name", ["libdav1d", "h265"])
def test_codec_key_requires_supported_canonical_name(codec_name: str) -> None:
    """Reject aliases and unsupported codec names when validating the policy."""
    with pytest.raises(ValidationError, match="Input should be"):
        SourceRelativeBitrate.model_validate({"codec_scales": {codec_name: 1.0}})


@pytest.mark.parametrize(
    "codec_scales",
    [
        {},
        {"h264": 0.0},
        {"h264": float("inf")},
    ],
)
def test_codec_scale_map_requires_finite_positive_factors(codec_scales: dict[str, float]) -> None:
    """The enabled policy requires at least one finite positive factor."""
    with pytest.raises(ValidationError):
        SourceRelativeBitrate(codec_scales=codec_scales)


@pytest.mark.parametrize(
    ("source_rate", "error_type", "message"),
    [
        (None, ValueError, "source_frame_rate"),
        (0.4, UnsupportedFrameRateError, "at least 1"),
    ],
)
def test_integer_frame_rate_refuses_missing_or_rounds_to_zero_rate(
    source_rate: float | None, error_type: type[ValueError], message: str
) -> None:
    """Distinguish missing input from a positive rate that rounds to zero."""
    config = TranscodeConfig(integer_frame_rate=True)
    with pytest.raises(error_type, match=message) as exc:
        config.resolve_for_source(
            source_frame_rate=source_rate,
            source_video_codec="h264",
            source_video_bit_rate=1,
        )
    assert type(exc.value) is error_type


def test_integer_frame_rate_changes_contract_id() -> None:
    """Integer frame retiming changes the rendition identity."""
    base = TranscodeConfig()
    cfr = TranscodeConfig(integer_frame_rate=True)
    assert base.contract_id != cfr.contract_id


def test_default_contract_id_is_stable() -> None:
    """Pin the default clip identity to force a behavior-version decision."""
    # A changed value means clip identity changed and needs a behavior_version decision.
    assert TranscodeConfig().contract_id == "9bdd32966694dcb89a19f22048b180dbe4515ce0c8e110411a0a657853069efa"


def test_setting_optional_source_relative_bitrate_changes_contract_id() -> None:
    """A non-None optional encoding policy changes clip identity."""
    assert (
        TranscodeConfig().contract_id
        != TranscodeConfig(source_relative_bitrate=SourceRelativeBitrate(codec_scales={"h264": 1.0})).contract_id
    )


def test_encoding_identity_and_execution_overrides() -> None:
    """A new encoding creates a different rendition; tuning does not."""
    data = PIPELINE_KIND.template_config()
    first = ResolvedVideoTranscodeConfig.resolve_data(data)
    tuned = ResolvedVideoTranscodeConfig.resolve_data(
        data,
        overrides=[
            "execution.media_concurrency=3",
            "execution.rows_per_checkpoint=17",
            "execution.ffmpeg_batch_size=3",
            "execution.transcode_memory_gib=1.5",
            "execution.publication_memory_gib=2.0",
        ],
    )
    assert tuned.execution.media_concurrency == 3
    assert tuned.execution.transcode_memory_gib == 1.5
    assert tuned.execution.publication_memory_gib == 2.0
    assert first.transcode.contract_id == tuned.transcode.contract_id
    second = ResolvedVideoTranscodeConfig.resolve_data(data, overrides=["transcode.video_bitrate=8M"])
    assert make_clip_id("span", first.transcode.contract_id) != make_clip_id("span", second.transcode.contract_id)


@pytest.mark.parametrize(
    "override",
    [
        "execution.media_concurrency=0",
        "execution.rows_per_checkpoint=0",
        "execution.transcode_memory_gib=0",
        "execution.transcode_memory_gib=-1",
        "execution.transcode_memory_gib=.inf",
        "execution.transcode_memory_gib=.nan",
        "execution.publication_memory_gib=0",
        "execution.publication_memory_gib=-1",
        "execution.publication_memory_gib=.inf",
        "execution.publication_memory_gib=.nan",
        "execution.unknown=1",
        "output.staging_root_uri=s3://example-bucket/curated/videos/lance/staging",
    ],
)
def test_invalid_config(override: str) -> None:
    """Reject invalid tuning and staging that could overlap canonical data."""
    with pytest.raises((ValidationError, ValueError)):
        ResolvedVideoTranscodeConfig.resolve_data(PIPELINE_KIND.template_config(), overrides=[override])


@pytest.mark.parametrize(
    "example",
    ["examples/video-transcode-integer-fps.yaml"],
)
def test_tracked_examples_resolve(example: str) -> None:
    """Published example configs stay runnable against the current schema."""
    repo_root = Path(__file__).resolve().parents[5]
    assert PIPELINE_KIND.validate(repo_root / example, ()) == {"ok": True}
