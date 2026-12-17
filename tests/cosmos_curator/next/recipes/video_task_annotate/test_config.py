# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the result-affecting annotation settings and run config."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from cosmos_curator.next.recipes.video_task_annotate.config import (
    InputConfig,
    OutputConfig,
    ResolvedVideoTaskAnnotateConfig,
)
from cosmos_curator.next.recipes.video_task_annotate.questions import DEFAULT_DEFECT_QUESTIONS


def test_defaults_select_the_pinned_model_and_questions(run_data: dict[str, object]) -> None:
    """Use the supported model key and the default defect prompt."""
    config = ResolvedVideoTaskAnnotateConfig.resolve_data(run_data)

    assert config.model.variant == "qwen3_vl_32b"
    assert config.questions == DEFAULT_DEFECT_QUESTIONS


def test_defaults_pin_video_sampling(run_data: dict[str, object]) -> None:
    """Set temporal bounds, whole-video pixel bounds, and a per-frame cap."""
    video = ResolvedVideoTaskAnnotateConfig.resolve_data(run_data).video

    assert video.media_io_kwargs() == {"video": {"fps": 2.0, "min_frames": 4, "max_frames": 768}}
    assert video.mm_processor_kwargs() == {
        "min_pixels": 4096,
        "max_pixels": 25_165_824,
        "cap_pixels_per_frame": True,
        "max_video_tokens": 768,
    }


def test_json_schema_shows_each_video_default() -> None:
    """Show every recipe video default on its own field in the schema."""
    properties = ResolvedVideoTaskAnnotateConfig.model_json_schema()["$defs"]["VideoTaskAnnotateVideoConfig"][
        "properties"
    ]

    assert {name: field["default"] for name, field in properties.items()} == {
        "fps": 2.0,
        "min_frames": 4,
        "max_frames": 768,
        "min_pixels": 4096,
        "max_pixels": 25_165_824,
        "max_video_tokens": 768,
    }


@pytest.mark.parametrize(
    ("section", "expected_media", "expected_processor"),
    [
        pytest.param(
            {"max_video_tokens": 512},
            {"video": {"fps": 2.0, "min_frames": 4, "max_frames": 768}},
            {"min_pixels": 4096, "max_pixels": 25_165_824, "cap_pixels_per_frame": True, "max_video_tokens": 512},
            id="token-cap-only",
        ),
        pytest.param(
            {"fps": 1.0},
            {"video": {"fps": 1.0, "min_frames": 4, "max_frames": 768}},
            {"min_pixels": 4096, "max_pixels": 25_165_824, "cap_pixels_per_frame": True, "max_video_tokens": 768},
            id="fps-only",
        ),
        pytest.param(
            {"fps": None, "min_frames": None, "max_frames": None},
            {},
            {"min_pixels": 4096, "max_pixels": 25_165_824, "cap_pixels_per_frame": True, "max_video_tokens": 768},
            id="null-temporal-group",
        ),
        pytest.param(
            {"max_video_tokens": None},
            {"video": {"fps": 2.0, "min_frames": 4, "max_frames": 768}},
            {"min_pixels": 4096, "max_pixels": 25_165_824},
            id="null-token-cap",
        ),
    ],
)
def test_video_section_changes_only_the_fields_it_names(
    run_data: dict[str, object],
    section: dict[str, float | None],
    expected_media: dict[str, dict[str, float]],
    expected_processor: dict[str, int | bool],
) -> None:
    """Keep the recipe default of every video field a section leaves out; a named null delegates its group."""
    video = ResolvedVideoTaskAnnotateConfig.resolve_data({**run_data, "video": section}).video

    assert video.media_io_kwargs() == expected_media
    assert video.mm_processor_kwargs() == expected_processor


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        pytest.param("fps", 0.0, "greater than 0", id="fps-zero"),
        pytest.param("fps", float("nan"), "finite number", id="fps-nan"),
        pytest.param("min_frames", 0, "greater than or equal to 1", id="min-frames-zero"),
        pytest.param("max_frames", 0, "greater than or equal to 1", id="max-frames-zero"),
        pytest.param("min_pixels", 0, "greater than 0", id="min-pixels-zero"),
        pytest.param("max_pixels", 0, "greater than 0", id="max-pixels-zero"),
        pytest.param("max_video_tokens", 0, "greater than 0", id="token-cap-zero"),
    ],
)
def test_video_overrides_keep_the_shared_bounds(
    run_data: dict[str, object], field: str, value: float, match: str
) -> None:
    """Refuse each value the shared video sampling bounds refuse."""
    with pytest.raises(ValidationError, match=match):
        ResolvedVideoTaskAnnotateConfig.resolve_data({**run_data, "video": {field: value}})


def test_defaults_emit_the_chosen_generation_policy(run_data: dict[str, object]) -> None:
    """Pin the chosen generation defaults and keep the added sampling controls neutral."""
    generation = ResolvedVideoTaskAnnotateConfig.resolve_data(run_data).generation

    assert generation.max_model_len == 32_768
    assert generation.sampling_params() == {
        "temperature": 0.1,
        "top_p": 0.001,
        "repetition_penalty": 1.05,
        "max_tokens": 512,
        "top_k": 0,
        "min_p": 0.0,
        "presence_penalty": 0.0,
    }


@pytest.mark.parametrize("max_output_tokens", [512, 513])
def test_output_cap_must_leave_context_headroom(run_data: dict[str, object], max_output_tokens: int) -> None:
    """Refuse an output cap at or above the context window."""
    with pytest.raises(ValidationError, match=r"max_output_tokens must be smaller than generation\.max_model_len"):
        ResolvedVideoTaskAnnotateConfig.resolve_data(
            {**run_data, "generation": {"max_model_len": 512, "max_output_tokens": max_output_tokens}}
        )


def test_in_flight_batch_limit_must_be_positive(run_data: dict[str, object]) -> None:
    """Reject zero concurrent engine calls at config resolution."""
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        ResolvedVideoTaskAnnotateConfig.resolve_data({**run_data, "execution": {"max_concurrent_batches": 0}})


def test_run_config_rejects_zero_source_frame_pixels(run_data: dict[str, object]) -> None:
    """Reject a zero source frame area when resolving the run config."""
    with pytest.raises(ValidationError, match="greater than 0") as exc_info:
        ResolvedVideoTaskAnnotateConfig.resolve_data({**run_data, "execution": {"source_frame_pixels": 0}})
    assert [error["loc"] for error in exc_info.value.errors()] == [("execution", "source_frame_pixels")]


@pytest.fixture
def run_data() -> dict[str, object]:
    """Supply only the required run settings."""
    return {
        "schema_version": 1,
        "kind": "video-task-annotate",
        "input": {"media_root": "s3://example-bucket/media"},
    }


def test_run_config_derives_default_locations(run_data: dict[str, object]) -> None:
    """Locate the table and staging directories relative to the media root."""
    config = ResolvedVideoTaskAnnotateConfig.resolve_data(run_data)

    assert config.input.clips_lance_uri == "s3://example-bucket/media/lance"
    assert config.output.staging_root_uri == "s3://example-bucket/media/staging/video-task-annotate"


def test_run_config_derives_table_for_typed_input(run_data: dict[str, object]) -> None:
    """Fill a default carried by an already constructed input section."""
    run_data["input"] = InputConfig(media_root="s3://example-bucket/media")

    assert ResolvedVideoTaskAnnotateConfig.resolve_data(run_data).input.clips_lance_uri == (
        "s3://example-bucket/media/lance"
    )


def test_run_config_derives_staging_for_typed_output(run_data: dict[str, object]) -> None:
    """Fill a default carried by an already constructed output section."""
    run_data["output"] = OutputConfig()

    assert ResolvedVideoTaskAnnotateConfig.model_validate(run_data).output.staging_root_uri == (
        "s3://example-bucket/media/staging/video-task-annotate"
    )


def test_run_config_schema_publishes_generation_default(run_data: dict[str, object]) -> None:
    """Show the generation section's default in the run config schema."""
    schema = ResolvedVideoTaskAnnotateConfig.model_json_schema()
    assert schema["properties"]["generation"]["default"] == (
        ResolvedVideoTaskAnnotateConfig.resolve_data(run_data).generation.model_dump()
    )


def test_published_output_default_validates(run_data: dict[str, object]) -> None:
    """Accept the output section the schema publishes when a user writes it back."""
    output = ResolvedVideoTaskAnnotateConfig.model_json_schema()["properties"]["output"]
    run_data["output"] = output.get("default", {})

    assert ResolvedVideoTaskAnnotateConfig.resolve_data(run_data).output.staging_root_uri == (
        "s3://example-bucket/media/staging/video-task-annotate"
    )


def test_published_location_defaults_validate(run_data: dict[str, object]) -> None:
    """Accept every input and output location default the schema publishes when a user writes it back."""
    definitions = ResolvedVideoTaskAnnotateConfig.model_json_schema()["$defs"]
    for section, definition in (("input", "InputConfig"), ("output", "OutputConfig")):
        properties = definitions[definition]["properties"]
        published = {name: field["default"] for name, field in properties.items() if "default" in field}
        run_data[section] = {**run_data.get(section, {}), **published}

    config = ResolvedVideoTaskAnnotateConfig.resolve_data(run_data)
    assert config.input.clips_lance_uri == "s3://example-bucket/media/lance"
    assert config.output.staging_root_uri == "s3://example-bucket/media/staging/video-task-annotate"


@pytest.mark.parametrize(
    ("section", "field", "settings"),
    [
        ("input", "media_root", {"media_root": ""}),
        ("input", "clips_lance_uri", {"media_root": "s3://example-bucket/media", "clips_lance_uri": ""}),
        ("output", "staging_root_uri", {"staging_root_uri": ""}),
    ],
)
def test_run_config_rejects_empty_location_override(
    run_data: dict[str, object], section: str, field: str, settings: dict[str, str]
) -> None:
    """Refuse explicitly empty locations at the corresponding field."""
    run_data[section] = settings

    with pytest.raises(ValidationError, match="Locations must be non-empty") as exc_info:
        ResolvedVideoTaskAnnotateConfig.resolve_data(run_data)
    assert [error["loc"] for error in exc_info.value.errors()] == [(section, field)]


def test_run_config_preserves_mapping_location_overrides(run_data: dict[str, object]) -> None:
    """Keep explicit locations instead of deriving new ones."""
    run_data["input"] = {
        "media_root": "s3://example-bucket/media",
        "clips_lance_uri": "s3://example-bucket/tables/clips.lance",
    }
    run_data["output"] = {"staging_root_uri": "s3://example-bucket/work/annotations"}
    config = ResolvedVideoTaskAnnotateConfig.resolve_data(run_data)

    assert config.input.clips_lance_uri == "s3://example-bucket/tables/clips.lance"
    assert config.output.staging_root_uri == "s3://example-bucket/work/annotations"


def test_run_config_preserves_typed_location_overrides() -> None:
    """Keep explicit locations in typed sections passed to the recipe."""
    config = ResolvedVideoTaskAnnotateConfig(
        schema_version=1,
        kind="video-task-annotate",
        input=InputConfig(
            media_root="s3://example-bucket/media", clips_lance_uri="s3://example-bucket/tables/annotations"
        ),
        output=OutputConfig(staging_root_uri="s3://example-bucket/work/annotations"),
    )

    assert config.input.clips_lance_uri == "s3://example-bucket/tables/annotations"
    assert config.output.staging_root_uri == "s3://example-bucket/work/annotations"


@pytest.mark.parametrize(
    ("media_root", "message"),
    [
        ("http://example.com/media", "unsupported local media URI scheme"),
        (" /data/media", "cannot contain surrounding whitespace"),
        ("file:///x?query=1", "Unsupported local file URI"),
    ],
)
def test_invalid_media_root_does_not_create_default_location_errors(
    run_data: dict[str, object], media_root: str, message: str
) -> None:
    """Report an invalid media root only at its input field."""
    run_data["input"] = {"media_root": media_root}

    with pytest.raises(ValidationError, match=message) as exc_info:
        ResolvedVideoTaskAnnotateConfig.resolve_data(run_data)
    assert [error["loc"] for error in exc_info.value.errors()] == [("input", "media_root")]


def test_run_config_pins_default_inference_sizing(run_data: dict[str, object]) -> None:
    """Pin the default replica, inference batch, and source frame sizes."""
    execution = ResolvedVideoTaskAnnotateConfig.resolve_data(run_data).execution

    assert execution.tensor_parallel_size == 2
    assert execution.inference_batch_size == 4
    assert execution.source_frame_pixels == 1920 * 1080


def test_run_config_pins_default_download_task_size(run_data: dict[str, object]) -> None:
    """Default to sixteen clips per serial download task."""
    assert ResolvedVideoTaskAnnotateConfig.resolve_data(run_data).execution.rows_per_media_task == 16


def test_run_config_keeps_semantic_sections_at_top_level(run_data: dict[str, object]) -> None:
    """Accept result-defining overrides at the top level alongside the run sections."""
    config = ResolvedVideoTaskAnnotateConfig.resolve_data(run_data, overrides=("generation.max_output_tokens=50",))

    assert config.generation.max_output_tokens == 50


@pytest.mark.parametrize("kind", ["video-transcode", None])
def test_run_config_requires_annotation_kind(run_data: dict[str, object], kind: str | None) -> None:
    """Refuse another recipe kind and a missing discriminator."""
    del run_data["kind"]
    if kind is not None:
        run_data["kind"] = kind

    with pytest.raises(ValidationError, match="kind") as exc_info:
        ResolvedVideoTaskAnnotateConfig.resolve_data(run_data)
    assert [error["loc"] for error in exc_info.value.errors()] == [("kind",)]


@pytest.mark.parametrize(
    ("uri", "message"),
    [
        (
            "s3://example-bucket/media/lance/run",
            r"input\.clips_lance_uri \('s3://example-bucket/media/lance'\) and output\.staging_root_uri",
        ),
        ("s3://example-bucket/media/clips", r"output\.staging_root_uri .* and <media_root>/clips"),
        ("s3://example-bucket/media", r"input\.clips_lance_uri .* and output\.staging_root_uri"),
    ],
)
def test_staging_cannot_overlap_table_or_clips(run_data: dict[str, object], uri: str, message: str) -> None:
    """Reject overlaps with the default table or clip payload directory."""
    run_data["output"] = {"staging_root_uri": uri}

    with pytest.raises(ValidationError, match=message) as exc_info:
        ResolvedVideoTaskAnnotateConfig.resolve_data(run_data)
    assert [error["loc"] for error in exc_info.value.errors()] == [()]


def test_staging_accepts_sibling_prefix_of_clips_directory(run_data: dict[str, object]) -> None:
    """Accept sibling directories whose names share a string prefix."""
    uri = "s3://example-bucket/media/clips2"
    run_data["output"] = {"staging_root_uri": uri}

    assert ResolvedVideoTaskAnnotateConfig.resolve_data(run_data).output.staging_root_uri == uri


@pytest.mark.parametrize("staging", ["work/payload/staging", "work"], ids=["inside-target", "contains-target"])
def test_staging_cannot_overlap_symlinked_clips_directory(
    run_data: dict[str, object], tmp_path: Path, staging: str
) -> None:
    """Reject staging that overlaps the directory a symlinked <media_root>/clips points to."""
    payload = tmp_path / "work" / "payload"
    payload.mkdir(parents=True)
    (tmp_path / "media").mkdir()
    (tmp_path / "media" / "clips").symlink_to(payload)
    run_data["input"] = {"media_root": str(tmp_path / "media")}
    run_data["output"] = {"staging_root_uri": str(tmp_path / staging)}

    with pytest.raises(ValidationError, match=r"output\.staging_root_uri .* and <media_root>/clips") as exc_info:
        ResolvedVideoTaskAnnotateConfig.resolve_data(run_data)
    assert [error["loc"] for error in exc_info.value.errors()] == [()]


def test_clip_table_cannot_nest_under_clips(run_data: dict[str, object]) -> None:
    """Reject a clip table inside the payload directory even with default staging."""
    run_data["input"] = {
        "media_root": "s3://example-bucket/media",
        "clips_lance_uri": "s3://example-bucket/media/clips/nested.lance",
    }

    with pytest.raises(ValidationError, match=r"input\.clips_lance_uri .* and <media_root>/clips") as exc_info:
        ResolvedVideoTaskAnnotateConfig.resolve_data(run_data)
    assert [error["loc"] for error in exc_info.value.errors()] == [()]
