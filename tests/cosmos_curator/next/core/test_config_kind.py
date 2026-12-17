# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for pipeline kinds derived from a recipe config model."""

import json
from pathlib import Path
from typing import Annotated, Literal

import pytest
import yaml
from pydantic import Field, ValidationError, model_validator

from cosmos_curator.next.core.config import ConfigSection, RecipeConfig, load_config_mapping
from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput

type ToyKind = Literal["toy"]


class Fast(ConfigSection):
    """Strided sampling."""

    method: Literal["fast"] = "fast"
    stride: int = Field(default=2, description="Items skipped between samples.")


class Exact(ConfigSection):
    """Exact sampling."""

    method: Literal["exact"] = "exact"
    tolerance: float = Field(default=0.1, description="Accepted relative error.")


class Sensor(ConfigSection):
    """One configured sensor."""

    pattern: str = Field(description="Glob matched against session files.")


class Output(ConfigSection):
    """Output locations; the table defaults beneath the root."""

    root_uri: str = Field(alias="root", min_length=1, description="Output root; derived defaults to <root>/table.")
    table: str = ""

    @model_validator(mode="before")
    @classmethod
    def _derive_table(cls, value: object) -> object:
        if isinstance(value, dict) and isinstance(value.get("root"), str):
            return {"table": f"{value['root']}/table", **value}
        return value


class ToyConfig(RecipeConfig):
    """A minimal recipe config exercising nested, union, mapping, and nullable fields."""

    schema_version: Literal[1]
    kind: ToyKind
    output: Output
    method: Annotated[Fast | Exact, Field(discriminator="method")] = Field(
        default_factory=Fast, description="Sampling method; set method: exact for exact sampling."
    )
    sensors: dict[str, Sensor] = Field(default_factory=dict)
    rear: Sensor | None = Field(default=None, description="Optional rear sensor; null has none.")
    limit: int | None = Field(default=None, ge=1, description="Maximum items; null processes everything.")


def _summary(config: ToyConfig) -> PipelineRunOutput:
    return PipelineRunOutput(json_payload={"root": config.output.root_uri}, message=f"toy: {config.output.root_uri}")


TOY_KIND = ConfigPipelineKind(
    model=ToyConfig,
    template=ConfigTemplate(
        description="Sample toys into a table.",
        example={"output": {"root": "s3://bucket/out"}, "sensors": {"front": {"pattern": "*/front.mp4"}}},
    ),
    run=_summary,
)


def _write(path: Path, data: dict[str, object]) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _config(**extra: object) -> dict[str, object]:
    return {"schema_version": 1, "kind": "toy", "output": {"root": "/data/out"}, **extra}


def test_name_comes_from_the_kind_literal_including_type_aliases() -> None:
    """The discriminator is read from the model, so it cannot drift from it."""
    assert TOY_KIND.name == "toy"


def test_rejects_models_with_defaulted_or_open_discriminators() -> None:
    """A defaulted schema_version or an open kind would let wrong files parse."""

    class Defaulted(RecipeConfig):
        schema_version: Literal[1] = 1
        kind: Literal["defaulted"]

    class Open(RecipeConfig):
        schema_version: Literal[1]
        kind: str

    template = ConfigTemplate(description="", example={})
    with pytest.raises(TypeError, match=r"Defaulted\.schema_version must be a required field"):
        ConfigPipelineKind(model=Defaulted, template=template, run=lambda _: PipelineRunOutput({}, ""))
    with pytest.raises(TypeError, match=r"Open\.kind must be annotated with a single-value Literal"):
        ConfigPipelineKind(model=Open, template=template, run=lambda _: PipelineRunOutput({}, ""))


def test_template_config_is_the_example_with_its_discriminators() -> None:
    """The template sets only what the example supplies; the model fills in, and derives, the rest."""
    config = TOY_KIND.template_config()

    assert config == {
        "schema_version": 1,
        "kind": "toy",
        "output": {"root": "s3://bucket/out"},
        "sensors": {"front": {"pattern": "*/front.mp4"}},
    }
    assert ToyConfig.resolve_data(config).output.table == "s3://bucket/out/table"
    # A fresh copy each time, so a caller editing it cannot change the kind's template.
    config["output"]["root"] = "/data/edited"
    assert TOY_KIND.template_config()["output"] == {"root": "s3://bucket/out"}


def test_template_overrides_reach_variants_and_null_sections() -> None:
    """Nothing beyond the example is set, so an override can switch a variant or fill a null section."""
    resolved = ToyConfig.resolve_data(
        TOY_KIND.template_config(), overrides=["method.method=exact", "rear.pattern='*/rear.mp4'"]
    )

    assert resolved.method == Exact()
    assert resolved.rear == Sensor(pattern="*/rear.mp4")


def test_saved_render_takes_overrides_into_null_sections(tmp_path: Path) -> None:
    """A rendered config writes unset sections as null, and an override can still fill one."""
    template = _write(tmp_path / "toy.yaml", TOY_KIND.template_config())
    rendered = tmp_path / "rendered.json"
    rendered.write_text(TOY_KIND.render(template, []), encoding="utf-8")
    assert json.loads(rendered.read_text())["rear"] is None

    resolved = ToyConfig.resolve(rendered, overrides=["rear.pattern='*/rear.mp4'"])

    assert resolved.rear == Sensor(pattern="*/rear.mp4")


def test_yaml_and_render_round_trip_with_public_field_names(tmp_path: Path) -> None:
    """A recipe can use a public YAML key that differs from its Python attribute."""
    path = tmp_path / "toy.yaml"
    path.write_text(TOY_KIND.template_yaml(), encoding="utf-8")
    assert yaml.safe_load(path.read_text()) == TOY_KIND.template_config()
    assert "cosmos-curator pipeline schema toy" in path.read_text()
    resolved = ToyConfig.resolve(path)
    rendered = json.loads(TOY_KIND.render(path, []))
    assert rendered["output"] == {"root": resolved.output.root_uri, "table": resolved.output.table}
    assert ToyConfig.resolve_data(rendered) == resolved


def test_template_payload_reports_required_model_fields() -> None:
    """The required nested field uses its public alias. Example sensor names stay optional."""
    payload = TOY_KIND.template_payload()

    assert payload["kind"] == "toy"
    assert payload["description"] == "Sample toys into a table."
    assert payload["required_fields"] == [
        {"path": "schema_version", "example": 1},
        {"path": "kind", "example": "toy"},
        {"path": "output.root", "example": "s3://bucket/out"},
    ]
    assert payload["config"] == TOY_KIND.template_config()


def test_declared_required_fields_need_example_values() -> None:
    """A required entry without an example value is rejected when the kind is built, not when it is shown."""
    with pytest.raises(ValueError, match="needs an example value at 'sensors'"):
        ConfigPipelineKind(
            model=ToyConfig,
            template=ConfigTemplate(
                description="Sample toys into a table.",
                example={"output": {"root": "s3://bucket/out"}},
                required=("output.root", "sensors"),
            ),
            run=_summary,
        )

    kind = ConfigPipelineKind(
        model=ToyConfig,
        template=ConfigTemplate(
            description="Sample toys into a table.",
            example={"output": {"root": "s3://bucket/out"}, "limit": 5},
            required=("output.root|output.table+limit",),
        ),
        run=_summary,
    )
    assert kind.template_payload()["required_fields"] == [
        {"path": "schema_version", "example": 1},
        {"path": "kind", "example": "toy"},
        {"path": "output.root|output.table+limit", "example": "s3://bucket/out"},
    ]
    # The example still fills in limit, which the payload does not report as required.
    assert kind.template_config()["limit"] == 5


def test_validate_render_and_schema_use_the_model(tmp_path: Path) -> None:
    """Every config operation goes through the same resolver."""
    path = _write(tmp_path / "toy.yaml", _config())

    assert TOY_KIND.validate(path, ["limit=3"]) == {"ok": True}
    rendered = json.loads(TOY_KIND.render(path, ["method={method: exact}"]))
    assert rendered["method"] == {"method": "exact", "tolerance": 0.1}
    assert rendered["output"]["table"] == "/data/out/table"
    assert json.loads(TOY_KIND.schema_json())["title"] == "ToyConfig"
    # The model is the whole contract, so rendering refuses what validation and a run refuse.
    with pytest.raises(ValidationError):
        TOY_KIND.validate(path, ["limit=0"])
    with pytest.raises(ValidationError):
        TOY_KIND.render(path, ["limit=0"])
    with pytest.raises(ValidationError):
        TOY_KIND.prepare_run(path, set_overrides=["limit=0"])


def test_prepare_run_resolves_eagerly_and_runs_the_resolved_config(tmp_path: Path) -> None:
    """Config faults surface from prepare_run; the closure runs the already-resolved config."""
    good = _write(tmp_path / "good.yaml", _config())
    bad = _write(tmp_path / "bad.yaml", _config(unknown=True))

    with pytest.raises(ValidationError):
        TOY_KIND.prepare_run(bad, set_overrides=[])
    assert TOY_KIND.prepare_run(good, set_overrides=["output.root=/data/other"])().message == "toy: /data/other"


def test_resolve_data_applies_overrides_to_a_copy() -> None:
    """Overrides are validated like written values and never mutate the caller's mapping."""
    data = _config()

    resolved = ToyConfig.resolve_data(data, overrides=["output.root=/data/else", "limit=2"])

    assert (resolved.output.root_uri, resolved.limit) == ("/data/else", 2)
    assert data == _config()


def test_load_config_mapping_reads_yaml_and_json(tmp_path: Path) -> None:
    """Both formats load; an empty file is an empty mapping."""
    yaml_path = tmp_path / "c.yml"
    yaml_path.write_text("a: 1\n", encoding="utf-8")
    json_path = tmp_path / "c.json"
    json_path.write_text('{"a": 1}', encoding="utf-8")
    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")

    assert load_config_mapping(yaml_path) == load_config_mapping(json_path) == {"a": 1}
    assert load_config_mapping(empty) == {}


def test_load_config_mapping_reports_bad_files(tmp_path: Path) -> None:
    """Missing, malformed, and non-mapping files fail with typed errors."""
    malformed = tmp_path / "bad.json"
    malformed.write_text("{", encoding="utf-8")
    listed = tmp_path / "list.yaml"
    listed.write_text("- 1\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="not found"):
        load_config_mapping(tmp_path / "missing.yaml")
    with pytest.raises(ValueError, match="Failed to parse config"):
        load_config_mapping(malformed)
    with pytest.raises(TypeError, match="must contain a mapping"):
        load_config_mapping(listed)
    # An OSError, which the CLI and the packaged runtime report as a config fault.
    with pytest.raises(IsADirectoryError):
        load_config_mapping(tmp_path)


def test_template_yaml_appends_optional_footer_comments_without_changing_parsed_config() -> None:
    """Template footer comments appear in YAML output while leaving parsed YAML and JSON payload unchanged."""
    commented = ConfigPipelineKind(
        model=ToyConfig,
        template=ConfigTemplate(
            description="Sample toys into a table.",
            example={"output": {"root": "s3://bucket/out"}},
            comments="Alternate mode:\n\nmethod:\n  method: exact",
        ),
        run=_summary,
    )

    rendered = commented.template_yaml()
    assert "# Alternate mode:" in rendered
    assert "# method:" in rendered
    assert "#   method: exact" in rendered
    assert yaml.safe_load(rendered) == commented.template_payload()["config"]
    assert commented.template_payload()["description"] == "Sample toys into a table."
