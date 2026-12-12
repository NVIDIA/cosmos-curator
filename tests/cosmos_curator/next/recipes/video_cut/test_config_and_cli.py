# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public config/CLI contracts and stable work identities."""

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from cosmos_curator.models.registry import resolve_registered_model
from cosmos_curator.next.filters.config import FilterBlockConfig
from cosmos_curator.next.recipes.video_cut import pipeline
from cosmos_curator.next.recipes.video_cut.config import (
    InputConfig,
    OutputConfig,
    ResolvedVideoCutConfig,
    TransNetV2Config,
)
from cosmos_curator.next.recipes.video_cut.contracts import make_source_id, make_span_id
from cosmos_curator.next.recipes.video_cut.pipeline_kind import PIPELINE_KIND
from tests.cosmos_curator.next.gpu_filter_fakes import FakeGpuFilterConfig


def test_normalization_and_contract_scope(config: ResolvedVideoCutConfig) -> None:
    """Tuning, destinations, and selection order leave compatible cutting work intact."""
    raw = config.model_dump(mode="json")
    raw["input"]["uris"] = list(reversed(raw["input"]["uris"])) * 2
    tuned = ResolvedVideoCutConfig.resolve_data(
        raw,
        overrides=[
            "execution.rows_per_checkpoint=10",
            "execution.rows_per_fragment=99",
            "execution.max_items=2",
            "execution.source_max_bytes=1234",
            "execution.media_attempts=5",
            "execution.media_concurrency=2",
        ],
    )
    assert config.execution.media_concurrency == "auto"
    assert tuned.execution.media_concurrency == 2
    assert tuned.execution.max_items == 2
    assert tuned.input == config.input
    assert config.split.cutting_contract["behavior_version"] == 2
    assert tuned.split.cutting_contract == config.split.cutting_contract
    changed = ResolvedVideoCutConfig.resolve_data(raw, overrides=["split.stride_s=1.0"])
    assert changed.split.cutting_contract != config.split.cutting_contract
    literal = "s3://test-bucket/a%2Fb//c.mp4"
    raw["input"]["uris"] = [literal]
    assert ResolvedVideoCutConfig.resolve_data(raw).input.uris == (literal,)
    assert make_source_id(literal) != make_source_id("s3://test-bucket/a/b//c.mp4")
    assert make_span_id(make_source_id(literal), 0, 10) != make_span_id(make_source_id(literal), 0, 11)


def test_local_sources_normalize_without_reading_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Paths and file URIs share identities, preserve literal filenames, and can mix with S3."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "videos" / "a ?#%2F.MP4"
    remote = "s3://test-bucket/a%2Fb//c.mp4"
    selected = InputConfig(uris=("videos/a ?#%2F.MP4", str(path), path.as_uri(), remote))
    assert selected.uris == tuple(sorted((str(path), remote)))
    assert not path.exists()
    assert InputConfig(root_uri="videos/").root_uri == str(path.parent)
    assert InputConfig(root_uri=path.parent.as_uri() + "/").root_uri == str(path.parent)
    assert InputConfig(root_uri="/").root_uri == "/"


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"uris": []},
        {"uris": ["s3://test-bucket/a.mp4"], "root_uri": "s3://test-bucket/raw"},
        {"root_uri": "https://test-bucket/raw"},
        {"root_uri": "s3://test-bucket/raw?signature=secret"},
        {"root_uri": "file://remote-host/videos"},
        {"root_uri": "file:/videos"},
        {"root_uri": "file:///videos?query=1"},
        {"root_uri": "file:///videos#fragment"},
        {"root_uri": "   "},
        {"uris": [""]},
        {"uris": ["/videos/a.mkv"]},
        {"uris": ["file:///videos/a.mkv"]},
        {"uris": ["file://remote-host/videos/a.mp4"]},
        {"uris": ["file:/videos/a.mp4"]},
        {"uris": ["file:///videos/a.mp4?query=1"]},
        {"uris": ["file:///videos/a.mp4#fragment"]},
        {"uris": [" /videos/a.mp4"]},
    ],
)
def test_input_requires_one_source_selection(raw: dict[str, object]) -> None:
    """A root and explicit objects are alternatives; invalid selectors fail offline."""
    with pytest.raises(ValidationError):
        InputConfig.model_validate(raw)


def test_media_root_derives_outputs_and_preserves_overrides(tmp_path: Path) -> None:
    """S3/local defaults share a root while existing explicit locations remain usable."""
    for root in ["s3://test-bucket/curated/video-cut/", str(tmp_path / "output") + "/"]:
        output = OutputConfig(media_root=root)
        normalized = root.rstrip("/")
        assert output.media_root == normalized
        assert output.spans_lance_uri == f"{normalized}/lance"
        assert output.staging_root_uri == f"{normalized}/staging/video-cut"
    output = OutputConfig(
        media_root="s3://test-bucket/new-root",
        spans_lance_uri=str(tmp_path / "existing.lance"),
        staging_root_uri="s3://test-bucket/existing-workspace",
    )
    assert output.spans_lance_uri == str(tmp_path / "existing.lance")
    assert output.staging_root_uri == "s3://test-bucket/existing-workspace"
    with pytest.raises(ValidationError, match="separate directories"):
        OutputConfig(media_root=str(tmp_path), staging_root_uri=str(tmp_path / "lance" / "staging"))


@pytest.mark.parametrize("root_uri", ["S3://test-bucket/raw/", "videos/", "file:///data/videos/"])
def test_root_config_renders_without_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root_uri: str) -> None:
    """CLI validation/rendering needs no source access and resolves defaults after overrides."""
    from cosmos_curator.client.cli import cosmos_curator  # noqa: PLC0415 - deployment CLI dependencies are dev-only

    monkeypatch.setattr(pipeline, "discover_items", lambda *_args, **_kwargs: pytest.fail("unexpected discovery"))
    monkeypatch.chdir(tmp_path)
    raw = {
        "schema_version": 1,
        "kind": "video-cut",
        "input": {"root_uri": root_uri},
        "output": {"media_root": "s3://test-bucket/output"},
    }
    path = tmp_path / "root.yaml"
    path.write_text(yaml.safe_dump(raw))
    runner = CliRunner()
    validation = runner.invoke(cosmos_curator, ["pipeline", "validate", str(path)])
    assert validation.exit_code == 0, validation.output
    rendered = runner.invoke(
        cosmos_curator, ["pipeline", "render", str(path), "--set", "output.media_root=s3://test-bucket/other"]
    )
    assert rendered.exit_code == 0, rendered.output
    resolved = json.loads(rendered.stdout)
    expected_root = {
        "S3://test-bucket/raw/": "s3://test-bucket/raw",
        "videos/": str(tmp_path / "videos"),
        "file:///data/videos/": "/data/videos",
    }[root_uri]
    assert resolved["input"] == {"uris": None, "root_uri": expected_root}
    assert resolved["output"]["spans_lance_uri"] == "s3://test-bucket/other/lance"
    assert resolved["output"]["staging_root_uri"] == "s3://test-bucket/other/staging/video-cut"
    explicit = ResolvedVideoCutConfig.resolve_data(raw | {"input": {"uris": ["s3://test-bucket/raw/a.mp4"]}})
    assert ResolvedVideoCutConfig.resolve_data(raw).split.cutting_contract == explicit.split.cutting_contract


@pytest.mark.parametrize(
    "override",
    [
        "input.uris=[]",
        "input.uris=[https://example.com/a.mp4]",
        "input.uris=[s3://test-bucket/a.mkv]",
        'input.uris=["s3://test-bucket/a.mp4?token=secret"]',
        'input.uris=["s3://test-bucket/a.mp4?"]',
        'input.uris=["s3://test-bucket/a.mp4/"]',
        'input.uris=["s3://test-bucket/a\\nb.mp4"]',
        "split.duration_s=0.0000000001",
        "split.min_duration_s=100.0",
        "execution.rows_per_checkpoint=0",
        "execution.max_items=0",
        "execution.source_max_bytes=0",
        "execution.media_attempts=0",
        "execution.media_concurrency=0",
        "execution.fixed_stride.probe_mode=auto",
        "execution.typo=1",
        "kind=video_cut",
    ],
)
def test_invalid_configs_fail_before_work(override: str) -> None:
    """Bad source selections and settings never reach runtime."""
    with pytest.raises(ValidationError):
        ResolvedVideoCutConfig.resolve_data(PIPELINE_KIND.template_config(), overrides=[override])


def test_the_template_switches_to_scene_cuts_with_one_override() -> None:
    """The template leaves split unset, so the method its description names is one override away."""
    config = ResolvedVideoCutConfig.resolve_data(PIPELINE_KIND.template_config(), overrides=["split.method=transnetv2"])

    assert config.split.method == "transnetv2"


def test_cli_template_render_schema_and_dispatch(
    config: ResolvedVideoCutConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Generic CLI and runtime select the new recipe, preserving lazy registration."""
    from cosmos_curator.client.cli import cosmos_curator  # noqa: PLC0415 - deployment CLI dependencies are dev-only
    from cosmos_curator.pipelines import pipeline_runtime  # noqa: PLC0415

    runner = CliRunner()
    template = runner.invoke(cosmos_curator, ["pipeline", "template", "video-cut"])
    assert template.exit_code == 0, template.output
    template_config = PIPELINE_KIND.template_config()
    assert yaml.safe_load(template.stdout) == template_config
    assert "root_uri" not in template_config["input"]
    assert "spans_lance_uri" not in template_config["output"]
    assert "execution" not in template_config
    template_path = tmp_path / "template.yaml"
    template_path.write_text(template.stdout)
    rendered = runner.invoke(
        cosmos_curator,
        ["pipeline", "render", str(template_path), "--set", "output.media_root=s3://test-bucket/actual-output"],
    )
    assert rendered.exit_code == 0, rendered.output
    output = json.loads(rendered.stdout)["output"]
    assert output["spans_lance_uri"] == "s3://test-bucket/actual-output/lance"
    assert output["staging_root_uri"] == "s3://test-bucket/actual-output/staging/video-cut"
    schema = runner.invoke(cosmos_curator, ["pipeline", "schema", "video-cut", "--json"])
    assert schema.exit_code == 0, schema.output
    assert json.loads(schema.stdout)["properties"]["kind"]["const"] == "video-cut"
    path = tmp_path / "config.json"
    path.write_text(config.model_dump_json())
    kind = pipeline_runtime.BUILTIN_PIPELINE_KINDS.get("video-cut")
    assert kind.validate(path, ()) == {"ok": True}
    assert json.loads(kind.render(path, ("execution.rows_per_checkpoint=3",)))["execution"]["rows_per_checkpoint"] == 3
    seen = []

    def run(resolved: ResolvedVideoCutConfig) -> dict[str, int]:
        seen.append(resolved)
        return {"selected_items": 2, "appended_rows": 3, "remaining_items": 1, "errors": 1}

    monkeypatch.setattr(pipeline, "run_config", run)
    pipeline_runtime.main(path)
    captured = capsys.readouterr()
    assert "video-cut: published 2 item(s) as 3 row(s) with 1 terminal error(s); 1 item(s) pending" in captured.out
    assert captured.err == ""
    assert seen == [config]


def test_transnetv2_resolution_and_contract(config: ResolvedVideoCutConfig) -> None:
    """Scene cuts have their own contract, while placement and batching do not affect reuse."""
    raw = config.model_dump(mode="json")
    raw["split"] = {"method": "transnetv2"}
    raw.pop("execution")
    resolved = ResolvedVideoCutConfig.resolve_data(raw)
    assert isinstance(resolved.split, TransNetV2Config)
    assert resolved.split.decoder == "pyav"
    assert resolved.split.cutting_contract["behavior_version"] == 2
    assert resolved.split.cutting_contract != config.split.cutting_contract
    model = resolve_registered_model("transnetv2")
    assert resolved.split.cutting_contract["model"] == {
        "model_id": model.model_id,
        "revision": model.revision,
        "precision": model.precision,
    }
    tuned = ResolvedVideoCutConfig.resolve_data(
        raw,
        overrides=[
            "execution.transnetv2.gpus=0.5",
            "execution.transnetv2.inference_concurrency=2",
            "execution.transnetv2.cpus=4",
            "execution.transnetv2.memory_gib=8",
            "execution.transnetv2.inference_cpus=0.5",
            "execution.transnetv2.inference_memory_gib=3",
            "execution.transnetv2.window_batch_size=8",
            "execution.rows_per_checkpoint=1",
        ],
    )
    assert tuned.split.cutting_contract == resolved.split.cutting_contract
    assert tuned.execution.rows_per_checkpoint == 1
    assert tuned.execution.transnetv2.cpus == 4
    assert tuned.execution.transnetv2.inference_concurrency == 2
    assert tuned.execution.transnetv2.memory_gib == 8
    assert tuned.execution.transnetv2.inference_cpus == 0.5
    assert tuned.execution.transnetv2.inference_memory_gib == 3
    assert (
        ResolvedVideoCutConfig.resolve_data(raw, overrides=["split.threshold=0.5"]).split.cutting_contract
        != resolved.split.cutting_contract
    )
    assert ResolvedVideoCutConfig.resolve_data(resolved.model_dump(mode="json")) == resolved


def test_nvdec_has_a_separate_cutting_contract() -> None:
    """GPU resizing can change predictions, so it must not reuse PyAV source checkpoints."""
    cpu = TransNetV2Config()
    assert cpu.decoder == "pyav"
    assert cpu.cutting_contract == TransNetV2Config(decoder="pyav").cutting_contract
    assert cpu.cutting_contract["decode"] == "pyav-rgb24-48x27-presentation-timestamps-v1"
    gpu = TransNetV2Config(decoder="nvdec")
    assert gpu.decoder == "nvdec"
    assert gpu.cutting_contract != cpu.cutting_contract
    assert gpu.cutting_contract["model"] == cpu.cutting_contract["model"]


@pytest.mark.parametrize(
    "override",
    [
        "split.threshold=1.1",
        "split.threshold=-0.1",
        "split.max_duration_s=1.0",
        "split.min_duration_s=0.0000000001",
        "split.stride_s=10.0",
        "execution.transnetv2.gpus=0",
        "execution.transnetv2.inference_concurrency=0",
        "execution.transnetv2.cpus=0",
        "execution.transnetv2.memory_gib=0",
        "execution.transnetv2.inference_cpus=0",
        "execution.transnetv2.inference_memory_gib=0",
        "execution.transnetv2.window_batch_size=0",
        "execution.transnetv2.weights_path=/config/models/transnetv2.pth",
    ],
)
def test_invalid_transnetv2_settings(config: ResolvedVideoCutConfig, override: str) -> None:
    """Method-specific settings reject fixed-stride options and invalid resources offline."""
    raw = config.model_dump(mode="json")
    raw["split"] = {"method": "transnetv2"}
    with pytest.raises(ValidationError):
        ResolvedVideoCutConfig.resolve_data(raw, overrides=[override])


# Gate and filter config tests below intentionally use resolve_data directly.


@pytest.fixture
def gpu_source_filters() -> dict[str, object]:
    """Return one valid object-presence filter block."""
    return {
        "filters": [
            {
                "kind": "object_presence",
                "name": "people",
                "classes": ["person"],
                "sample_fps": 2.0,
                "min_score": 0.5,
            }
        ]
    }


@pytest.mark.parametrize(
    "split",
    [{"method": "fixed-stride"}, {"method": "transnetv2", "decoder": "nvdec"}],
    ids=["fixed-stride", "nvdec"],
)
def test_source_gates_require_pyav_scene_cuts(config: ResolvedVideoCutConfig, split: dict[str, str]) -> None:
    """The gates run in the PyAV decode task, so a cutting path without that task refuses them offline."""
    raw = config.model_dump(mode="json") | {"split": split, "source_gates": {"min_duration_s": 2.0}}
    with pytest.raises(
        ValidationError, match=re.escape("source_gates requires split.method transnetv2 with decoder pyav")
    ):
        ResolvedVideoCutConfig.resolve_data(raw)


def test_source_gates_are_accepted_for_pyav_scene_cuts(config: ResolvedVideoCutConfig) -> None:
    """The PyAV scene-cut path, the one with a decode task, accepts the gates."""
    split = {"method": "transnetv2", "decoder": "pyav"}
    raw = config.model_dump(mode="json") | {"split": split, "source_gates": {"min_duration_s": 2.0}}
    resolved = ResolvedVideoCutConfig.resolve_data(raw)
    assert resolved.source_gates is not None
    assert resolved.source_gates.min_duration_s == 2.0


@pytest.mark.parametrize(
    "split",
    [{"method": "fixed-stride"}, {"method": "transnetv2", "decoder": "nvdec"}],
    ids=["fixed-stride", "nvdec"],
)
def test_source_filters_require_pyav_scene_cuts(config: ResolvedVideoCutConfig, split: dict[str, str]) -> None:
    """Frame filters must run in the existing native-resolution PyAV decode pass."""
    raw = config.model_dump(mode="json") | {
        "split": split,
        "source_filters": {"filters": [{"kind": "blockiness", "name": "blockiness", "sample_fps": 0.2}]},
    }
    with pytest.raises(
        ValidationError, match=re.escape("source_filters requires split.method transnetv2 with decoder pyav")
    ):
        ResolvedVideoCutConfig.resolve_data(raw)


def test_source_filters_are_accepted_for_pyav_scene_cuts(config: ResolvedVideoCutConfig) -> None:
    """The path that already decodes native frames accepts the filter block."""
    raw = config.model_dump(mode="json") | {
        "split": {"method": "transnetv2", "decoder": "pyav"},
        "source_filters": {"filters": [{"kind": "blockiness", "name": "blockiness", "sample_fps": 0.2}]},
    }
    resolved = ResolvedVideoCutConfig.resolve_data(raw)
    assert resolved.source_filters is not None
    assert resolved.source_filters.filters[0].name == "blockiness"


@pytest.fixture
def gpu_filter_settings(config: ResolvedVideoCutConfig) -> dict[str, Any]:
    """Supply a validated fake GPU filter to the PyAV recipe."""
    gpu = FakeGpuFilterConfig(kind="blockiness", name="gpu", sample_fps=1.0)
    return config.model_dump(mode="json") | {
        "split": {"method": "transnetv2", "decoder": "pyav"},
        "source_filters": FilterBlockConfig(filters=(gpu,)),
    }


@pytest.mark.parametrize("gates", [{}, {"source_gates": {"min_duration_s": 2.0}}], ids=["missing", "minimum-only"])
def test_gpu_filters_require_a_maximum_source_duration(
    gpu_filter_settings: dict[str, Any], gates: dict[str, dict[str, float]]
) -> None:
    """A missing or minimum-only gate does not bound the prepared GPU payload."""
    with pytest.raises(ValidationError, match=r"GPU filters \['gpu'\] require source_gates\.max_duration_s"):
        ResolvedVideoCutConfig.resolve_data(gpu_filter_settings | gates)


def test_explicit_maximum_source_duration_allows_gpu_filters(gpu_filter_settings: dict[str, Any]) -> None:
    """Resolve the recipe with a GPU filter and its explicit duration bound."""
    resolved = ResolvedVideoCutConfig.resolve_data(gpu_filter_settings | {"source_gates": {"max_duration_s": 10.0}})

    assert resolved.source_gates is not None
    assert resolved.source_gates.max_duration_ns == 10_000_000_000
    assert resolved.source_filters is not None
    assert [config.name for config in resolved.source_filters.gpu_filters()] == ["gpu"]


def test_execution_tuning_accepts_the_configured_gpu_filter_name(gpu_filter_settings: dict[str, Any]) -> None:
    """Bind host execution settings to the GPU filter by name."""
    gpu_filter_settings["execution"]["source_filters"] = {"gpu": {"gpus": 0.5}}
    resolved = ResolvedVideoCutConfig.resolve_data(gpu_filter_settings | {"source_gates": {"max_duration_s": 10.0}})

    assert resolved.execution.source_filters["gpu"].gpus == 0.5


@pytest.mark.parametrize(
    ("source_filters", "expected_location"),
    [
        (
            {
                "filters": [
                    {
                        "kind": "object_presence",
                        "name": "people",
                        "classes": ["person"],
                        "sample_fps": 0.0,
                        "min_score": 0.5,
                    }
                ]
            },
            ("source_filters", "filters", 0, "object_presence", "sample_fps"),
        ),
        (
            {"filters": [{"kind": "blockiness", "name": "blockiness", "sample_fps": 0.0}]},
            ("source_filters", "filters", 0, "blockiness", "sample_fps"),
        ),
    ],
    ids=["gpu", "cpu"],
)
def test_invalid_source_filter_field_keeps_its_location_without_cascade(
    config: ResolvedVideoCutConfig,
    source_filters: dict[str, object],
    expected_location: tuple[str | int, ...],
) -> None:
    """Report a malformed filter once at its nested source_filters field."""
    raw = config.model_dump(mode="json") | {
        "split": {"method": "transnetv2", "decoder": "pyav"},
        "source_filters": source_filters,
    }

    with pytest.raises(ValidationError, match="Input should be greater than 0") as exc_info:
        ResolvedVideoCutConfig.resolve_data(raw)

    errors = exc_info.value.errors()
    assert [error["loc"] for error in errors] == [expected_location]
    assert [error["type"] for error in errors] == ["greater_than"]


@pytest.mark.parametrize("source_gates", [5, [1]], ids=["integer", "list"])
def test_invalid_source_gates_type_reports_source_gates(
    config: ResolvedVideoCutConfig,
    gpu_source_filters: dict[str, object],
    source_gates: object,
) -> None:
    """Report a malformed gate block as a field validation error."""
    raw = config.model_dump(mode="json") | {
        "split": {"method": "transnetv2", "decoder": "pyav"},
        "source_gates": source_gates,
        "source_filters": gpu_source_filters,
    }

    with pytest.raises(ValidationError, match="valid dictionary") as exc_info:
        ResolvedVideoCutConfig.resolve_data(raw)

    assert [error["loc"] for error in exc_info.value.errors()] == [("source_gates",)]


@pytest.mark.parametrize("name", ["missing", "blockiness"])
def test_execution_tuning_must_name_a_configured_gpu_filter(
    config: ResolvedVideoCutConfig,
    name: str,
) -> None:
    """Host execution settings cannot target an absent plugin or a CPU plugin."""
    raw = config.model_dump(mode="json") | {
        "split": {"method": "transnetv2", "decoder": "pyav"},
        "source_filters": {"filters": [{"kind": "blockiness", "name": "blockiness", "sample_fps": 0.2}]},
    }
    raw["execution"]["source_filters"] = {name: {"gpus": 0.5}}
    with pytest.raises(ValidationError, match=r"execution.source_filters names no GPU filter.*GPU filters: \[\]"):
        ResolvedVideoCutConfig.resolve_data(raw)


def test_gpu_filter_execution_tuning_stays_out_of_the_cutting_contract(config: ResolvedVideoCutConfig) -> None:
    """Actor resources, pool concurrency, and detector batch size can change without rebinding source decisions."""
    raw = config.model_dump(mode="json") | {
        "split": {"method": "transnetv2", "decoder": "pyav"},
        "source_gates": {"max_duration_s": 901.0},
        "source_filters": {
            "filters": [
                {
                    "kind": "object_presence",
                    "name": "people",
                    "classes": ["person"],
                    "sample_fps": 2.0,
                    "min_score": 0.5,
                }
            ]
        },
    }
    baseline = ResolvedVideoCutConfig.resolve_data(raw)
    tuned = ResolvedVideoCutConfig.resolve_data(
        raw,
        overrides=[
            "execution.source_filters.people.gpus=0.5",
            "execution.source_filters.people.concurrency=2",
            "execution.source_filters.people.batch_size=4",
        ],
    )
    stage = tuned.execution.source_filters["people"]
    assert (stage.gpus, stage.concurrency, stage.cpus, stage.memory_gib, stage.batch_size) == (0.5, 2, 1.0, 2.0, 4)
    assert tuned.cutting_contract == baseline.cutting_contract


@pytest.mark.parametrize(
    "split", [{"method": "fixed-stride"}, {"method": "transnetv2"}], ids=["fixed-stride", "transnetv2"]
)
def test_cutting_contract_without_gates_is_the_split_contract(
    config: ResolvedVideoCutConfig, split: dict[str, str]
) -> None:
    """An unset gate decides nothing, so an ungated config is bound by the split's contract alone."""
    resolved = ResolvedVideoCutConfig.resolve_data(config.model_dump(mode="json") | {"split": split})
    assert resolved.cutting_contract == resolved.split.cutting_contract


def test_source_gates_join_the_cutting_contract(config: ResolvedVideoCutConfig) -> None:
    """Gates decide which sources survive, so a changed gate value is a different cutting contract."""
    raw = config.model_dump(mode="json") | {"split": {"method": "transnetv2"}, "source_gates": {"min_duration_s": 2.0}}
    gated = ResolvedVideoCutConfig.resolve_data(raw)
    assert gated.cutting_contract == {
        **gated.split.cutting_contract,
        "source_gates": {"behavior_version": 2, "min_duration_ns": 2_000_000_000},
    }
    changed = ResolvedVideoCutConfig.resolve_data(raw, overrides=["source_gates.min_duration_s=3.0"])
    assert changed.cutting_contract != gated.cutting_contract


def test_source_filters_join_the_cutting_contract(config: ResolvedVideoCutConfig) -> None:
    """Filter sampling, scoring, and decisions bind the source plans they can reject."""
    raw = config.model_dump(mode="json") | {
        "split": {"method": "transnetv2"},
        "source_filters": {
            "filters": [
                {
                    "kind": "blockiness",
                    "name": "blockiness",
                    "sample_fps": 0.2,
                    "min_samples": 4,
                    "max_score": 0.3,
                }
            ]
        },
    }
    filtered = ResolvedVideoCutConfig.resolve_data(raw)
    assert filtered.cutting_contract == {
        **filtered.split.cutting_contract,
        "source_filters": {
            "decision": "all_pass",
            "evaluate_all": False,
            "filters": [
                {
                    "kind": "blockiness",
                    "name": "blockiness",
                    "version": 2,
                    "sample_fps": 0.2,
                    "min_samples": 4,
                    "max_score": 0.3,
                    "algorithm": "multiscale-boundary-interior-v1",
                    "sampling": "closest-frame-grid-v2",
                }
            ],
        },
    }
    changed_raw = filtered.model_dump(mode="json")
    changed_raw["source_filters"]["filters"][0]["max_score"] = 0.4
    changed = ResolvedVideoCutConfig.resolve_data(changed_raw)
    assert changed.cutting_contract != filtered.cutting_contract


def test_gated_config_renders_canonical_gates_that_resolve_back(config: ResolvedVideoCutConfig, tmp_path: Path) -> None:
    """Rendered JSON, which a fresh driver revalidates, carries every gate field and sorted frame rates."""
    raw = config.model_dump(mode="json") | {
        "split": {"method": "transnetv2"},
        "source_gates": {"min_duration_s": 2.0, "frame_rates": [30, 24]},
    }
    path = tmp_path / "gated.yaml"
    path.write_text(yaml.safe_dump(raw))
    rendered = json.loads(PIPELINE_KIND.render(path, ()))
    assert rendered["source_gates"] == {
        "min_duration_s": 2.0,
        "max_duration_s": None,
        "min_bit_rate_bps": None,
        "frame_rates": [24, 30],
        "min_long_side": None,
        "min_short_side": None,
    }
    assert ResolvedVideoCutConfig.resolve_data(rendered) == ResolvedVideoCutConfig.resolve_data(raw)


def test_filtered_config_renders_canonical_filters_that_resolve_back(
    config: ResolvedVideoCutConfig,
    tmp_path: Path,
) -> None:
    """Rendered config preserves ordered plugin settings and decision policy."""
    raw = config.model_dump(mode="json") | {
        "split": {"method": "transnetv2"},
        "source_filters": {
            "decision": "all_pass",
            "evaluate_all": True,
            "filters": [
                {
                    "kind": "blockiness",
                    "name": "compression",
                    "sample_fps": 0.2,
                    "min_samples": 4,
                    "max_score": None,
                }
            ],
        },
    }
    path = tmp_path / "filtered.yaml"
    path.write_text(yaml.safe_dump(raw))
    rendered = json.loads(PIPELINE_KIND.render(path, ()))
    assert rendered["source_filters"] == raw["source_filters"]
    assert ResolvedVideoCutConfig.resolve_data(rendered) == ResolvedVideoCutConfig.resolve_data(raw)


def test_schema_describes_source_gates() -> None:
    """The published schema lists every gate."""
    schema = json.loads(PIPELINE_KIND.schema_json())
    assert "source_gates" in schema["properties"]
    assert set(schema["$defs"]["SourceGatesConfig"]["properties"]) == {
        "min_duration_s",
        "max_duration_s",
        "min_bit_rate_bps",
        "frame_rates",
        "min_long_side",
        "min_short_side",
    }


def test_schema_describes_source_filters() -> None:
    """The public schema exposes both plugins and the shared GPU execution settings."""
    schema = json.loads(PIPELINE_KIND.schema_json())
    assert "source_filters" in schema["properties"]
    assert set(schema["$defs"]["BlockinessFilterConfig"]["properties"]) == {
        "kind",
        "name",
        "sample_fps",
        "min_samples",
        "max_score",
    }
    assert set(schema["$defs"]["ObjectPresenceFilterConfig"]["properties"]) == {
        "kind",
        "name",
        "sample_fps",
        "min_samples",
        "classes",
        "min_score",
        "min_ratio",
    }
    assert set(schema["$defs"]["FrameFilterStageExecutionConfig"]["properties"]) == {
        "gpus",
        "concurrency",
        "cpus",
        "memory_gib",
        "batch_size",
    }
