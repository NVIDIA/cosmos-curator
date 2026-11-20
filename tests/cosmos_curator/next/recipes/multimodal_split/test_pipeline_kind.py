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

"""Tests for the ``multimodal-split`` config resolution and pipeline-kind surface."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from cosmos_curator.next.recipes.multimodal_split import pipeline
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.pipeline_kind import PIPELINE_KIND


def _write_config(root: Path, prefix: str, *, clip: dict[str, object] | None = None, **input_fields: object) -> Path:
    path = root / "config.yaml"
    payload = {
        "schema_version": 2,
        "kind": "multimodal-split",
        "input": {
            "input_path_prefix": prefix,
            "mp4_index_uri": f"{prefix.rstrip('/')}-mp4-index/manifest.lance",
            **input_fields,
        },
        "sensors": {
            "front": {
                "sensor_type": "camera",
                "uri_pattern": "camera/front.mp4",
                "time_axis": {"field": "eof_ns", "clock": "sensor_clock"},
            }
        },
        "output": {"path": str(root / "media")},
        # Shorter than the 10 s default so a fixture session holds whole clips
        # without encoding ten seconds of video per test. Pass ``clip={}`` to
        # omit the section entirely.
        "clip": {"duration_s": 1.0} if clip is None else clip,
    }
    if not payload["clip"]:
        del payload["clip"]
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_the_packaged_template_is_a_valid_config_with_one_camera(tmp_path: Path) -> None:
    """`pipeline template` output must be usable without hand-editing to make it parse.

    It configures only the one camera every episode needs: an example sensor marked
    required would refuse every session that lacks it.
    """
    path = tmp_path / "template.yaml"
    path.write_text(PIPELINE_KIND.template_yaml(), encoding="utf-8")

    resolved = ResolvedMultimodalSplitConfig.resolve(path)

    assert resolved.kind == "multimodal-split"
    assert resolved.input.input_path_prefix == "s3://example-bucket/recordings"
    assert resolved.input.session_id_list_path is None
    assert resolved.input.limit is None
    assert {key: sensor.sensor_type for key, sensor in resolved.sensors.items()} == {"front": "camera"}
    assert [field["path"] for field in PIPELINE_KIND.template_payload()["required_fields"]] == [
        "schema_version",
        "kind",
        "input.input_path_prefix",
        "input.mp4_index_uri",
        "sensors",
        "output.path",
    ]


def test_schema_documents_optional_discovery_and_sensor_settings() -> None:
    """Authors can look up how to supply a session list or choose an MCAP topic."""
    definitions = json.loads(PIPELINE_KIND.schema_json())["$defs"]
    session_list = definitions["MultimodalSplitInputConfig"]["properties"]["session_id_list_path"]
    topic = definitions["MultimodalSplitSensorConfig"]["properties"]["topic"]
    assert session_list["default"] is None
    assert "read instead of listing the prefix" in session_list["description"]
    assert topic["default"] is None
    assert "several" in topic["description"]


def test_validate_accepts_a_good_config_and_reports_the_failure_for_a_bad_one(tmp_path: Path) -> None:
    """`pipeline validate` is the operator's pre-flight check."""
    good = _write_config(tmp_path, "s3://example-bucket/recordings")
    assert PIPELINE_KIND.validate(good, []) == {"ok": True}

    bad = tmp_path / "bad.yaml"
    bad.write_text(
        yaml.safe_dump({"schema_version": 2, "kind": "multimodal-split", "input": {"input_path_prefix": "gs://x/y"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="Unsupported storage scheme"):
        PIPELINE_KIND.validate(bad, [])


def test_a_config_without_a_clip_section_resolves_to_the_clip_defaults(tmp_path: Path) -> None:
    """Configs written before the clip section existed must keep loading unchanged."""
    path = _write_config(tmp_path, "s3://example-bucket/recordings", clip={})

    resolved = ResolvedMultimodalSplitConfig.resolve(path)

    assert resolved.clip.duration_s == 10.0


def test_render_emits_the_canonicalized_config(tmp_path: Path) -> None:
    """Render shows the values that will actually execute, after canonicalization."""
    path = _write_config(tmp_path, "s3://example-bucket/recordings///")

    rendered = json.loads(PIPELINE_KIND.render(path, []))

    assert rendered["input"]["input_path_prefix"] == "s3://example-bucket/recordings"


def test_render_prints_a_non_ascii_path_as_the_operator_typed_it(tmp_path: Path) -> None:
    """Render exists to be read, so a prefix should come back looking like itself.

    Escaped, the path is still correct JSON and still parses to the same string;
    it just stops being greppable against the bucket it names, which is most of
    what an operator is doing with this output.
    """
    path = _write_config(tmp_path, "s3://example-bucket/café")

    rendered = PIPELINE_KIND.render(path, [])

    assert "s3://example-bucket/café" in rendered
    assert "caf\\u00e9" not in rendered


def test_an_empty_override_value_is_the_empty_string_and_null_is_spelled_out(tmp_path: Path) -> None:
    """`--set key=` assigns "", which is what the shared override helper means by it.

    A bare ``key=`` used to resolve to ``None`` here, so it silently cleared an
    optional field; it now reaches validation as the empty string and is rejected
    by the field's own rules. Clearing a field is spelled with YAML's ``null``.
    """
    path = _write_config(tmp_path, "s3://example-bucket/recordings", session_id_list_path="/data/sessions.txt")

    with pytest.raises(ValidationError, match="Storage locations cannot be empty"):
        ResolvedMultimodalSplitConfig.resolve(path, overrides=["input.session_id_list_path="])

    resolved = ResolvedMultimodalSplitConfig.resolve(path, overrides=["input.session_id_list_path=null"])
    assert resolved.input.session_id_list_path is None


def test_the_wrong_kind_is_rejected(tmp_path: Path) -> None:
    """The discriminator must match, so a misrouted config fails loudly."""
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {"schema_version": 1, "kind": "robot-action-split", "input": {"input_path_prefix": "/data"}},
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        ResolvedMultimodalSplitConfig.resolve(path)


def test_the_schema_documents_the_input_section() -> None:
    """`pipeline schema` is how an operator discovers the fields."""
    schema = json.loads(PIPELINE_KIND.schema_json())

    assert schema["$defs"]["MultimodalSplitInputConfig"]["required"] == ["input_path_prefix", "mp4_index_uri"]
    assert {"duration_s", "whole_session"} <= schema["$defs"]["MultimodalSplitClipConfig"]["properties"].keys()
    # ``clip`` and ``encoder`` are fully defaulted, so adding them must not make them mandatory.
    # ``sensors`` and ``output`` have no defensible default and must stay required.
    assert set(schema["required"]) == {"schema_version", "kind", "input", "sensors", "output"}


def test_a_prepared_run_reports_what_it_published(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The run receives the overridden config, and its message summarizes the pipeline's counts."""
    summary: dict[str, object] = {
        "episodes_newly_published": 6,
        "episodes_dropped": 1,
        "camera_clips_written": 6,
        "sensor_clips_written": 2,
        "sessions": 2,
        "episodes_lance_uri": "s3://example-bucket/media/episodes.lance",
        "episodes_lance_version": 3,
        "failures": 0,
    }
    seen: list[ResolvedMultimodalSplitConfig] = []

    def run_config(config: ResolvedMultimodalSplitConfig) -> dict[str, object]:
        seen.append(config)
        return summary

    monkeypatch.setattr(pipeline, "run_config", run_config)
    path = _write_config(tmp_path, "s3://example-bucket/recordings")

    output = PIPELINE_KIND.prepare_run(path, set_overrides=["input.limit=1"])()

    assert [config.input.limit for config in seen] == [1]
    assert output.json_payload == summary
    assert output.message == (
        "multimodal-split: published 6 new episode(s), recorded terminal data errors for 1 episode(s), and wrote "
        "6 camera clip(s) and 2 sensor clip(s) from 2 session(s) to s3://example-bucket/media/episodes.lance at "
        "Lance v3, with 0 failure(s)."
    )


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_a_run_splits_the_sessions_it_discovers(
    tmp_path: Path,
    make_session: Callable[..., Path],
) -> None:
    """The kind's run path is the real pipeline, not a stand-in that reports a count."""
    sessions = tmp_path / "recordings"
    make_session(sessions, "session-a")
    make_session(sessions, "session-b")
    path = _write_config(tmp_path, str(sessions))

    output = PIPELINE_KIND.prepare_run(path, set_overrides=[])()

    assert output.json_payload["sessions"] == 2
    assert output.json_payload["camera_clips_written"] == 6
    assert output.json_payload["episodes_planned"] == 6
    assert output.json_payload["episodes_newly_published"] == 6
    assert output.json_payload["failures"] == 0
    assert output.json_payload["episodes_lance_uri"] == str(tmp_path / "media" / "episodes.lance")
    assert "published 6 new episode(s)" in output.message
    assert "recorded terminal data errors for 0 episode(s)" in output.message
    assert "episodes.lance at Lance v" in output.message
    assert "6 camera clip(s)" in output.message


@pytest.mark.integration
@pytest.mark.usefixtures("ray_local")
def test_a_run_applies_overrides_before_discovering(
    tmp_path: Path,
    make_session: Callable[..., Path],
) -> None:
    """--set must reach discovery, not just config validation."""
    sessions = tmp_path / "recordings"
    for name in ("session-a", "session-b", "session-c"):
        make_session(sessions, name)
    path = _write_config(tmp_path, str(sessions))

    output = PIPELINE_KIND.prepare_run(path, set_overrides=["input.limit=1"])()

    assert output.json_payload["sessions"] == 1


def test_preparing_a_run_does_not_execute_it(tmp_path: Path) -> None:
    """prepare_run resolves config eagerly but defers the work until called."""
    path = _write_config(tmp_path, str(tmp_path / "does-not-exist"))

    prepared = PIPELINE_KIND.prepare_run(path, set_overrides=[])

    with pytest.raises(FileNotFoundError, match="Configured mp4-index manifest does not exist"):
        prepared()


def test_the_resolved_config_is_frozen(tmp_path: Path) -> None:
    """The executing contract cannot drift after resolution."""
    path = _write_config(tmp_path, "s3://example-bucket/recordings")
    resolved = ResolvedMultimodalSplitConfig.resolve(path)

    assert isinstance(resolved, ResolvedMultimodalSplitConfig)
    with pytest.raises(ValidationError, match="frozen"):
        resolved.schema_version = 1
