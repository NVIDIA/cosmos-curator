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

"""Tests for the ``data-integrity`` pipeline-kind surface the CLI drives."""

import json
import pathlib

import pytest
import yaml
from pydantic import ValidationError

from cosmos_curator.next.recipes.data_integrity import pipeline
from cosmos_curator.next.recipes.data_integrity.config import DataIntegrityPipelineConfig, Mp4ContainerConfig
from cosmos_curator.next.recipes.data_integrity.pipeline_kind import PIPELINE_KIND
from tests.cosmos_curator.next.recipes.data_integrity._engine_fixtures import declared_checks


#: What the config operations and preparing a run must not load: only the run itself
#: needs Ray and Lance. ``pyarrow`` is not on the list, since the config model's
#: mp4-index clock vocabulary already imports it.
def _write_config(tmp_path: pathlib.Path, store_root: str | None = "/data/di-store") -> pathlib.Path:
    """Write the smallest valid config to a file the kind's callables can take."""
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 2,
                "kind": "data-integrity",
                "input": {"sessions": ["/data/clips/one"]},
                "output": {"store_root": store_root},
                **declared_checks(),
            }
        )
    )
    return path


def test_template_can_measure_cameras_without_an_mp4_index() -> None:
    """A first run can use container timestamps when there is no recorder index."""
    config = yaml.safe_load(PIPELINE_KIND.template_yaml())
    resolved = DataIntegrityPipelineConfig.resolve_data(config)
    assert resolved.index_uris() == ()
    camera = resolved.sensors["front_camera"].container
    assert isinstance(camera, Mp4ContainerConfig)
    assert camera.timestamp_fields == ("eof_ns", "edited_pts_ns")
    assert [field["path"] for field in PIPELINE_KIND.template_payload()["required_fields"]] == [
        "schema_version",
        "kind",
        "input.sessions|input.session_list_uri|input.session_roots",
        "sources",
        "sensors",
        "metrics",
        "output.store_root",
    ]


def test_rendering_resolves_the_config_it_was_given(tmp_path: pathlib.Path) -> None:
    """``pipeline render`` shows every default the run will actually use."""
    rendered = json.loads(PIPELINE_KIND.render(_write_config(tmp_path), ["execution.session_concurrency=2"]))

    assert rendered["execution"]["session_concurrency"] == 2
    assert rendered["checks"]["thresholds"]["max_gaps"] == 0


def test_validation_reports_a_bad_config_rather_than_a_bad_run(tmp_path: pathlib.Path) -> None:
    """The store root is checked before any stream is read."""
    with pytest.raises(ValidationError, match="az://"):
        PIPELINE_KIND.validate(_write_config(tmp_path, store_root="az://container/store"), [])


def test_every_config_operation_refuses_a_config_that_names_no_store(tmp_path: pathlib.Path) -> None:
    """``validate`` has to refuse exactly what ``run`` would, or it is not validation.

    A null ``store_root`` is legal for the Ray-free ``di`` tool, which may report
    without persisting, but a pipeline run has no report to fall back on. The kind's
    model requires the store, so the schema, ``validate``, ``render``, and the run all
    refuse the same config rather than one passing what another rejects.
    """
    path = _write_config(tmp_path, store_root=None)
    with pytest.raises(ValidationError, match=r"output\.store_root"):
        PIPELINE_KIND.validate(path, [])
    with pytest.raises(ValidationError, match=r"output\.store_root"):
        PIPELINE_KIND.render(path, [])
    with pytest.raises(ValidationError, match=r"output\.store_root"):
        PIPELINE_KIND.prepare_run(path, set_overrides=[])
    output_schema = json.loads(PIPELINE_KIND.schema_json())["$defs"]["DataIntegrityPipelineOutputConfig"]
    assert output_schema["required"] == ["store_root"]


def test_the_schema_it_publishes_names_every_block() -> None:
    """``pipeline schema`` is what an agent reads to write a config."""
    schema = json.loads(PIPELINE_KIND.schema_json())

    assert set(schema["properties"]) == {
        "schema_version",
        "kind",
        "input",
        "sources",
        "sensors",
        "metrics",
        "clock_mappings",
        "checks",
        "output",
        "execution",
    }


def test_preparing_a_run_resolves_the_config_before_starting_ray(tmp_path: pathlib.Path) -> None:
    """A typo'd config must fail while the CLI is still the thing reporting errors."""
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"schema_version": 2, "kind": "data-integrity", "input": {}}))

    with pytest.raises(ValidationError):
        PIPELINE_KIND.prepare_run(bad, set_overrides=[])


def test_a_prepared_run_reports_its_findings_without_failing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Findings ride in the payload and the message; the exit status stays the runtime's."""
    summary = {
        "run_id": "abc",
        "sessions": 2,
        "streams": 7,
        "unreadable": 1,
        "unreachable": 0,
        "unlisted_sessions": 0,
        "empty_sessions": 0,
        "failed_metrics": 3,
        "failed_session_metrics": 2,
        "store_root": "/data/di-store",
    }
    monkeypatch.setattr(pipeline, "run_config", lambda _config: summary)

    output = PIPELINE_KIND.prepare_run(_write_config(tmp_path), set_overrides=[])()

    assert output.json_payload == summary
    assert "run abc committed 7 stream(s)" in output.message
    assert "1 unreadable, 3 failed metric(s), 2 failed session metric(s)" in output.message
    assert "held no streams" not in output.message


def test_a_prepared_run_mentions_sessions_that_held_nothing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The quiet finding: a session that lists clean and empty is worth a line, not a failure."""
    summary = {
        "run_id": "abc",
        "sessions": 2,
        "streams": 7,
        "unreadable": 0,
        "unreachable": 0,
        "unlisted_sessions": 0,
        "empty_sessions": 1,
        "failed_metrics": 0,
        "failed_session_metrics": 1,
        "store_root": "/data/di-store",
    }
    monkeypatch.setattr(pipeline, "run_config", lambda _config: summary)

    output = PIPELINE_KIND.prepare_run(_write_config(tmp_path), set_overrides=[])()

    assert "1 session(s) held no streams" in output.message
    # A session-grain failure shows even when every stream metric passed.
    assert "0 failed metric(s), 1 failed session metric(s)" in output.message
