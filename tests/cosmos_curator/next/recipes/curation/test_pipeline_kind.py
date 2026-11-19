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

"""Tests for the ``curate`` pipeline kind's promises to its callers.

``prepare_run`` resolves the config NOW and imports the runtime LATER. Both
halves are contracts rather than optimizations: resolving eagerly is what lets
the generic runtime tell a config fault from a run fault by where it arose, and
deferring the runtime import is what keeps lance, ray and cuml off the path of
``pipeline template`` and ``pipeline validate``.

The schema documents the selection rules and the run payload reports their outcome.
"""

import json
import pathlib

import pytest
import yaml

from cosmos_curator.next.recipes.curation.pipeline import CurateResult, MergeStats
from cosmos_curator.next.recipes.curation.pipeline_kind import PIPELINE_KIND, _run_message, _run_payload


def _write_config(directory: pathlib.Path, **overrides: object) -> pathlib.Path:
    """Write a minimal valid Curate config, applying keyword overrides."""
    config_path = directory / "curate.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"schema_version": 1, "kind": "curate", "clips_lance_uri": "s3://bucket/clips.lance"} | overrides,
        ),
        encoding="utf-8",
    )
    return config_path


def test_a_bad_config_fails_at_prepare_time_rather_than_at_run_time(tmp_path: pathlib.Path) -> None:
    """The config is resolved before ``prepare_run`` returns, not inside the closure.

    This is what makes the two fault classes distinguishable by origin. Were the
    resolve to happen inside the returned closure, every config error would reach
    the generic runtime from the same place a mid-run failure does, and be
    reported as one.
    """
    config_path = _write_config(tmp_path, dedup_eps=0.0)

    with pytest.raises(ValueError, match="dedup_eps"):
        PIPELINE_KIND.prepare_run(config_path, set_overrides=[])


def test_the_template_inherits_the_weights_and_the_schema_explains_their_identity() -> None:
    """Changing the fusion weights changes the rule a table version was selected under."""
    weights = json.loads(PIPELINE_KIND.schema_json())["properties"]["weights"]

    assert "weights" not in PIPELINE_KIND.template_config()
    assert "are not comparable" in weights["description"]
    assert "under review" in weights["description"]


def test_the_example_target_is_optional() -> None:
    """Showing a target count in the example leaves it optional for tools."""
    assert "target" in PIPELINE_KIND.template_config()
    assert [field["path"] for field in PIPELINE_KIND.template_payload()["required_fields"]] == [
        "schema_version",
        "kind",
        "clips_lance_uri",
    ]


def _result(**overrides: object) -> CurateResult:
    """Build a plausible run summary, applying keyword overrides."""
    fields: dict[str, object] = {
        "clips_lance_uri": "s3://bucket/clips.lance",
        "read_version": 46,
        "committed_version": 47,
        "eligible_rows": 1000,
        "written_rows": 1000,
        "requested_k": 8,
        "effective_k": 8,
        "subtask_k": 4,
        "fit_rows": 1000,
        "fairness_groups": 12,
        "unfunded_groups": 0,
        "target": 500,
        "reason_counts": {"selected": 500},
        "merge_stats": MergeStats(labels_in=3, labels_out=2, clips_moved=7, seconds=0.5),
        "centroids_uri": "s3://bucket/clips.lance__curate_centroids/v47.npz",
    }
    return CurateResult(**(fields | overrides))  # type: ignore[arg-type]


def test_the_reported_payload_publishes_every_field_under_its_result_name() -> None:
    """The ``--json`` payload names each field exactly as ``CurateResult`` does.

    These keys are what operators script against and what the runbook documents,
    so a rename on either side is a silent breakage: a reader of the JSON gets
    ``null`` rather than an error. Deriving the expectation from the result's own
    attribute names cross-checks two independently written lists, since
    ``_run_payload`` spells all fifteen keys by hand.
    """
    payload = _run_payload(_result())

    assert set(payload) == {field.name for field in CurateResult.__attrs_attrs__}
    assert payload["merge_stats"] == {"labels_in": 3, "labels_out": 2, "clips_moved": 7, "seconds": 0.5}


def test_the_one_line_summary_reports_unfunded_groups_only_when_there_are_some() -> None:
    """The summary names unfunded groups when any exist, and stays quiet otherwise.

    A group funded at zero contributed nothing, and which of its siblings were
    funded instead was decided by the seeded residual order - which no column
    preserves, because fairness groups are never persisted. So the line is the
    only place that fact is ever stated, and it has to be absent when it would
    be untrue.
    """
    assert "UNFUNDED" not in _run_message(_result(unfunded_groups=0))
    assert "2 of 12 fairness group(s) UNFUNDED, which ones decided by fairness_residual_seed alone" in _run_message(
        _result(unfunded_groups=2)
    )
