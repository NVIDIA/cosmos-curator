# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Slurm runner's workspace cleanup on temporary checkouts."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="The Slurm runner uses GNU find and coreutils.")

_CLEANUP = Path(__file__).resolve().parents[1] / ".gitlab/scripts/cleanup_stale_slurm_ci_builds.sh"
_CHECKOUT = "runner/0/group/tools/curator/.git"


def test_cleanup_removes_only_stale_project_jobs(tmp_path: Path) -> None:
    """Cover both layouts and an interrupted removal in a shared root containing shell metacharacters."""
    root = tmp_path / "shared [ci] builds"
    builds = root / ".config"
    prefix_dir = tmp_path / "shared"
    prefix_dir.mkdir()
    # An interrupted removal leaves a pruning- directory with a refreshed mtime.
    fresh = {"project-7-job-105", "pruning-project-7-job-109", "pruning-project-70-job-110"}
    for name, contents in (
        ("100", _CHECKOUT),
        ("101", "runner/0/other/tools/curator/.git"),
        ("102", ".enroot"),
        ("103-backup", _CHECKOUT),
        ("200", _CHECKOUT),
        ("project-7-job-104", ".enroot"),
        ("project-7-job-105", ".enroot"),
        ("project-7-job-200", ".enroot"),
        ("project-70-job-106", ".enroot"),
        ("project-7-job-107-backup", ".enroot"),
        ("pruning-project-7-job-109", ".enroot"),
        ("pruning-project-70-job-110", ".enroot"),
    ):
        (builds / name / contents).mkdir(parents=True)
        if name not in fresh:
            os.utime(builds / name, (1, 1))
    before = set(builds.iterdir())

    subprocess.run(  # noqa: S603
        [_CLEANUP],
        env={
            **os.environ,
            "NEMO_CI_PATH": str(root),
            "CI_PROJECT_ID": "7",
            "CI_PROJECT_PATH": "group/tools/curator",
            "CI_JOB_ID": "200",
        },
        capture_output=True,
        check=True,
    )

    removed = {"100", "project-7-job-104", "pruning-project-7-job-109"}
    assert set(builds.iterdir()) == before - {builds / name for name in removed}
    assert prefix_dir.is_dir()
