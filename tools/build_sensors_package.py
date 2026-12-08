#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the standalone sensors wheel and source archive from tracked sources."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from setuptools_scm import get_version


def stage_project(repository: Path, project: Path) -> None:
    """Copy standalone metadata and tracked sensor sources into an isolated project."""
    for name in ("pyproject.toml", "README.md"):
        shutil.copyfile(repository / "packages/sensors" / name, project / name)
    shutil.copyfile(repository / "LICENSE", project / "LICENSE")
    tracked = subprocess.check_output(  # noqa: S603
        ["git", "-c", f"safe.directory={repository}", "ls-files", "-z", "--", "cosmos_curator/sensors"],  # noqa: S607
        cwd=repository,
    )
    for relative in tracked.decode().split("\0"):
        if not relative:
            continue
        destination = project / "src" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repository / relative, destination)


def main() -> None:
    """Build an sdist and then its wheel using the repository's Git-derived version."""
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=repository / "dist/sensors")
    args = parser.parse_args()
    environment = os.environ.copy()
    if not environment.get("SETUPTOOLS_SCM_PRETEND_VERSION_FOR_COSMOS_CURATOR_SENSORS"):
        environment["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_COSMOS_CURATOR_SENSORS"] = environment.get(
            "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_COSMOS_CURATOR"
        ) or get_version(root=str(repository), local_scheme="no-local-version")
    with tempfile.TemporaryDirectory(prefix="cosmos-curator-sensors-build-") as temporary:
        project = Path(temporary)
        stage_project(repository, project)
        subprocess.run(  # noqa: S603
            [sys.executable, "-m", "build", "--outdir", str(args.outdir.resolve()), str(project)],
            env=environment,
            check=True,
        )


if __name__ == "__main__":
    main()
