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
"""Tests for package/cosmos_curator/check_env_media.py."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

MEDIA_CHECK = Path(__file__).resolve().parents[3] / "package/cosmos_curator/check_env_media.py"


@pytest.fixture
def env_dir(tmp_path: Path) -> Path:
    """Stand-ins on PYTHONPATH let the build CLI run without changing any installed packages."""
    (tmp_path / "pixi.toml").write_text(
        '[environments]\ndefault = ["media"]\npaddle-ocr = ["media"]\nseedvr = ["media"]\n'
        'model-download = ["core"]\nstyle-transfer = ["media"]\ncustom-video = { features = ["core", "media"] }\n'
    )
    (tmp_path / "pip.py").write_text(
        'import sys\nfrom pathlib import Path\nprint("pip", *sys.argv[1:])\n'
        'if sys.argv[1:] == ["uninstall", "-y", "imageio-ffmpeg"]:\n    Path("imageio_ffmpeg.py").unlink()\n'
    )
    (tmp_path / "av.py").write_text(
        'import sys\nassert "cv2" not in sys.modules\n__version__ = "test-av"\nlibrary_versions = {}\n'
    )
    (tmp_path / "cv2.py").write_text(
        'import sys\nfrom types import SimpleNamespace\nassert "av" not in sys.modules\n__version__ = "test-cv2"\n'
        "CAP_FFMPEG = object()\nvideoio_registry = SimpleNamespace(hasBackend=lambda backend: backend is CAP_FFMPEG)\n"
    )
    return tmp_path


def _run_check(env_dir: Path, env: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [sys.executable, "-S", str(MEDIA_CHECK), *args],
        cwd=env_dir,
        env={
            **os.environ,
            "PYTHONPATH": str(env_dir),
            "PIXI_PROJECT_MANIFEST": str(env_dir / "pixi.toml"),
            "PIXI_ENVIRONMENT_NAME": env,
        },
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(("env", "module"), [("default", "av"), ("custom-video", "cv2")])
def test_media_feature_requires_both_modules(env_dir: Path, env: str, module: str) -> None:
    """Missing packages must not turn a required media check into a successful no-op."""
    (env_dir / f"{module}.py").unlink()
    result = _run_check(env_dir, env)
    assert result.returncode != 0
    assert f"env '{env}' declares the media feature but is missing: {module}" in result.stderr


def test_media_free_env_needs_no_wheels(env_dir: Path) -> None:
    """A media-free environment needs no packages, including in redistributable builds."""
    (env_dir / "av.py").unlink()
    (env_dir / "cv2.py").unlink()
    result = _run_check(env_dir, "model-download", "--wheelhouse", str(env_dir))
    assert result.returncode == 0, result.stderr
    assert "pip " not in result.stdout


@pytest.mark.parametrize(
    ("env", "prefix"),
    [("default", "opencv_python"), ("paddle-ocr", "opencv_python"), ("seedvr", "opencv_python_headless")],
)
def test_replaces_opencv_before_import(env_dir: Path, env: str, prefix: str) -> None:
    """Remove all overlapping flavors and import only the newly installed wheel."""
    for name in ("opencv_python", "opencv_python_headless"):
        (env_dir / f"{name}-1.whl").touch()
    (env_dir / "cv2.py").rename(env_dir / "wheel_cv2.py")
    (env_dir / "cv2.py").write_text('raise ImportError("OpenCV was imported before replacement")\n')
    with (env_dir / "pip.py").open("a") as pip:
        pip.write('if sys.argv[1] == "install": Path("wheel_cv2.py").replace("cv2.py")\n')
    result = _run_check(env_dir, env, "--wheelhouse", str(env_dir))
    assert result.returncode == 0, result.stderr
    expected_wheel = env_dir / f"{prefix}-1.whl"
    assert [line for line in result.stdout.splitlines() if line.startswith("pip ")] == [
        "pip uninstall -y opencv-python-headless opencv-python opencv-contrib-python",
        f"pip install --no-cache-dir --no-deps {expected_wheel}",
    ]
    assert "OpenCV test-cv2: FFmpeg backend available" in result.stdout


@pytest.mark.parametrize("count", [0, 2])
def test_requires_exactly_one_matching_wheel(env_dir: Path, count: int) -> None:
    """An empty or ambiguous wheelhouse must fail the build."""
    for version in range(count):
        (env_dir / f"opencv_python-{version}.whl").touch()
    result = _run_check(env_dir, "default", "--wheelhouse", str(env_dir))
    assert result.returncode != 0
    assert f"expected exactly 1 opencv_python wheel in {env_dir}, found {count}" in result.stderr


def test_rejects_imageio_ffmpeg_left_after_uninstall(env_dir: Path) -> None:
    """A successful pip exit is not sufficient if the bundled binary is still present."""
    (env_dir / "imageio_ffmpeg.py").touch()
    (env_dir / "pip.py").write_text("")
    result = _run_check(env_dir, "style-transfer")
    assert result.returncode != 0
    assert "imageio-ffmpeg still present in env 'style-transfer'" in result.stderr


@pytest.mark.parametrize(
    ("package", "operation"), [("imageio-ffmpeg", "uninstall"), ("opencv", "uninstall"), ("opencv", "install")]
)
def test_pip_failure_aborts(env_dir: Path, package: str, operation: str) -> None:
    """A nonzero exit from any pip operation must fail the CLI."""
    args = []
    if package == "imageio-ffmpeg":
        (env_dir / "imageio_ffmpeg.py").touch()
    else:
        (env_dir / "opencv_python-1.whl").touch()
        args = ["--wheelhouse", str(env_dir)]
    with (env_dir / "pip.py").open("a") as pip:
        pip.write(f'if sys.argv[1] == {operation!r}: sys.exit("simulated pip failure")\n')
    result = _run_check(env_dir, "default", *args)
    assert result.returncode != 0
    assert "simulated pip failure" in result.stderr


def test_rejects_cv2_without_ffmpeg(env_dir: Path) -> None:
    """Even in an environment without the media feature, an installed OpenCV must work."""
    with (env_dir / "cv2.py").open("a") as cv2:
        cv2.write("videoio_registry.hasBackend = lambda backend: False\n")
    result = _run_check(env_dir, "model-download")
    assert result.returncode != 0
    assert "OpenCV test-cv2 in env 'model-download' has no FFmpeg backend" in result.stderr


def test_failed_av_import_aborts(env_dir: Path) -> None:
    """The child interpreter's import failure must reach the parent."""
    (env_dir / "av.py").write_text('raise ImportError("missing libavcodec")\n')
    result = _run_check(env_dir, "model-download")
    assert result.returncode != 0
    assert "missing libavcodec" in result.stderr


def test_cli_rediscovers_modules_after_uninstall_and_isolates_imports(env_dir: Path) -> None:
    """Use real module discovery and two interpreters without touching any installed packages."""
    (env_dir / "imageio_ffmpeg.py").touch()
    result = _run_check(env_dir, "style-transfer")
    assert result.returncode == 0, result.stderr
    assert "confirmed removed from env 'style-transfer'" in result.stdout
    assert "test-av" in result.stdout
    assert "test-cv2" in result.stdout
