# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001, T201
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
"""Clean up and verify media packages inside a Pixi environment during Docker image builds."""

import argparse
import os
import subprocess
import sys
import tomllib
from importlib import import_module, invalidate_caches
from importlib.util import find_spec
from pathlib import Path

_REGULAR_OPENCV_ENVS = frozenset({"default", "paddle-ocr"})
_OPENCV_PACKAGES = ("opencv-python-headless", "opencv-python", "opencv-contrib-python")


def _run_pip(*args: str) -> None:
    subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pip", *args],
        stdin=subprocess.DEVNULL,
        check=True,
    )


def _select_opencv_wheel(env: str, wheelhouse: Path) -> Path:
    prefix = "opencv_python" if env in _REGULAR_OPENCV_ENVS else "opencv_python_headless"
    wheels = sorted(wheelhouse.glob(f"{prefix}-*.whl"))
    if len(wheels) != 1:
        msg = f"expected exactly 1 {prefix} wheel in {wheelhouse}, found {len(wheels)}: {wheels}"
        raise RuntimeError(msg)
    return wheels[0]


def check_env_media(*, wheelhouse: Path | None = None) -> None:
    """Remove disallowed media wheels, select redistributable OpenCV, and verify imports."""
    env = os.environ["PIXI_ENVIRONMENT_NAME"]
    with Path(os.environ["PIXI_PROJECT_MANIFEST"]).open("rb") as manifest:
        env_config = tomllib.load(manifest)["environments"][env]
    features = env_config.get("features", []) if isinstance(env_config, dict) else env_config
    missing_modules = [name for name in ("av", "cv2") if find_spec(name) is None]
    if "media" in features and missing_modules:
        msg = f"Pixi env '{env}' declares the media feature but is missing: {', '.join(missing_modules)}"
        raise RuntimeError(msg)

    if find_spec("imageio_ffmpeg") is not None:
        print(
            f"[imageio-ffmpeg] present in env '{env}'; removing "
            "(unused -- we encode via PyAV -- and its bundled ffmpeg binary must not ship)",
            flush=True,
        )
        _run_pip("uninstall", "-y", "imageio-ffmpeg")
        invalidate_caches()
        if find_spec("imageio_ffmpeg") is not None:
            msg = (
                f"imageio-ffmpeg still present in env '{env}' after uninstall; "
                "aborting build (this package must not remain in the image)"
            )
            raise RuntimeError(msg)
        print(f"[imageio-ffmpeg] confirmed removed from env '{env}'", flush=True)

    if "av" not in missing_modules:
        # PyAV can preload FFmpeg libraries that a standalone cv2 import would fail to locate.
        subprocess.run(
            [sys.executable, "-c", "import av; print(av.__version__, av.library_versions)"],
            check=True,
        )

    if "cv2" not in missing_modules:
        if wheelhouse is not None:
            wheel = _select_opencv_wheel(env, wheelhouse)
            _run_pip("uninstall", "-y", *_OPENCV_PACKAGES)
            _run_pip("install", "--no-cache-dir", "--no-deps", str(wheel))
            invalidate_caches()
        cv2 = import_module("cv2")
        if not cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG):
            msg = f"OpenCV {cv2.__version__} in env '{env}' has no FFmpeg backend"
            raise RuntimeError(msg)
        print(f"OpenCV {cv2.__version__}: FFmpeg backend available", flush=True)


def main() -> None:
    """CLI entry point for build-time media cleanup and checks."""
    parser = argparse.ArgumentParser(description="Clean up and verify media packages in a Pixi environment.")
    parser.add_argument(
        "--wheelhouse",
        type=Path,
        help="Replace OpenCV with the environment's wheel from this wheelhouse.",
    )
    args = parser.parse_args()
    check_env_media(wheelhouse=args.wheelhouse)


if __name__ == "__main__":
    main()
