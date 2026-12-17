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
"""Tests for Dockerfile generation utilities."""

import os
import re
import shutil
import subprocess
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from cosmos_curator.client.image_cli import image_app
from cosmos_curator.client.utils import docker_utils

REPO_ROOT = Path(__file__).resolve().parents[4]
DOCKERFILE_TEMPLATE_PATH = REPO_ROOT / "package" / "cosmos_curator" / "default.dockerfile.jinja2"


@pytest.mark.parametrize("redistributable", [False, True])
@pytest.mark.parametrize("strip_ray_java", [False, True])
def test_ray_java_cleanup_stays_in_install_layers(
    tmp_path: Path,
    *,
    redistributable: bool,
    strip_ray_java: bool,
) -> None:
    """The independent flag must strip Java before either install layer is committed."""
    contents = docker_utils.generate_dockerfile(
        dockerfile_template_path=DOCKERFILE_TEMPLATE_PATH,
        conda_env_names=["default", "seedvr", "cuml"],
        dockerfile_output_path=tmp_path / "Dockerfile",
        redistributable=redistributable,
        strip_ray_java=strip_ray_java,
    ).read_text()
    cleanup = "rm -rf -- .pixi/envs/"
    cleanup_blocks = [block for block in _run_blocks(contents) if cleanup in block]
    assert len(cleanup_blocks) == (2 if strip_ray_java else 0)
    for block in cleanup_blocks:
        assert block.index("pixi install") < block.index(cleanup) < block.index("pixi clean cache")
    assert _empty_continuation_lines(contents) == []


def _render_dockerfile_path(
    tmp_path: Path,
    *,
    slim: bool,
    redistributable: bool,
    conda_env_names: list[str] | None = None,
) -> Path:
    return docker_utils.generate_dockerfile(
        dockerfile_template_path=DOCKERFILE_TEMPLATE_PATH,
        conda_env_names=["default"] if conda_env_names is None else conda_env_names,
        dockerfile_output_path=tmp_path / f"Dockerfile-slim-{slim}-redistributable-{redistributable}",
        slim=slim,
        redistributable=redistributable,
    )


def _render_dockerfile(
    tmp_path: Path,
    *,
    slim: bool,
    redistributable: bool,
    conda_env_names: list[str] | None = None,
) -> str:
    return _render_dockerfile_path(
        tmp_path,
        slim=slim,
        redistributable=redistributable,
        conda_env_names=conda_env_names,
    ).read_text()


@pytest.mark.parametrize(
    ("slim", "envs", "expected"),
    [(False, ["default"], True), (True, ["default"], False), (False, ["seedvr"], False)],
)
def test_edie_smoke_runs_in_installed_sensor_environment(
    tmp_path: Path, *, slim: bool, envs: list[str], expected: bool
) -> None:
    """Run the decoder in full images; slim images have no installed environment yet."""
    contents = _render_dockerfile(tmp_path, slim=slim, redistributable=False, conda_env_names=envs)
    command = "RUN pixi run --as-is -e default python tests/packaging/novatel_edie_smoke.py"
    assert (command in contents) == expected
    if expected:
        assert contents.index("COPY --chown=1000:1000 tests") < contents.index(command)


def _write_buildx_parse_check_dockerfile(source_path: Path, output_path: Path) -> None:
    """Write a BuildKit-checkable Dockerfile that avoids external image pulls."""
    lines = source_path.read_text().splitlines()
    if lines and lines[0].startswith("# syntax="):
        lines = lines[1:]
    contents = "\n".join(lines) + "\n"
    contents = re.sub(r"^FROM\s+\S+\s+AS\s+", "FROM scratch AS ", contents, flags=re.MULTILINE)
    output_path.write_text(contents)


_MIN_BUILDX_CHECK_VERSION = (0, 12)


def _buildx_supports_check(buildx_command: list[str]) -> bool:
    """Return True if buildx runs and is new enough for `build --check` (v0.12+)."""
    result = subprocess.run(  # noqa: S603
        [*buildx_command, "version"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if result.returncode != 0:
        return False
    match = re.search(r"v(\d+)\.(\d+)", result.stdout)
    return match is not None and (int(match.group(1)), int(match.group(2))) >= _MIN_BUILDX_CHECK_VERSION


def _resolve_buildx_command() -> list[str] | None:
    """Return a buildx invocation that supports `build --check`, or None.

    buildx can be a Docker CLI plugin (invoked as `docker buildx`) or a standalone
    binary (e.g. Homebrew's `docker-buildx` on macOS, which is not necessarily
    registered as a `docker buildx` plugin). `--check` requires buildx v0.12+.
    """
    docker_path = shutil.which("docker")
    if docker_path is not None and _buildx_supports_check([docker_path, "buildx"]):
        return [docker_path, "buildx"]

    standalone = shutil.which("docker-buildx")
    if standalone is not None and _buildx_supports_check([standalone]):
        return [standalone]

    return None


def _empty_continuation_lines(contents: str) -> list[int]:
    lines = contents.splitlines()
    return [
        line_number
        for line_number, (previous_line, line) in enumerate(pairwise(lines), start=2)
        if previous_line.rstrip().endswith("\\") and not line.strip()
    ]


def _run_blocks(contents: str) -> list[str]:
    blocks: list[str] = []
    current_block: list[str] = []
    in_run = False

    for line in contents.splitlines():
        if line.startswith("RUN "):
            if current_block:
                blocks.append("\n".join(current_block))
            current_block = [line]
            in_run = line.rstrip().endswith("\\")
            if not in_run:
                blocks.append("\n".join(current_block))
                current_block = []
            continue

        if in_run:
            current_block.append(line)
            in_run = line.rstrip().endswith("\\")
            if not in_run:
                blocks.append("\n".join(current_block))
                current_block = []

    if current_block:
        blocks.append("\n".join(current_block))

    return blocks


@pytest.mark.parametrize(("slim", "redistributable"), [(False, False), (True, False), (False, True)])
def test_generated_dockerfile_parses_with_buildx_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    slim: bool,
    redistributable: bool,
) -> None:
    """Rendered Dockerfiles should parse with the BuildKit frontend used by image builds."""
    monkeypatch.chdir(REPO_ROOT)

    dockerfile_path = _render_dockerfile_path(tmp_path, slim=slim, redistributable=redistributable)
    check_path = tmp_path / f"{dockerfile_path.name}.parse-check"
    _write_buildx_parse_check_dockerfile(dockerfile_path, check_path)

    buildx_command = _resolve_buildx_command()
    if buildx_command is None:
        if os.environ.get("COSMOS_CURATOR_REQUIRE_BUILDX_CHECK") == "1":
            pytest.fail("COSMOS_CURATOR_REQUIRE_BUILDX_CHECK=1 but buildx with --check support (v0.12+) is unavailable")
        pytest.skip("buildx with --check support (v0.12+) is not available")

    result = subprocess.run(  # noqa: S603
        [*buildx_command, "build", "--check", "-f", str(check_path), "."],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    # Some buildx versions return nonzero when checks emit warnings. Syntax errors
    # do not reach "Check complete", so this still catches malformed Dockerfiles.
    assert result.returncode == 0 or "Check complete" in result.stdout, result.stdout


@pytest.mark.parametrize(("slim", "redistributable"), [(False, False), (True, False), (False, True)])
def test_generated_dockerfile_has_no_empty_continuation_lines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    slim: bool,
    redistributable: bool,
) -> None:
    """Dockerfile continuations must not include blank rendered template lines."""
    monkeypatch.chdir(REPO_ROOT)

    contents = _render_dockerfile(tmp_path, slim=slim, redistributable=redistributable)

    assert _empty_continuation_lines(contents) == []
    if redistributable:
        pkg_config_arg = contents.find("ARG PKG_CONFIG_PATH")
        pkg_config_env = contents.find('PKG_CONFIG_PATH="/opt/ffmpeg/lib/pkgconfig:${PKG_CONFIG_PATH:-}"')
        assert pkg_config_arg != -1
        assert pkg_config_env != -1
        assert pkg_config_arg < pkg_config_env
    else:
        assert "ARG PKG_CONFIG_PATH" not in contents
        assert "/opt/ffmpeg" not in contents


def test_first_failed_media_check_stops_install_layer(tmp_path: Path) -> None:
    """A failure in the first environment must skip the second check and fail the RUN."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not available on this host")

    contents = _render_dockerfile(tmp_path, slim=False, redistributable=False, conda_env_names=["default", "seedvr"])
    (install_block,) = (block for block in _run_blocks(contents) if "=== pixi install attempt" in block)
    checks = install_block.split("$success &&", 1)[1]
    assert "pixi run --as-is -e seedvr python /tmp/check_env_media.py &&" in checks
    fail_default = 'pixi() { echo "$*"; [[ "$*" != "run --as-is -e default "* ]]; }\n'
    result = subprocess.run(  # noqa: S603
        [bash, "-c", fail_default + checks],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert result.stdout.splitlines() == ["run --as-is -e default python /tmp/check_env_media.py"]


@pytest.mark.parametrize(("slim", "redistributable"), [(False, False), (True, False), (False, True)])
def test_runtime_image_caches_flashinfer_compilation(tmp_path: Path, *, slim: bool, redistributable: bool) -> None:
    """The final stage must ship the compiler launcher in every image that enables it."""
    contents = _render_dockerfile(tmp_path, slim=slim, redistributable=redistributable)
    main_stage = contents.split(" AS main\n", maxsplit=1)[1]
    assert any("apt-get install" in block and "ccache" in block.split() for block in _run_blocks(main_stage))
    for compiler in ("CXX", "NVCC"):
        assert f'FLASHINFER_{compiler}_LAUNCHER="ccache compiler_check=content"' in main_stage


def test_normal_full_dockerfile_uses_root_pixi_media_stack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normal full images install directly from the root Pixi lock."""
    monkeypatch.chdir(REPO_ROOT)

    contents = _render_dockerfile(
        tmp_path,
        slim=False,
        redistributable=False,
        conda_env_names=["default", "cuml", "seedvr"],
    )

    assert "AS ffmpeg-builder" not in contents
    assert "AS pyav-builder" not in contents
    assert "AS opencv-builder" not in contents
    assert "ARG PIXI_VERSION=v0.87.0" in contents
    assert "/opt/cosmos-curator-wheelhouse" not in contents
    assert "file:///opt/cosmos-curator-wheelhouse/" not in contents
    assert "COPY --chown=1000:1000 pixi.toml pixi.lock conda-pypi-map.json" in contents
    assert "pixi install  -e default -e seedvr --frozen" in contents
    assert "=== pixi install cuml attempt $attempt/10 ===" in contents
    assert (
        "RUN --mount=type=bind,source=package/cosmos_curator/check_env_media.py,target=/tmp/check_env_media.py"
        in contents
    )
    assert "pixi run --as-is -e default python /tmp/check_env_media.py &&" in contents
    assert "--wheelhouse" not in contents


def test_normal_slim_dockerfile_copies_root_lock_without_installing_envs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normal slim images defer Pixi installation to runtime."""
    monkeypatch.chdir(REPO_ROOT)

    contents = _render_dockerfile(
        tmp_path,
        slim=True,
        redistributable=False,
        conda_env_names=["default", "model-download"],
    )

    assert "COPY --chown=1000:1000 pixi.toml pixi.lock conda-pypi-map.json" in contents
    assert 'ENV COSMOS_CURATOR_SLIM_ENVS="default,model-download"' in contents
    assert "ENV PYTHONPATH=/opt/cosmos-curator" in contents
    assert "pixi install attempt" not in contents
    assert "AS ffmpeg-builder" not in contents
    assert "/opt/ffmpeg" not in contents


def test_redistributable_dockerfile_builds_custom_media_stack_from_distributable_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redistributable images build PyAV/OpenCV wheels against the custom FFmpeg."""
    monkeypatch.chdir(REPO_ROOT)

    contents = _render_dockerfile(tmp_path, slim=False, redistributable=True)

    assert "AS ffmpeg-builder" in contents
    assert "AS pyav-builder" in contents
    assert "AS opencv-builder" in contents
    assert "COPY distributable/pixi.toml distributable/pixi.lock /pyav-build/" in contents
    assert "COPY distributable/pixi.toml distributable/pixi.lock /opencv-build/" in contents
    assert "COPY --chown=1000:1000 distributable/pixi.toml /opt/cosmos-curator/pixi.toml" in contents
    assert "ENV PIP_BUILD_CONSTRAINT=/opencv-build/build-constraints.txt" in contents
    assert "echo 'scikit-build==0.19.1' > \"$PIP_BUILD_CONSTRAINT\"" in contents
    assert (
        "COPY --from=opencv-builder /pyav-wheelhouse /opencv-wheelhouse /opencv-build/pixi.lock "
        "/opt/cosmos-curator-wheelhouse/" in contents
    )
    assert "mv /opt/cosmos-curator-wheelhouse/pixi.lock /opt/cosmos-curator/pixi.lock" in contents
    assert (
        "RUN --mount=type=bind,source=package/cosmos_curator/check_env_media.py,target=/tmp/check_env_media.py"
        in contents
    )
    assert (
        "pixi run --as-is -e default python /tmp/check_env_media.py "
        "--wheelhouse /opt/cosmos-curator-wheelhouse &&" in contents
    )
    assert contents.count('from importlib.metadata import version; print(version("av"))') == 2
    assert 'from importlib.metadata import version; print(version("opencv-python-headless"))' in contents
    pyav_build = next(block for block in _run_blocks(contents) if "--wheel-dir /pyav-wheelhouse" in block)
    assert re.search(r"'cython==[\d.]+' 'setuptools==[\d.]+' > build-constraints\.txt", pyav_build)
    assert '--build-constraint build-constraints.txt --wheel-dir /pyav-wheelhouse "av==${AV_VERSION}"' in pyav_build
    assert 'patch_lock_wheel av "av-${AV_VERSION}"' in contents
    assert "grep -q 'files.pythonhosted.org/.*/av-' pixi.lock" in contents
    assert "--no-build-isolation" not in contents
    assert "av==17.0.0" not in contents
    assert "av-17.0.0" not in contents
    assert "file:///opt/cosmos-curator-wheelhouse/" in contents
    assert "ERROR: full image runtime pixi.lock still references bundled PyPI wheels (av/opencv)" in contents
    assert "ERROR: redistributable runtime image contains libopenh264" in contents
    assert "libopenh264-dev" not in contents
    assert "libopenh264-7" not in contents
    assert "pypi.nvidia.com" not in contents
    assert "pixi-nvidia-wheels" not in contents
    assert "/wheels-ready" not in contents
    assert "file:///pixi-cache/nvidia-wheels" not in contents


def test_image_build_dry_run_renders_redistributable_branch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The image CLI should use the redistributable manifest and template branch."""
    monkeypatch.chdir(REPO_ROOT)
    dockerfile_path = tmp_path / "Dockerfile"

    image_app.build(
        curator_path=str(REPO_ROOT),
        dockerfile_output_path=str(dockerfile_path),
        envs="",
        redistributable=True,
        dry_run=True,
    )

    contents = dockerfile_path.read_text()
    assert "Dockerfile template for cosmos-curator images" in contents
    assert "COPY distributable/pixi.toml distributable/pixi.lock /pyav-build/" in contents


def test_image_build_rejects_redistributable_slim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redistributable builds are full images because the custom wheels are baked into the image."""
    monkeypatch.chdir(REPO_ROOT)

    with pytest.raises(SystemExit) as exc_info:
        image_app.build(
            curator_path=str(REPO_ROOT),
            dockerfile_output_path=str(tmp_path / "Dockerfile"),
            envs="",
            redistributable=True,
            slim=True,
            dry_run=True,
        )

    assert exc_info.value.code == 1


def _capture_build_command(monkeypatch: pytest.MonkeyPatch, **build_kwargs: object) -> list[str]:
    """Run docker_utils.build with subprocess stubbed and return the buildx command."""
    captured: dict[str, list[str]] = {}

    def fake_check_call(cmd: list[str], *_args: object, **_kwargs: object) -> int:
        captured["cmd"] = cmd
        return 0

    monkeypatch.setattr(docker_utils.subprocess, "check_call", fake_check_call)
    docker_utils.build(
        curator_path=Path.cwd(),
        dockerfile_path=Path("Dockerfile"),
        image="reg/img:tag",
        **build_kwargs,  # type: ignore[arg-type]
    )
    return captured["cmd"]


@pytest.mark.parametrize(("compression", "compression_level"), [("gzip", 6), ("zstd", 3)])
def test_build_push_forces_requested_compression(
    monkeypatch: pytest.MonkeyPatch,
    compression: str,
    compression_level: int,
) -> None:
    """Explicit compression applies to every pushed layer, including cached layers."""
    cmd = _capture_build_command(
        monkeypatch,
        push=True,
        load=False,
        compression=compression,
        compression_level=compression_level,
    )

    assert "--push" not in cmd
    output_value = cmd[cmd.index("--output") + 1]
    # Assert the meaningful attributes are present without pinning their order,
    # since BuildKit treats the comma-separated --output keys as unordered.
    attributes = set(output_value.split(","))
    assert {
        "type=image",
        "push=true",
        f"compression={compression}",
        f"compression-level={compression_level}",
        "force-compression=true",
        "oci-mediatypes=true",
    } <= attributes


def test_build_push_defaults_to_gzip_with_zstd_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default image export must convert zstd cache layers to gzip for Enroot."""
    cache_to = "type=registry,ref=reg/img:cache,compression=zstd"
    cmd = _capture_build_command(
        monkeypatch,
        push=True,
        load=False,
        cache_from=["type=registry,ref=reg/img:cache"],
        cache_to=cache_to,
    )

    attributes = set(cmd[cmd.index("--output") + 1].split(","))
    assert {"type=image", "push=true", "compression=gzip", "force-compression=true"} <= attributes
    assert cmd[cmd.index("--cache-to") + 1] == cache_to


def test_image_build_cli_defaults_to_gzip(tmp_path: Path) -> None:
    """CLI defaults must preserve gzip enforcement when forwarding to the builder."""
    with patch.object(docker_utils.subprocess, "check_call") as check_call:
        result = CliRunner().invoke(
            image_app.image_build,
            [
                "--curator-path",
                str(REPO_ROOT),
                "--dockerfile-output-path",
                str(tmp_path / "Dockerfile"),
                "--envs",
                "",
                "--push",
                "--no-load",
            ],
        )

    assert result.exit_code == 0, result.output
    check_call.assert_called_once()
    cmd = check_call.call_args.args[0]
    attributes = set(cmd[cmd.index("--output") + 1].split(","))
    assert {"compression=gzip", "force-compression=true"} <= attributes


def test_build_compression_does_not_affect_local_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compression only applies to push; load-only builds keep --load and no exporter."""
    cmd = _capture_build_command(monkeypatch, push=False, load=True, compression="zstd")

    assert "--load" in cmd
    assert "--output" not in cmd


def test_redistributable_dockerfile_with_cuml_keeps_local_video_wheel_lockfile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cuml install layer should not revert or delete the redistributable lockfile."""
    monkeypatch.chdir(REPO_ROOT)

    contents = _render_dockerfile(
        tmp_path,
        slim=False,
        redistributable=True,
        conda_env_names=["default", "cuml"],
    )
    cuml_blocks = [block for block in _run_blocks(contents) if "=== pixi install cuml attempt $attempt/10 ===" in block]

    assert len(cuml_blocks) == 1
    cuml_block = cuml_blocks[0]
    assert "rm -f pixi.lock" not in cuml_block
    assert "source=pixi.lock,target=/tmp/cosmos-curator-pixi.lock,readonly" not in cuml_block
    assert "cp /tmp/cosmos-curator-pixi.lock pixi.lock" not in cuml_block
