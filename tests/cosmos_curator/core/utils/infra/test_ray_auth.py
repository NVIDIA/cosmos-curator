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
"""Tests for Ray authentication helpers shared across launchers and HTTP scrapers."""

import logging
import os
import stat
from collections.abc import Iterator
from pathlib import Path

import pytest

from cosmos_curator.core.utils.infra import ray_auth

_RAY_AUTH_ENV_VARS = ("RAY_AUTH_MODE", "RAY_AUTH_TOKEN", "RAY_AUTH_TOKEN_PATH")


@pytest.fixture
def isolated_ray_auth_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Clear RAY_AUTH_* variables, isolate HOME, and restore original env state on teardown."""
    previous = {name: os.environ.get(name) for name in _RAY_AUTH_ENV_VARS}
    for name in _RAY_AUTH_ENV_VARS:
        os.environ.pop(name, None)
    monkeypatch.setenv("HOME", str(tmp_path))
    try:
        yield tmp_path
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


class TestRayAuthHeaders:
    """Bearer header construction for direct HTTP calls against Ray endpoints."""

    def test_returns_empty_when_auth_mode_disabled(
        self, isolated_ray_auth_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Explicit RAY_AUTH_MODE=disabled suppresses headers even if a token is set."""
        token_file = isolated_ray_auth_env / "token"
        token_file.write_text("file-token\n", encoding="utf-8")
        monkeypatch.setenv("RAY_AUTH_MODE", "disabled")
        monkeypatch.setenv("RAY_AUTH_TOKEN_PATH", str(token_file))
        monkeypatch.setenv("RAY_AUTH_TOKEN", "env-token")
        assert ray_auth.ray_auth_headers() == {}

    def test_precedence_env_then_path_then_default_home_file(
        self, isolated_ray_auth_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Follows Ray's lookup order: RAY_AUTH_TOKEN, RAY_AUTH_TOKEN_PATH, then ~/.ray/auth_token."""
        default_token = isolated_ray_auth_env / ".ray" / "auth_token"
        default_token.parent.mkdir()
        default_token.write_text("home-token\n", encoding="utf-8")

        assert ray_auth.ray_auth_headers() == {"Authorization": "Bearer home-token"}

        token_file = isolated_ray_auth_env / "token"
        token_file.write_text("file-token\n", encoding="utf-8")
        monkeypatch.setenv("RAY_AUTH_TOKEN_PATH", str(token_file))
        assert ray_auth.ray_auth_headers() == {"Authorization": "Bearer file-token"}

        monkeypatch.setenv("RAY_AUTH_TOKEN", "env-token")
        assert ray_auth.ray_auth_headers() == {"Authorization": "Bearer env-token"}

    def test_unreadable_token_path_does_not_fall_back_to_home_file(
        self, isolated_ray_auth_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An explicit but unreadable RAY_AUTH_TOKEN_PATH does not silently read ~/.ray/auth_token."""
        default_token = isolated_ray_auth_env / ".ray" / "auth_token"
        default_token.parent.mkdir()
        default_token.write_text("home-token\n", encoding="utf-8")
        monkeypatch.setenv("RAY_AUTH_TOKEN_PATH", str(isolated_ray_auth_env / "missing"))
        assert ray_auth.ray_auth_headers() == {}

        monkeypatch.setenv("RAY_AUTH_TOKEN", "env-token")
        assert ray_auth.ray_auth_headers() == {"Authorization": "Bearer env-token"}

    def test_reads_first_nonblank_line_from_token_file(
        self, isolated_ray_auth_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Matches Ray's token loader by reading only the stripped first nonblank line."""
        token_file = isolated_ray_auth_env / "token"
        token_file.write_text("\n  \n  first-token  \nsecond-line\n", encoding="utf-8")
        monkeypatch.setenv("RAY_AUTH_TOKEN_PATH", str(token_file))
        assert ray_auth.ray_auth_headers() == {"Authorization": "Bearer first-token"}

        token_file.write_text("   \n\t\n", encoding="utf-8")
        assert ray_auth.ray_auth_headers() == {}


class TestEnsureRayStartAuth:
    """Authentication setup before invoking ``ray start`` on Ray 2.61+."""

    def test_single_node_provisions_0600_token_file(self, isolated_ray_auth_env: Path) -> None:
        """Single-node launches generate a private 0600 token file and export RAY_AUTH_*."""
        token_path = ray_auth.ensure_ray_start_auth(single_node=True, token_dir=isolated_ray_auth_env)
        assert token_path is not None
        try:
            assert token_path.parent == isolated_ray_auth_env
            assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
            token = token_path.read_text(encoding="utf-8")
            assert len(token) == 64
            assert os.environ["RAY_AUTH_MODE"] == "token"
            assert os.environ["RAY_AUTH_TOKEN_PATH"] == str(token_path)
        finally:
            token_path.unlink(missing_ok=True)

    def test_multi_node_without_shared_token_disables_auth(self, isolated_ray_auth_env: Path) -> None:
        """Multi-node launches with no distributed token fall back to RAY_AUTH_MODE=disabled."""
        del isolated_ray_auth_env
        token_path = ray_auth.ensure_ray_start_auth(single_node=False)
        assert token_path is None
        assert os.environ["RAY_AUTH_MODE"] == "disabled"
        assert "RAY_AUTH_TOKEN_PATH" not in os.environ

    def test_multi_node_fallback_warns_through_stdlib_logging(
        self, isolated_ray_auth_env: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Launcher scripts format stdlib records, so the fallback warning must not go through loguru."""
        del isolated_ray_auth_env
        with caplog.at_level(logging.WARNING, logger=ray_auth.__name__):
            ray_auth.ensure_ray_start_auth(single_node=False)
        warnings = [record for record in caplog.records if "RAY_AUTH_MODE=disabled" in record.getMessage()]
        assert [record.levelname for record in warnings] == ["WARNING"]

    @pytest.mark.parametrize(
        ("env_var", "value"),
        [
            ("RAY_AUTH_MODE", "disabled"),
            ("RAY_AUTH_MODE", "token"),
            ("RAY_AUTH_TOKEN", "existing-token"),
            ("RAY_AUTH_TOKEN_PATH", "/existing/token"),
        ],
    )
    def test_leaves_existing_env_configuration_untouched(
        self, isolated_ray_auth_env: Path, monkeypatch: pytest.MonkeyPatch, env_var: str, value: str
    ) -> None:
        """Explicit RAY_AUTH_* env configuration is never overwritten."""
        monkeypatch.setenv(env_var, value)
        assert ray_auth.ensure_ray_start_auth(single_node=True, token_dir=isolated_ray_auth_env) is None
        assert os.environ[env_var] == value

    def test_leaves_existing_default_token_file_untouched(self, isolated_ray_auth_env: Path) -> None:
        """An existing ~/.ray/auth_token file satisfies auth without generating another file."""
        default_token = isolated_ray_auth_env / ".ray" / "auth_token"
        default_token.parent.mkdir()
        default_token.write_text("existing-home-token", encoding="utf-8")
        assert ray_auth.ensure_ray_start_auth(single_node=True, token_dir=isolated_ray_auth_env) is None
        assert "RAY_AUTH_MODE" not in os.environ
        assert "RAY_AUTH_TOKEN_PATH" not in os.environ
