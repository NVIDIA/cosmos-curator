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
"""Ray token authentication helpers for launchers and HTTP scrapers."""

import logging
import os
import secrets
import tempfile
from pathlib import Path

from loguru import logger

# ensure_ray_start_auth runs in the launcher scripts, which format stdlib logging records
# (see json_logging); loguru output there would bypass PYTHON_LOG_FORMAT=json.
_launcher_logger = logging.getLogger(__name__)

RAY_AUTH_MODE_ENV_VAR = "RAY_AUTH_MODE"
RAY_AUTH_TOKEN_ENV_VAR = "RAY_AUTH_TOKEN"  # noqa: S105
RAY_AUTH_TOKEN_PATH_ENV_VAR = "RAY_AUTH_TOKEN_PATH"  # noqa: S105


def _default_token_path() -> Path:
    return Path.home() / ".ray" / "auth_token"


def _read_token_file(path: Path, *, warn_on_error: bool) -> str:
    try:
        contents = path.read_text(encoding="utf-8")
    except OSError:
        if warn_on_error:
            logger.warning(f"{RAY_AUTH_TOKEN_PATH_ENV_VAR} is set but unreadable: {path}")
        return ""
    for line in contents.splitlines():
        token = line.strip()
        if token:
            return token
    return ""


def ray_auth_headers() -> dict[str, str]:
    """Build the Bearer Authorization header for Ray HTTP endpoints when token auth is active.

    Plain ``requests`` calls do not read Ray's token sources. Follows Ray's
    lookup precedence: ``RAY_AUTH_TOKEN`` first, then ``RAY_AUTH_TOKEN_PATH``,
    then ``~/.ray/auth_token`` (skipped when an explicit ``RAY_AUTH_TOKEN_PATH``
    is configured). Returns an empty dict when ``RAY_AUTH_MODE=disabled`` or no
    token is available.
    """
    if os.getenv(RAY_AUTH_MODE_ENV_VAR, "").strip().lower() == "disabled":
        return {}

    token = os.getenv(RAY_AUTH_TOKEN_ENV_VAR, "").strip()
    if not token:
        token_path = os.getenv(RAY_AUTH_TOKEN_PATH_ENV_VAR, "").strip()
        if token_path:
            token = _read_token_file(Path(token_path), warn_on_error=True)
        else:
            default_path = _default_token_path()
            if default_path.is_file():
                token = _read_token_file(default_path, warn_on_error=False)
    return {"Authorization": f"Bearer {token}"} if token else {}


def ensure_ray_start_auth(*, single_node: bool, token_dir: Path | None = None) -> Path | None:
    """Ensure ``ray start`` has authentication configured on Ray 2.61+.

    Leaves the environment untouched when ``RAY_AUTH_MODE``, ``RAY_AUTH_TOKEN``,
    ``RAY_AUTH_TOKEN_PATH``, or ``~/.ray/auth_token`` is already configured.
    Otherwise provisions a ``0600`` token file on single-node launches where head
    and clients share a filesystem, or falls back to ``RAY_AUTH_MODE=disabled``
    on multi-node launches where this process cannot distribute a shared secret
    across separate nodes.

    Returns:
        Path to a newly created token file that the caller may delete on exit,
        or ``None`` when no file was created.

    """
    if (
        os.getenv(RAY_AUTH_MODE_ENV_VAR, "").strip()
        or os.getenv(RAY_AUTH_TOKEN_ENV_VAR, "").strip()
        or os.getenv(RAY_AUTH_TOKEN_PATH_ENV_VAR, "").strip()
        or _default_token_path().is_file()
    ):
        return None

    if single_node:
        target_dir = token_dir or Path(tempfile.gettempdir())
        fd, raw_path = tempfile.mkstemp(prefix="ray-auth-token-", dir=target_dir)
        token_path = Path(raw_path)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                if hasattr(os, "fchmod"):
                    os.fchmod(handle.fileno(), 0o600)
                handle.write(secrets.token_hex(32))
        except Exception:
            token_path.unlink(missing_ok=True)
            raise
        os.environ[RAY_AUTH_MODE_ENV_VAR] = "token"
        os.environ[RAY_AUTH_TOKEN_PATH_ENV_VAR] = str(token_path)
        _launcher_logger.info("Provisioned single-node Ray auth token at %s", token_path)
        return token_path

    os.environ[RAY_AUTH_MODE_ENV_VAR] = "disabled"
    _launcher_logger.warning(
        "No Ray authentication token or RAY_AUTH_MODE was configured for a multi-node launch; "
        "disabling Ray token authentication (RAY_AUTH_MODE=disabled)."
    )
    return None
