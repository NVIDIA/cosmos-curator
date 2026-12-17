# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for runtime cosmos-curator config loading and named endpoint profiles."""

from pathlib import Path

import pytest
import yaml

from cosmos_curator.core.utils import environment
from cosmos_curator.core.utils.config import config as runtime_config
from cosmos_curator.core.utils.config.config import (
    ConfigFileData,
    EndpointConfig,
    OpenAIConfig,
    OpenAIEndpointConfig,
    resolve_config_file_path,
    resolve_endpoint_profile,
)


def _write_yaml(path: Path, data: object) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_endpoints_round_trip_with_legacy_openai_section() -> None:
    """Named endpoints round-trip alongside legacy OpenAI config without interfering."""
    parsed = ConfigFileData.from_dict(
        {
            "endpoints": {
                "default": {"base_url": "https://nim.example.com/v1", "api_key": "secret-key"},
                "nim_internal": {"base_url": "http://nim.internal:8000/v1"},
            },
            "openai": {
                "caption": {"base_url": "https://legacy.example.com/v1", "api_key": "legacy-key"},
            },
        }
    )

    assert parsed.endpoints is not None
    assert parsed.endpoints["default"] == EndpointConfig(base_url="https://nim.example.com/v1", api_key="secret-key")
    assert parsed.endpoints["nim_internal"] == EndpointConfig(base_url="http://nim.internal:8000/v1")
    assert "secret-key" not in repr(parsed.endpoints["default"])
    assert parsed.openai == OpenAIConfig(
        caption=OpenAIEndpointConfig(api_key="legacy-key", base_url="https://legacy.example.com/v1")
    )

    serialized = parsed.to_dict()
    assert serialized["endpoints"]["default"]["api_key"] == "secret-key"
    assert serialized["endpoints"]["nim_internal"]["base_url"] == "http://nim.internal:8000/v1"
    assert ConfigFileData.from_dict(serialized) == parsed


def test_null_endpoint_profile_does_not_block_other_profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty or commented-out endpoint profile parses as None without breaking other profiles."""
    cfg_path = _write_yaml(
        tmp_path / "config.yaml",
        {
            "endpoints": {
                "default": {"base_url": "https://nim.example.com/v1"},
                "disabled_nim": None,
            }
        },
    )
    monkeypatch.setenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, str(cfg_path))

    parsed = ConfigFileData.from_file()
    assert parsed is not None
    assert parsed.endpoints is not None
    assert parsed.endpoints["disabled_nim"] is None
    assert ConfigFileData.from_dict(parsed.to_dict()) == parsed
    assert resolve_endpoint_profile("default").base_url == "https://nim.example.com/v1"
    with pytest.raises(RuntimeError, match="not found"):
        resolve_endpoint_profile("disabled_nim")


def test_resolve_config_file_path_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Env override takes precedence over container path, which takes precedence over local user config."""
    env_file = _write_yaml(tmp_path / "env.yaml", {})
    container_file = _write_yaml(tmp_path / "container.yaml", {})
    local_file = _write_yaml(tmp_path / "local.yaml", {})

    monkeypatch.setattr(runtime_config, "CONTAINER_PATHS_COSMOS_CURATOR_CONFIG_FILE", container_file)
    monkeypatch.setattr(runtime_config, "LOCAL_COSMOS_CURATOR_CONFIG_FILE", local_file)

    monkeypatch.setenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, str(env_file))
    assert resolve_config_file_path() == env_file

    monkeypatch.delenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR)
    assert resolve_config_file_path() == container_file

    container_file.unlink()
    assert resolve_config_file_path() == local_file

    local_file.unlink()
    assert resolve_config_file_path() is None


def test_resolve_config_file_path_rejects_missing_or_empty_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit COSMOS_CURATOR_CONFIG_FILE override must point to an existing file."""
    monkeypatch.setenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, str(tmp_path / "missing.yaml"))
    with pytest.raises(FileNotFoundError, match="missing file"):
        resolve_config_file_path()

    monkeypatch.setenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, "   ")
    with pytest.raises(ValueError, match="empty"):
        resolve_config_file_path()


def test_resolve_endpoint_profile_supports_auth_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Profiles support inline api_key and unauthenticated internal endpoints."""
    cfg_path = _write_yaml(
        tmp_path / "config.yaml",
        {
            "endpoints": {
                "default": {"base_url": "https://nim.example.com/v1/", "api_key": " inline-secret "},
                "blank_key": {"base_url": "http://nim.blank:8000/v1", "api_key": "   "},
                "internal_nim": {"base_url": "http://nim.internal:8000/v1/?route=video/"},
            }
        },
    )
    monkeypatch.setenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, str(cfg_path))

    inline = resolve_endpoint_profile("default")
    assert inline.base_url == "https://nim.example.com/v1"
    assert inline.api_key == "inline-secret"
    assert "inline-secret" not in repr(inline)

    blank = resolve_endpoint_profile("blank_key")
    assert blank.base_url == "http://nim.blank:8000/v1"
    assert blank.api_key is None

    unauth = resolve_endpoint_profile("internal_nim")
    assert unauth.base_url == "http://nim.internal:8000/v1?route=video/"
    assert unauth.api_key is None


@pytest.mark.parametrize(
    ("profile_data", "exc_type", "match"),
    [
        ({}, RuntimeError, "not found"),
        ({"default": {"api_key": "k"}}, ValueError, "base_url"),
        ({"default": {"base_url": "ftp://nim.example.com/v1"}}, ValueError, "http:// or https://"),
        ({"default": {"base_url": "https://user:pass@nim.example.com/v1"}}, ValueError, "embed credentials"),
    ],
)
def test_resolve_endpoint_profile_rejects_invalid_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile_data: dict[str, object],
    exc_type: type[Exception],
    match: str,
) -> None:
    """Missing profiles, bad base URLs, and embedded credentials fail clearly."""
    cfg_path = _write_yaml(tmp_path / "config.yaml", {"endpoints": profile_data})
    monkeypatch.setenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, str(cfg_path))

    with pytest.raises(exc_type, match=match):
        resolve_endpoint_profile("default")


def test_resolve_endpoint_profile_ignores_legacy_openai_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Endpoint profiles read only top-level endpoints.<name>, not legacy openai.<name>."""
    cfg_path = _write_yaml(
        tmp_path / "config.yaml",
        {"openai": {"caption": {"base_url": "https://legacy.example.com/v1", "api_key": "k"}}},
    )
    monkeypatch.setenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, str(cfg_path))

    with pytest.raises(RuntimeError, match=r"endpoints\.default\.base_url"):
        resolve_endpoint_profile("default")


def test_openai_config_direct_construction_keeps_backward_compatibility() -> None:
    """Existing callers instantiating OpenAIConfig and OpenAIEndpointConfig keep working unchanged."""
    endpoint = OpenAIEndpointConfig(api_key="key", base_url="http://localhost:8000/v1")
    cfg = OpenAIConfig(caption=endpoint)
    assert cfg.caption is endpoint
