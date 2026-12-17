# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Utilities for reading the runtime cosmos-curator config file.

See README.md for more info on what the config file is.
"""

import os
import pathlib
from typing import Any, Self
from urllib.parse import urlsplit

import attrs
import cattrs
import yaml

from cosmos_curator.core.utils.environment import (
    CONTAINER_PATHS_COSMOS_CURATOR_CONFIG_FILE,
    COSMOS_CURATOR_CONFIG_FILE_ENV_VAR,
    LOCAL_COSMOS_CURATOR_CONFIG_FILE,
)


@attrs.define
class EndpointConfig:
    """Configuration for a single named OpenAI-compatible API endpoint.

    Optional ``api_key`` supplies Bearer authentication; omitting it represents
    an unauthenticated internal endpoint (such as an in-cluster NIM server).
    """

    base_url: str | None = attrs.field(default=None, repr=True)
    api_key: str | None = attrs.field(default=None, repr=False)


@attrs.frozen
class ResolvedEndpoint:
    """Runtime-resolved OpenAI-compatible endpoint URL and optional credential."""

    base_url: str
    api_key: str | None = attrs.field(default=None, repr=False)


@attrs.define
class OpenAIEndpointConfig:
    """Configuration for a single OpenAI-compatible API endpoint."""

    api_key: str = attrs.field(repr=False)
    base_url: str | None = attrs.field(default=None, repr=True)


@attrs.define
class OpenAIConfig:
    """Configuration for OpenAI API access with separate endpoints per use case."""

    caption: OpenAIEndpointConfig | None = None
    enhance: OpenAIEndpointConfig | None = None
    embedding: OpenAIEndpointConfig | None = None
    filter: OpenAIEndpointConfig | None = None
    classifier: OpenAIEndpointConfig | None = None


@attrs.define
class Gemini:
    """A class to represent Gemini configuration details."""

    api_key: str = attrs.field(repr=False)


@attrs.define
class Huggingface:
    """A class to represent and interact with Huggingface configuration details."""

    api_key: str = attrs.field(repr=False)


def resolve_config_file_path() -> pathlib.Path | None:
    """Locate the active cosmos-curator runtime config file, if one exists."""
    override = os.environ.get(COSMOS_CURATOR_CONFIG_FILE_ENV_VAR)
    if override is not None:
        stripped = override.strip()
        if not stripped:
            msg = f"{COSMOS_CURATOR_CONFIG_FILE_ENV_VAR} is set but empty"
            raise ValueError(msg)
        path = pathlib.Path(stripped).expanduser()
        if not path.is_file():
            msg = f"{COSMOS_CURATOR_CONFIG_FILE_ENV_VAR} points to a missing file: {path}"
            raise FileNotFoundError(msg)
        return path
    if CONTAINER_PATHS_COSMOS_CURATOR_CONFIG_FILE.is_file():
        return CONTAINER_PATHS_COSMOS_CURATOR_CONFIG_FILE
    if LOCAL_COSMOS_CURATOR_CONFIG_FILE.is_file():
        return LOCAL_COSMOS_CURATOR_CONFIG_FILE
    return None


@attrs.define
class ConfigFileData:
    """A class to handle the configuration data for cosmos-curator.

    This class supports loading from and saving to a configuration file.

    The config file is stored at ~/.config/cosmos_curator/config.yaml. An example config file is:

    ``` yaml
    endpoints:
        default:
            base_url: "https://endpoint.example.com/v1"
            api_key: "xyz"
        nim_local:
            base_url: "http://nim.internal:8000/v1"
    openai:
        caption:
            api_key: "xyz"
            base_url: "https://caption.endpoint/v1"
        enhance:
            api_key: "xyz"
            base_url: "https://enhance.endpoint/v1"
    gemini:
        api_key: "xyz"
    huggingface:
        user: "abc"
        api_key: "xyz"
    ```
    """

    endpoints: dict[str, EndpointConfig | None] | None = None
    openai: OpenAIConfig | None = None
    gemini: Gemini | None = None
    huggingface: Huggingface | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Convert a dict to a ConfigFileData object.

        Args:
            data: The dict to convert.

        Returns:
            The ConfigFileData object.

        """
        return cattrs.structure(data, cls)

    @classmethod
    def from_file(cls) -> Self | None:
        """Load a ConfigFileData object from a file.

        Returns:
            The ConfigFileData object.

        """
        file = resolve_config_file_path()
        if file is None:
            return None

        loaded = yaml.safe_load(file.read_text(encoding="utf-8"))
        if loaded is None:
            return cls()
        if not isinstance(loaded, dict):
            msg = f"cosmos-curator config file must contain a mapping at the top level: {file}"
            raise TypeError(msg)
        return cls.from_dict(loaded)

    def to_dict(self) -> dict[str, Any]:
        """Convert a ConfigFileData object to a dict.

        Returns:
            The dict.

        """
        data = cattrs.unstructure(self, ConfigFileData)
        assert isinstance(data, dict)
        return data


def resolve_endpoint_profile(profile: str) -> ResolvedEndpoint:
    """Resolve one named endpoint profile under ``endpoints.<profile>`` from runtime config.

    Supports both API-key authenticated endpoints (``api_key``) and
    unauthenticated internal endpoints (``api_key`` omitted).
    """
    if not profile or profile != profile.strip():
        msg = f"Endpoint profile name must be non-empty without surrounding whitespace, got {profile!r}"
        raise ValueError(msg)
    config = maybe_load_config()
    endpoint = config.endpoints.get(profile) if config is not None and config.endpoints is not None else None
    if endpoint is None:
        msg = (
            f"Endpoint profile {profile!r} not found. Configure endpoints.{profile}.base_url "
            "(and optional api_key) in ~/.config/cosmos_curator/config.yaml "
            f"or set {COSMOS_CURATOR_CONFIG_FILE_ENV_VAR}."
        )
        raise RuntimeError(msg)
    if not isinstance(endpoint.base_url, str) or not endpoint.base_url.strip():
        msg = f"Endpoint profile {profile!r} must set a non-empty http:// or https:// base_url"
        raise ValueError(msg)
    raw_url = endpoint.base_url.strip()
    parsed = urlsplit(raw_url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        msg = f"Endpoint profile {profile!r} base_url must be an http:// or https:// URL"
        raise ValueError(msg)
    if parsed.username is not None or parsed.password is not None:
        msg = f"Endpoint profile {profile!r} base_url must not embed credentials; use api_key instead"
        raise ValueError(msg)
    api_key = endpoint.api_key.strip() or None if endpoint.api_key is not None else None
    return ResolvedEndpoint(
        base_url=parsed._replace(path=parsed.path.rstrip("/")).geturl(),
        api_key=api_key,
    )


def resolve_model_name_auto(client: object, model_name: str, *, endpoint_label: str = "OpenAI") -> str:
    """Resolve a model name, querying ``/v1/models`` when set to ``auto``.

    Args:
        client: An OpenAI-compatible client with a ``models.list()`` method.
        model_name: The model name to resolve. If ``"auto"``, queries the endpoint.
        endpoint_label: Label for error messages (e.g. ``"OpenAI caption"``).

    Returns:
        The resolved model name.

    Raises:
        RuntimeError: If ``"auto"`` is used but the endpoint serves zero or multiple models.

    """
    if model_name != "auto":
        return model_name

    response = client.models.list()  # type: ignore[attr-defined]
    model_ids: list[str] = [m.id for m in response.data]
    if len(model_ids) == 1:
        return model_ids[0]
    if not model_ids:
        msg = f"{endpoint_label} endpoint serves no models; specify an explicit model name."
        raise RuntimeError(msg)
    msg = (
        f"{endpoint_label} endpoint serves multiple models: {model_ids}. "
        f"Specify an explicit model name instead of 'auto'."
    )
    raise RuntimeError(msg)


def maybe_load_config() -> ConfigFileData | None:
    """Load a ConfigFileData object from a file.

    Returns:
        The ConfigFileData object.

    """
    return ConfigFileData.from_file()


def load_config() -> ConfigFileData:
    """Load a ConfigFileData object from a file.

    Returns:
        The ConfigFileData object.

    """
    config = maybe_load_config()
    if config is None:
        error_msg = (
            "cosmos-curator config file not found. Please create a config file at ~/.config/cosmos_curator/config.yaml"
        )
        raise RuntimeError(error_msg)
    return config
