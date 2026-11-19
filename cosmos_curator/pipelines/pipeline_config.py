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

"""Read a pipeline config's ``kind`` so the deployment CLI and packaged runtime can select its pipeline kind."""

from pathlib import Path


def load_pipeline_kind_name(config: Path) -> str:
    """Load the exact string ``kind`` discriminator from a JSON/YAML config."""
    # Deferred so that CLI startup and --help stay free of pydantic; every command
    # that reads a config loads its recipe's model right after this anyway.
    from cosmos_curator.next.core.config import load_config_mapping  # noqa: PLC0415

    kind = load_config_mapping(config).get("kind")
    if not isinstance(kind, str):
        msg = f"Config must contain a string 'kind' key (got: {kind!r})"
        raise TypeError(msg)
    return kind
