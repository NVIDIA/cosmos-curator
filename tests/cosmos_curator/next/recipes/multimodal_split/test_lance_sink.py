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

"""Episode schema validation shared by downstream captioning and embedding."""

from pathlib import Path

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.recipes.multimodal_split.lance_sink import validate_episode_table
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from cosmos_curator.next.utils.lance_utils import LANCE_DATA_STORAGE_VERSION


@pytest.mark.parametrize(
    "extension",
    [None, pa.field("result__test_v1", pa.struct([pa.field("value", pa.string(), nullable=False)]))],
)
def test_episode_schema_accepts_nullable_extensions(tmp_path: Path, extension: pa.Field | None) -> None:
    """Consumers accept base tables and nullable enrichment fields."""
    schema = EPISODE_SCHEMA if extension is None else EPISODE_SCHEMA.append(extension)
    uri = str(tmp_path / "episodes.lance")
    dataset = lance.write_dataset(schema.empty_table(), uri, data_storage_version=LANCE_DATA_STORAGE_VERSION)
    validate_episode_table(dataset, uri=uri)


def test_incompatible_storage_version_base_field_and_extension_are_rejected(tmp_path: Path) -> None:
    """Existing tables fail closed at each schema compatibility boundary."""
    wrong_version = str(tmp_path / "wrong-version.lance")
    dataset = lance.write_dataset(EPISODE_SCHEMA.empty_table(), wrong_version, data_storage_version="2.1")
    with pytest.raises(ValueError, match="data_storage_version"):
        validate_episode_table(dataset, uri=wrong_version)

    wrong_base = str(tmp_path / "wrong-base.lance")
    schema = EPISODE_SCHEMA.set(
        EPISODE_SCHEMA.get_field_index("episode_id"),
        pa.field("episode_id", pa.large_string(), nullable=False),
    )
    dataset = lance.write_dataset(schema.empty_table(), wrong_base, data_storage_version=LANCE_DATA_STORAGE_VERSION)
    with pytest.raises(ValueError, match=r"incompatible producer-owned field.*episode_id"):
        validate_episode_table(dataset, uri=wrong_base)

    wrong_extension = str(tmp_path / "wrong-extension.lance")
    schema = EPISODE_SCHEMA.append(pa.field("required_result", pa.string(), nullable=False))
    dataset = lance.write_dataset(
        schema.empty_table(), wrong_extension, data_storage_version=LANCE_DATA_STORAGE_VERSION
    )
    with pytest.raises(ValueError, match=r"non-nullable extension field.*required_result"):
        validate_episode_table(dataset, uri=wrong_extension)
