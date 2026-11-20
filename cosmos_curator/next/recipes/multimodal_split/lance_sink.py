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

"""Canonical episode-table validation for downstream recipes."""

import lance
import pyarrow as pa

from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from cosmos_curator.next.utils import lance_fragment_recovery
from cosmos_curator.next.utils.lance_utils import LANCE_DATA_STORAGE_VERSION


def validate_episode_table(dataset: lance.LanceDataset, *, uri: str, schema: pa.Schema = EPISODE_SCHEMA) -> None:
    """Require the episode base schema while allowing nullable enrichments."""
    lance_fragment_recovery.validate_table(
        dataset,
        uri=uri,
        schema=schema,
        data_storage_version=LANCE_DATA_STORAGE_VERSION,
    )
