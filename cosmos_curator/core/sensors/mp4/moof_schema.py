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

"""Deprecated: the moof-table sidecar shape, kept temporarily for callers outside this package.

Index artifacts carry moofs under :data:`~cosmos_curator.core.sensors.mp4.index_artifact.MOOF_SCHEMA`.
Remove this module once no caller writes moof-table sidecars.
"""

from cosmos_curator.core.sensors.mp4.index_artifact import MOOF_SCHEMA

MOOF_TABLE_SCHEMA = MOOF_SCHEMA
