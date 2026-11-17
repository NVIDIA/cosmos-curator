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


"""Check input readability and output writability before processing."""

import uuid

from loguru import logger

from cosmos_curator.core.utils.storage.storage_utils import get_storage_client, path_to_prefix
from cosmos_curator.next.recipes.multimodal_split.uris import slashed
from cosmos_curator.next.utils.local_uri import local_path

# Says what it is and whose it is, so an operator who finds one knows it is ours
# and safe to remove. Unique per attempt, because two runs may preflight the
# same prefix at once and neither may delete the other's.
_PROBE_PREFIX = ".multimodal-split-preflight"


def check_readable(location: str, *, storage_profile: str = "default") -> None:
    """Require a local directory or a listable remote input prefix using the configured credentials.

    An empty remote prefix is allowed. Wrap failures in RuntimeError with the location.
    """
    try:
        # Inside the try: resolving a client is where a missing credential file
        # is discovered, and that error says nothing about which prefix wanted it.
        client = get_storage_client(location, profile_name=storage_profile)
        if client is None:
            if not local_path(location).is_dir():
                msg = f"Input prefix {location} is not a readable directory"
                raise NotADirectoryError(msg)  # noqa: TRY301 -- reported as the check's own failure
        else:
            # Trailing slash: object storage matches a prefix as a raw string,
            # so listing "sessions/foo" also finds "sessions/foo-bar/...", and a
            # prefix that holds nothing would pass on a sibling's contents.
            client.list_recursive_directory(path_to_prefix(slashed(location)), limit=1)
    except Exception as error:
        msg = f"Cannot read the input prefix {location}: {type(error).__name__}: {error}"
        raise RuntimeError(msg) from error


def check_writable(location: str, *, storage_profile: str = "default") -> None:
    """Verify output writability by writing and deleting a probe.

    Wrap write failures in RuntimeError; log cleanup failures without rejecting the run.
    """
    probe_name = f"{_PROBE_PREFIX}-{uuid.uuid4().hex}"
    probe = f"{location.rstrip('/')}/{probe_name}"
    client = None
    try:
        client = get_storage_client(location, profile_name=storage_profile, can_overwrite=True, can_delete=True)
        if client is None:
            path = local_path(location) / probe_name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")
        else:
            client.upload_bytes(path_to_prefix(probe), b"")
    except Exception as error:
        msg = f"Cannot write to the output path {location}: {type(error).__name__}: {error}"
        raise RuntimeError(msg) from error

    try:
        if client is None:
            (local_path(location) / probe_name).unlink()
        else:
            client.delete_object(path_to_prefix(probe))
    except Exception as error:  # noqa: BLE001 -- the write already proved what this checks
        logger.warning("Left a preflight probe behind at {}: {!r}", probe, error)
