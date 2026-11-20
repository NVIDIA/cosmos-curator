# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Discover MCAP work items only for a new append selection."""

import fnmatch
from pathlib import Path, PurePosixPath

import pyarrow as pa

from cosmos_curator.core.utils.storage.storage_utils import get_files_relative, get_storage_client
from cosmos_curator.next.recipes.mcap_index.config import ResolvedMcapIndexConfig
from cosmos_curator.next.recipes.mcap_index.contracts import INPUT_SCHEMA, make_source_id
from cosmos_curator.next.recipes.mp4_index.placement import index_artifact_location
from cosmos_curator.next.utils.uris import normalize_location


def discover_items(config: ResolvedMcapIndexConfig) -> pa.Table:
    """Select explicit sources or matching descendants outside hidden working directories."""
    uris = config.input.uris
    if uris is None:
        assert config.input.path_prefix is not None
        root = config.input.path_prefix
        prefix = f"{root.rstrip('/')}/"
        client = get_storage_client(root, profile_name=config.execution.storage_profile)
        if client is None and not Path(root).is_dir():
            msg = f"input.path_prefix must name an existing directory: {root}"
            raise ValueError(msg)
        relative_paths = get_files_relative(prefix, client=client)
        uris = tuple(
            sorted(
                {
                    normalize_location(f"{prefix}{relative}")
                    for relative in relative_paths
                    if relative.lower().endswith(".mcap")
                    and not any(part.startswith(".") for part in PurePosixPath(relative).parts)
                    and any(fnmatch.fnmatchcase(relative, glob) for glob in config.input.globs)
                    and not any(fnmatch.fnmatchcase(relative, glob) for glob in (config.input.exclude_globs or ()))
                }
            )
        )
    if config.input.limit is not None:
        uris = uris[: config.input.limit]
    destinations: dict[str, str] = {}
    for uri in uris:
        location = index_artifact_location(
            uri,
            root=config.output.index_root,
            optional_path=config.output.index_placement.optional_path,
            session_id_path_depth=config.execution.session_id_path_depth,
        )
        if location in destinations and destinations[location] != uri:
            msg = f"MCAP sources {destinations[location]} and {uri} map to the same index artifact: {location}"
            raise ValueError(msg)
        destinations[location] = uri
    return pa.Table.from_pylist(
        [{"source_id": make_source_id(uri), "source_uri": uri} for uri in uris], schema=INPUT_SCHEMA
    )
