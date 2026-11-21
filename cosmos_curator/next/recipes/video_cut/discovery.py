# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Discover identified S3 or local source work items before selection and Ray execution."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa

from cosmos_curator.core.utils.storage.s3_client import S3Prefix
from cosmos_curator.next.recipes.video_cut.config import InputConfig, ResolvedVideoCutConfig
from cosmos_curator.next.recipes.video_cut.contracts import INPUT_SCHEMA, make_source_id
from cosmos_curator.next.utils.local_uri import uri_scheme
from cosmos_curator.next.utils.storage import s3_client
from cosmos_curator.next.utils.uris import normalize_s3_uri

# Concurrent file size lookups during local discovery.
_STAT_CONCURRENCY = 32


def discover_items(config: ResolvedVideoCutConfig) -> pa.Table:
    """Discover normalized source URIs and identify them in the append contract's input schema."""
    sources = _resolve_input_sources(config.input, storage_profile=config.execution.storage_profile)
    return pa.Table.from_pylist(
        [
            {"source_id": make_source_id(uri), "source_uri": uri, "listed_size_bytes": size}
            for uri, size in sorted(sources.items())
        ],
        schema=INPUT_SCHEMA,
    )


def _resolve_input_sources(config: InputConfig, *, storage_profile: str) -> dict[str, int | None]:
    """Select explicit sources or all MP4 descendants of an S3 prefix or local directory, with listed sizes.

    Explicit S3 sources have no listed size: finding one would cost a request per object.
    """
    if config.uris is not None:
        return {uri: None if uri_scheme(uri) == "s3" else _local_file_size(Path(uri)) for uri in config.uris}
    if config.root_uri is None:  # Guarded by config validation.
        msg = "input must set uris or root_uri"
        raise ValueError(msg)
    if uri_scheme(config.root_uri) != "s3":
        return _local_input_sources(Path(config.root_uri))
    root = S3Prefix(config.root_uri)
    # A directory boundary prevents root 'raw' from also selecting 'raw-old'.
    prefix = f"{root.prefix}/" if root.prefix else ""
    listing_root = S3Prefix(f"s3://{root.bucket}/{prefix}")
    sources: dict[str, int | None] = {}
    for listed in s3_client(storage_profile).list_recursive(listing_root):
        key = listed["Key"]
        if not key.lower().endswith(".mp4"):
            continue
        if not key.startswith(prefix):
            msg = f"S3 discovery returned an object outside {listing_root.path}: s3://{root.bucket}/{key}"
            raise ValueError(msg)
        sources[normalize_s3_uri(f"s3://{root.bucket}/{key}")] = listed.get("Size")
    return sources


def _local_file_size(path: Path) -> int | None:
    """Return a regular file's size, or None for a path that later fails as a terminal source error."""
    return path.stat().st_size if path.is_file() else None


def _local_input_sources(root: Path) -> dict[str, int | None]:
    """List regular MP4 files and their sizes without hiding directory errors or following directory symlinks.

    Directory entries' types identify regular files without a system call, and only
    symlinked files are resolved. On a parallel filesystem each resolution and size
    lookup is a metadata round trip, so sizes are read concurrently.
    """
    pending = [os.path.realpath(root)]
    files: list[str] = []
    links: list[str] = []
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    pending.append(entry.path)
                elif entry.is_symlink():
                    links.append(entry.path)
                elif entry.name.lower().endswith(".mp4") and entry.is_file(follow_symlinks=False):
                    files.append(entry.path)
    for link in links:
        target = Path(link).resolve()
        if target.suffix.lower() == ".mp4" and target.is_file():
            files.append(str(target))
    with ThreadPoolExecutor(max_workers=_STAT_CONCURRENCY) as pool:
        sizes = list(pool.map(lambda path: Path(path).stat().st_size, files))
    return dict(zip(files, sizes, strict=True))
