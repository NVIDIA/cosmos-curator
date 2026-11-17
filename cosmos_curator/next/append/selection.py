# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Immutable Arrow snapshots of frozen append selections, bound to workspace manifests by digest.

A new selection writes its snapshot before its manifest, which records the
snapshot's SHA-256 digest. Recovery verifies the exact bytes against that digest
before decoding any work item. A snapshot without a manifest belongs to no
selection, and ``RecoveryWorkspace.load_or_clear`` removes it.
"""

import hashlib
from typing import Self

import attrs
import pyarrow as pa
import pyarrow.fs as pafs

from cosmos_curator.next.core.ray_checkpoints import read_staged_table, write_staged_table
from cosmos_curator.next.core.recovery_workspace import RecoveryStateError, RecoveryWorkspace
from cosmos_curator.next.utils.arrow_utils import arrow_filesystem, filesystem_path
from cosmos_curator.next.utils.storage import download_bytes, write_if_absent

_SNAPSHOT_NAME = "selection.arrow"
# Persisted manifest key: renaming it changes every manifest and orphans saved work.
_DIGEST_KEY = "selection_sha256"
_REMEDY = "Remove the workspace to discard its staged results."


@attrs.frozen
class SelectionSnapshot:
    """The exact Arrow IPC bytes of one selection's work items."""

    data: bytes = attrs.field(repr=False)

    @classmethod
    def from_table(cls, items: pa.Table) -> Self:
        """Freeze canonical items once, preserving their complete Arrow schema and values."""
        sink = pa.BufferOutputStream()
        write_staged_table(items, sink)
        return cls(sink.getvalue().to_pybytes())

    @property
    def reference(self) -> dict[str, str]:
        """Return the manifest entry that binds a workspace to these exact bytes."""
        return {_DIGEST_KEY: hashlib.sha256(self.data).hexdigest()}

    def write(self, root: str, *, storage_profile: str) -> None:
        """Atomically create the snapshot, refusing to overwrite different saved bytes."""
        uri = f"{root}/{_SNAPSHOT_NAME}"
        if (
            not write_if_absent(uri, self.data, storage_profile=storage_profile)
            and download_bytes(uri, storage_profile=storage_profile) != self.data
        ):
            msg = f"Selection snapshot already contains different data: {uri}"
            raise RecoveryStateError(msg)

    @classmethod
    def load(cls, workspace: RecoveryWorkspace, *, storage_profile: str) -> Self:
        """Read the snapshot a saved manifest references and verify its digest, without source discovery."""
        invalid = f"Invalid item selection in recovery workspace {workspace.root}"
        uri = f"{workspace.root}/{_SNAPSHOT_NAME}"
        filesystem = arrow_filesystem(uri, storage_profile=storage_profile)
        if filesystem.get_file_info(filesystem_path(uri)).type != pafs.FileType.File:
            msg = f"{invalid}: its snapshot is missing. {_REMEDY}"
            raise RecoveryStateError(msg)
        snapshot = cls(download_bytes(uri, storage_profile=storage_profile))
        if workspace.manifest.get(_DIGEST_KEY) != snapshot.reference[_DIGEST_KEY]:
            msg = f"{invalid}: its snapshot does not match the manifest's digest. {_REMEDY}"
            raise RecoveryStateError(msg)
        return snapshot

    def table(self) -> pa.Table:
        """Decode the work items."""
        return read_staged_table(pa.BufferReader(self.data))
