# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read static mountings directly from NCore V4 ITAR calibration archives."""

import lzma
import struct
from collections.abc import Iterable
from threading import RLock
from typing import TYPE_CHECKING, BinaryIO, cast

import numpy as np
from cbor2 import CBORDecodeError
from ncore.data.v4 import PosesComponent
from ncore.impl.common.transformations import PoseGraphInterpolator
from ncore.impl.data.stores import IndexedTarStore, open_compressed_consolidated
from ncore.impl.data.v4.components import VERSION
from zarr import open_group  # type: ignore[import-untyped]
from zarr.errors import GroupNotFoundError, MetadataError  # type: ignore[import-untyped]

from cosmos_curator.sensors.calibration.pose import validated_static_matrix

if TYPE_CHECKING:
    from zarr.hierarchy import Group  # type: ignore[import-untyped]


type StaticRelationship = tuple[str, str, str]


class _CompleteReadStream:
    """Fill sized NCore reads from a borrowed stream."""

    def __init__(self, archive: BinaryIO) -> None:
        self._archive = archive

    def read(self, size: int = -1) -> bytes:
        first = self._archive.read(size)
        if len(first) >= size or not first:
            return first
        data = bytearray(first)
        while len(data) < size:
            part = self._archive.read(size - len(data))
            if not part:
                break
            data.extend(part)
        return bytes(data)

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._archive.seek(offset, whence)

    def tell(self) -> int:
        return self._archive.tell()


class _BorrowedIndexedTarStore(IndexedTarStore):
    """Initialize NCore 19.9's read store over an already-open stream."""

    def __init__(self, archive: BinaryIO) -> None:
        """Use the pinned SDK's index and reads with caller-owned I/O."""
        # NCore 19.9's path constructor opens the file before loading its index.
        # Its read-side implementation needs only these fields.
        self.mode = "r"
        self.mutex = RLock()
        self.tar_file_object = cast("BinaryIO", _CompleteReadStream(archive))
        self.index, self._tail_buffer = self._load_tar_index(self.tar_file_object, index_tail_read_size=1 << 20)

    def close(self) -> None:
        """Keep the stream open for the caller."""


def _read_static_edge(root: "Group", component: str, source: str, target: str) -> PoseGraphInterpolator.Edge:
    context = f"component {component!r}, relationship {source!r} -> {target!r}"
    try:
        group = root[PosesComponent.COMPONENT_NAME][component]
    except KeyError as exc:
        msg = f"No pose component {component!r} in calibration archive"
        raise ValueError(msg) from exc
    reader = PosesComponent.Reader(component, group)
    version = reader.component_version
    if not reader.supports_component_version(version):
        msg = f"Unsupported pose component version {version!r} for {context}"
        raise ValueError(msg)
    try:
        matrix = reader.get_static_pose(source, target)
    except KeyError as exc:
        msg = f"No static pose for {context}"
        raise ValueError(msg) from exc
    return PoseGraphInterpolator.Edge(
        source, target, validated_static_matrix(source, target, matrix), timestamps_us=None
    )


def _read_archive_edges(
    archive: BinaryIO,
    relationships: tuple[StaticRelationship, ...],
) -> list[PoseGraphInterpolator.Edge]:
    if not archive.readable() or not archive.seekable():
        msg = "Calibration archive must be readable and seekable"
        raise ValueError(msg)

    position = archive.tell()
    try:
        with _BorrowedIndexedTarStore(archive) as store:
            root = (
                open_compressed_consolidated(store, mode="r")
                if ".zmetadata.cbor.xz" in store
                else open_group(store, mode="r")
            )
            version = root.attrs.get("version")
            if version != VERSION:
                msg = f"Expected NCore V4 calibration, found archive version {version!r}"
                raise ValueError(msg)
            return [_read_static_edge(root, *selection) for selection in relationships]
    except (
        AssertionError,
        CBORDecodeError,
        EOFError,
        GroupNotFoundError,
        IndexError,
        KeyError,
        MetadataError,
        lzma.LZMAError,
        struct.error,
        TypeError,
    ) as exc:
        msg = f"Invalid NCore V4 ITAR archive: {exc}"
        raise ValueError(msg) from exc
    finally:
        archive.seek(position)


def read_itar_extrinsics(
    archives: Iterable[tuple[BinaryIO, Iterable[StaticRelationship]]],
    *,
    source_frame: str,
    target_frame: str,
) -> PoseGraphInterpolator.Edge:
    """Resolve a mounting from explicitly selected native ITAR static poses.

    Pass each seekable binary stream together with its selected relationships.
    Each relationship is `(component_name, stored_source_frame, stored_target_frame)`
    in its stored direction. The selected edges must form a connected tree.
    NCore composes or inverts them to map `source_frame` into `target_frame`.
    The caller owns the streams. Their positions are restored, and the returned
    edge can be used after they close. Treat a shared edge as read-only.
    """
    if source_frame == target_frame:
        msg = "Calibration must connect distinct output frames"
        raise ValueError(msg)
    edges = []
    for archive, relationships in archives:
        if selected := tuple(relationships):
            edges.extend(_read_archive_edges(archive, selected))
    if not edges:
        msg = "Select at least one static calibration relationship"
        raise ValueError(msg)
    graph = PoseGraphInterpolator(edges)
    try:
        matrix = graph.evaluate_poses(source_frame, target_frame, np.zeros((), dtype=np.uint64))
    except KeyError as exc:
        msg = f"No selected static path from {source_frame!r} to {target_frame!r}: {exc}"
        raise ValueError(msg) from exc
    return PoseGraphInterpolator.Edge(
        source_frame, target_frame, validated_static_matrix(source_frame, target_frame, matrix), timestamps_us=None
    )
