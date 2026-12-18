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

"""Open one declared sensor's file from a URI as a sensorlib sensor.

The I/O half around the engine (:mod:`cosmos_curator.sensors.data_integrity.engine`):
resolving a local path or cloud URI, opening the container, and composing a
:class:`~cosmos_curator.sensors.sensor.Sensor`. The sensor library never takes a URI,
which is why this sits in the recipe.

* An MCAP sensor (GPS) reads its topic in recorded order (:mod:`.gps_streams`).
* An MP4 sensor (camera) is an indexed sensor whose frames are never read. With
  ``container.index_uri``, a covered file is described by its mp4-index row and the
  video is never opened. Otherwise the video's header is indexed for ``pts_ns`` /
  ``edited_pts_ns``; EOF/SOF/MOE clocks require the index. ``edited_pts_ns`` covers
  only the frames a sequential decode presents; every other field covers every sample.
"""

import io
import pathlib
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, BinaryIO, cast

import numpy as np
import numpy.typing as npt
from loguru import logger

from cosmos_curator.core.utils.storage.storage_utils import is_remote_path
from cosmos_curator.core.utils.storage_cli import open_storage_source
from cosmos_curator.next.recipes.data_integrity import storage_io
from cosmos_curator.next.recipes.data_integrity.config import (
    CONTAINER_TIMESTAMP_FIELDS,
    McapContainerConfig,
    SensorConfig,
)
from cosmos_curator.next.recipes.data_integrity.gps_streams import gps_sensor
from cosmos_curator.next.recipes.mp4_index.index_lookup import Mp4IndexLookup
from cosmos_curator.next.recipes.mp4_index.timestamp_field_selection import first_complete_alignment_field
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mp4.box_primitives import BoxNotFoundError, MalformedBoxHeaderError
from cosmos_curator.sensors.containers.mp4.container import Mp4Container, Mp4PacketProducer
from cosmos_curator.sensors.containers.mp4.index import IndexedVideo, Mp4Index
from cosmos_curator.sensors.containers.mp4.indexing import index_video
from cosmos_curator.sensors.contracts import IndexedPacketProducer, Packet, TimeAxis, VideoCodecSetup
from cosmos_curator.sensors.data.camera import CameraData
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder
from cosmos_curator.sensors.sensor import Sensor

#: The camera clock preference when a caller names none, matching the config default.
_CONTAINER_FIELDS = frozenset(CONTAINER_TIMESTAMP_FIELDS)


@contextmanager
def open_source(
    source: str,
    *,
    s3_profile_name: str | None,
    endpoint_url: str | None = None,
    stream_wrapper: Callable[[BinaryIO], BinaryIO] | None = None,
) -> Generator[BinaryIO]:
    """Yield a fresh readable stream for ``source``, cloud URI or local path alike.

    ``stream_wrapper``, when given, wraps that stream before it is yielded (a
    byte-counting reader for download progress, a cancellable one for Ctrl-C).

    Both local and remote sources receive the same wrappers. This recipe owns
    opening and closing storage; the sensor library borrows the resulting readable,
    seekable binary stream and may change its position.
    """
    if is_remote_path(source):
        with open_storage_source(
            source,
            s3_profile_name=s3_profile_name,
            endpoint_url=endpoint_url,
        ) as remote_stream:
            yield stream_wrapper(remote_stream) if stream_wrapper is not None else remote_stream
    else:
        with pathlib.Path(source).open("rb") as local_stream:
            yield stream_wrapper(local_stream) if stream_wrapper is not None else local_stream


def error_chain(exc: BaseException) -> Generator[BaseException]:
    """Yield *exc* and the errors it was raised from, including transport wrappers.

    ``smart_open`` reports every failed S3 call as a plain ``IOError``, hiding the
    code and status on the ``botocore`` error it attaches as ``backend_error`` (and
    chains as ``__cause__``). So a 404, a 403 and a 500 all arrive as the same
    exception type, and telling them apart means looking past the wrapper.

    The walk under :func:`error_code` and :func:`http_status`, which are what the rest
    of the recipe reads an error's shape through. All three live here rather than
    beside :func:`~.session_runner.is_infrastructure_error`, their other caller,
    because this is the module that opens sources and so the module the wrapper comes
    from; ``session_runner`` already imports from here, and the reverse would be a
    cycle.
    """
    seen: set[int] = set()
    pending: list[BaseException | None] = [exc]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending.append(current.__cause__)
        backend_error = getattr(current, "backend_error", None)
        pending.append(backend_error if isinstance(backend_error, BaseException) else None)


def error_code(exc: BaseException) -> str | None:
    """Read the backend's error code off an exception shaped like ``botocore``'s ``ClientError``.

    Searched through the exception chain rather than read off ``exc`` alone, because
    the reads on this path arrive through ``smart_open``, which replaces every failed
    S3 call with a plain ``IOError`` carrying none of this (see :func:`error_chain`).
    Read only from the top, an ``AccessDenied`` on an object fetch looks like nothing
    at all, and the stream it belongs to gets a manufactured data-quality error
    instead of being counted unreachable.

    Public, and sited here rather than beside its other caller, for the same reason as
    :func:`error_chain`. Absence and unreachability are different questions, but they
    are answered off the same two attributes, and reading those twice is how the
    answers come to disagree -- one saying a denied object is simply not there.
    """
    for error in error_chain(exc):
        response = getattr(error, "response", None)
        if not isinstance(response, Mapping):
            continue
        detail = response.get("Error")
        if not isinstance(detail, Mapping):
            continue
        code = detail.get("Code")
        if isinstance(code, str):
            return code
    return None


def http_status(exc: BaseException) -> int | None:
    """Read the HTTP status of a failed cloud call, from either SDK's shape for it.

    Chain-searched, and public, for the same reasons as :func:`error_code`.
    """
    for error in error_chain(exc):
        response = getattr(error, "response", None)
        if isinstance(response, Mapping):
            metadata = response.get("ResponseMetadata")
            if isinstance(metadata, Mapping):
                status = metadata.get("HTTPStatusCode")
                if isinstance(status, int):
                    return status
        # azure.core.exceptions.HttpResponseError carries it directly.
        status = getattr(error, "status_code", None)
        if isinstance(status, int):
            return status
    return None


def observed_size_bytes(
    source: str,
    *,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
) -> int | None:
    """Return how many bytes sit at *source* now, or ``None`` if the size cannot be read.

    Costs one metadata lookup: a ``HEAD`` for a cloud object, an ``os.stat`` for a file.
    Both are best effort, and the caller opens the video when the answer is ``None``.
    """
    if is_remote_path(source):
        stat = storage_io.object_stat(
            source,
            s3_profile_name=s3_profile_name,
            endpoint_url=endpoint_url,
        )
        return None if stat is None else stat.size_bytes
    try:
        return pathlib.Path(source).stat().st_size
    except OSError:
        return None


class _TimestampsOnlySource(io.RawIOBase):
    """A media source that refuses every read: data integrity checks a video's timestamps, never its frames.

    Lets an indexed camera be composed as a sensor without opening the video. Its
    batches carry the index's timestamps; decoding a frame fails, since the source
    reports no bytes and refuses every read.
    """

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:  # noqa: ARG002 -- nothing to seek
        return 0

    def readinto(self, buffer: Any) -> int:  # noqa: ANN401, ARG002 -- io's own buffer protocol
        msg = "data-integrity camera checks read timestamps only"
        raise RuntimeError(msg)


def media_clock(source: str) -> str:
    """Name the clock of one video's own container timestamps: its media timeline, shared with no other file."""
    return f"media:{source}"


def _camera_axis(source: str, field: str, clock: str) -> TimeAxis:
    """Put ``field`` on the sensor ``clock``, or on the video's own media clock for a container field."""
    return TimeAxis(field, media_clock(source) if field in _CONTAINER_FIELDS else clock)


def _indexed_video(
    source: str, video: IndexedVideo, fields: Sequence[str], clock: str
) -> tuple[Mp4Index, TimeAxis] | None:
    """Build the index for *video* on its first complete field, or ``None`` when the row cannot describe the stream.

    A row with none of *fields* raises: the row is current, and the video could not
    supply a sensor clock the index lacks. A row whose frame count disagrees with its
    own metadata is answered by reading the video instead.

    Raises:
        ValueError: if the row populates none of *fields* for every frame.

    """
    frame_index, metadata = video.frame_index, video.metadata
    field = first_complete_alignment_field(frame_index, fields)
    if field is None:
        msg = (
            f"mp4-index record for {source} has no complete camera timestamp column from "
            f"{list(fields)}; set container.timestamp_fields to include one it has"
        )
        raise ValueError(msg)
    if len(frame_index) == 0 or len(frame_index) != metadata.frame_count:
        logger.debug("mp4-index row for {} cannot answer; opening the video", source)
        return None
    axis = _camera_axis(source, field, clock)
    return Mp4Index(video, {axis.field: axis.clock}), axis


@dataclass(frozen=True)
class _PresentedIndex:
    """The frames of an MP4 index that a sequential decode presents, as a stream index.

    The selected IDs and every declared timeline are gathered once, as read-only arrays.
    """

    index: Mp4Index
    positions: npt.NDArray[np.int64]
    observation_ids: npt.NDArray[np.int64] = field(init=False)
    _timelines: Mapping[TimeAxis, npt.NDArray[np.int64]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        selected_ids = self.index.observation_ids[self.positions]
        timelines = {
            axis: self.index.timestamps_ns(axis)[self.positions]
            for axis in (TimeAxis(name, clock) for name, clock in self.index.time_axes.items())
        }
        for array in (selected_ids, *timelines.values()):
            array.flags.writeable = False
        object.__setattr__(self, "observation_ids", selected_ids)
        object.__setattr__(self, "_timelines", MappingProxyType(timelines))

    @property
    def video(self) -> IndexedVideo:
        return self.index.video

    @property
    def time_axes(self) -> Mapping[str, str]:
        return self.index.time_axes

    @property
    def decoder_config(self) -> VideoCodecSetup:
        return self.index.decoder_config

    def timestamps_ns(self, time_axis: TimeAxis) -> npt.NDArray[np.int64]:
        if time_axis not in self._timelines:
            msg = f"index does not declare time axis {time_axis}"
            raise ValueError(msg)
        return self._timelines[time_axis]


@dataclass(frozen=True)
class _PresentedPackets:
    """An MP4 packet producer whose observations are the frames a sequential decode presents."""

    packets: Mp4PacketProducer
    index: _PresentedIndex

    def scan(self) -> Iterator[Packet]:
        return self.packets.scan()

    def read(self, positions: npt.NDArray[np.int64]) -> Iterator[Packet]:
        return self.packets.read(self.index.positions[positions])


def camera_sensor(index: Mp4Index, axis: TimeAxis) -> Sensor[Any, CameraData]:
    """Compose an indexed camera whose batches carry ``axis`` timestamps and whose frames are never read.

    On ``edited_pts_ns`` the camera holds only the frames a sequential decode presents, leaving out samples an
    edit list trims; on every other field it holds every sample.

    Raises:
        UnindexableVideoError: ``edited_pts_ns`` is requested and the edit list cannot be applied.

    """
    container = Mp4Container(cast("BinaryIO", _TimestampsOnlySource()), index=index)
    producer = container.packets(track_id=index.video.metadata.track_id)
    packets: IndexedPacketProducer = (
        _PresentedPackets(producer, _PresentedIndex(index, index.presentation_positions()))
        if axis.field == "edited_pts_ns"
        else producer
    )
    return Sensor(packets=packets, decoder=CpuVideoDecoder(), time_axis=axis)


def _container_field(source: str, fields: Sequence[str]) -> str:
    """Return the first container clock in *fields*, which the video itself can supply.

    Only reached for a stream the configured index has no usable row for: config
    validation requires a container clock when no index is configured.

    Raises:
        ValueError: if *fields* names none.

    """
    field = next((field for field in fields if field in _CONTAINER_FIELDS), None)
    if field is None:
        msg = (
            f"no requested camera timestamps for {source} from {list(fields)}: the mp4-index has no usable row "
            "for it; add edited_pts_ns to container.timestamp_fields to measure it on container PTS"
        )
        raise ValueError(msg)
    return field


@contextmanager
def open_sensor(  # noqa: PLR0913 -- the source, its sensor, and the read settings
    source: str,
    sensor: SensorConfig,
    *,
    clock: str,
    s3_profile_name: str | None = None,
    endpoint_url: str | None = None,
    index_lookups: Mapping[str, Mp4IndexLookup] | None = None,
    stream_wrapper: Callable[[BinaryIO], BinaryIO] | None = None,
) -> Generator[Sensor[Any, Any]]:
    """Open ``source`` as ``sensor``, unmapped, on ``clock``; the source stays open until exit.

    Args:
        source: local path or ``s3://`` URI.
        sensor: the declared sensor this file belongs to.
        clock: the named clock the sensor's timestamps are on.
        s3_profile_name: AWS profile for ``s3://`` sources.
        endpoint_url: S3 endpoint override.
        index_lookups: opened mp4-index manifests, by ``container.index_uri``.
        stream_wrapper: optional wrapper around the opened byte stream.

    Raises:
        ValueError: if the file holds no requested camera clock, or is not MP4/MOV.

    """
    container = sensor.container
    if isinstance(container, McapContainerConfig):
        with (
            open_source(
                source,
                s3_profile_name=s3_profile_name,
                endpoint_url=endpoint_url,
                stream_wrapper=stream_wrapper,
            ) as src,
            McapContainer(src) as mcap,
        ):
            yield gps_sensor(mcap, container.topic, clock=clock)
        return

    indexed = None
    lookup = (index_lookups or {}).get(container.index_uri) if container.index_uri is not None else None
    if lookup is not None:
        record = lookup.indexed_video_for(
            source,
            media_size_bytes=observed_size_bytes(
                source,
                s3_profile_name=s3_profile_name,
                endpoint_url=endpoint_url,
            ),
        )
        indexed = None if record is None else _indexed_video(source, record, container.timestamp_fields, clock)
    if indexed is None:
        axis = _camera_axis(source, _container_field(source, container.timestamp_fields), clock)
        with open_source(
            source,
            s3_profile_name=s3_profile_name,
            endpoint_url=endpoint_url,
            stream_wrapper=stream_wrapper,
        ) as src:
            try:
                video = index_video(src)
            except (BoxNotFoundError, MalformedBoxHeaderError) as exc:
                msg = f"{source} could not be read as MP4/MOV ({exc}); container kind mp4 reads MP4/MOV files only"
                raise ValueError(msg) from exc
        indexed = Mp4Index(video, {axis.field: axis.clock}), axis
    yield camera_sensor(*indexed)
