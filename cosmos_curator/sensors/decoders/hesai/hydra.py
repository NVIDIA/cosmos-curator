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
"""Hydra-backed Hesai packet decoding and sensor measurement batches."""

import tempfile
import time
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from functools import partial
from itertools import batched
from pathlib import Path
from types import MappingProxyType
from typing import Final

import attrs
import numpy as np
from hydra4 import Hydra
from hydra4.msgs import (
    builtin_interfaces__msg__Time as _Time,
)
from hydra4.msgs import (
    pandar_msgs__msg__PandarPacket as _PandarPacket,
)
from hydra4.msgs import (
    pandar_msgs__msg__PandarScan as _PandarScan,
)
from hydra4.msgs import (
    std_msgs__msg__Header as _Header,
)
from numpy.typing import NDArray
from pypcd4 import PointCloud  # type: ignore[attr-defined]

from cosmos_curator.sensors.contracts import (
    Observation,
    Packet,
    StreamMetadata,
    TimeAxis,
    _time_axis_clocks,
    _timestamp_ns,
)
from cosmos_curator.sensors.data.lidar import LidarData, LidarMetadata
from cosmos_curator.sensors.intrinsics.hesai import (
    validate_hesai_p128_intrinsics,
)
from cosmos_curator.sensors.schemas.hesai_intrinsics_pb2 import HesaiP128Intrinsics

_DEFAULT_PACKET_BATCH_SIZE: Final[int] = 500


@attrs.frozen
class HesaiP128Sweep:
    """Points accumulated until a Pandar128E3X azimuth wrap, including an initial partial rotation.

    XYZ is in metres in the sensor-body frame: origin at the receptor centre,
    X away from the connector, Z toward the top and Y completing a right-handed
    system. Hydra's Cartesian output is adapted to this frame without rig transforms.
    sensor_timestamps_ns contains device-derived per-point times; sweep_timestamp_ns
    is their minimum. Duplicate-return filtering can remove points; surviving
    points have no return-type label.
    """

    points_xyz: NDArray[np.float32]
    intensity: NDArray[np.float32]
    ring: NDArray[np.uint16]
    sensor_timestamps_ns: NDArray[np.int64]
    sweep_timestamp_ns: int


@attrs.frozen
class HesaiP128PacketPoints:
    """Decoded points from one UDP packet, with its source sequence and recorder arrival time.

    XYZ uses the same physical P128 sensor-body frame as :class:`HesaiP128Sweep`.
    ``points_timestamps_ns`` contains device-derived per-point times in the
    decoder's declared device clock. Arrays have independent storage per result.
    """

    sequence: int
    log_time_ns: int
    points_xyz: NDArray[np.float32]
    intensity: NDArray[np.float32]
    ring: NDArray[np.uint16]
    points_timestamps_ns: NDArray[np.int64]


_MAX_ALIGN_ROWS = int(np.iinfo(np.uint16).max) + 1


class HesaiP128Decoder:
    """Decode Pandar128E3X UDP packets through Hydra with explicit intrinsics and a device clock.

    Output XYZ uses the physical P128 sensor-body frame documented by HesaiP128Sweep.
    Each decode pass owns independent sweep state. Packets are borrowed.

    Only sensor_timestamp_ns is declared: the earliest retained point time in a sweep.
    Packet log_time_ns supplies recorder arrival time, not device time. Sweep decoding
    requires an unindexed producer because one sweep can span many messages.
    """

    def __init__(  # noqa: PLR0913 -- explicit vendor settings and clock declaration
        self,
        intrinsics: HesaiP128Intrinsics,
        *,
        time_axes: Sequence[TimeAxis],
        min_distance: float | None = None,
        max_distance: float | None = None,
        dual_return_distance_threshold: float = 0.1,
        packet_batch_size: int = _DEFAULT_PACKET_BATCH_SIZE,
    ) -> None:
        """Snapshot per-laser intrinsics and declare the device timeline without opening resources."""
        axes = _time_axis_clocks(time_axes)
        if set(axes) != {"sensor_timestamp_ns"}:
            msg = "Hesai decoding requires exactly one sensor_timestamp_ns time axis"
            raise ValueError(msg)
        if packet_batch_size < 1:
            msg = f"packet_batch_size must be >= 1, got {packet_batch_size}"
            raise ValueError(msg)
        validate_hesai_p128_intrinsics(intrinsics)
        # Decoder passes retain a snapshot even if the caller later edits its protobuf.
        intrinsics = HesaiP128Intrinsics.FromString(intrinsics.SerializeToString())
        self._time_axes = MappingProxyType(axes)
        self._adapter_factory = partial(
            _HydraP128Adapter,
            intrinsics,
            min_distance=min_distance,
            max_distance=max_distance,
            dual_return_distance_threshold=dual_return_distance_threshold,
            packet_batch_size=packet_batch_size,
        )
        self._metadata = LidarMetadata(motion_compensated=False, reference_frame="sensor", sensor_model="Pandar128E3X")

    @property
    def time_axes(self) -> Mapping[str, str]:
        """Declared device clock for sweep timestamps."""
        return self._time_axes

    @staticmethod
    def _validated_packets(packets: Iterable[Packet]) -> Iterator[tuple[Packet, int]]:
        metadata: StreamMetadata | None = None
        for packet in packets:
            if metadata is None:
                metadata = packet.metadata
            elif packet.metadata != metadata:
                msg = "Hesai decoding requires packets from a single stream"
                raise ValueError(msg)
            if "log_time_ns" not in packet.timestamps_ns:
                msg = "Hesai packets require a log_time_ns recorder arrival timestamp"
                raise ValueError(msg)
            yield packet, _timestamp_ns("log_time_ns", packet.timestamps_ns["log_time_ns"])

    def decode(self, packets: Iterator[Packet]) -> Generator[Observation[HesaiP128Sweep]]:
        """Yield sweep segments in source order; discard the unfinished final rotation."""
        adapter = self._adapter_factory()
        incoming = self._validated_packets(packets)
        for sweep in adapter.decode_sweeps((packet.data, log_time_ns) for packet, log_time_ns in incoming):
            yield Observation(sweep, MappingProxyType({"sensor_timestamp_ns": sweep.sweep_timestamp_ns}))

    def decode_packets(self, packets: Iterable[Packet]) -> Generator[HesaiP128PacketPoints]:
        """Yield one result per packet, including empty results.

        Duplicate-return filtering stays within each packet.
        """
        adapter = self._adapter_factory()
        for packet, log_time_ns in self._validated_packets(packets):
            yield adapter.decode_packet(packet.data, sequence=packet.sequence, log_time_ns=log_time_ns)

    def batch(self, observations: Sequence[Observation[HesaiP128Sweep]], *, time_axis: TimeAxis) -> LidarData:
        """Build one row per sweep, preserving point-to-row association while sorting point times."""
        if self._time_axes.get(time_axis.field) != time_axis.clock:
            msg = f"decoder does not declare time axis {time_axis}"
            raise ValueError(msg)
        if len(observations) > _MAX_ALIGN_ROWS:
            msg = (
                f"cannot build LidarData from {len(observations)} rows: "
                f"points_align_index is uint16, max {_MAX_ALIGN_ROWS}"
            )
            raise ValueError(msg)
        if not observations:
            empty_ts = np.empty(0, dtype=np.int64)
            return LidarData(
                clock=time_axis.clock,
                align_timestamps_ns=empty_ts,
                sensor_timestamps_ns=empty_ts,
                points_xyz=np.empty((0, 3), dtype=np.float32),
                points_timestamps_ns=empty_ts,
                metadata=self._metadata,
                points_intensity=np.empty(0, dtype=np.float32),
                points_ring=np.empty(0, dtype=np.uint16),
                points_align_index=np.empty(0, dtype=np.uint16),
            )
        sweeps = [observation.value for observation in observations]
        point_times = np.concatenate([sweep.sensor_timestamps_ns for sweep in sweeps])
        order = np.argsort(point_times, kind="stable")
        return LidarData(
            clock=time_axis.clock,
            align_timestamps_ns=np.array(
                [observation.timestamps_ns[time_axis.field] for observation in observations], dtype=np.int64
            ),
            sensor_timestamps_ns=np.array([sweep.sweep_timestamp_ns for sweep in sweeps], dtype=np.int64),
            points_xyz=np.concatenate([sweep.points_xyz for sweep in sweeps], axis=0)[order],
            points_timestamps_ns=point_times[order],
            metadata=self._metadata,
            points_intensity=np.concatenate([sweep.intensity for sweep in sweeps])[order],
            points_ring=np.concatenate([sweep.ring for sweep in sweeps])[order],
            points_align_index=np.concatenate(
                [np.full(len(sweep.points_xyz), row, dtype=np.uint16) for row, sweep in enumerate(sweeps)]
            )[order],
        )


_NS_PER_S: Final[int] = 1_000_000_000

# Sensor frame convention — decoded points live in Pandar128E3X's own frame,
# no rig transform applied. Callers apply frame transforms downstream.
_FRAME_ID: Final[str] = "pandar128_top"


def _calibration_csv(intrinsics: HesaiP128Intrinsics) -> str:
    """Adapt angles to Hydra's row-ordered file input with float32 round-trip precision."""
    validate_hesai_p128_intrinsics(intrinsics)
    return "Channel,Elevation,Azimuth\n" + "".join(
        f"{laser.laser_id},{laser.elevation_deg:.9g},{laser.azimuth_offset_deg:.9g}\n"
        for laser in sorted(intrinsics.lasers, key=lambda laser: laser.laser_id)
    )


class _HydraP128Adapter:
    """Decode Pandar128E3X UDP packets through hydra4 as packets or sweeps.

    ``decode_sweeps`` accepts ``(payload_bytes, arrival_timestamp_ns)`` tuples containing
    unchanged UDP payloads and recorder arrival timestamps. It uses Hydra's
    OT-128 decoder, whose wire format is compatible with Pandar128E3X.

    The process timezone must be UTC because Hydra interprets packet calendar
    fields through a timezone-naive datetime. This prevents a local timezone
    offset; output timestamps still belong to the device clock, whose UTC
    synchronization is not established by decoding.

    Hydra accumulates points across packet batches and emits sweeps when it
    detects an azimuth wrap. The adapter converts each emitted cloud into a
    ``HesaiP128Sweep``. The trailing partial sweep is dropped because Hydra has
    no ``flush()`` API to emit its remaining points.

    Construction supplies caller-provided intrinsics through a temporary Hesai
    angle correction CSV because Hydra requires a filesystem path. Hydra loads
    it eagerly; the file is deleted before construction returns. Each instance
    carries one decode pass's intrinsics and Hydra state.

    The adapter is not thread-safe; callers wanting concurrent decoding should
    build one instance per worker.
    """

    def __init__(
        self,
        intrinsics: HesaiP128Intrinsics,
        *,
        min_distance: float | None = None,
        max_distance: float | None = None,
        dual_return_distance_threshold: float = 0.1,
        packet_batch_size: int = _DEFAULT_PACKET_BATCH_SIZE,
    ) -> None:
        """Adapt public intrinsics to a per-instance CSV file and build the Hydra decoder."""
        if packet_batch_size < 1:
            msg = f"packet_batch_size must be >= 1, got {packet_batch_size}"
            raise ValueError(msg)
        # shortcut: Hydra uses local datetime conversion; remove this guard when the backend is replaced or fixed.
        if time.timezone != 0 or (time.daylight and time.altzone != 0):
            msg = "The current Hydra backend requires UTC workers; start with TZ=UTC"
            raise ValueError(msg)
        calibration_csv = _calibration_csv(intrinsics)
        with tempfile.TemporaryDirectory(prefix="hesai_p128_calib_") as directory:
            calibration_path = Path(directory) / "intrinsics.csv"
            calibration_path.write_text(calibration_csv, encoding="utf-8")
            self._hydra = Hydra(
                model=Hydra.Model.PandarOT128,
                calibration_path=calibration_path,
                min_distance=min_distance,
                max_distance=max_distance,
                dual_return_distance_threshold=dual_return_distance_threshold,
            )
        self._point_dtype = self._hydra.metadata.build_dtype()
        self._packet_batch_size = packet_batch_size

    def decode_packet(self, payload: bytes, *, sequence: int, log_time_ns: int) -> HesaiP128PacketPoints:
        """Decode both blocks with Hydra 0.2.0 and filter duplicate returns within the packet."""
        first, second = self._hydra.decoder(_build_p128_packet(payload, log_time_ns))
        first_points = np.array(first.points, dtype=self._point_dtype)
        second_points = np.array(second.points, dtype=self._point_dtype)
        threshold = self._hydra.dual_return_distance_threshold
        if threshold > 0 and first.azimuth % 36000 == second.azimuth % 36000:
            # shortcut: Hydra 0.2.0 exposes this filter privately, use its public API when available.
            first_points = self._hydra._deduplicate(first_points, second_points, threshold)  # noqa: SLF001
        if not first_points.size:
            points = second_points
        elif not second_points.size:
            points = first_points
        else:
            points = np.concatenate((first_points, second_points))
        return HesaiP128PacketPoints(sequence, log_time_ns, *_point_arrays(points))

    def decode_sweeps(self, packets: Iterable[tuple[bytes, int]]) -> Iterator[HesaiP128Sweep]:
        """Feed ``(payload_bytes, arrival_timestamp_ns)`` tuples to hydra4 and yield sweeps.

        Sweep boundaries are detected internally by hydra4; this method
        forwards batches of packets and yields one :class:`HesaiP128Sweep`
        per :class:`hydra4.PointCloud` emitted. The trailing packets past
        the last wrap remain in hydra4's accumulator and are silently
        discarded when the iterator ends.
        """
        for batch in batched(packets, self._packet_batch_size):  # noqa: B911
            scan = _build_p128_scan(batch)
            for cloud in self._hydra.to_pypcd4(scan):
                yield _cloud_to_p128_sweep(cloud)


def _build_p128_scan(batch: tuple[tuple[bytes, int], ...]) -> _PandarScan:
    first_ts_ns = batch[0][1]
    header = _Header(stamp=_ns_to_time(first_ts_ns), frame_id=_FRAME_ID)
    packets = [_build_p128_packet(payload, arrival_ts_ns) for payload, arrival_ts_ns in batch]
    return _PandarScan(header=header, packets=packets)


def _build_p128_packet(payload: bytes, log_time_ns: int) -> _PandarPacket:
    return _PandarPacket(stamp=_ns_to_time(log_time_ns), data=np.frombuffer(payload, dtype=np.uint8), size=len(payload))


def _ns_to_time(ts_ns: int) -> _Time:
    return _Time(sec=ts_ns // _NS_PER_S, nanosec=ts_ns % _NS_PER_S)


def _point_arrays(
    data: NDArray[np.void],
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.uint16], NDArray[np.int64]]:
    xyz = np.stack(
        [
            -np.asarray(data["y"], dtype=np.float32),
            np.asarray(data["x"], dtype=np.float32),
            np.asarray(data["z"], dtype=np.float32),
        ],
        axis=1,
    )
    times = np.rint(np.asarray(data["stamp"], dtype=np.float64) * _NS_PER_S).astype(np.int64)
    return xyz, np.asarray(data["intensity"], dtype=np.float32), np.asarray(data["ring"], dtype=np.uint16), times


def _cloud_to_p128_sweep(cloud: PointCloud) -> HesaiP128Sweep:
    xyz, intensity, ring, sensor_timestamps_ns = _point_arrays(cloud.pc_data)
    sweep_timestamp_ns = int(sensor_timestamps_ns.min()) if sensor_timestamps_ns.size else 0
    return HesaiP128Sweep(
        points_xyz=xyz,
        intensity=intensity,
        ring=ring,
        sensor_timestamps_ns=sensor_timestamps_ns,
        sweep_timestamp_ns=sweep_timestamp_ns,
    )
