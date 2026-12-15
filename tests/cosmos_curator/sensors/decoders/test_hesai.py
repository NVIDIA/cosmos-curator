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
"""Tests for :mod:`cosmos_curator.sensors.decoders.hesai.hydra`."""

import io
import math
import os
import struct
import time
from collections.abc import Iterator, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from mcap.writer import Writer

from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.contracts import Decoder, Observation, Packet, StreamMetadata, TimeAxis
from cosmos_curator.sensors.data.lidar import LidarData
from cosmos_curator.sensors.decoders.hesai import hydra
from cosmos_curator.sensors.decoders.hesai.hydra import (
    HesaiP128Decoder,
    HesaiP128Sweep,
    _HydraP128Adapter,
)
from cosmos_curator.sensors.intrinsics.hesai import hesai_p128_intrinsics_from_angles
from cosmos_curator.sensors.schemas.hesai_intrinsics_pb2 import HesaiP128Intrinsics
from cosmos_curator.sensors.sensor import Sensor

pytestmark = pytest.mark.usefixtures("utc_process_timezone")


@pytest.fixture
def utc_process_timezone(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Use UTC for Hydra calendar decoding without changing the caller's timezone afterward."""
    previous = os.environ.get("TZ")
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    try:
        yield
    finally:
        if previous is None:
            monkeypatch.delenv("TZ")
        else:
            monkeypatch.setenv("TZ", previous)
        time.tzset()


_PRE_HEADER_SIZE = 6
_HEADER_SIZE = 6
_CHANNEL_COUNT = 128
_BYTES_PER_CHANNEL = 3  # baseline (no Weight Factor)
_BLOCK_DATA_SIZE = _CHANNEL_COUNT * _BYTES_PER_CHANNEL  # 384
_CRC_SIZE = 4
_BODY_SIZE = 2 + _BLOCK_DATA_SIZE + 2 + _BLOCK_DATA_SIZE + _CRC_SIZE  # 776
_FUNCTIONAL_SAFETY_SIZE = 17
_TAIL_SIZE = 56
_BASELINE_PAYLOAD_SIZE = _PRE_HEADER_SIZE + _HEADER_SIZE + _BODY_SIZE + _FUNCTIONAL_SAFETY_SIZE + _TAIL_SIZE  # 861

_HEADER_FLAGS_FUNC_SAFETY = 0x04  # bit[2] — turns on the 17 B Functional Safety block

_TAIL_OFF_AZ_STATE = 9
_TAIL_OFF_OP_STATE = 11
_TAIL_OFF_RET_MODE = 12
_TAIL_OFF_DATETIME = 15
_TAIL_OFF_TIMESTAMP = 21

_OP_STATE_HIGH_RES = 0
_OP_STATE_STANDARD = 2

# Hesai Pandar Tail return-mode wire codes (manual §3.1.2 Tail).
_RETURN_MODE_STRONGEST = 0x37  # single-return
_RETURN_MODE_LAST_STRONGEST = 0x39  # dual-return

_DIS_UNIT_M = 0.004  # per manual §3.1.2.2: distance quanta = 4 mm

_HUNDREDTHS_PER_DEGREE = 100
_ONE_REVOLUTION_HUNDREDTHS = 360 * _HUNDREDTHS_PER_DEGREE  # 36000
# The sweep fixture advances by Hydra's expected high-resolution 0.1° step.
_PACKET_AZIMUTH_STEP_HUNDREDTHS = 10
_PACKETS_PER_FULL_SWEEP = _ONE_REVOLUTION_HUNDREDTHS // _PACKET_AZIMUTH_STEP_HUNDREDTHS  # 3600

# Calendar fields encoded into synthetic packets; decoding requires a UTC process timezone.
_SENSOR_DATETIME = datetime(2026, 1, 1, 0, 0, 0, 0, tzinfo=UTC)


# ─────────────────────────────────────────────────────────────────────────────
# Fixture builders
# ─────────────────────────────────────────────────────────────────────────────


def _make_intrinsics(
    elevations_deg: Sequence[float] | None = None,
    azimuth_offsets_deg: Sequence[float] | None = None,
) -> HesaiP128Intrinsics:
    """Build per-laser intrinsics with zero angles by default."""
    elevations = elevations_deg if elevations_deg is not None else [0.0] * _CHANNEL_COUNT
    azimuth_offsets = azimuth_offsets_deg if azimuth_offsets_deg is not None else [0.0] * _CHANNEL_COUNT
    return hesai_p128_intrinsics_from_angles(elevations, azimuth_offsets)


def _encode_block(returns: dict[int, tuple[float, int]]) -> bytes:
    """Encode one 128-channel block; distance is metres, intensity is 0..255.

    Channels not mentioned in ``returns`` receive distance=0 (invalid return),
    which hydra4 skips.
    """
    block = bytearray(_BLOCK_DATA_SIZE)
    for channel, (distance_m, intensity) in returns.items():
        if not 0 <= channel < _CHANNEL_COUNT:
            msg = f"channel out of range [0, {_CHANNEL_COUNT}): {channel}"
            raise ValueError(msg)
        distance_quanta = round(distance_m / _DIS_UNIT_M)
        if not 0 <= distance_quanta <= 0xFFFF:
            msg = f"distance out of encodable range: {distance_m} m"
            raise ValueError(msg)
        if not 0 <= intensity <= 0xFF:
            msg = f"intensity out of range: {intensity}"
            raise ValueError(msg)
        offset = channel * _BYTES_PER_CHANNEL
        struct.pack_into("<HB", block, offset, distance_quanta, intensity)
    return bytes(block)


def _make_packet(
    *,
    azimuth_hundredths: int,
    returns: dict[int, tuple[float, int]] | None = None,
    second_block_returns: dict[int, tuple[float, int]] | None = None,
    second_block_azimuth_hundredths: int | None = None,
    operational_state: int = _OP_STATE_STANDARD,
    return_mode: int = _RETURN_MODE_STRONGEST,
    timestamp_us: int = 0,
) -> bytes:
    """Build one synthetic 861 B Pandar128E3X UDP body with Functional Safety on.

    ``returns`` populates block 1; ``second_block_returns`` populates block 2
    (defaults to a copy of ``returns``, matching the block-1/block-2 pairing
    used by dual-return packets). The second block's azimuth defaults to the first.
    """
    if returns is None:
        returns = {}
    if second_block_returns is None:
        second_block_returns = returns
    if second_block_azimuth_hundredths is None:
        second_block_azimuth_hundredths = azimuth_hundredths

    payload = bytearray(_BASELINE_PAYLOAD_SIZE)

    # Pre-Header.
    payload[0] = 0xEE
    payload[1] = 0xFF
    payload[2] = 0x01  # protocol major
    payload[3] = 0x04  # protocol minor

    payload[6:10] = bytes((128, 2, 0, 4))

    # Header — flags byte at offset 11 enables Functional Safety.
    payload[11] = _HEADER_FLAGS_FUNC_SAFETY

    # Body: azimuth_1 | block_1 | azimuth_2 | block_2 | CRC.
    body_offset = _PRE_HEADER_SIZE + _HEADER_SIZE
    struct.pack_into("<H", payload, body_offset, azimuth_hundredths)
    payload[body_offset + 2 : body_offset + 2 + _BLOCK_DATA_SIZE] = _encode_block(returns)
    struct.pack_into("<H", payload, body_offset + 2 + _BLOCK_DATA_SIZE, second_block_azimuth_hundredths)
    payload[body_offset + 2 + _BLOCK_DATA_SIZE + 2 : body_offset + 2 + _BLOCK_DATA_SIZE + 2 + _BLOCK_DATA_SIZE] = (
        _encode_block(second_block_returns)
    )
    # CRC bytes intentionally zero — hydra4's decoder does not validate CRC.

    # Functional Safety: 17 zero bytes at offset body_offset + _BODY_SIZE.
    # Already zero from bytearray init.

    # Tail (56 bytes) at offset body_offset + _BODY_SIZE + _FUNCTIONAL_SAFETY_SIZE = 805.
    tail_offset = body_offset + _BODY_SIZE + _FUNCTIONAL_SAFETY_SIZE
    # Azimuth State: both blocks at state 0 (both bits pairs = 00).
    struct.pack_into("<H", payload, tail_offset + _TAIL_OFF_AZ_STATE, 0)
    payload[tail_offset + _TAIL_OFF_OP_STATE] = operational_state
    payload[tail_offset + _TAIL_OFF_RET_MODE] = return_mode
    # Date/Time: Year - 1900, Month, Day, Hour, Minute, Second.
    struct.pack_into(
        "<6B",
        payload,
        tail_offset + _TAIL_OFF_DATETIME,
        _SENSOR_DATETIME.year - 1900,
        _SENSOR_DATETIME.month,
        _SENSOR_DATETIME.day,
        _SENSOR_DATETIME.hour,
        _SENSOR_DATETIME.minute,
        _SENSOR_DATETIME.second,
    )
    struct.pack_into("<I", payload, tail_offset + _TAIL_OFF_TIMESTAMP, timestamp_us)

    assert len(payload) == _BASELINE_PAYLOAD_SIZE
    return bytes(payload)


def _sweep_of_packets(
    start_hundredths: int,
    step_hundredths: int,
    count: int,
    *,
    returns: dict[int, tuple[float, int]] | None = None,
    arrival_start_ns: int = 0,
    arrival_step_ns: int = 100_000,
) -> list[tuple[bytes, int]]:
    """Build ``count`` packets marching azimuth forward, wrapping mod 360°."""
    packets: list[tuple[bytes, int]] = []
    for i in range(count):
        azimuth = (start_hundredths + i * step_hundredths) % _ONE_REVOLUTION_HUNDREDTHS
        payload = _make_packet(azimuth_hundredths=azimuth, returns=returns)
        packets.append((payload, arrival_start_ns + i * arrival_step_ns))
    return packets


# ─────────────────────────────────────────────────────────────────────────────
# Intrinsics lifecycle
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("packet_mode", [False, True])
def test_adapter_decodes_after_constructor_removes_calibration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, packet_mode: bool
) -> None:
    """Hydra receives the angle CSV during construction and never needs it while decoding."""
    original_hydra = hydra.Hydra
    paths: list[Path] = []

    class RecordingHydra(original_hydra):
        def __init__(self, *args: object, **kwargs: object) -> None:
            calibration_path = kwargs["calibration_path"]
            assert isinstance(calibration_path, Path)
            paths.append(calibration_path)
            expected = "Channel,Elevation,Azimuth\n" + "".join(f"{laser},0,0\n" for laser in range(1, 129))
            assert calibration_path.read_text() == expected
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(hydra, "Hydra", RecordingHydra)
    monkeypatch.setattr(hydra.tempfile, "TemporaryDirectory", partial(hydra.tempfile.TemporaryDirectory, dir=tmp_path))
    adapter = _HydraP128Adapter(_make_intrinsics())
    assert len(paths) == 1
    assert not paths[0].exists()
    assert not list(tmp_path.iterdir())
    packets = [(_make_packet(azimuth_hundredths=azimuth, returns={0: (5.0, 10)}), _HOST_NS) for azimuth in (35990, 0)]
    if packet_mode:
        result = adapter.decode_packet(packets[0][0], sequence=7, log_time_ns=_HOST_NS)
        assert result.sequence == 7
        assert len(result.points_xyz) > 0
    else:
        (sweep,) = adapter.decode_sweeps(packets)
        assert len(sweep.points_xyz) > 0
    assert not list(tmp_path.iterdir())


def test_adapter_rejects_bad_packet_batch_size() -> None:
    """Non-positive packet_batch_size is rejected at construction."""
    with pytest.raises(ValueError, match="packet_batch_size"):
        _HydraP128Adapter(_make_intrinsics(), packet_batch_size=0)


@pytest.mark.parametrize(
    ("timezone", "daylight", "altzone"),
    [(3600, 0, 3600), (-3600, 0, -3600), (0, 1, -3600)],
)
def test_adapter_rejects_non_utc_workers(
    monkeypatch: pytest.MonkeyPatch, timezone: int, daylight: int, altzone: int
) -> None:
    """Reject local offsets, including zones that use UTC only outside daylight saving time."""
    monkeypatch.setattr(time, "timezone", timezone)
    monkeypatch.setattr(time, "daylight", daylight)
    monkeypatch.setattr(time, "altzone", altzone)
    with pytest.raises(ValueError, match="TZ=UTC"):
        _HydraP128Adapter(_make_intrinsics())


def test_adapter_unlinks_calibration_when_hydra_constructor_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure inside the hydra4 constructor must not leak the intrinsics temp file."""
    leaked_path_holder: dict[str, Path] = {}

    class _RaisingHydra:
        Model = hydra.Hydra.Model

        def __init__(self, *_args: object, **kwargs: object) -> None:
            calibration_path = kwargs["calibration_path"]
            assert isinstance(calibration_path, Path)
            leaked_path_holder["path"] = calibration_path
            msg = "simulated hydra4 constructor failure"
            raise RuntimeError(msg)

    monkeypatch.setattr(hydra, "Hydra", _RaisingHydra)

    with pytest.raises(RuntimeError, match="simulated hydra4 constructor failure"):
        _HydraP128Adapter(_make_intrinsics())

    calibration_path = leaked_path_holder["path"]
    assert not calibration_path.exists(), f"temp file leaked at {calibration_path}"
    assert not calibration_path.parent.exists()


# ─────────────────────────────────────────────────────────────────────────────
# Empty input
# ─────────────────────────────────────────────────────────────────────────────


def test_adapter_empty_iterable_yields_nothing() -> None:
    """An empty packet stream yields no HesaiP128Sweep values."""
    adapter = _HydraP128Adapter(_make_intrinsics())
    assert list(adapter.decode_sweeps([])) == []


# ─────────────────────────────────────────────────────────────────────────────
# Sweep emission — the fundamental hydra4 contract
# ─────────────────────────────────────────────────────────────────────────────


def test_adapter_no_wrap_emits_nothing() -> None:
    """One partial sweep with no wrap-around must not emit a PointCloud."""
    packets = _sweep_of_packets(
        start_hundredths=0,
        step_hundredths=10,  # 0.1° per packet
        count=_PACKETS_PER_FULL_SWEEP - 1,  # stops at 359.9°, no wrap yet
        returns={0: (5.0, 100)},
    )
    adapter = _HydraP128Adapter(_make_intrinsics())
    assert list(adapter.decode_sweeps(packets)) == []


def test_adapter_azimuth_wraparound_emits_one_sweep() -> None:
    """A wrap from ~360° back to 0° must trigger hydra4 to emit one PointCloud."""
    # 3601 packets = one full rotation plus the first packet of the next sweep,
    # which triggers hydra4's wrap detection and emission of the first sweep.
    packets = _sweep_of_packets(
        start_hundredths=0,
        step_hundredths=10,
        count=_PACKETS_PER_FULL_SWEEP + 1,
        returns={0: (5.0, 100)},
    )
    adapter = _HydraP128Adapter(_make_intrinsics())
    sweeps = list(adapter.decode_sweeps(packets))
    assert len(sweeps) == 1
    assert isinstance(sweeps[0], HesaiP128Sweep)


def test_adapter_minimum_sweep_boundary_two_wraps_yields_two_sweeps() -> None:
    """Two full revolutions plus one packet must yield exactly two PointClouds."""
    packets = _sweep_of_packets(
        start_hundredths=0,
        step_hundredths=10,
        count=2 * _PACKETS_PER_FULL_SWEEP + 1,
        returns={0: (5.0, 100)},
    )
    adapter = _HydraP128Adapter(_make_intrinsics())
    sweeps = list(adapter.decode_sweeps(packets))
    assert len(sweeps) == 2


# ─────────────────────────────────────────────────────────────────────────────
# Round-trip geometry
# ─────────────────────────────────────────────────────────────────────────────


def _decode_one_sweep(
    packets: list[tuple[bytes, int]],
    intrinsics: HesaiP128Intrinsics | None = None,
) -> HesaiP128Sweep:
    adapter = _HydraP128Adapter(intrinsics if intrinsics is not None else _make_intrinsics())
    sweeps = list(adapter.decode_sweeps(packets))
    assert len(sweeps) == 1, f"expected 1 sweep, got {len(sweeps)}"
    return sweeps[0]


@pytest.mark.parametrize(
    ("azimuth_deg", "expected_xyz"),
    [(0, (-10, 0, 0)), (90, (0, 10, 0)), (180, (10, 0, 0)), (270, (0, -10, 0))],
)
def test_adapter_single_return_geometry_zero_calibration(azimuth_deg: int, expected_xyz: tuple[int, int, int]) -> None:
    """Known wire directions define the public P128 frame, independent of Hydra.

    Verifies the end-to-end wire → hydra4 → HesaiP128Sweep geometry pipeline
    without any elevation or azimuth-offset contribution from intrinsics.
    """
    channel = 0
    distance_m = 10.0
    intensity = 200
    azimuth_hundredths = round(azimuth_deg * _HUNDREDTHS_PER_DEGREE)

    # One sweep worth of empty packets, plus one packet at 90° with a real
    # return, plus a wrap-triggering packet to force hydra4 to emit.
    step = 10
    prefix = _sweep_of_packets(
        start_hundredths=0,
        step_hundredths=step,
        count=azimuth_hundredths // step,
    )
    target = (
        _make_packet(azimuth_hundredths=azimuth_hundredths, returns={channel: (distance_m, intensity)}),
        len(prefix) * 100_000,
    )
    suffix = _sweep_of_packets(
        start_hundredths=azimuth_hundredths + step,
        step_hundredths=step,
        count=_PACKETS_PER_FULL_SWEEP - azimuth_hundredths // step,
        arrival_start_ns=(len(prefix) + 1) * 100_000,
    )
    packets = [*prefix, target, *suffix]

    sweep = _decode_one_sweep(packets)

    # There should be exactly one accepted return — two blocks would double it,
    # but block 2 has the same content in our fixture so both fire. For dual
    # return-mode 0x37 (STRONGEST) is single-return, so block 1 only.
    assert sweep.points_xyz.shape[0] == 1, sweep.points_xyz
    np.testing.assert_allclose(sweep.points_xyz[0], expected_xyz, atol=1e-4)
    assert sweep.ring[0] == channel
    assert math.isclose(float(sweep.intensity[0]), intensity, abs_tol=1e-6)


def test_adapter_geometry_matches_calibration_elevation() -> None:
    """A non-zero intrinsics elevation tilts the point off the XY plane.

    Feeds hydra4 a per-unit intrinsics with one channel at 15° elevation and
    checks the resulting point's Z / XY radius matches the expected trig.
    """
    channel = 0
    elevation_deg = 15.0
    elevations = [0.0] * _CHANNEL_COUNT
    elevations[channel] = elevation_deg

    distance_m = 20.0
    azimuth_deg = 0.0  # Along -X in the public P128 frame under zero azimuth offset.
    azimuth_hundredths = round(azimuth_deg * _HUNDREDTHS_PER_DEGREE)

    step = 10
    target = (
        _make_packet(azimuth_hundredths=azimuth_hundredths, returns={channel: (distance_m, 100)}),
        0,
    )
    rest = _sweep_of_packets(
        start_hundredths=azimuth_hundredths + step,
        step_hundredths=step,
        count=_PACKETS_PER_FULL_SWEEP,
        arrival_start_ns=100_000,
    )
    packets = [target, *rest]

    sweep = _decode_one_sweep(packets, _make_intrinsics(elevations_deg=elevations))

    assert sweep.points_xyz.shape[0] == 1
    x, y, z = sweep.points_xyz[0]
    # elevation in radians: hydra4 stores intrinsics in radians internally,
    # even though the CSV is degrees.
    expected_z = distance_m * math.sin(math.radians(elevation_deg))
    expected_xy = distance_m * math.cos(math.radians(elevation_deg))
    assert math.isclose(x, -expected_xy, abs_tol=1e-3)
    assert math.isclose(y, 0, abs_tol=1e-3)
    assert math.isclose(z, expected_z, abs_tol=1e-3)
    assert math.isclose(math.hypot(x, y), expected_xy, abs_tol=1e-3)


def test_adapter_sweep_timestamp_derived_from_sensor_clock() -> None:
    """``sweep_timestamp_ns`` must be the min of per-point ``sensor_timestamps_ns``."""
    channel = 0
    step = 10
    target = (
        _make_packet(azimuth_hundredths=0, returns={channel: (5.0, 100)}),
        0,
    )
    rest = _sweep_of_packets(
        start_hundredths=step,
        step_hundredths=step,
        count=_PACKETS_PER_FULL_SWEEP,
        arrival_start_ns=100_000,
    )
    sweep = _decode_one_sweep([target, *rest])
    assert sweep.sweep_timestamp_ns == int(np.asarray(sweep.sensor_timestamps_ns).min())
    # Channel 0's second-block firing offset is 46.645 us; Hydra retains that duplicate return.
    expected_ns = int(_SENSOR_DATETIME.timestamp()) * 1_000_000_000 + 46_645
    # Hydra computes epoch seconds in float64 before the adapter rounds to integer ns.
    assert abs(sweep.sweep_timestamp_ns - expected_ns) <= 512


_AXIS = TimeAxis("sensor_timestamp_ns", "lidar_device")
_HOST_NS = 1_800_000_000_000_000_000
_PACKETS_PER_SWEEP = 3600
_STREAM = StreamMetadata(stream_id=1, name="/lidar", encoding="hesai.pandar.udp")


def _packets(count: int) -> list[Packet]:
    """Build real wire packets with advancing device time distinct from arrival time."""
    return [
        Packet(
            data=_make_packet(
                azimuth_hundredths=(index * 10) % 36000,
                returns={0: (5.0, 100)},
                timestamp_us=index * 100,
            ),
            metadata=_STREAM,
            timestamps_ns={"log_time_ns": _HOST_NS + index},
            sequence=index,
        )
        for index in range(count)
    ]


def _decoder(**options: object) -> HesaiP128Decoder:
    return HesaiP128Decoder(_make_intrinsics(), time_axes=[_AXIS], **options)


@pytest.mark.parametrize("packet_batch_size", [500, 4096, 8000])
def test_sweeps_span_calls_and_multiple_sweeps_can_be_emitted_together(packet_batch_size: int) -> None:
    """Packet batching cannot change the two rotations or their point counts."""
    decoder = _decoder(packet_batch_size=packet_batch_size)
    observations = list(decoder.decode(iter(_packets(2 * _PACKETS_PER_SWEEP + 1))))
    assert len(observations) == 2
    assert all(len(observation.value.points_xyz) == _PACKETS_PER_SWEEP for observation in observations)
    for observation in observations:
        timestamp = int(observation.value.sensor_timestamps_ns.min())
        assert observation.timestamps_ns == {"sensor_timestamp_ns": timestamp}
        assert timestamp < _HOST_NS
    assert observations[0].value.sweep_timestamp_ns < observations[1].value.sweep_timestamp_ns
    with pytest.raises(TypeError):
        observations[0].timestamps_ns["sensor_timestamp_ns"] = 0


def test_repeated_scans_do_not_reuse_a_partial_sweep() -> None:
    """A trailing half rotation from one scan cannot contaminate the next scan."""
    packets = _packets(_PACKETS_PER_SWEEP + _PACKETS_PER_SWEEP // 2)
    decoder = _decoder()
    first = list(decoder.decode(iter(packets)))
    second = list(decoder.decode(iter(packets)))
    assert len(first) == len(second) == 1
    np.testing.assert_array_equal(first[0].value.points_xyz, second[0].value.points_xyz)
    np.testing.assert_array_equal(first[0].value.sensor_timestamps_ns, second[0].value.sensor_timestamps_ns)


@pytest.mark.parametrize("finish", ["exhaust", "close", "error"])
def test_decode_pass_is_lazy_and_propagates_source_errors(
    finish: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each pass consumes packets lazily and propagates source errors without retaining files."""
    monkeypatch.setattr(
        hydra.tempfile,
        "TemporaryDirectory",
        partial(hydra.tempfile.TemporaryDirectory, dir=tmp_path),
    )
    packets = _packets(2 * _PACKETS_PER_SWEEP + 1)
    consumed = 0

    def source() -> Iterator[Packet]:
        nonlocal consumed
        for packet in packets:
            consumed += 1
            yield packet
        if finish == "error":
            msg = "source read failed"
            raise OSError(msg)

    decoder = _decoder()
    assert not list(tmp_path.iterdir())
    decoded = decoder.decode(source())
    next(decoded)
    assert consumed < len(packets)
    assert not list(tmp_path.iterdir())
    if finish == "close":
        consumed_before_close = consumed
        decoded.close()
        assert consumed == consumed_before_close
    elif finish == "error":
        with pytest.raises(OSError, match="source read failed"):
            list(decoded)
    else:
        assert len(list(decoded)) == 1
    assert not list(tmp_path.iterdir())


def test_empty_packet_stream_has_no_observations() -> None:
    """An empty scan cannot invent a sweep or a recorder-time observation."""
    assert list(_decoder().decode(iter(()))) == []


@pytest.mark.parametrize(
    "axes",
    [[], [TimeAxis("log_time_ns", "host")], [_AXIS, TimeAxis("publish_time_ns", "host")]],
)
def test_only_device_sweep_time_can_be_declared(axes: list[TimeAxis]) -> None:
    """A receipt timestamp is not a timestamp for an assembled sweep."""
    with pytest.raises(ValueError, match="sensor_timestamp_ns"):
        HesaiP128Decoder(_make_intrinsics(), time_axes=axes)


def test_bad_packet_batch_size_is_rejected_before_decoding() -> None:
    """Invalid batching fails without allocating vendor resources."""
    with pytest.raises(ValueError, match="packet_batch_size"):
        _decoder(packet_batch_size=0)


def test_decode_rejects_packets_from_multiple_streams() -> None:
    """A single adapter and intrinsics must not accumulate two sensors' packets."""
    packets = _packets(2)
    packets[1] = replace(packets[1], metadata=replace(_STREAM, stream_id=2))
    with pytest.raises(ValueError, match="single stream"):
        list(_decoder().decode(iter(packets)))


def test_missing_arrival_timestamp_is_rejected() -> None:
    """The wrapper supplies the vendor adapter an explicit arrival time, without fallback."""
    packet = replace(_packets(1)[0], timestamps_ns={"publish_time_ns": 100})
    with pytest.raises(ValueError, match="log_time_ns"):
        list(_decoder().decode(iter([packet])))


def test_batch_sorts_point_columns_together_and_retains_sweep_rows() -> None:
    """Point ordering can differ from sweep membership without losing either."""
    first = HesaiP128Sweep(
        points_xyz=np.array([[3, 0, 0], [1, 0, 0]], dtype=np.float32),
        intensity=np.array([30, 10], dtype=np.float32),
        ring=np.array([3, 1], dtype=np.uint16),
        sensor_timestamps_ns=np.array([300, 100], dtype=np.int64),
        sweep_timestamp_ns=100,
    )
    second = HesaiP128Sweep(
        points_xyz=np.array([[2, 0, 0], [4, 0, 0]], dtype=np.float32),
        intensity=np.array([20, 40], dtype=np.float32),
        ring=np.array([2, 4], dtype=np.uint16),
        sensor_timestamps_ns=np.array([200, 400], dtype=np.int64),
        sweep_timestamp_ns=200,
    )
    observations = [Observation(sweep, {"sensor_timestamp_ns": sweep.sweep_timestamp_ns}) for sweep in [first, second]]
    decoder: Decoder[HesaiP128Sweep, LidarData] = _decoder()
    batch = decoder.batch(observations, time_axis=_AXIS)
    np.testing.assert_array_equal(batch.align_timestamps_ns, [100, 200])
    np.testing.assert_array_equal(batch.sensor_timestamps_ns, [100, 200])
    np.testing.assert_array_equal(batch.points_timestamps_ns, [100, 200, 300, 400])
    np.testing.assert_array_equal(batch.points_xyz[:, 0], [1, 2, 3, 4])
    np.testing.assert_array_equal(batch.points_intensity, [10, 20, 30, 40])
    np.testing.assert_array_equal(batch.points_ring, [1, 2, 3, 4])
    np.testing.assert_array_equal(batch.points_align_index, [0, 1, 0, 1])
    np.testing.assert_array_equal(first.sensor_timestamps_ns, [300, 100])
    assert batch.metadata.motion_compensated is False
    assert batch.metadata.reference_frame == "sensor"


def test_empty_batch_preserves_optional_array_shapes() -> None:
    """Empty and populated output use the same optional point columns."""
    batch = _decoder().batch([], time_axis=_AXIS)
    assert batch.points_xyz.shape == (0, 3)
    for array in [batch.points_timestamps_ns, batch.points_intensity, batch.points_ring, batch.points_align_index]:
        assert array is not None
        assert array.shape == (0,)


def test_batch_rejects_row_index_overflow() -> None:
    """Too many sweep rows cannot wrap uint16 point membership onto earlier rows."""
    sweep = HesaiP128Sweep(
        points_xyz=np.zeros((1, 3), dtype=np.float32),
        intensity=np.zeros(1, dtype=np.float32),
        ring=np.zeros(1, dtype=np.uint16),
        sensor_timestamps_ns=np.zeros(1, dtype=np.int64),
        sweep_timestamp_ns=0,
    )
    observation = Observation(sweep, {"sensor_timestamp_ns": 0})
    with pytest.raises(ValueError, match="points_align_index is uint16"):
        _decoder().batch([observation] * 65537, time_axis=_AXIS)


def test_batch_rejects_undeclared_clock_even_when_empty() -> None:
    """Clock declarations are checked before producing any output."""
    with pytest.raises(ValueError, match="does not declare"):
        _decoder().batch([], time_axis=TimeAxis("sensor_timestamp_ns", "host"))


def test_mcap_sensor_reads_whole_sweeps_and_can_repeat_a_read() -> None:
    """Generic source selection uses device sweep time and keeps every point in the selected sweep."""
    decoder = _decoder()
    with io.BytesIO() as source:
        writer = Writer(source)
        writer.start()
        channel = writer.register_channel("/lidar", "hesai.pandar.udp", schema_id=0)
        for packet in _packets(_PACKETS_PER_SWEEP + 1):
            timestamp = packet.timestamps_ns["log_time_ns"]
            writer.add_message(channel, timestamp, packet.data, timestamp, sequence=packet.sequence)
        writer.finish()
        source.seek(0)
        with McapContainer(source) as container:
            sensor = Sensor(packets=container.packets(channel_id=channel), decoder=decoder, time_axis=_AXIS)
            start = sensor.start_ns
            for _ in range(2):
                batches = list(sensor.read(start, start + 1))
                assert len(batches) == 1
                batch = batches[0]
                assert len(batch.align_timestamps_ns) == 1
                assert len(batch.points_xyz) == _PACKETS_PER_SWEEP
                assert int(batch.points_timestamps_ns.max()) > start + 1
                assert int(batch.points_timestamps_ns.min()) == start
        assert not source.closed


@pytest.mark.parametrize("packet_batch_size", [500, 4096])
def test_p128_repeated_scans_preserve_all_point_columns(packet_batch_size: int) -> None:
    """Repeating a scan preserves every point column, timestamp and sweep membership."""
    intrinsics = _make_intrinsics()
    decoder: Decoder[HesaiP128Sweep, LidarData] = HesaiP128Decoder(
        intrinsics, time_axes=[_AXIS], packet_batch_size=packet_batch_size
    )
    packets = _packets(5400)  # One emitted sweep and a partial tail that must not leak into the next scan.
    expected = decoder.batch(list(decoder.decode(iter(packets))), time_axis=_AXIS)
    assert len(expected.align_timestamps_ns) == 1
    assert decoder.time_axes == {_AXIS.field: _AXIS.clock}
    for _ in range(2):
        actual = decoder.batch(list(decoder.decode(iter(packets))), time_axis=_AXIS)
        assert actual.metadata == expected.metadata
        assert actual.metadata.motion_compensated is False
        assert actual.metadata.reference_frame == "sensor"
        for column in (
            "align_timestamps_ns",
            "sensor_timestamps_ns",
            "points_xyz",
            "points_timestamps_ns",
            "points_intensity",
            "points_ring",
            "points_align_index",
        ):
            np.testing.assert_array_equal(getattr(actual, column), getattr(expected, column))


def test_decode_packets_preserves_close_returns_at_different_azimuths() -> None:
    """Nearby same-ring returns at different azimuths are distinct points."""
    packet = replace(
        _packets(1)[0],
        data=_make_packet(
            azimuth_hundredths=1000,
            second_block_azimuth_hundredths=2000,
            returns={0: (5.0, 10)},
            second_block_returns={0: (5.04, 20)},
        ),
    )
    (points,) = _decoder().decode_packets([packet])
    np.testing.assert_array_equal(points.ring, [0, 0])
    np.testing.assert_array_equal(points.intensity, [10, 20])
    np.testing.assert_allclose(np.linalg.norm(points.points_xyz, axis=1), [5.0, 5.04], atol=1e-5)


def test_decode_packets_yields_immediately_and_owns_arrays() -> None:
    """Retain packet boundaries and filter returns within each packet, including at EOF."""
    payloads = [
        _make_packet(
            azimuth_hundredths=35990,
            returns={0: (5.0, 10), 2: (8.0, 11)},
            second_block_returns={0: (5.04, 20)},
        ),
        _make_packet(azimuth_hundredths=35990, returns={0: (5.0, 30)}, second_block_returns={0: (5.04, 40)}),
        _make_packet(azimuth_hundredths=35990),
        _make_packet(azimuth_hundredths=35990, returns={0: (5.0, 50)}),
    ]
    packets = [replace(packet, data=payload) for packet, payload in zip(_packets(len(payloads)), payloads, strict=True)]
    decoder = HesaiP128Decoder(_make_intrinsics(), time_axes=[_AXIS])
    consumed: list[int] = []

    def source() -> Iterator[Packet]:
        for packet in packets:
            consumed.append(packet.sequence)
            yield packet

    decoded = decoder.decode_packets(source())
    assert not consumed
    first = next(decoded)
    assert consumed == [0]
    assert (first.sequence, first.log_time_ns) == (0, _HOST_NS)
    assert first.ring.tolist() == [2, 0]
    assert first.intensity.tolist() == [11, 20]
    second = next(decoded)
    assert consumed == [0, 1]
    assert (second.sequence, second.log_time_ns) == (1, _HOST_NS + 1)
    assert second.intensity.tolist() == [40]
    empty, last = decoded
    assert consumed == [0, 1, 2, 3]
    assert empty.sequence == 2
    assert empty.points_xyz.shape == (0, 3)
    assert empty.intensity.size == empty.ring.size == empty.points_timestamps_ns.size == 0
    assert last.sequence == 3
    assert last.intensity.tolist() == [50]

    wrap = replace(packets[0], data=_make_packet(azimuth_hundredths=0))
    (reference,) = decoder.decode(iter([packets[0], wrap]))
    np.testing.assert_array_equal(first.points_xyz, reference.value.points_xyz)
    np.testing.assert_array_equal(first.intensity, reference.value.intensity)
    np.testing.assert_array_equal(first.ring, reference.value.ring)
    np.testing.assert_array_equal(first.points_timestamps_ns, reference.value.sensor_timestamps_ns)
    assert not np.shares_memory(first.points_xyz, second.points_xyz)
    assert first.points_timestamps_ns.dtype == np.int64


def test_decode_packets_checks_stream_and_recorder_time() -> None:
    """Reject mixed streams and missing recorder arrival times in packet mode."""
    first, second = _packets(2)
    decoder = HesaiP128Decoder(_make_intrinsics(), time_axes=[_AXIS])
    with pytest.raises(ValueError, match="single stream"):
        list(decoder.decode_packets([first, replace(second, metadata=replace(second.metadata, stream_id=2))]))
    with pytest.raises(ValueError, match="log_time_ns"):
        next(decoder.decode_packets([replace(first, timestamps_ns={})]))


def test_public_decoder_requires_protobuf_intrinsics() -> None:
    """The decoder requires explicit per-laser intrinsics rather than CSV text."""
    csv_text = "Channel,Elevation,Azimuth\n"
    with pytest.raises(TypeError, match="HesaiP128Intrinsics protobuf"):
        HesaiP128Decoder(cast("HesaiP128Intrinsics", csv_text), time_axes=[_AXIS])


def test_public_calibration_azimuth_sign_and_caller_mutation() -> None:
    """A +90° correction rotates -X onto +Y; caller edits cannot alter the decoder."""
    intrinsics = _make_intrinsics()
    intrinsics.lasers[0].azimuth_offset_deg = 90
    decoder = HesaiP128Decoder(intrinsics, time_axes=[_AXIS])
    intrinsics.lasers[0].azimuth_offset_deg = 0
    observation = next(decoder.decode(iter(_packets(7201))))
    np.testing.assert_allclose(observation.value.points_xyz[0], [0, 5, 0], atol=1e-5)
