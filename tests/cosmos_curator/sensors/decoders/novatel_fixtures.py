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

"""Independent OEM7 binary golden vectors shared by native decoder tests."""

import struct
from datetime import UTC, datetime, timedelta

from cosmos_curator.sensors.decoders.novatel import (
    BESTPOS_MESSAGE_ID,
    INSPVAX_MESSAGE_ID,
    TIME_MESSAGE_ID,
    crc32_novatel,
)

_FIELDS = {
    "ins_status": 3,
    "position_type": 53,
    "latitude_deg": 37.4275,
    "longitude_deg": -122.1697,
    "height_msl_m": 12.5,
    "undulation_m": -30.25,
    "north_velocity_m_s": 1.5,
    "east_velocity_m_s": -2.0,
    "up_velocity_m_s": 0.10,
    "roll_deg": 0.5,
    "pitch_deg": -0.30,
    "azimuth_deg": 91.20,
    "latitude_std_m": 0.01,
    "longitude_std_m": 0.02,
    "height_std_m": 0.03,
    "north_velocity_std_m_s": 0.04,
    "east_velocity_std_m_s": 0.05,
    "up_velocity_std_m_s": 0.06,
    "roll_std_deg": 0.07,
    "pitch_std_deg": 0.08,
    "azimuth_std_deg": 0.09,
    "ext_sol_status": 0x3,
    "time_since_update_s": 0,
}

_BODY = struct.Struct("<IIdddfddddddfffffffffIH")

_BESTPOS_BODY = struct.Struct("<IIdddfIfff4sffBBBBBBBB")

_TIME_BODY = struct.Struct("<IdddIBBBBII")


def build_inspvax_message(
    *, week: int = 2265, ms: int = 123_456, ins_status: int = 3, position_type: int = 53, valid_crc: bool = True
) -> bytes:
    """Assemble a full NovAtel binary INSPVAX message (28B header + 126B body + CRC)."""
    body = _BODY.pack(
        ins_status,
        position_type,
        _FIELDS["latitude_deg"],
        _FIELDS["longitude_deg"],
        _FIELDS["height_msl_m"],
        _FIELDS["undulation_m"],
        _FIELDS["north_velocity_m_s"],
        _FIELDS["east_velocity_m_s"],
        _FIELDS["up_velocity_m_s"],
        _FIELDS["roll_deg"],
        _FIELDS["pitch_deg"],
        _FIELDS["azimuth_deg"],
        _FIELDS["latitude_std_m"],
        _FIELDS["longitude_std_m"],
        _FIELDS["height_std_m"],
        _FIELDS["north_velocity_std_m_s"],
        _FIELDS["east_velocity_std_m_s"],
        _FIELDS["up_velocity_std_m_s"],
        _FIELDS["roll_std_deg"],
        _FIELDS["pitch_std_deg"],
        _FIELDS["azimuth_std_deg"],
        _FIELDS["ext_sol_status"],
        _FIELDS["time_since_update_s"],
    )
    assert len(body) == 126
    header = struct.pack(
        "<BBBBHBBHHBBHIIHH",
        0xAA,
        0x44,
        0x12,
        28,  # sync + header length
        INSPVAX_MESSAGE_ID,
        0,
        0,
        len(body),  # msg id, type, port, msg length
        0,
        0,
        0,
        week,
        ms,
        0,
        0,
        0,  # seq, idle, time_status, week, ms, rx_status, reserved, sw
    )
    msg = header + body
    crc = crc32_novatel(msg)
    if not valid_crc:
        crc ^= 0x1  # flip a bit
    return msg + struct.pack("<I", crc)


_BESTPOS_FIELDS = {
    "solution_status": 0,
    "position_type": 50,
    "latitude_deg": 37.402255555555556,
    "longitude_deg": -122.25870916666666,
    "height_msl_m": 110.0,
    "undulation_m": -30.8581940829754,
    "latitude_std_m": 0.01,
    "longitude_std_m": 0.02,
    "height_std_m": 0.03,
    "diff_age_s": 0.0,
    "sol_age_s": 0.05,
    "satellites_tracked": 12,
    "satellites_used": 10,
}


def build_bestpos_message(*, week: int = 2282, ms: int = 316_046_000, valid_crc: bool = True) -> bytes:
    """Assemble a full NovAtel binary BESTPOS message (28B header + 72B body + CRC)."""
    body = _BESTPOS_BODY.pack(
        _BESTPOS_FIELDS["solution_status"],
        _BESTPOS_FIELDS["position_type"],
        _BESTPOS_FIELDS["latitude_deg"],
        _BESTPOS_FIELDS["longitude_deg"],
        _BESTPOS_FIELDS["height_msl_m"],
        _BESTPOS_FIELDS["undulation_m"],
        0,
        _BESTPOS_FIELDS["latitude_std_m"],
        _BESTPOS_FIELDS["longitude_std_m"],
        _BESTPOS_FIELDS["height_std_m"],
        b"AAAA",
        _BESTPOS_FIELDS["diff_age_s"],
        _BESTPOS_FIELDS["sol_age_s"],
        _BESTPOS_FIELDS["satellites_tracked"],
        _BESTPOS_FIELDS["satellites_used"],
        0,
        0,
        0,
        0,
        0,
        0,
    )
    assert len(body) == 72
    header = struct.pack(
        "<BBBBHBBHHBBHIIHH",
        0xAA,
        0x44,
        0x12,
        28,
        BESTPOS_MESSAGE_ID,
        0,
        0,
        len(body),
        0,
        0,
        0,
        week,
        ms,
        0,
        0,
        0,
    )
    msg = header + body
    crc = crc32_novatel(msg)
    if not valid_crc:
        crc ^= 0x1
    return msg + struct.pack("<I", crc)


def build_time_message(
    *,
    week: int = 2265,
    ms: int = 123_456,
    receiver_clock_offset_s: float = -2e-9,
    utc_offset_s: float = -18.000000002,
    header_time_status: int | None = 180,
    clock_status: int = 0,
    utc_status: int = 1,
    utc_calendar: tuple[int, int, int, int, int, int] | None = None,
    valid_crc: bool = True,
) -> bytes:
    """Build TIME with coherent calendar fields unless explicitly overridden.

    Calendar columns are year, month, day, hour, minute and milliseconds into
    the minute. ``header_time_status=None`` selects the short header, which has
    no status byte. Mapping tests supply independent, fixed expected UTC values.
    """
    if utc_calendar is None:
        utc = datetime(1980, 1, 6, tzinfo=UTC) + timedelta(
            weeks=week, milliseconds=ms, seconds=utc_offset_s - receiver_clock_offset_s
        )
        utc_calendar = (utc.year, utc.month, utc.day, utc.hour, utc.minute, utc.second * 1000 + utc.microsecond // 1000)
    body = _TIME_BODY.pack(
        clock_status,
        receiver_clock_offset_s,
        5e-10,
        utc_offset_s,
        *utc_calendar,
        utc_status,
    )
    header = (
        struct.pack("<BBBBHHI", 0xAA, 0x44, 0x13, len(body), TIME_MESSAGE_ID, week, ms)
        if header_time_status is None
        else struct.pack(
            "<BBBBHBBHHBBHIIHH",
            0xAA,
            0x44,
            0x12,
            28,
            TIME_MESSAGE_ID,
            0,
            0,
            len(body),
            0,
            0,
            header_time_status,
            week,
            ms,
            0,
            0,
            0,
        )
    )
    message = header + body
    crc = crc32_novatel(message)
    if not valid_crc:
        crc ^= 0x1
    return message + struct.pack("<I", crc)
