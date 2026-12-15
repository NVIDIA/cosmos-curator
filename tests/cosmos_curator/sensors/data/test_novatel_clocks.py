# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native GPS-reference times change only when explicit TIME mappings are applied."""

from dataclasses import fields

import numpy as np
import pytest

from cosmos_curator.sensors.clock_config import ClockMappingConfig, ClockMappingStep, build_clock_mappings
from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.contracts import Packet, StreamMetadata, TimeAxis
from cosmos_curator.sensors.data.novatel import NovatelTimeData
from cosmos_curator.sensors.data.pps import ClockReadings, PpsData
from cosmos_curator.sensors.decoders.novatel import NovatelEdieDecoder
from tests.cosmos_curator.sensors.decoders.novatel_fixtures import build_time_message


def evidence(*packets: bytes) -> NovatelTimeData:
    """Decode public TIME messages without recording-specific framing."""
    axis = TimeAxis("sensor_timestamp_ns", "novatel")
    decoder = NovatelEdieDecoder(data_type=NovatelTimeData, time_axes=[axis])
    observations = list(
        decoder.decode(
            iter(Packet(p, StreamMetadata(0, "time", "novatel.oem7.binary"), {}, i) for i, p in enumerate(packets))
        )
    )
    return decoder.batch(observations, time_axis=axis)


def test_configured_time_and_pps_compose_with_explicit_pairs() -> None:
    """Use qualified TIME records, a reversed PPS map, and a file-relative clock."""
    time = evidence(
        build_time_message(ms=1000),
        build_time_message(ms=2000, header_time_status=None),
        build_time_message(ms=3000),
    )
    direct = time.utc_clock_map(source_clock="novatel")
    pts_ns = (0, 2_000_000_000)
    ptp_readings = np.array([10, 2_000_000_010], dtype=np.int64)
    valid = np.ones(2, dtype=bool)
    pps = PpsData(
        "recorder",
        {"ptp": ClockReadings(ptp_readings, valid, 1), "utc": ClockReadings(direct.target_timestamps_ns, valid, 1)},
    )
    specs = {
        "novatel_to_pts": ClockMappingConfig(
            kind="chain",
            steps=(
                ClockMappingStep(mapping="novatel_to_utc"),
                ClockMappingStep(mapping="ptp_to_utc", inverse=True),
                ClockMappingStep(mapping="ptp_to_pts"),
            ),
        ),
        "novatel_to_utc": ClockMappingConfig(
            kind="novatel_time", sensor="time", source_clock="novatel", target_clock="utc", max_extrapolation_ns=10
        ),
        "ptp_to_utc": ClockMappingConfig(kind="paired_readings", sensor="pps", source_clock="ptp", target_clock="utc"),
        "ptp_to_pts": ClockMappingConfig(
            kind="paired_values",
            source_clock="ptp",
            target_clock="pts",
            source_timestamps_ns=(10, 2_000_000_010),
            target_timestamps_ns=pts_ns,
        ),
    }
    mappings = build_clock_mappings(specs, evidence={"time": time, "pps": pps})
    configured = mappings["novatel_to_utc"]
    assert isinstance(configured, ClockMap)
    np.testing.assert_array_equal(configured.source_timestamps_ns, direct.source_timestamps_ns)
    np.testing.assert_array_equal(configured.target_timestamps_ns, direct.target_timestamps_ns)
    assert configured.source_support_ns == (
        int(direct.source_timestamps_ns[0]) - 10,
        int(direct.source_timestamps_ns[1]) + 10,
    )
    mapped = mappings["novatel_to_pts"]
    assert mapped.source_support_ns == direct.source_support_ns
    np.testing.assert_array_equal(mapped.map(time.sensor_timestamps_ns), [0, 1_000_000_000, 2_000_000_000])


@pytest.mark.parametrize(
    ("source_clock", "max_gap_ns", "message_options", "error"),
    [
        ("wrong", 2_000_000_000, {}, "does not match.*clock.*novatel"),
        ("novatel", 999_999_999, {}, "maximum clock correspondence gap"),
        ("novatel", 2_000_000_000, {"utc_calendar": (2023, 3, 5, 22, 47, 33200)}, "calendar disagrees"),
    ],
)
def test_configured_time_preserves_evidence_checks(
    source_clock: str, max_gap_ns: int, message_options: dict, error: str
) -> None:
    """Conflicting clocks and invalid or insufficient TIME evidence identify the named map."""
    time = evidence(build_time_message(ms=1000), build_time_message(ms=2000, **message_options))
    spec = ClockMappingConfig(
        kind="novatel_time", sensor="time", source_clock=source_clock, target_clock="utc", max_gap_ns=max_gap_ns
    )
    with pytest.raises(ValueError, match=f"to_utc.*{error}"):
        build_clock_mappings({"to_utc": spec}, evidence={"time": time})


def test_configured_time_rejects_the_wrong_batch_type() -> None:
    """An evidence reference must resolve to a batch of the requested kind."""
    spec = ClockMappingConfig(kind="novatel_time", sensor="time", source_clock="novatel", target_clock="utc")
    pps = PpsData("recorder", {"novatel": ClockReadings(np.array([1]), np.array([True]), 1)})
    with pytest.raises(ValueError, match=r"to_utc.*NovatelTimeData"):
        build_clock_mappings({"to_utc": spec}, evidence={"time": pps})


@pytest.mark.parametrize(
    ("receiver_offset_s", "utc_offset_s", "expected_adjustment_ns", "calendar_ms"),
    [
        (0.0, -18.0, 0, 45000),
        (0.125, -17.875, 0, 45000),
        (0.00025, -18.0, -250000, 44999),
        (-0.00025, -18.0, 250000, 45000),
    ],
)
def test_time_evidence_maps_exact_epochs_without_rewriting_native_fields(
    receiver_offset_s: float, utc_offset_s: float, expected_adjustment_ns: int, calendar_ms: int
) -> None:
    """Recorded receiver/UTC offsets are explicit, rather than a hard-coded GPS-UTC constant."""
    source = evidence(
        *(
            build_time_message(week=2209, ms=ms, receiver_clock_offset_s=receiver_offset_s, utc_offset_s=utc_offset_s)
            for ms in (515163000, 515164000)
        )
    )
    before = {field.name: getattr(source, field.name).copy() for field in fields(source) if field.name != "clock"}
    mapping = source.utc_clock_map(source_clock="novatel")
    # Fixed pair: GPS week 2209 / 515163 seconds corresponds to UTC 2022-05-13 23:05:45 at -18 seconds.
    np.testing.assert_array_equal(source.sensor_timestamps_ns, [1336518363000000000, 1336518364000000000])
    np.testing.assert_array_equal(
        mapping.map(source.sensor_timestamps_ns),
        np.array([1652483145000000000, 1652483146000000000], dtype=np.int64) + expected_adjustment_ns,
    )
    np.testing.assert_array_equal(source.utc_year, [2022, 2022])
    np.testing.assert_array_equal(source.utc_month, [5, 5])
    np.testing.assert_array_equal(source.utc_day, [13, 13])
    np.testing.assert_array_equal(source.utc_hour, [23, 23])
    np.testing.assert_array_equal(source.utc_minute, [5, 5])
    np.testing.assert_array_equal(source.utc_millisecond, [calendar_ms, calendar_ms + 1000])
    assert source.clock == mapping.source_clock == "novatel"
    for name, values in before.items():
        np.testing.assert_array_equal(getattr(source, name), values)


def test_utc_calendar_rolls_over_independently_of_the_header_week() -> None:
    """Valid GPS-reference readings on Sunday can map across Saturday/Sunday UTC midnight."""
    source = evidence(build_time_message(ms=17000), build_time_message(ms=18000))
    mapping = source.utc_clock_map(source_clock="novatel")
    np.testing.assert_array_equal(mapping.map(source.sensor_timestamps_ns), [1685836799000000000, 1685836800000000000])
    np.testing.assert_array_equal(source.utc_day, [3, 4])
    np.testing.assert_array_equal(source.utc_hour, [23, 0])
    np.testing.assert_array_equal(source.utc_minute, [59, 0])
    np.testing.assert_array_equal(source.utc_millisecond, [59000, 0])


def test_missing_discontinuous_or_distant_time_evidence_cannot_be_used() -> None:
    """Native data remains readable even when it cannot establish a usable clock relationship."""
    invalid = evidence(build_time_message(ms=1000, utc_status=0), build_time_message(ms=2000))
    assert len(invalid) == 2
    with pytest.raises(ValueError, match="at least two"):
        invalid.utc_clock_map(source_clock="novatel")
    leap = evidence(build_time_message(ms=1000), build_time_message(ms=2000, utc_offset_s=-19))
    with pytest.raises(ValueError, match="Discontinuous"):
        leap.utc_clock_map(source_clock="novatel")
    gap = evidence(build_time_message(ms=1000), build_time_message(ms=10000))
    with pytest.raises(ValueError, match="maximum clock"):
        gap.utc_clock_map(source_clock="novatel")


@pytest.mark.parametrize("header_time_status", [None, 0, 20, 60, 100, 130, 140, 160, 170, 180, 200, 255])
def test_header_time_status_survives_both_header_formats(header_time_status: int | None) -> None:
    """Retain fine/coarse/unknown codes and real absence without choosing a mapping acceptance policy."""
    source = evidence(build_time_message(header_time_status=header_time_status))
    np.testing.assert_array_equal(source.header_time_status, [-1 if header_time_status is None else header_time_status])
    np.testing.assert_array_equal(source.sensor_timestamps_ns, [1369872123456000000])
    np.testing.assert_array_equal(source.align_timestamps_ns, source.sensor_timestamps_ns)
    np.testing.assert_array_equal(source.utc_status, [1])
    np.testing.assert_array_equal(source.clock_status, [0])


@pytest.mark.parametrize(
    ("field", "status"),
    [
        ("utc_status", 0),
        ("utc_status", 2),
        ("utc_status", 255),
        ("clock_status", 1),
        ("clock_status", 2),
        ("clock_status", 0xFFFFFFFF),
    ],
)
def test_unusable_body_status_cannot_supply_a_clock_map(field: str, status: int) -> None:
    """The existing valid clock-model/UTC-status requirements apply without changing recorded values."""
    source = evidence(*(build_time_message(ms=ms, **{field: status}) for ms in (1000, 2000)))
    np.testing.assert_array_equal(getattr(source, field), [status, status])
    before = source.sensor_timestamps_ns.copy()
    with pytest.raises(ValueError, match="at least two"):
        source.utc_clock_map(source_clock="novatel")
    np.testing.assert_array_equal(source.sensor_timestamps_ns, before)
    np.testing.assert_array_equal(getattr(source, field), [status, status])


_CONTRADICTORY_CALENDARS = [
    pytest.param((2023, 3, 5, 22, 47, 33200), id="contradictory-date"),
    pytest.param((2023, 0, 3, 23, 59, 44000), id="absent-month"),
    pytest.param((2023, 6, 0, 23, 59, 44000), id="absent-day"),
    pytest.param((2023, 2, 30, 23, 59, 44000), id="invalid-date"),
    pytest.param((2023, 6, 3, 24, 59, 44000), id="invalid-hour"),
    pytest.param((2023, 6, 3, 23, 60, 44000), id="invalid-minute"),
    pytest.param((2023, 6, 3, 23, 59, 61000), id="invalid-millisecond"),
    pytest.param((0, 6, 3, 23, 59, 44000), id="absent-year"),
    pytest.param((0xFFFFFFFF, 6, 3, 23, 59, 44000), id="unrepresentable-year"),
    pytest.param((1600, 6, 3, 23, 59, 44000), id="nanoseconds-underflow"),
    pytest.param((2500, 6, 3, 23, 59, 44000), id="nanoseconds-overflow"),
]


@pytest.mark.parametrize("calendar", _CONTRADICTORY_CALENDARS)
def test_decoder_preserves_contradictory_calendar_evidence(calendar: tuple[int, int, int, int, int, int]) -> None:
    """Semantically unusable TIME records still have valid framing/CRC and remain inspectable."""
    source = evidence(build_time_message(ms=2000, utc_calendar=calendar))
    for name, value in zip(("year", "month", "day", "hour", "minute", "millisecond"), calendar, strict=True):
        np.testing.assert_array_equal(getattr(source, f"utc_{name}"), [value])
    np.testing.assert_array_equal(source.clock_status, [0])
    np.testing.assert_array_equal(source.utc_status, [1])


@pytest.mark.parametrize("calendar", _CONTRADICTORY_CALENDARS)
def test_clock_map_rejects_contradictory_calendar_evidence(calendar: tuple[int, int, int, int, int, int]) -> None:
    """Two good records must not hide a contradictory, otherwise-qualified record between them."""
    source = evidence(
        build_time_message(ms=1000),
        build_time_message(ms=2000, utc_calendar=calendar),
        build_time_message(ms=3000),
    )
    with pytest.raises(ValueError, match=r"(?i)calendar|UTC"):
        source.utc_clock_map(source_clock="novatel")


def test_decoder_preserves_explicit_leap_second_calendar_values() -> None:
    """Milliseconds 60000..60999 identify the recorded leap second, not a normalized next minute."""
    source = evidence(
        build_time_message(
            week=1930,
            ms=17000,
            receiver_clock_offset_s=0,
            utc_offset_s=-17,
            utc_calendar=(2016, 12, 31, 23, 59, 60000),
        )
    )
    np.testing.assert_array_equal(source.utc_millisecond, [60000])
    np.testing.assert_array_equal(source.utc_day, [31])


def test_clock_map_rejects_explicit_leap_second_without_offset_step() -> None:
    """Leap-second evidence needs its own refusal test even while the recorded UTC offset stays constant."""
    source = evidence(
        *(
            build_time_message(
                week=1930,
                ms=17000 + delta_ms,
                receiver_clock_offset_s=0,
                utc_offset_s=-17,
                utc_calendar=(2016, 12, 31, 23, 59, 60000 + delta_ms),
            )
            for delta_ms in (0, 500)
        )
    )
    with pytest.raises(ValueError, match=r"(?i)leap"):
        source.utc_clock_map(source_clock="novatel")


@pytest.mark.parametrize("difference_ns", [-1000001, -1000000, 1000000, 1000001])
def test_calendar_consistency_has_a_one_millisecond_inclusive_bound(difference_ns: int) -> None:
    """Only discrepancies beyond the calendar-resolution allowance reject otherwise-qualified evidence."""
    source = evidence(
        *(
            build_time_message(
                week=2209,
                ms=515163000 + delta_ms,
                receiver_clock_offset_s=-difference_ns / 1_000_000_000,
                utc_offset_s=-18,
                utc_calendar=(2022, 5, 13, 23, 5, 45000 + delta_ms),
            )
            for delta_ms in (0, 1000)
        )
    )
    if abs(difference_ns) > 1000000:
        with pytest.raises(ValueError, match=r"(?i)calendar"):
            source.utc_clock_map(source_clock="novatel")
    else:
        mapping = source.utc_clock_map(source_clock="novatel")
        expected = np.array([1652483145000000000, 1652483146000000000], dtype=np.int64) + difference_ns
        np.testing.assert_array_equal(mapping.map(source.sensor_timestamps_ns), expected)


def test_unqualified_record_with_absent_calendar_remains_excluded() -> None:
    """Calendar checks apply only to readings selected by the existing clock/UTC-status requirements."""
    source = evidence(
        build_time_message(ms=1000),
        build_time_message(ms=2000, utc_status=0, utc_calendar=(0, 0, 0, 0, 0, 0)),
        build_time_message(ms=3000),
    )
    mapping = source.utc_clock_map(source_clock="novatel")
    np.testing.assert_array_equal(mapping.source_timestamps_ns, source.sensor_timestamps_ns[[0, 2]])
    np.testing.assert_array_equal(source.utc_year, [2023, 0, 2023])


def test_calendar_disagreement_cannot_wrap_signed_nanoseconds() -> None:
    """Opposite int64 endpoints must not appear less than a millisecond apart after subtraction."""
    source = evidence(
        build_time_message(week=14727, ms=517654853, receiver_clock_offset_s=-0.00075, utc_offset_s=-18),
        build_time_message(
            week=14727,
            ms=517654854,
            receiver_clock_offset_s=-0.00075,
            utc_offset_s=-18,
            utc_calendar=(1677, 9, 21, 0, 12, 43146),
        ),
    )
    with pytest.raises(ValueError, match=r"(?i)calendar"):
        source.utc_clock_map(source_clock="novatel")


def test_calendar_accepts_a_valid_gregorian_leap_day() -> None:
    """February 29 remains a valid ordinary UTC date in a leap year."""
    source = evidence(
        build_time_message(week=2094, ms=561618000),
        build_time_message(week=2094, ms=561619000),
    )
    np.testing.assert_array_equal(source.utc_day, [29, 29])
    mapping = source.utc_clock_map(source_clock="novatel")
    np.testing.assert_array_equal(mapping.map(source.sensor_timestamps_ns), [1582977600000000000, 1582977601000000000])


@pytest.mark.parametrize("status", [160, 170, 180])
def test_default_header_policy_accepts_each_fine_status(status: int) -> None:
    """All three documented fine-time states qualify by default."""
    source = evidence(*(build_time_message(ms=ms, header_time_status=status) for ms in (1000, 2000)))
    mapping = source.utc_clock_map(source_clock="novatel")
    np.testing.assert_array_equal(mapping.source_timestamps_ns, source.sensor_timestamps_ns)


@pytest.mark.parametrize("status", [None, 0, 20, 60, 80, 100, 120, 130, 140, 200, 255])
def test_default_header_policy_excludes_other_statuses(status: int | None) -> None:
    """Missing, coarse, unknown and satellite-only status do not meet the default evidence policy."""
    source = evidence(*(build_time_message(ms=ms, header_time_status=status) for ms in (1000, 2000)))
    with pytest.raises(ValueError, match="at least two"):
        source.utc_clock_map(source_clock="novatel")
    np.testing.assert_array_equal(source.header_time_status, [-1 if status is None else status] * 2)


@pytest.mark.parametrize("status", [0, 20, 60, 100, 120, 140, 200, 255])
def test_caller_can_explicitly_accept_other_header_statuses(status: int) -> None:
    """Qualification uses an explicit set, not a numerical threshold or a fixed list of known codes."""
    source = evidence(*(build_time_message(ms=ms, header_time_status=status) for ms in (1000, 2000)))
    mapping = source.utc_clock_map(source_clock="novatel", accepted_header_time_statuses={status})
    np.testing.assert_array_equal(mapping.source_timestamps_ns, source.sensor_timestamps_ns)


@pytest.mark.parametrize("accepted", [(160, 170, 180), ()])
def test_missing_status_opt_in_can_select_short_headers_only(accepted: tuple[int, ...]) -> None:
    """An empty accepted-code set remains useful when the caller only wants absent status."""
    source = evidence(
        build_time_message(ms=1000, header_time_status=None),
        build_time_message(ms=2000, header_time_status=None),
        build_time_message(ms=3000, header_time_status=180),
    )
    mapping = source.utc_clock_map(
        source_clock="novatel", accepted_header_time_statuses=accepted, allow_missing_header_time_status=True
    )
    expected = source.sensor_timestamps_ns if accepted else source.sensor_timestamps_ns[:2]
    np.testing.assert_array_equal(mapping.source_timestamps_ns, expected)
    np.testing.assert_array_equal(source.header_time_status, [-1, -1, 180])


def test_mixed_header_status_restricts_support_without_mutating_source() -> None:
    """Excluded readings stay available but do not extend a mapping's supported interval."""
    source = evidence(
        *(
            build_time_message(ms=i * 1000, header_time_status=status)
            for i, status in enumerate([20, 160, 100, 180, 255])
        )
    )
    before = {field.name: getattr(source, field.name).copy() for field in fields(source) if field.name != "clock"}
    mapping = source.utc_clock_map(source_clock="novatel")
    np.testing.assert_array_equal(mapping.source_timestamps_ns, source.sensor_timestamps_ns[[1, 3]])
    assert mapping.source_support_ns == (int(source.sensor_timestamps_ns[1]), int(source.sensor_timestamps_ns[3]))
    with pytest.raises(ValueError, match="exceed clock support"):
        mapping.map(source.sensor_timestamps_ns[[0, 4]])
    for name, values in before.items():
        np.testing.assert_array_equal(getattr(source, name), values)


def test_header_exclusions_cannot_bridge_an_excessive_evidence_gap() -> None:
    """Maximum gap applies to the selected correspondences, not to excluded intermediate records."""
    source = evidence(
        *(build_time_message(ms=i * 1000, header_time_status=status) for i, status in enumerate([180, 100, 100, 160]))
    )
    with pytest.raises(ValueError, match="maximum clock correspondence gap"):
        source.utc_clock_map(source_clock="novatel")


@pytest.mark.parametrize(("field", "status"), [("clock_status", 1), ("utc_status", 0)])
def test_header_override_does_not_bypass_body_status_checks(field: str, status: int) -> None:
    """Accepting coarse header time does not make an invalid clock model or UTC value usable."""
    source = evidence(*(build_time_message(ms=ms, header_time_status=100, **{field: status}) for ms in (1000, 2000)))
    with pytest.raises(ValueError, match="at least two"):
        source.utc_clock_map(source_clock="novatel", accepted_header_time_statuses={100})


def test_calendar_validation_follows_the_selected_header_policy() -> None:
    """Calendar contradictions are fatal when selected, and overrides do not waive that validation."""
    source = evidence(
        build_time_message(ms=1000),
        build_time_message(ms=2000, header_time_status=100, utc_calendar=(2023, 3, 5, 22, 47, 33200)),
        build_time_message(ms=3000),
    )
    default_mapping = source.utc_clock_map(source_clock="novatel")
    np.testing.assert_array_equal(default_mapping.source_timestamps_ns, source.sensor_timestamps_ns[[0, 2]])
    with pytest.raises(ValueError, match=r"(?i)calendar"):
        source.utc_clock_map(source_clock="novatel", accepted_header_time_statuses={100, 160, 170, 180})


@pytest.mark.parametrize("accepted", [None, 180, (-1,), (256,), (1.5,), ("FINE",), (True,), (None,)])
def test_invalid_header_status_configuration_is_rejected(accepted: object) -> None:
    """Unknown byte codes are configurable, but absent-status sentinels and noninteger codes are not."""
    source = evidence(build_time_message(ms=1000), build_time_message(ms=2000))
    with pytest.raises(ValueError, match="accepted_header_time_statuses"):
        source.utc_clock_map(source_clock="novatel", accepted_header_time_statuses=accepted)


@pytest.mark.parametrize("allow_missing", [None, 0, "false"])
def test_missing_status_option_requires_a_boolean(allow_missing: object) -> None:
    """A string or number must not implicitly opt into absent status."""
    source = evidence(build_time_message(ms=1000), build_time_message(ms=2000))
    with pytest.raises(ValueError, match="allow_missing_header_time_status"):
        source.utc_clock_map(source_clock="novatel", allow_missing_header_time_status=allow_missing)


def test_empty_header_status_set_without_missing_opt_in_supplies_no_evidence() -> None:
    """An explicitly empty selection cannot silently fall back to default statuses."""
    source = evidence(build_time_message(ms=1000), build_time_message(ms=2000))
    with pytest.raises(ValueError, match="at least two"):
        source.utc_clock_map(source_clock="novatel", accepted_header_time_statuses=())
