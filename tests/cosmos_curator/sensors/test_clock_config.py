# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configured clock chains retain the measured correspondence semantics."""

import numpy as np
import pytest
from pydantic import ValidationError

from cosmos_curator.sensors.clock_config import (
    ClockMappingConfig,
    build_clock_mappings,
    clock_mapping_endpoints,
    validate_clock_mappings,
    validate_sensor_clock_mapping,
)
from cosmos_curator.sensors.data.pps import ClockReadings, PpsData


def _pairs(source: str, target: str, origin: int) -> ClockMappingConfig:
    return ClockMappingConfig.model_validate(
        {
            "kind": "paired_values",
            "source_clock": source,
            "target_clock": target,
            "source_timestamps_ns": [0, 100],
            "target_timestamps_ns": [origin, origin + 100],
        }
    )


def test_configured_chain_supports_inverse_steps_and_rejects_extrapolation() -> None:
    """Named chains keep inverse direction and measured support at every hop."""
    specs = {
        "gps_to_utc": _pairs("gps", "utc", 10),
        "ptp_to_utc": _pairs("ptp", "utc", 20),
        "gps_to_ptp": ClockMappingConfig.model_validate(
            {"kind": "chain", "steps": [{"mapping": "gps_to_utc"}, {"mapping": "ptp_to_utc", "inverse": True}]}
        ),
    }
    assert clock_mapping_endpoints(specs, "gps_to_ptp") == ("gps", "ptp")
    mapping = build_clock_mappings(specs)["gps_to_ptp"]
    np.testing.assert_array_equal(mapping.map(np.array([10, 30, 100], dtype=np.int64)), [0, 20, 90])
    with pytest.raises(ValueError, match="support"):
        mapping.map(np.array([9], dtype=np.int64))


@pytest.mark.parametrize("reference", ["missing", "loop"])
def test_configured_chains_reject_unknown_and_cyclic_references(reference: str) -> None:
    """Invalid references fail before numerical map construction."""
    spec = ClockMappingConfig.model_validate({"kind": "chain", "steps": [{"mapping": reference}]})
    with pytest.raises(ValueError, match="Unknown or cyclic"):
        build_clock_mappings({"loop": spec})


def test_configured_chains_reject_disconnected_clocks() -> None:
    """Adjacent steps must name the same intermediate clock."""
    specs = {
        "first": _pairs("gps", "utc", 10),
        "second": _pairs("recorder", "ptp", 20),
        "chain": ClockMappingConfig.model_validate(
            {"kind": "chain", "steps": [{"mapping": "first"}, {"mapping": "second"}]}
        ),
    }
    with pytest.raises(ValueError, match="disconnected"):
        clock_mapping_endpoints(specs, "chain")


@pytest.mark.parametrize("second_start", [50, 200], ids=["overlapping-support", "disjoint-support"])
def test_chain_support_is_checked_at_construction(second_start: int) -> None:
    """Connected clock declarations do not establish numerical interval coverage."""
    specs = {
        "gps_to_utc": _pairs("gps", "utc", 10),
        "utc_to_ptp": ClockMappingConfig(
            kind="paired_values",
            source_clock="utc",
            target_clock="ptp",
            source_timestamps_ns=(second_start, second_start + 100),
            target_timestamps_ns=(0, 100),
        ),
        "gps_to_ptp": ClockMappingConfig.model_validate(
            {"kind": "chain", "steps": [{"mapping": "gps_to_utc"}, {"mapping": "utc_to_ptp"}]}
        ),
    }
    validate_clock_mappings(specs)
    if second_start == 200:
        with pytest.raises(ValueError, match="no representable common support"):
            build_clock_mappings(specs)
    else:
        mapping = build_clock_mappings(specs)["gps_to_ptp"]
        assert mapping.source_support_ns == (40, 100)
        np.testing.assert_array_equal(mapping.map(np.array([40, 100])), [0, 60])


@pytest.mark.parametrize(("source", "target"), [([0], [1]), ([0, 0], [1, 2]), ([0, 1], [2, 1]), ([0, 1], [1, 2**63])])
def test_configured_pairs_require_valid_integer_support(source: list[int], target: list[int]) -> None:
    """Correspondence arrays preserve the numerical mapping's integer requirements."""
    with pytest.raises(ValueError, match="correspondences"):
        ClockMappingConfig.model_validate(
            {
                "kind": "paired_values",
                "source_clock": "a",
                "target_clock": "b",
                "source_timestamps_ns": source,
                "target_timestamps_ns": target,
            }
        )


def test_configured_extrapolation_reaches_inverse_chain_steps() -> None:
    """YAML-style declarations carry each source-clock bound into numerical and reversed maps."""
    specs = {
        name: ClockMappingConfig.model_validate(
            {**_pairs(source, "utc", origin).model_dump(), "max_extrapolation_ns": 3}
        )
        for name, source, origin in (("gps_to_utc", "gps", 10), ("ptp_to_utc", "ptp", 20))
    }
    specs["chain"] = ClockMappingConfig.model_validate(
        {"kind": "chain", "steps": [{"mapping": "gps_to_utc"}, {"mapping": "ptp_to_utc", "inverse": True}]}
    )
    mapping = build_clock_mappings(specs)["chain"]
    assert mapping.source_support_ns == (7, 103)
    np.testing.assert_array_equal(mapping.map(np.array([7, 103])), [-3, 93])


@pytest.mark.parametrize("bound", [-1, True, 1.5, 2**63])
def test_configured_extrapolation_rejects_invalid_bounds(bound: object) -> None:
    """Config validation rejects unsupported duration values before building numerical maps."""
    with pytest.raises(ValueError, match="max_extrapolation_ns"):
        ClockMappingConfig.model_validate({**_pairs("a", "b", 10).model_dump(), "max_extrapolation_ns": bound})


def test_chain_extrapolation_is_declared_on_individual_maps() -> None:
    """A chain cannot add extrapolation beyond its explicitly bounded edges."""
    with pytest.raises(ValueError, match="individual maps"):
        ClockMappingConfig.model_validate({"kind": "chain", "steps": [{"mapping": "a"}], "max_extrapolation_ns": 1})


@pytest.mark.parametrize("kind", ["paired_readings", "novatel_time"])
def test_evidence_declarations_share_clock_validation(kind: str) -> None:
    """Evidence references resolve endpoints without importing their decoders or opening sources."""
    spec = ClockMappingConfig.model_validate(
        {"kind": kind, "sensor": "evidence", "source_clock": "gps", "target_clock": "utc"}
    )
    assert clock_mapping_endpoints({"to_utc": spec}, "to_utc") == ("gps", "utc")
    validate_clock_mappings({"to_utc": spec})
    with pytest.raises(ValueError, match=r"to_utc.*missing evidence.*evidence"):
        build_clock_mappings({"to_utc": spec})


@pytest.fixture
def pps_evidence() -> PpsData:
    """Supply mixed-unit readings with one unavailable PTP value."""
    return PpsData(
        "recorder",
        {
            "host": ClockReadings(np.array([1, 2, 3], dtype=np.int64), np.ones(3, dtype=bool), 1000),
            "ptp": ClockReadings(np.array([1200, 0, 3200], dtype=np.int64), np.array([True, False, True]), 1),
        },
    )


def _pps_mapping(**options: object) -> ClockMappingConfig:
    return ClockMappingConfig.model_validate(
        {"kind": "paired_readings", "sensor": "pulses", "source_clock": "host", "target_clock": "ptp", **options}
    )


def test_configured_pps_uses_qualified_pairs_and_bounded_extrapolation(pps_evidence: PpsData) -> None:
    """Use the direct API's qualified pairs and accept an interval at the limit."""
    spec = _pps_mapping(max_gap_ns=2_000, max_extrapolation_ns=10)
    mapping = build_clock_mappings({"host_to_ptp": spec}, evidence={"pulses": pps_evidence})["host_to_ptp"]
    direct = pps_evidence.clock_map("host", "ptp")
    np.testing.assert_array_equal(mapping.source_timestamps_ns, direct.source_timestamps_ns)
    np.testing.assert_array_equal(mapping.target_timestamps_ns, direct.target_timestamps_ns)
    np.testing.assert_array_equal(mapping.map(np.array([990, 2_000, 3_010], dtype=np.int64)), [1190, 2200, 3210])
    with pytest.raises(ValueError, match="support"):
        mapping.map(np.array([989], dtype=np.int64))


@pytest.mark.parametrize("limit", [float("nan"), float("inf"), True, 2000.0, 0, 2**63])
def test_direct_pps_rejects_invalid_gap_limits(pps_evidence: PpsData, limit: float) -> None:
    """The direct API requires a positive integer duration for a configured gap limit."""
    with pytest.raises(ValueError, match="max_gap_ns"):
        pps_evidence.clock_map("host", "ptp", max_gap_ns=limit)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"target_clock": "utc"}, "missing clock.*utc"),
        ({"max_gap_ns": 1_999}, "maximum clock correspondence gap"),
    ],
)
def test_configured_pps_errors_identify_the_mapping(
    pps_evidence: PpsData, options: dict[str, object], error: str
) -> None:
    """Report clock columns and invalid or exceeded gap limits against the named map."""
    with pytest.raises(ValueError, match=f"host_to_ptp.*{error}"):
        build_clock_mappings({"host_to_ptp": _pps_mapping(**options)}, evidence={"pulses": pps_evidence})


@pytest.mark.parametrize(
    "change",
    [
        {"sensor": None},
        {"source_timestamps_ns": [1, 2]},
        {"target_clock": "ptp"},
        {"max_gap_s": 2.0},
        {"max_gap_ns": True},
        {"max_gap_ns": 2_000.0},
        {"max_gap_ns": 0},
        {"max_gap_ns": 2**63},
    ],
)
def test_invalid_evidence_declarations_are_rejected(change: dict) -> None:
    """Evidence forms preserve their required sensor, clock, and finite gap rules."""
    with pytest.raises(ValidationError):
        ClockMappingConfig.model_validate(
            {"kind": "novatel_time", "sensor": "time", "source_clock": "gps", "target_clock": "utc", **change}
        )


def test_sensor_bindings_allow_different_inputs_and_require_a_common_destination() -> None:
    """Sensor inputs can differ; each mapping must accept its input and produce the chosen clock."""
    specs = {"camera": _pairs("camera_pts", "ptp", 10), "pose": _pairs("gps", "ptp", 20)}
    validate_clock_mappings(specs)
    for name, clock in (("camera", "camera_pts"), ("pose", "gps")):
        assert validate_sensor_clock_mapping(specs, name, sensor_clock=clock, target_clock="ptp") == "ptp"
    with pytest.raises(ValueError, match="source clock"):
        validate_sensor_clock_mapping(specs, "pose", sensor_clock="recorder")
    with pytest.raises(ValueError, match="target clock"):
        validate_sensor_clock_mapping(specs, "pose", sensor_clock="gps", target_clock="utc")
    assert validate_sensor_clock_mapping(specs, None, sensor_clock="ptp", target_clock="ptp") == "ptp"
    with pytest.raises(ValueError, match="target clock"):
        validate_sensor_clock_mapping(specs, None, sensor_clock="gps", target_clock="ptp")
    assert validate_sensor_clock_mapping(specs, None, target_clock="ptp") is None
    assert validate_sensor_clock_mapping(specs, "pose", target_clock="ptp") == "ptp"


def test_all_definitions_are_checked_even_without_sensor_selection() -> None:
    """An unused chain cannot hide a misspelled reference."""
    spec = ClockMappingConfig.model_validate({"kind": "chain", "steps": [{"mapping": "missing"}]})
    with pytest.raises(ValueError, match="Unknown or cyclic"):
        validate_clock_mappings({"unused": spec})
