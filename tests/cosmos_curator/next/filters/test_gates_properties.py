# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Property-based tests for pure source-metadata and bit-rate gates."""

import dataclasses

from hypothesis import given
from hypothesis import strategies as st

from cosmos_curator.next.filters.contracts import GateReason
from cosmos_curator.next.filters.gates import SourceGatesConfig, bit_rate_rejection, metadata_rejection
from cosmos_curator.next.media.ffmpeg import VideoMetadata
from cosmos_curator.next.media.spans import seconds_to_nanoseconds


def _positive_duration_s() -> st.SearchStrategy[float]:
    """Generate positive finite durations that convert to at least 1 ns."""
    return st.one_of(
        st.integers(min_value=1, max_value=10_000_000_000).map(lambda ns: ns / 1_000_000_000),
        st.floats(min_value=1e-6, max_value=7200.0, allow_nan=False, allow_infinity=False),
    )


_GATE_FIELDS: tuple[str, ...] = (
    "min_duration_s",
    "max_duration_s",
    "min_bit_rate_bps",
    "frame_rates",
    "min_long_side",
    "min_short_side",
)


@st.composite
def _source_gates_strategy(draw: st.DrawFn) -> SourceGatesConfig:
    """Generate any valid SourceGatesConfig with at least one gate enabled."""
    enabled = draw(st.sets(st.sampled_from(_GATE_FIELDS), min_size=1))

    min_duration_s: float | None = draw(_positive_duration_s()) if "min_duration_s" in enabled else None
    max_duration_s: float | None = draw(_positive_duration_s()) if "max_duration_s" in enabled else None
    if min_duration_s is not None and max_duration_s is not None and min_duration_s > max_duration_s:
        min_duration_s, max_duration_s = max_duration_s, min_duration_s

    min_bit_rate_bps = draw(st.integers(min_value=1, max_value=100_000_000)) if "min_bit_rate_bps" in enabled else None
    frame_rates = (
        tuple(draw(st.lists(st.integers(min_value=1, max_value=240), min_size=1, max_size=8, unique=True)))
        if "frame_rates" in enabled
        else None
    )
    min_long_side = draw(st.integers(min_value=1, max_value=8192)) if "min_long_side" in enabled else None
    min_short_side = draw(st.integers(min_value=1, max_value=8192)) if "min_short_side" in enabled else None

    return SourceGatesConfig(
        min_duration_s=min_duration_s,
        max_duration_s=max_duration_s,
        min_bit_rate_bps=min_bit_rate_bps,
        frame_rates=frame_rates,
        min_long_side=min_long_side,
        min_short_side=min_short_side,
    )


@st.composite
def _video_metadata_strategy(draw: st.DrawFn) -> VideoMetadata:
    """Generate arbitrary valid VideoMetadata probe records."""
    return VideoMetadata(
        duration_ns=draw(st.integers(min_value=0, max_value=10_000_000_000_000)),
        width=draw(st.integers(min_value=1, max_value=8192)),
        height=draw(st.integers(min_value=1, max_value=8192)),
        frame_rate=draw(st.floats(min_value=0.1, max_value=250.0, allow_nan=False, allow_infinity=False)),
        frame_count=draw(st.none() | st.integers(min_value=0, max_value=100_000)),
        video_codec="h264",
    )


@given(meta=_video_metadata_strategy(), gates=_source_gates_strategy())
def test_combined_gates_report_the_first_individual_failure(
    meta: VideoMetadata,
    gates: SourceGatesConfig,
) -> None:
    """Enabling gates together preserves the earliest rejection from checking each gate alone."""
    failures = {
        metadata_rejection(meta, SourceGatesConfig.model_validate({field: value}))
        for field, value in gates.model_dump(exclude_none=True).items()
    }
    expected = next((reason for reason in GateReason if reason in failures), None)
    assert metadata_rejection(meta, gates) is expected


@given(
    meta=_video_metadata_strategy(),
    gates=_source_gates_strategy(),
    extra_bit_rate=st.integers(min_value=1, max_value=100_000_000),
)
def test_metadata_rejection_is_independent_of_bit_rate_gate(
    meta: VideoMetadata,
    gates: SourceGatesConfig,
    extra_bit_rate: int,
) -> None:
    """Configuring or changing min_bit_rate_bps never changes cheap metadata_rejection."""
    with_bit_rate = gates.model_copy(update={"min_bit_rate_bps": extra_bit_rate})
    assert metadata_rejection(meta, gates) is metadata_rejection(meta, with_bit_rate)


@given(meta=_video_metadata_strategy(), gates=_source_gates_strategy())
def test_metadata_rejection_is_orientation_invariant(
    meta: VideoMetadata,
    gates: SourceGatesConfig,
) -> None:
    """Swapping width and height never changes the metadata gate verdict or reason."""
    rotated = dataclasses.replace(meta, width=meta.height, height=meta.width)
    assert metadata_rejection(meta, gates) is metadata_rejection(rotated, gates)


@given(
    min_s=_positive_duration_s(),
    max_s=_positive_duration_s(),
    base_meta=_video_metadata_strategy(),
)
def test_duration_bounds_are_strict_at_one_nanosecond(
    min_s: float,
    max_s: float,
    base_meta: VideoMetadata,
) -> None:
    """Values at min_duration_ns and max_duration_ns pass; 1 ns past either bound rejects."""
    low_s, high_s = (min_s, max_s) if min_s <= max_s else (max_s, min_s)
    gates = SourceGatesConfig(min_duration_s=low_s, max_duration_s=high_s)
    min_ns = gates.min_duration_ns
    max_ns = gates.max_duration_ns
    assert min_ns is not None
    assert max_ns is not None
    assert min_ns == seconds_to_nanoseconds(low_s)
    assert max_ns == seconds_to_nanoseconds(high_s)

    assert metadata_rejection(dataclasses.replace(base_meta, duration_ns=min_ns), gates) is None
    assert metadata_rejection(dataclasses.replace(base_meta, duration_ns=max_ns), gates) is None
    assert metadata_rejection(dataclasses.replace(base_meta, duration_ns=min_ns - 1), gates) is GateReason.MIN_DURATION
    assert metadata_rejection(dataclasses.replace(base_meta, duration_ns=max_ns + 1), gates) is GateReason.MAX_DURATION


@given(
    min_long=st.integers(min_value=1, max_value=8192),
    min_short=st.integers(min_value=1, max_value=8192),
    base_meta=_video_metadata_strategy(),
)
def test_resolution_bounds_are_strict_and_symmetric(
    min_long: int,
    min_short: int,
    base_meta: VideoMetadata,
) -> None:
    """Exact long/short minimums pass in both orientations; 1 px below either rejects."""
    long_bound = max(min_long, min_short)
    short_bound = min(min_long, min_short)
    gates = SourceGatesConfig(min_long_side=long_bound, min_short_side=short_bound)

    for width, height in ((long_bound, short_bound), (short_bound, long_bound)):
        assert metadata_rejection(dataclasses.replace(base_meta, width=width, height=height), gates) is None

    for width, height in (
        (long_bound - 1, short_bound),
        (short_bound, long_bound - 1),
        (long_bound, short_bound - 1),
        (short_bound - 1, long_bound),
    ):
        assert (
            metadata_rejection(dataclasses.replace(base_meta, width=width, height=height), gates)
            is GateReason.MIN_RESOLUTION
        )


@given(
    min_bps=st.integers(min_value=1, max_value=100_000_000),
    observed_bps=st.none() | st.integers(min_value=0, max_value=200_000_000),
)
def test_bit_rate_gate_is_strict_and_allows_unmeasured_streams(
    min_bps: int,
    observed_bps: int | None,
) -> None:
    """Strict lower bound on measured bit rate, while unmeasured (None) and unset gates always pass."""
    gates = SourceGatesConfig(min_bit_rate_bps=min_bps)

    assert bit_rate_rejection(min_bps, gates) is None
    assert bit_rate_rejection(min_bps - 1, gates) is GateReason.MIN_BIT_RATE
    assert bit_rate_rejection(None, gates) is None

    expected = GateReason.MIN_BIT_RATE if (observed_bps is not None and observed_bps < min_bps) else None
    assert bit_rate_rejection(observed_bps, gates) is expected

    # When min_bit_rate_bps is unset, bit_rate_rejection never rejects.
    unset_gates = SourceGatesConfig(min_long_side=1)
    assert bit_rate_rejection(observed_bps, unset_gates) is None


@given(
    base_fps=st.integers(min_value=1, max_value=500),
    base_meta=_video_metadata_strategy(),
)
def test_frame_rate_gate_rounds_halves_to_even(
    base_fps: int,
    base_meta: VideoMetadata,
) -> None:
    """Exact halfway frame rates n + 0.5 round to the even neighbour."""
    halfway = base_fps + 0.5
    expected_even = base_fps if base_fps % 2 == 0 else base_fps + 1
    other_neighbor = base_fps + 1 if base_fps % 2 == 0 else base_fps
    source = dataclasses.replace(base_meta, frame_rate=halfway)

    assert metadata_rejection(source, SourceGatesConfig(frame_rates=(expected_even,))) is None
    assert metadata_rejection(source, SourceGatesConfig(frame_rates=(other_neighbor,))) is GateReason.FRAME_RATE


@given(
    rates=st.lists(st.integers(min_value=1, max_value=240), min_size=1, max_size=8, unique=True),
    meta=_video_metadata_strategy(),
    data=st.data(),
)
def test_frame_rate_list_order_does_not_affect_contract_or_decision(
    rates: list[int],
    meta: VideoMetadata,
    data: st.DataObject,
) -> None:
    """Permuting configured frame_rates yields identical normalized gates, contracts, and verdicts."""
    permuted = data.draw(st.permutations(rates))
    g1 = SourceGatesConfig(frame_rates=tuple(rates))
    g2 = SourceGatesConfig(frame_rates=tuple(permuted))

    assert g1.frame_rates == g2.frame_rates == tuple(sorted(rates))
    assert g1.contract == g2.contract
    assert metadata_rejection(meta, g1) is metadata_rejection(meta, g2)


@given(gates=_source_gates_strategy())
def test_contract_includes_only_configured_gates_with_integer_nanosecond_durations(
    gates: SourceGatesConfig,
) -> None:
    """Unset gates are omitted from the contract digest and duration fields are integer nanoseconds."""
    contract = gates.contract
    assert "behavior_version" in contract
    expected_values = {
        "min_duration_ns": gates.min_duration_ns,
        "max_duration_ns": gates.max_duration_ns,
        "min_bit_rate_bps": gates.min_bit_rate_bps,
        "frame_rates": None if gates.frame_rates is None else list(gates.frame_rates),
        "min_long_side": gates.min_long_side,
        "min_short_side": gates.min_short_side,
    }
    for key, value in expected_values.items():
        if value is None:
            assert key not in contract
        else:
            assert contract[key] == value
            if key.endswith("_ns"):
                assert type(contract[key]) is int
