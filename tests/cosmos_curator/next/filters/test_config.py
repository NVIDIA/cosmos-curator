# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test source gates, filter blocks, built-in plugins, and refused values.

Cover the contract a host binds its output to.
"""

import math
import subprocess
import sys
from typing import Any

import pytest
from pydantic import ValidationError

from cosmos_curator.models.rtmdet_identity import (
    RTMDET_CHECKPOINT_SHA256,
    RTMDET_MODEL_KEY,
    RTMDET_SCORE_THRESHOLD,
)
from cosmos_curator.next.filters.blockiness.config import BlockinessFilterConfig
from cosmos_curator.next.filters.config import AtLeastRule, FilterBlockConfig
from cosmos_curator.next.filters.gates import SourceGatesConfig
from cosmos_curator.next.filters.motion.config import MotionFilterConfig
from cosmos_curator.next.filters.object_presence.config import ObjectPresenceFilterConfig
from tests.cosmos_curator.next.gpu_filter_fakes import FakeGpuFilterConfig


def test_payload_bound_includes_the_grid_end_sample() -> None:
    """Reserve a full RGB input per RTMDet-m sample, including the grid end."""
    config = ObjectPresenceFilterConfig(
        kind="object_presence", name="people", classes=("person",), sample_fps=2.0, min_score=0.5
    )
    block = FilterBlockConfig(filters=(config,))
    assert block.max_gpu_prepared_bytes(3_600_000_000_000) == 7_201 * 640 * 640 * 3


def test_gpu_plugin_payloads_sum() -> None:
    """Each GPU plugin owns a separate transient frame column in the decode output."""
    block = FilterBlockConfig(
        filters=(
            ObjectPresenceFilterConfig(
                kind="object_presence", name="people", classes=("person",), sample_fps=1.0, min_score=0.5
            ),
            ObjectPresenceFilterConfig(
                kind="object_presence", name="vehicles", classes=("car",), sample_fps=2.0, min_score=0.5
            ),
        )
    )
    assert block.max_gpu_prepared_bytes(10_000_000_000) == (11 + 21) * 640 * 640 * 3


def test_cpu_plugins_add_no_frame_payload_charge() -> None:
    """A CPU plugin retains reduced values rather than a transient GPU frame column."""
    block = FilterBlockConfig(filters=(BlockinessFilterConfig(kind="blockiness", name="blockiness", sample_fps=2.0),))
    assert block.max_gpu_prepared_bytes(3_600_000_000_000) == 0


def test_gpu_plugin_adds_bounded_frame_payload_charge() -> None:
    """Multiply the GPU sample ceiling by the prepared bytes per sample."""
    gpu = FakeGpuFilterConfig(kind="blockiness", name="gpu", sample_fps=2.0)
    block = FilterBlockConfig(filters=(gpu,))

    # At 2 Hz for 1.25 s, ceil(2.5) + 1 gives 4 samples of 4 x 4 RGB bytes.
    assert block.max_gpu_prepared_bytes(1_250_000_000) == 192


@pytest.mark.parametrize(
    ("gate", "entry"),
    [
        ({"min_duration_s": 2.5}, {"min_duration_ns": 2_500_000_000}),
        ({"max_duration_s": 60.0}, {"max_duration_ns": 60_000_000_000}),
        ({"min_bit_rate_bps": 4_096_000}, {"min_bit_rate_bps": 4_096_000}),
        ({"frame_rates": [30, 24, 25]}, {"frame_rates": [24, 25, 30]}),
        ({"min_long_side": 1280}, {"min_long_side": 1280}),
        ({"min_short_side": 720}, {"min_short_side": 720}),
    ],
    ids=["min-duration", "max-duration", "min-bit-rate", "frame-rates", "min-long-side", "min-short-side"],
)
def test_contract_records_only_the_gates_that_are_set(gate: dict[str, Any], entry: dict[str, Any]) -> None:
    """Each gate is optional; durations are recorded in nanoseconds and frame rates in sorted order."""
    assert SourceGatesConfig.model_validate(gate).contract == {"behavior_version": 2, **entry}


def test_at_least_one_gate_must_be_set() -> None:
    """An empty block decides nothing, yet would still change the contract of the table it is bound to."""
    with pytest.raises(ValidationError, match="set at least one gate"):
        SourceGatesConfig()


def test_equal_duration_bounds_are_allowed() -> None:
    """Equal bounds are accepted: only a minimum above the maximum contradicts itself."""
    gates = SourceGatesConfig(min_duration_s=5.0, max_duration_s=5.0)
    assert (gates.min_duration_ns, gates.max_duration_ns) == (5_000_000_000, 5_000_000_000)


def test_a_minimum_duration_of_one_nanosecond_is_allowed() -> None:
    """The shortest accepted minimum is the one that rounds to 1 ns on the probe's timeline."""
    assert SourceGatesConfig(min_duration_s=6e-10).min_duration_ns == 1


@pytest.mark.parametrize(
    ("gate", "message"),
    [
        ({"min_duration_s": 0.0}, "greater than 0"),
        ({"max_duration_s": -1.0}, "greater than 0"),
        ({"min_duration_s": float("inf")}, "finite number"),
        ({"max_duration_s": float("nan")}, "finite number"),
        ({"min_duration_s": 5e-10}, "min_duration_s must be at least 1 ns"),
        ({"min_duration_s": 10.0, "max_duration_s": 5.0}, "min_duration_s must not exceed max_duration_s"),
        ({"min_bit_rate_bps": 0}, "greater than or equal to 1"),
        ({"frame_rates": []}, "at least 1 item"),
        ({"frame_rates": [0]}, "greater than or equal to 1"),
        ({"frame_rates": [24, 30, 24]}, "frame_rates must not repeat a value"),
        ({"min_long_side": 0}, "greater than or equal to 1"),
        ({"min_short_side": 0}, "greater than or equal to 1"),
        ({"min_duration_s": 2.0, "min_width": 1280}, "Extra inputs are not permitted"),
    ],
    ids=[
        "zero-duration",
        "negative-duration",
        "infinite-duration",
        "nan-duration",
        "sub-nanosecond-minimum",
        "inverted-durations",
        "zero-bit-rate",
        "no-frame-rates",
        "zero-frame-rate",
        "repeated-frame-rate",
        "zero-long-side",
        "zero-short-side",
        "unknown-gate",
    ],
)
def test_values_that_cannot_describe_a_gate_are_refused(gate: dict[str, Any], message: str) -> None:
    """A misspelled gate would otherwise pass every source, and other values have no defined decision."""
    with pytest.raises(ValidationError, match=message):
        SourceGatesConfig.model_validate(gate)


def test_blockiness_contract_records_every_result_defining_setting() -> None:
    """Bind the persisted name, metric, sampling rule, threshold, and minimum-sample policy."""
    config = BlockinessFilterConfig(
        kind="blockiness",
        name="compression",
        sample_fps=0.2,
        min_samples=4,
        max_score=0.3,
    )
    assert config.contract == {
        "kind": "blockiness",
        "name": "compression",
        "version": 2,
        "sample_fps": 0.2,
        "min_samples": 4,
        "max_score": 0.3,
        "algorithm": "multiscale-boundary-interior-v1",
        "sampling": "closest-frame-grid-v2",
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", "artifact_score"),
        ("sample_fps", 0.5),
        ("min_samples", 5),
        ("max_score", 0.4),
    ],
)
def test_blockiness_contract_changes_with_result_defining_settings(field: str, value: float) -> None:
    """A changed score or sampling setting cannot reuse an earlier cutting contract."""
    config = BlockinessFilterConfig(
        kind="blockiness",
        name="compression",
        sample_fps=0.2,
        min_samples=4,
        max_score=0.3,
    )
    assert config.model_copy(update={field: value}).contract != config.contract


def test_motion_contract_records_every_result_defining_setting() -> None:
    """Bind the persisted name, threshold, every-frame selection, and reduction."""
    config = MotionFilterConfig(kind="motion", name="camera_motion", min_score=0.01)
    assert config.contract == {
        "kind": "motion",
        "name": "camera_motion",
        "version": 1,
        "min_score": 0.01,
        "sampling": "every-display-frame-v1",
        "reduction": "frame-mean-block-area-v1",
    }


@pytest.mark.parametrize("setting", [{"sample_fps": 1.0}, {"min_samples": 2}])
def test_motion_config_refuses_sampling_settings(setting: dict[str, Any]) -> None:
    """Motion reads every display frame, so a sampling setting would be silently ignored."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        FilterBlockConfig.model_validate({"filters": [{"kind": "motion", "name": "motion", **setting}]})


def test_a_zero_motion_threshold_still_decides() -> None:
    """A zero threshold counts as set, so the filter decides."""
    assert MotionFilterConfig(kind="motion", name="motion", min_score=0.0).deciding


@pytest.mark.parametrize(
    ("min_score", "message"),
    [(-0.01, "greater than or equal to 0"), (float("inf"), "finite number")],
    ids=["negative", "infinite"],
)
def test_motion_refuses_a_threshold_outside_its_range(min_score: float, message: str) -> None:
    """A motion score is finite and non-negative, so a negative or infinite threshold is refused."""
    with pytest.raises(ValidationError, match=message):
        MotionFilterConfig(kind="motion", name="motion", min_score=min_score)


@pytest.mark.parametrize(
    ("max_duration_ns", "sample_fps", "min_samples", "expected"),
    [
        (10_000_000_000, 2.0, None, 21),
        (5_000_000_000, 1.0, 12, 13),
        (1_099_511_626_804, 500_000_000.0, None, 549_755_813_403),
        (2**54 + 2, 500_000_000.0, None, 9_007_199_254_740_994),
    ],
    ids=["base-rate", "minimum-samples", "naive-float-overcounts", "naive-float-undercounts"],
)
def test_distinct_frame_ceiling_uses_exact_nanosecond_arithmetic(
    max_duration_ns: int,
    sample_fps: float,
    min_samples: int | None,
    expected: int,
) -> None:
    """Compute the shared distinct-frame ceiling without float rounding changing the integer result."""
    config = BlockinessFilterConfig(
        kind="blockiness",
        name="compression",
        sample_fps=sample_fps,
        min_samples=min_samples,
    )
    assert config.distinct_frame_ceiling(max_duration_ns) == expected


def test_sample_fps_accepts_the_two_nanosecond_grid_limit() -> None:
    """Accept a 500-megahertz base rate with an exactly two-nanosecond grid step."""
    config = BlockinessFilterConfig(kind="blockiness", name="compression", sample_fps=500_000_000.0)
    assert config.sample_fps == 500_000_000.0


def test_object_presence_contract_records_every_result_defining_setting() -> None:
    """Bind class selection, detector identity, sampling, counting, and decision settings."""
    config = ObjectPresenceFilterConfig(
        kind="object_presence",
        name="vehicles",
        classes=("truck", "car"),
        sample_fps=2.0,
        min_samples=4,
        min_score=0.5,
        min_ratio=0.4,
    )
    assert config.contract == {
        "kind": "object_presence",
        "name": "vehicles",
        "version": 1,
        "model": {"key": RTMDET_MODEL_KEY, "sha256": RTMDET_CHECKPOINT_SHA256},
        "classes": ["car", "truck"],
        "sample_fps": 2.0,
        "min_samples": 4,
        "min_score": 0.5,
        "min_ratio": 0.4,
        "count_rule": "at-least-one-object-v1",
        "input": "keep-ratio-640-pad-114-bgr-v1",
        "postprocess": "rtmdet-coco-reference-v1",
        "sampling": "closest-frame-grid-v2",
    }


def test_object_presence_refuses_unknown_coco_classes() -> None:
    """A configured class must name an output channel in the pinned COCO checkpoint."""
    with pytest.raises(ValidationError, match=r"Not COCO classes.*forklift"):
        ObjectPresenceFilterConfig(
            kind="object_presence",
            name="vehicles",
            classes=("forklift",),
            sample_fps=2.0,
            min_score=0.5,
        )


def test_object_presence_refuses_repeated_classes() -> None:
    """One checkpoint class appears at most once in a filter's canonical identity."""
    with pytest.raises(ValidationError, match="classes must be distinct"):
        ObjectPresenceFilterConfig(
            kind="object_presence",
            name="people",
            classes=("person", "person"),
            sample_fps=2.0,
            min_score=0.5,
        )


def test_object_presence_refuses_empty_classes() -> None:
    """Require at least one COCO category to match."""
    with pytest.raises(ValidationError, match="classes must contain at least one COCO category"):
        ObjectPresenceFilterConfig(
            kind="object_presence",
            name="people",
            classes=(),
            sample_fps=2.0,
            min_score=0.5,
        )


def test_object_presence_accepts_the_detector_score_cutoff() -> None:
    """The lowest configurable threshold is the score the detector itself retains above."""
    config = ObjectPresenceFilterConfig(
        kind="object_presence",
        name="people",
        classes=("person",),
        sample_fps=2.0,
        min_score=RTMDET_SCORE_THRESHOLD,
    )
    assert config.min_score == RTMDET_SCORE_THRESHOLD


def test_object_presence_refuses_a_score_just_below_the_detector_cutoff() -> None:
    """A threshold below the detector cutoff cannot affect which detections count."""
    with pytest.raises(ValidationError, match=r"greater than or equal to 0\.001"):
        ObjectPresenceFilterConfig(
            kind="object_presence",
            name="people",
            classes=("person",),
            sample_fps=2.0,
            min_score=math.nextafter(RTMDET_SCORE_THRESHOLD, 0.0),
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("min_score", 0.0),
        ("min_score", 1.0),
        ("min_ratio", 0.0),
        ("min_ratio", 1.01),
    ],
)
def test_object_presence_refuses_thresholds_outside_their_probability_ranges(field: str, value: float) -> None:
    """Detection and source-level ratios stay inside their defined open or half-open ranges."""
    settings: dict[str, object] = {
        "kind": "object_presence",
        "name": "people",
        "classes": ("person",),
        "sample_fps": 2.0,
        "min_score": 0.5,
    }
    settings[field] = value
    with pytest.raises(ValidationError, match=field):
        ObjectPresenceFilterConfig.model_validate(settings)


@pytest.mark.parametrize("name", ["", "Blockiness", "1blockiness", "block-iness", "blockiness score"])
def test_filter_names_use_the_persisted_reason_grammar(name: str) -> None:
    """A filter name must fit the published ``filter:<name>`` reason format."""
    with pytest.raises(ValidationError):
        BlockinessFilterConfig(kind="blockiness", name=name, sample_fps=0.2)


@pytest.mark.parametrize(
    "filter_config",
    [
        {"kind": "blockiness", "name": "blockiness", "sample_fps": 0.0},
        {"kind": "blockiness", "name": "blockiness", "sample_fps": float("inf")},
        {
            "kind": "blockiness",
            "name": "blockiness",
            "sample_fps": math.nextafter(500_000_000.0, math.inf),
        },
        {"kind": "blockiness", "name": "blockiness", "sample_fps": 0.2, "min_samples": 0},
        {"kind": "blockiness", "name": "blockiness", "sample_fps": 0.2, "max_score": 0.0},
        {"kind": "unknown", "name": "unknown", "sample_fps": 0.2},
    ],
    ids=["zero-rate", "infinite-rate", "sub-two-nanosecond-rate", "zero-minimum", "zero-threshold", "unknown-kind"],
)
def test_invalid_filter_settings_are_refused(filter_config: dict[str, Any]) -> None:
    """Undefined filter settings fail during dependency-light config validation."""
    with pytest.raises(ValidationError):
        FilterBlockConfig.model_validate({"filters": [filter_config]})


def test_filter_block_preserves_order_and_refuses_repeated_names() -> None:
    """Order chooses evaluation and rejection precedence, so every name is unique."""
    filters = [
        {"kind": "blockiness", "name": "first", "sample_fps": 0.2, "max_score": 0.3},
        {"kind": "blockiness", "name": "second", "sample_fps": 0.5, "max_score": 0.4},
    ]
    assert [config.name for config in FilterBlockConfig.model_validate({"filters": filters}).filters] == [
        "first",
        "second",
    ]
    filters[1]["name"] = "first"
    with pytest.raises(ValidationError, match="names must be unique"):
        FilterBlockConfig.model_validate({"filters": filters})


def test_cpu_filters_must_precede_gpu_filters() -> None:
    """Reject an order that the CPU decode pass cannot honor."""
    cpu = BlockinessFilterConfig(kind="blockiness", name="cpu", sample_fps=1.0)
    gpu = FakeGpuFilterConfig(kind="blockiness", name="gpu", sample_fps=1.0)
    assert FilterBlockConfig(filters=(cpu, gpu)).gpu_filters() == (gpu,)

    with pytest.raises(ValidationError, match="list every CPU filter before every GPU filter"):
        FilterBlockConfig(filters=(gpu, cpu))


@pytest.mark.parametrize("decision", ["any_pass", {"at_least": 1}])
def test_non_all_pass_rules_need_a_deciding_filter(decision: object) -> None:
    """A rule that asks for passes is undefined when every filter is score-only."""
    with pytest.raises(ValidationError, match="need at least one filter with thresholds"):
        FilterBlockConfig.model_validate(
            {
                "decision": decision,
                "filters": [{"kind": "blockiness", "name": "score", "sample_fps": 0.2}],
            }
        )


def test_at_least_cannot_exceed_the_deciding_filter_count() -> None:
    """The requested number of passes must be reachable by configured deciding filters."""
    with pytest.raises(ValidationError, match="exceeds the 1 deciding filters"):
        FilterBlockConfig(
            decision=AtLeastRule(at_least=2),
            filters=(
                BlockinessFilterConfig(
                    kind="blockiness",
                    name="blockiness",
                    sample_fps=0.2,
                    max_score=0.3,
                ),
            ),
        )


def test_filter_config_imports_no_runtime_or_model_dependencies() -> None:
    """Offline config validation does not load OpenCV, torch, or the RTMDet runtime."""
    script = """
import sys
import cosmos_curator.next.filters.config
import cosmos_curator.next.recipes.video_cut.config
for name in ("cv2", "torch", "cosmos_curator.models.rtmdet"):
    assert name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-c", script], check=True)  # noqa: S603 - fixed args, our own interpreter
