# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic 3/6 motion, grid phase and clip-boundary qualification."""

import copy
from pathlib import Path
from unittest.mock import Mock

import attrs
import numpy as np
import pytest
from ncore.impl.common.transformations import PoseGraphInterpolator

from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling import contracts, preparation
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.bindings import resolve_runtime
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.config import ResolvedConfig
from tests.cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.conftest import synthetic_rows


def test_dense_motion_axes_and_embedded_time(config: ResolvedConfig, tmp_path: Path) -> None:
    """Body +Y heading is world +Y; derived velocity uses the same producer-reported point."""
    runtime = resolve_runtime(config)
    row = synthetic_rows(tmp_path, count=1)[0]
    motion = preparation.prepare_motion(row, runtime["inputs"])
    assert motion["num_ticks"] == 190
    assert np.allclose(motion["heading"], np.pi / 2)
    assert np.allclose(motion["velocity_xy"][5:25, 0], 0)
    assert np.allclose(motion["velocity_xy"][5:25, 1], 5)
    assert motion["max_pose_gap_ns"] == 0
    plan = preparation.plan_events(motion, runtime["inputs"])
    assert plan.events
    assert not preparation.check_plan(plan, motion["num_ticks"], runtime["inputs"])["errors"]


@pytest.mark.parametrize("field", ["align_timestamps_ns", "sensor_timestamps_ns"])
@pytest.mark.parametrize("offset", [0, -1])
def test_nonincreasing_motion_is_invalid_episode(
    config: ResolvedConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, offset: int
) -> None:
    """Decoded duplicate/reset timestamps retain the recipe's terminal invalid-input boundary."""
    row = synthetic_rows(tmp_path, count=1)[0]
    inputs = resolve_runtime(config)["inputs"]
    ego = next(media for media in row["sensor_media"] if media["sensor_type"] == "egotrajectory")
    trajectory = preparation.read_ego_trajectory(
        Path(ego["media_location"]).read_bytes(),
        **{key: inputs["ego_config"][key] for key in ("topic", "schema_name", "protobuf_mapping", "frame")},
    )
    timestamps = getattr(trajectory, field).copy()
    timestamps[1] = timestamps[0] + offset
    monkeypatch.setattr(
        preparation, "read_ego_trajectory", Mock(return_value=attrs.evolve(trajectory, **{field: timestamps}))
    )
    if field == "sensor_timestamps_ns" and offset == 0:
        # Unselected repeated sensor times were supported before the sensor-reader update.
        assert preparation.prepare_motion(row, inputs)["num_ticks"] == 190
    else:
        with pytest.raises(preparation.EpisodePreparationError, match=f"non-monotonic ego timeline:.*{field}"):
            preparation.prepare_motion(row, inputs)


def test_calibration_metadata_does_not_rebase_motion(
    config: ResolvedConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """World/body labels and a native mounting survive alignment without moving the physical point."""
    row = synthetic_rows(tmp_path, count=1)[0]
    inputs = resolve_runtime(config)["inputs"]
    baseline = preparation.prepare_motion(row, inputs)
    ego = next(media for media in row["sensor_media"] if media["sensor_type"] == "egotrajectory")
    trajectory = preparation.read_ego_trajectory(
        Path(ego["media_location"]).read_bytes(),
        **{key: inputs["ego_config"][key] for key in ("topic", "schema_name", "protobuf_mapping", "frame")},
    )
    assert trajectory.frame == "world_enu"
    assert trajectory.body_frame is None
    assert trajectory.extrinsics is None
    transform = np.eye(4)
    transform[0, 3] = 100
    mounting = PoseGraphInterpolator.Edge("producer_rfu", "rig", transform, timestamps_us=None)
    annotated = attrs.evolve(trajectory, body_frame="producer_rfu", extrinsics=mounting)
    monkeypatch.setattr(preparation, "read_ego_trajectory", Mock(return_value=annotated))
    real_align = preparation.align_ego_trajectory_nearest
    align = Mock(wraps=real_align)
    monkeypatch.setattr(preparation, "align_ego_trajectory_nearest", align)
    observed = preparation.prepare_motion(row, inputs)
    # Inspect the real alignment result as well as the recipe's unchanged motion outputs.
    for key in ("xy", "heading", "velocity_xy", "ticks_ns"):
        np.testing.assert_array_equal(observed[key], baseline[key])
    source, requested = align.call_args.args
    selected = real_align(source, requested, **align.call_args.kwargs)
    assert selected.frame == "world_enu"
    assert selected.body_frame == "producer_rfu"
    assert selected.extrinsics is mounting


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"record_schema_version": 6, "media_contract_version": 10}, "unsupported"),
        ({"timestamp_source": "container_pts"}, "common clock"),
        ({"exclusive_end_ns": 0}, "exclusive_end_ns"),
        ({"exclusive_end_ns": 100_000_000, "row_count": 3}, "two motion ticks"),
        ({"sampling_fps": 0}, "sampling_fps"),
        ({"row_count": 569}, "row_count"),
        ({"sampling_fps": 15, "row_count": 285}, "every 10 Hz phase"),
    ],
)
def test_readiness_rejects_unqualified_metadata(
    config: ResolvedConfig, tmp_path: Path, change: dict, message: str
) -> None:
    """Readiness rejects unqualified clocks, schemas, rates and grids without opening artifacts."""
    row = synthetic_rows(tmp_path, count=1)[0]
    with pytest.raises(ValueError, match=message):
        preparation.validate_row({**row, **change}, resolve_runtime(config)["inputs"])


def test_camera_phase_ties_and_boundary_exclusions(config: ResolvedConfig, tmp_path: Path) -> None:
    """Map actual presentation positions with inclusive tolerance and reject out-of-clip samples."""
    row = synthetic_rows(tmp_path, count=1)[0]
    inputs = resolve_runtime(config)["inputs"]
    mapping = preparation.frame_positions(row, (0, 5, 10), inputs)
    assert mapping["positions"].tolist() == [0, 15, 30]
    assert mapping["source_ns"].tolist() == [0, 500_000_000, 1_000_000_000]
    tied = preparation.frame_positions({**row, "sampling_fps": 75, "row_count": 1425}, (1,), inputs)
    assert tied["positions"].tolist() == [7]
    with pytest.raises(preparation.CameraCoverageError, match="tolerance"):
        preparation.frame_positions(row, (190,), inputs)
    assert preparation.resolved_upper_bound({"min_start_tick": 200, "max_start_tick": None}, 190) == 200


def test_worker_component_mismatch(config: ResolvedConfig) -> None:
    """A qualified worker cannot produce results for a different bound component build."""
    component = copy.deepcopy(contracts.result_contract(resolve_runtime(config))["component"])
    component["source_sha256"] = "f" * 64
    with pytest.raises(RuntimeError, match="component identity"):
        contracts.verify_component(component)
