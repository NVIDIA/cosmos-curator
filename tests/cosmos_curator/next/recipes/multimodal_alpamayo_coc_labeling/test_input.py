# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic 3/6 motion, grid phase and clip-boundary qualification."""

import copy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import attrs
import numpy as np
import pyarrow as pa
import pytest
from foxglove_schemas_protobuf.PoseInFrame_pb2 import PoseInFrame
from google.protobuf import descriptor_pb2
from google.protobuf.descriptor import FileDescriptor
from ncore.impl.common.transformations import PoseGraphInterpolator

from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling import contracts, preparation
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.bindings import resolve_runtime
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.config import ResolvedConfig
from cosmos_curator.next.recipes.multimodal_split import output_index
from cosmos_curator.next.recipes.multimodal_split.output_index import require_episode_index
from cosmos_curator.sensors.containers.mcap.index import McapIndex
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from tests.cosmos_curator.core.sensors.test_utils import McapSample, write_protobuf_mcap
from tests.cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.conftest import synthetic_rows
from tests.cosmos_curator.next.recipes.multimodal_caption.conftest import episode, sensor
from tests.cosmos_curator.next.recipes.multimodal_caption.index_fixtures import sensor_index
from tests.cosmos_curator.sensors.helpers import protobuf_descriptor_set_from_proto, protobuf_message_class


@pytest.mark.parametrize("error_type", [ValueError, pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowIOError])
def test_camera_index_content_keeps_legacy_coc_failure_policy(
    config: ResolvedConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    """Only original ValueError subclasses become CoC episode errors; other failures abort."""
    row = synthetic_rows(tmp_path, count=1)[0]
    failure = error_type("Invalid index content")
    monkeypatch.setattr(output_index, "_read_index", Mock(side_effect=failure))
    expected = preparation.EpisodePreparationError if isinstance(failure, ValueError) else error_type
    with pytest.raises(expected) as caught:
        preparation.read_camera_media(row, resolve_runtime(config)["inputs"])
    if isinstance(failure, ValueError):
        assert caught.value.__cause__ is failure
    else:
        assert caught.value is failure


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


@pytest.mark.parametrize("offset", [0, -1])
def test_nonincreasing_motion_is_invalid_episode(
    config: ResolvedConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offset: int
) -> None:
    """The motion algorithm requires ordered measurement times even when the reader preserves source order."""
    row = synthetic_rows(tmp_path, count=1)[0]
    inputs = resolve_runtime(config)["inputs"]
    read_index = preparation.read_episode_sensor_index

    def nonincreasing(*args: Any, **kwargs: Any) -> tuple[McapIndex, TimeAxis]:  # noqa: ANN401 -- wrap transport signature.
        index, axis = read_index(*args, **kwargs)
        channel = row["sensor_media"][0]["channel_id"]
        stream = index.stream_indexes[channel]
        times = stream.timestamps_ns(axis).copy()
        times[1] = times[0] + offset
        changed = replace(stream, timelines={**stream.timelines, axis.field: times})
        return replace(index, stream_indexes={**index.stream_indexes, channel: changed}), axis

    monkeypatch.setattr(preparation, "read_episode_sensor_index", nonincreasing)
    with pytest.raises(preparation.EpisodePreparationError, match=r"sensor_timestamps_ns.*strictly sorted"):
        preparation.prepare_motion(row, inputs)


def test_calibration_metadata_does_not_rebase_motion(
    config: ResolvedConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """World/body labels and a native mounting survive alignment without moving the physical point."""
    row = synthetic_rows(tmp_path, count=1)[0]
    inputs = resolve_runtime(config)["inputs"]
    baseline = preparation.prepare_motion(row, inputs)
    transform = np.eye(4)
    transform[0, 3] = 100
    mounting = PoseGraphInterpolator.Edge("producer_rfu", "rig", transform, timestamps_us=None)
    decoder_batch = preparation.ProtobufDecoder.batch
    sample = preparation.EgoTrajectorySampler.sample
    selected_batches = []

    def annotated_batch(decoder: Any, *args: Any, **kwargs: Any) -> EgoTrajectory:  # noqa: ANN401 -- decoder spy.
        batch = decoder_batch(decoder, *args, **kwargs)
        return attrs.evolve(batch, body_frame="producer_rfu", extrinsics=mounting)

    def record_sample(sampler: Any, *args: Any, **kwargs: Any) -> EgoTrajectory:  # noqa: ANN401 -- sampler spy.
        batch = sample(sampler, *args, **kwargs)
        selected_batches.append(batch)
        return batch

    monkeypatch.setattr(preparation.ProtobufDecoder, "batch", annotated_batch)
    monkeypatch.setattr(preparation.EgoTrajectorySampler, "sample", record_sample)
    observed = preparation.prepare_motion(row, inputs)
    # Inspect the real alignment result as well as the recipe's unchanged motion outputs.
    for key in ("xy", "heading", "velocity_xy", "ticks_ns"):
        np.testing.assert_array_equal(observed[key], baseline[key])
    (selected,) = selected_batches
    assert selected.frame == "world_enu"
    assert selected.body_frame == "producer_rfu"
    assert selected.extrinsics is mounting


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"record_schema_version": 3, "media_contract_version": 6}, "unsupported"),
        ({"timestamp_clock": ""}, "timestamp_clock"),
        ({"exclusive_end_ns": 0}, "exclusive_end_ns"),
        ({"exclusive_end_ns": 100_000_000, "row_count": 3}, "two motion ticks"),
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

    index = require_episode_index(row, "front")
    provenance = index.provenance.set_column(
        index.provenance.schema.get_field_index("source_timestamps_ns"),
        index.provenance.schema.field("source_timestamps_ns"),
        pa.array([[0, 90_000_000, 110_000_000]], type=index.provenance.schema.field("source_timestamps_ns").type),
    )
    tied = preparation.frame_positions(row, (1,), inputs, camera_index=replace(index, provenance=provenance))
    assert tied["positions"].tolist() == [1]
    exact_boundary = {**inputs, "max_frame_delta_ns": 10_000_000}
    assert preparation.frame_positions(row, (1,), exact_boundary, camera_index=replace(index, provenance=provenance))[
        "positions"
    ].tolist() == [1]
    with pytest.raises(preparation.CameraCoverageError, match="tolerance"):
        preparation.frame_positions(
            row,
            (1,),
            {**inputs, "max_frame_delta_ns": 9_999_999},
            camera_index=replace(index, provenance=provenance),
        )
    with pytest.raises(preparation.CameraCoverageError, match="tolerance"):
        preparation.frame_positions(row, (190,), inputs)
    assert preparation.resolved_upper_bound({"min_start_tick": 200, "max_start_tick": None}, 190) == 200


def test_worker_component_mismatch(config: ResolvedConfig) -> None:
    """A qualified worker cannot produce results for a different bound component build."""
    component = copy.deepcopy(contracts.result_contract(resolve_runtime(config))["component"])
    component["source_sha256"] = "f" * 64
    with pytest.raises(RuntimeError, match="component identity"):
        contracts.verify_component(component)


@pytest.mark.parametrize(
    "schema_name", ["foxglove.PoseInFrame", "cosmos_curator.sensors.egotrajectory.v1.EgotrajectorySample"]
)
def test_indexed_measurements_and_explicit_mapping_drive_motion(
    config: ResolvedConfig, tmp_path: Path, schema_name: str
) -> None:
    """Both public schemas select by mapped sensor times while decreasing recorder times have no effect."""
    descriptor_set = descriptor_pb2.FileDescriptorSet()
    if schema_name == "foxglove.PoseInFrame":
        added = set()

        def add(descriptor: FileDescriptor) -> None:
            if descriptor.name not in added:
                for dependency in descriptor.dependencies:
                    add(dependency)
                descriptor.CopyToProto(descriptor_set.file.add())
                added.add(descriptor.name)

        add(PoseInFrame.DESCRIPTOR.file)
        message_class = PoseInFrame
    else:
        descriptor_set = protobuf_descriptor_set_from_proto(
            Path(__file__).parents[5] / "cosmos_curator/sensors/schemas/egotrajectory.proto"
        )
        message_class = protobuf_message_class(descriptor_set, schema_name)
    source_origin = 10_000_000_000
    samples = []
    for tick in range(200):
        message = message_class()
        sensor_ns = source_origin + tick * 10_000_000
        if schema_name == "foxglove.PoseInFrame":
            message.timestamp.seconds, message.timestamp.nanos = divmod(sensor_ns, 1_000_000_000)
            message.pose.position.y, message.pose.orientation.w = tick * 0.05, 1.0
        else:
            message.sensor_timestamp_ns = sensor_ns
            message.position_m.extend([0, tick * 0.05, 0])
            message.orientation_xyzw.extend([0, 0, 0, 1])
            message.pose_valid = True
        samples.append(McapSample(log_time_ns=1_000_000_000 - tick, data=message.SerializeToString()))
    path = tmp_path / "native.mcap"
    write_protobuf_mcap(
        path,
        samples,
        topic="/ego",
        schema_name=schema_name,
        schema_data=descriptor_set.SerializeToString(),
        library="indexed clock regression",
    )
    descriptor = {
        **sensor(),
        "media_location": str(path),
        "media_size_bytes": path.stat().st_size,
        "media_sha256": sha256(path.read_bytes()).hexdigest(),
        **sensor_index(path, mapping=schema_name, clock="gps_reference"),
    }
    row = episode(0, sensor_media=[descriptor], exclusive_end_ns=2_000_000_000)
    declared = config.model_dump()
    declared["context"]["ego"]["protobuf_mapping"] = schema_name
    inputs = resolve_runtime(ResolvedConfig.resolve_data(declared))["inputs"]
    with pytest.raises(preparation.EpisodePreparationError, match="explicit clock mapping"):
        preparation.prepare_motion(row, inputs)
    declared["context"]["ego"]["clock_mapping"] = "to_episode"
    declared["clock_mappings"] = {
        "to_episode": {
            "kind": "paired_values",
            "source_clock": "gps_reference",
            "target_clock": "test_clock",
            "source_timestamps_ns": [source_origin, source_origin + 2_000_000_000],
            "target_timestamps_ns": [0, 2_000_000_000],
        }
    }
    inputs = resolve_runtime(ResolvedConfig.resolve_data(declared))["inputs"]
    motion = preparation.prepare_motion(row, inputs)
    assert motion["num_ticks"] == 20
    np.testing.assert_allclose(motion["xy"][:, 1], np.arange(20) * 0.5)
    np.testing.assert_allclose(motion["velocity_xy"][:, 1], 5.0)
    assert motion["max_pose_gap_ns"] == 0
