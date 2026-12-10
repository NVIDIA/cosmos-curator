# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused synthetic contract tests for deterministic Ego caption context."""

import json
import math
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from foxglove_schemas_protobuf.PoseInFrame_pb2 import PoseInFrame
from google.protobuf import descriptor_pb2
from google.protobuf.descriptor import FileDescriptor

from cosmos_curator.next.legacy.caption_fragment_recovery.bindings import (
    CaptionPublicationBindings,
    CaptionResultBindings,
    CaptionRunBindings,
)
from cosmos_curator.next.legacy.caption_fragment_recovery.inference import caption_request
from cosmos_curator.next.recipes.multimodal_caption import ego_context, ego_context_adapter, pipeline
from cosmos_curator.next.recipes.multimodal_caption.config import ResolvedMultimodalCaptionConfig
from cosmos_curator.next.recipes.multimodal_caption.contracts import (
    EGO_CONTEXT_MAX_NEAREST_POSE_DELTA_NS,
    build_terminal_result_row,
    caption_contract_digest,
    caption_inference_bindings,
    resolve_context_definition,
    resolve_ego_identity,
    resolve_model,
    result_field_names,
    result_fields,
    staged_result_schema,
)
from cosmos_curator.next.recipes.multimodal_caption.ego_context import (
    EgoContextBuilder,
    EgoTrajectoryContextPolicy,
    build_ego_trajectory_absolute_poses,
    build_ego_trajectory_absolute_poses_with_relative_motion,
    build_ego_trajectory_summary,
)
from cosmos_curator.next.recipes.multimodal_caption.ego_context_adapter import append_ego_context_batch
from cosmos_curator.next.recipes.video_caption.inference import (
    ItemMediaError,
    canonicalize_llm_batch,
    caption_llm_postprocess,
    caption_llm_preprocess,
    fetch_media_batch,
)
from cosmos_curator.next.utils.media_reader import MediaSystemicError
from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.exceptions import AlignmentError, AlignmentFailureReason
from tests.cosmos_curator.core.sensors.test_utils import McapSample, write_protobuf_mcap

_SCHEMA_NAME = "foxglove.PoseInFrame"
_TOPIC = "/ego"
_FRAME = "world"


@pytest.fixture(autouse=True)
def supplied_index_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate adapter error translation; standalone index validation has separate real-artifact tests."""
    monkeypatch.setattr(
        ego_context_adapter,
        "read_episode_sensor_index",
        lambda *_args, **_kwargs: (None, TimeAxis("sensor_timestamp_ns", "test_clock")),
    )


_MAPPING = {
    "fields": {
        "sensor_timestamp_ns": {"from": "timestamp", "type": "protobuf_timestamp"},
        "position_m": {
            "group": ["pose.position.x", "pose.position.y", "pose.position.z"],
            "type": "float",
        },
        "orientation_xyzw": {
            "group": [
                "pose.orientation.x",
                "pose.orientation.y",
                "pose.orientation.z",
                "pose.orientation.w",
            ],
            "type": "float",
        },
        "pose_valid": {"default": True},
    }
}


def _descriptor_set() -> bytes:
    descriptor_set = descriptor_pb2.FileDescriptorSet()
    added: set[str] = set()

    def add(descriptor: FileDescriptor) -> None:
        if descriptor.name in added:
            return
        for dependency in descriptor.dependencies:
            add(dependency)
        descriptor.CopyToProto(descriptor_set.file.add())
        added.add(descriptor.name)

    add(PoseInFrame.DESCRIPTOR.file)
    return descriptor_set.SerializeToString()


def _payload(timestamp_ns: int, position_x: float) -> bytes:
    message = PoseInFrame(frame_id="ignored")
    message.timestamp.seconds = timestamp_ns // 1_000_000_000
    message.timestamp.nanos = timestamp_ns % 1_000_000_000
    message.pose.position.x = position_x
    message.pose.orientation.w = 1.0
    return bytes(message.SerializeToString())


def _mcap(tmp_path: Path, samples: list[tuple[int, int, float]]) -> bytes:
    path = tmp_path / f"trajectory-{len(list(tmp_path.iterdir()))}.mcap"
    write_protobuf_mcap(
        path,
        [
            McapSample(log_time_ns=log_time, data=_payload(timestamp, position))
            for log_time, timestamp, position in samples
        ],
        topic=_TOPIC,
        schema_name=_SCHEMA_NAME,
        schema_data=_descriptor_set(),
        library="synthetic multimodal caption test",
    )
    return path.read_bytes()


def _motion_mcap(
    tmp_path: Path, positions: list[tuple[float, float, float]], quaternions: list[tuple[float, float, float, float]]
) -> bytes:
    messages = []
    for index, (position, orientation) in enumerate(zip(positions, quaternions, strict=True)):
        message = PoseInFrame(frame_id="ignored")
        message.timestamp.nanos = 90 + index * 50
        message.pose.position.x, message.pose.position.y, message.pose.position.z = position
        (
            message.pose.orientation.x,
            message.pose.orientation.y,
            message.pose.orientation.z,
            message.pose.orientation.w,
        ) = orientation
        messages.append(McapSample(log_time_ns=90 + index * 50, data=message.SerializeToString()))
    path = tmp_path / "motion.mcap"
    write_protobuf_mcap(
        path, messages, topic=_TOPIC, schema_name=_SCHEMA_NAME, schema_data=_descriptor_set(), library="synthetic"
    )
    return path.read_bytes()


def _motion_context(payload: bytes, count: int, *, combined: bool = True) -> tuple[bytes, str]:
    builder = (
        build_ego_trajectory_absolute_poses_with_relative_motion if combined else build_ego_trajectory_absolute_poses
    )
    return builder(
        payload,
        episode_start_ns=100,
        exclusive_end_ns=100 + count * 50,
        topic=_TOPIC,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        frame=_FRAME,
        policy=EgoTrajectoryContextPolicy(
            clock="test_clock", representation_version=1, cadence_period_ns=50, max_delta_ns=20
        ),
    )


def test_combined_halo_origin_preserves_absolute_payload_and_native_summary(tmp_path: Path) -> None:
    """Removing only the additive blocks reproduces the complete incumbent bytes."""
    payload = _mcap(tmp_path, [(900, 90, 9.0), (1_400, 140, 14.0), (1_900, 190, 20.0)])
    context_bytes, digest = _motion_context(payload, 3)
    context = json.loads(context_bytes)
    motions = [sample.pop("relative_motion") for sample in context["samples"]]
    assert motions == [
        {"forward_m": 0.0, "left_m": 0.0, "up_m": 0.0, "heading_change_deg": 0.0},
        {"forward_m": 0.0, "left_m": -5.0, "up_m": 0.0, "heading_change_deg": 0.0},
        {"forward_m": 0.0, "left_m": -11.0, "up_m": 0.0, "heading_change_deg": 0.0},
    ]
    assert context["summary"] == {
        "duration_ns": 150,
        "recorded_pose_count": 2,
        "path_length_m": 6.0,
        "net_displacement_m": 6.0,
    }
    absolute_bytes, _ = _motion_context(payload, 3, combined=False)
    stripped_bytes = json.dumps(context, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    assert stripped_bytes == absolute_bytes
    assert digest == sha256(context_bytes).hexdigest()
    assert b"-0.0" not in context_bytes


def test_motion_uses_initial_horizontal_axes_and_wrapped_attitude_heading(tmp_path: Path) -> None:
    """Turn offsets return toward zero; displacement can be negative; quaternion signs are immaterial."""
    angles = [90.0, 120.0, 90.0, 270.0, 269.99]
    quaternions = [(0.0, 0.0, math.sin(math.radians(a) / 2), math.cos(math.radians(a) / 2)) for a in angles]
    quaternions[2] = tuple(-v for v in quaternions[2])
    positions = [(10.0, 20.0, 30.0), (8.0, 19.0, 31.23456), (10.0, 20.0, 30.0), (11.0, 20.0, 30.0), (11.0, 20.0, 30.0)]
    payload = _motion_mcap(tmp_path, positions, quaternions)
    context_bytes, _ = _motion_context(payload, len(positions))
    context = json.loads(context_bytes)
    motions = [sample["relative_motion"] for sample in context["samples"]]
    assert motions[1] == {"forward_m": 2.0, "left_m": 1.0, "up_m": 1.235, "heading_change_deg": 30.0}
    assert motions[2] == motions[0]
    assert motions[3] == {"forward_m": -1.0, "left_m": 0.0, "up_m": 0.0, "heading_change_deg": -180.0}
    assert motions[4]["heading_change_deg"] == -180.0
    assert context["samples"][2]["orientation_xyzw"] == list(quaternions[2])


def test_tilt_and_standstill_heading_do_not_rotate_enu_up(tmp_path: Path) -> None:
    """Pitch changes horizontal normalization, while heading at a fixed position comes from attitude."""
    half_pitch = math.radians(60.0) / 2
    payload = _motion_mcap(
        tmp_path,
        [(0.0, 0.0, 0.0), (1.0, 2.0, 3.0), (1.0, 2.0, 3.0)],
        [
            (math.sin(half_pitch), 0.0, 0.0, math.cos(half_pitch)),
            (0.0, 0.0, 0.0, 1.0),
            (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)),
        ],
    )
    context_bytes, _ = _motion_context(payload, 3)
    samples = json.loads(context_bytes)["samples"]
    assert samples[1]["relative_motion"] == {"forward_m": 2.0, "left_m": -1.0, "up_m": 3.0, "heading_change_deg": 0.0}
    assert samples[2]["relative_motion"] == {"forward_m": 2.0, "left_m": -1.0, "up_m": 3.0, "heading_change_deg": 90.0}


@pytest.mark.parametrize(
    ("bad_orientation", "expected_message"),
    [
        pytest.param(
            (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)),
            "Relative motion requires a defined horizontal body-forward heading",
            id="vertical",
        ),
        pytest.param((0.0, 0.0, 0.0, 0.0), "Failed to decode Ego trajectory (ValueError)", id="zero"),
        pytest.param((math.nan, 0.0, 0.0, 1.0), "Failed to decode Ego trajectory (ValueError)", id="nan"),
    ],
)
def test_combined_invalid_heading_is_safe_adapter_item_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_orientation: tuple[float, float, float, float],
    expected_message: str,
) -> None:
    """Undefined projection or invalid source orientation fails only its episode, without source values."""
    payload = _motion_mcap(tmp_path, [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)], [(0.0, 0.0, 0.0, 1.0), bad_orientation])
    monkeypatch.setattr(ego_context_adapter, "read_and_validate_media", lambda *_args, **_kwargs: payload)
    result = append_ego_context_batch(
        _adapter_batch(start_ns=100, exclusive_end_ns=200),
        storage_profile="default",
        attempts=1,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        topic=_TOPIC,
        frame=_FRAME,
        policy=EgoTrajectoryContextPolicy(
            clock="test_clock", representation_version=1, cadence_period_ns=50, max_delta_ns=20
        ),
        prompt_template="{ego_trajectory_context}",
        build_context=build_ego_trajectory_absolute_poses_with_relative_motion,
    ).to_pylist()[0]
    assert result["download_error_type"] == "ValueError"
    assert result["download_error_message"] == expected_message
    assert result["context_digest"] is None
    assert result["rendered_prompt"] is None


def test_context_bytes_pin_summary_grid_halo_and_digest(tmp_path: Path) -> None:
    """Measurement times drive qualification; unrelated recorder times leave pinned bytes unchanged."""
    mapping = pipeline._load_ego_mapping()
    payload = _mcap(tmp_path, [(900, 90, 9.0), (1_400, 140, 14.0), (2_000, 200, 20.0), (2_600, 260, 26.0)])
    context_bytes, digest = build_ego_trajectory_absolute_poses(
        payload,
        episode_start_ns=100,
        exclusive_end_ns=250,
        topic=_TOPIC,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=mapping,
        frame=_FRAME,
        policy=EgoTrajectoryContextPolicy(
            clock="test_clock", representation_version=1, cadence_period_ns=50, max_delta_ns=60
        ),
    )

    expected = (
        b'{"frame":"world","representation_version":1,"samples":['
        b'{"orientation_xyzw":[0.0,0.0,0.0,1.0],"position_m":[9.0,0.0,0.0],'
        b'"relative_time_ns":0,"requested_align_timestamp_ns":100},'
        b'{"orientation_xyzw":[0.0,0.0,0.0,1.0],"position_m":[14.0,0.0,0.0],'
        b'"relative_time_ns":50,"requested_align_timestamp_ns":150},'
        b'{"orientation_xyzw":[0.0,0.0,0.0,1.0],"position_m":[20.0,0.0,0.0],'
        b'"relative_time_ns":100,"requested_align_timestamp_ns":200}],'
        b'"summary":{"duration_ns":150,"net_displacement_m":6.0,"path_length_m":6.0,'
        b'"recorded_pose_count":2}}'
    )
    assert context_bytes == expected
    assert len(context_bytes) == 526
    assert (
        digest == sha256(expected).hexdigest() == ("fc77a63292dd2b6dadcd9197069c28107a8388aff0710d47001c25bdb0ed4385")
    )

    summary_bytes, summary_digest = build_ego_trajectory_summary(
        payload,
        episode_start_ns=100,
        exclusive_end_ns=250,
        topic=_TOPIC,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=mapping,
        frame=_FRAME,
        policy=EgoTrajectoryContextPolicy(
            clock="test_clock", representation_version=1, cadence_period_ns=50, max_delta_ns=60
        ),
    )
    expected_summary = (
        b'{"frame":"world","representation_version":1,"summary":{"duration_ns":150,'
        b'"net_displacement_m":6.0,"path_length_m":6.0,"recorded_pose_count":2}}'
    )
    absolute_without_samples = json.loads(expected)
    del absolute_without_samples["samples"]
    assert summary_bytes == json.dumps(
        absolute_without_samples,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    assert summary_bytes == expected_summary
    assert len(summary_bytes) == 143
    assert summary_digest == "fd72ee8606ad1c536e45aab0db825ff1b8408488319a2b2de0ad2a1920ea1c19"


@pytest.mark.parametrize(
    "builder",
    [
        build_ego_trajectory_absolute_poses,
        build_ego_trajectory_summary,
        build_ego_trajectory_absolute_poses_with_relative_motion,
    ],
)
def test_context_uses_measurement_order_and_ignores_recorder_times(tmp_path: Path, builder: EgoContextBuilder) -> None:
    """Recorder order cannot select poses or conceal an unordered measurement timeline."""
    samples = [(1_900, 90, 9.0), (900, 140, 14.0), (1_400, 190, 20.0)]
    ordered = _mcap(tmp_path, samples)
    changed_log_times = _mcap(
        tmp_path, [(100 + index, sensor, position) for index, (_, sensor, position) in enumerate(samples)]
    )
    shuffled = _mcap(tmp_path, [samples[2], samples[0], samples[1]])
    kwargs = {
        "episode_start_ns": 100,
        "exclusive_end_ns": 250,
        "topic": _TOPIC,
        "schema_name": _SCHEMA_NAME,
        "protobuf_mapping": _MAPPING,
        "frame": _FRAME,
        "policy": EgoTrajectoryContextPolicy(
            clock="test_clock", representation_version=1, cadence_period_ns=50, max_delta_ns=60
        ),
    }
    assert builder(changed_log_times, **kwargs) == builder(ordered, **kwargs)
    with pytest.raises(ValueError, match="Failed to decode Ego trajectory"):
        builder(shuffled, **kwargs)


def test_context_does_not_substitute_recorder_times_for_measurement_times(tmp_path: Path) -> None:
    """The former divergent-clock fixture requires an explicit conversion before captioning."""
    payload = _mcap(tmp_path, [(90, 900, 9.0), (140, 1_400, 14.0), (200, 2_000, 20.0)])
    with pytest.raises(ValueError, match="at least one recorded in-span pose"):
        build_ego_trajectory_absolute_poses(
            payload,
            episode_start_ns=100,
            exclusive_end_ns=250,
            topic=_TOPIC,
            schema_name=_SCHEMA_NAME,
            protobuf_mapping=pipeline._load_ego_mapping(),
            frame=_FRAME,
            policy=EgoTrajectoryContextPolicy(
                clock="test_clock", representation_version=1, cadence_period_ns=50, max_delta_ns=60
            ),
        )


@pytest.mark.parametrize("bad_schema", [False, True])
def test_empty_topic_still_validates_its_embedded_descriptor(tmp_path: Path, bad_schema: bool) -> None:  # noqa: FBT001
    """An empty topic with an invalid descriptor must fail decoding, rather than qualify as empty data."""
    path = tmp_path / "empty.mcap"
    write_protobuf_mcap(
        path, [], topic=_TOPIC, schema_name=_SCHEMA_NAME, schema_data=b"invalid" if bad_schema else _descriptor_set()
    )
    expected = "Failed to decode Ego trajectory" if bad_schema else "at least one recorded in-span pose"
    with pytest.raises(ValueError, match=expected) as error:
        build_ego_trajectory_absolute_poses(
            path.read_bytes(),
            topic=_TOPIC,
            schema_name=_SCHEMA_NAME,
            protobuf_mapping=_MAPPING,
            frame=_FRAME,
            episode_start_ns=0,
            exclusive_end_ns=1,
            policy=EgoTrajectoryContextPolicy(
                clock="test_clock", representation_version=1, cadence_period_ns=1, max_delta_ns=1
            ),
        )
    if bad_schema:
        assert "invalid protobuf schema" in str(error.value.__cause__)


@pytest.mark.parametrize(("topic", "schema_name"), [("/missing", _SCHEMA_NAME), (_TOPIC, "wrong.Pose")])
def test_context_rejects_missing_topic_or_unexpected_schema(tmp_path: Path, topic: str, schema_name: str) -> None:
    """Decoding keeps the caller's exact topic and schema requirement and sanitizes failures."""
    with pytest.raises(ValueError, match=r"^Failed to decode Ego trajectory \(ValueError\)$"):
        build_ego_trajectory_absolute_poses(
            _mcap(tmp_path, [(100, 1_000, 1.0)]),
            episode_start_ns=100,
            exclusive_end_ns=200,
            topic=topic,
            schema_name=schema_name,
            protobuf_mapping=_MAPPING,
            frame=_FRAME,
            policy=EgoTrajectoryContextPolicy(
                clock="test_clock", representation_version=1, cadence_period_ns=50, max_delta_ns=60
            ),
        )


@pytest.mark.parametrize("extrapolation_ns", [0, 100])
def test_clock_mapping_cannot_hide_an_invalid_pose(tmp_path: Path, extrapolation_ns: int) -> None:
    """Unmappable rows fail coverage; permitted extrapolation retains them for validity checks."""
    payload = _mcap(tmp_path, [(1, 0, 0.0), (2, 100, 1.0), (3, 150, 1.0)])
    protobuf_mapping = {
        "fields": {
            **_MAPPING["fields"],
            "pose_valid": {"from": "pose.position.x", "type": "bool", "valid_when": {"equals": 1.0}},
        }
    }
    mapping = ClockMap(
        "device", "test_clock", np.array([100, 150]), np.array([1000, 1050]), max_extrapolation_ns=extrapolation_ns
    )
    expected = "pose_valid=true" if extrapolation_ns else "Failed to decode Ego trajectory"
    with pytest.raises(ValueError, match=expected):
        build_ego_trajectory_absolute_poses(
            payload,
            episode_start_ns=1000,
            exclusive_end_ns=1051,
            topic=_TOPIC,
            schema_name=_SCHEMA_NAME,
            protobuf_mapping=protobuf_mapping,
            frame=_FRAME,
            policy=EgoTrajectoryContextPolicy(
                clock="test_clock", representation_version=1, cadence_period_ns=50, max_delta_ns=20
            ),
            clock_mapping=mapping,
        )


def test_context_rejects_invalid_pose_and_maximum_delta(tmp_path: Path) -> None:
    """V1 rejects incompatible validity and unsupported grid requests."""
    mapping = {
        "fields": {
            **_MAPPING["fields"],
            "pose_valid": {"from": "pose.position.x", "type": "bool", "valid_when": {"equals": 1.0}},
        }
    }
    with pytest.raises(ValueError, match="pose_valid=true"):
        build_ego_trajectory_absolute_poses(
            _mcap(tmp_path, [(90, 900, 0.0), (140, 1_400, 1.0)]),
            episode_start_ns=100,
            exclusive_end_ns=200,
            topic=_TOPIC,
            schema_name=_SCHEMA_NAME,
            protobuf_mapping=mapping,
            frame=_FRAME,
            policy=EgoTrajectoryContextPolicy(
                clock="test_clock", representation_version=1, cadence_period_ns=50, max_delta_ns=60
            ),
        )

    payload = _mcap(tmp_path, [(1_000, 100, 1.0)])
    with pytest.raises(AlignmentError, match="max_delta_ns=10 exceeded"):
        build_ego_trajectory_absolute_poses(
            payload,
            episode_start_ns=100,
            exclusive_end_ns=200,
            topic=_TOPIC,
            schema_name=_SCHEMA_NAME,
            protobuf_mapping=_MAPPING,
            frame=_FRAME,
            policy=EgoTrajectoryContextPolicy(
                clock="test_clock", representation_version=1, cadence_period_ns=50, max_delta_ns=10
            ),
        )
    with pytest.raises(AlignmentError, match="max_delta_ns=10 exceeded"):
        build_ego_trajectory_summary(
            payload,
            episode_start_ns=100,
            exclusive_end_ns=200,
            topic=_TOPIC,
            schema_name=_SCHEMA_NAME,
            protobuf_mapping=_MAPPING,
            frame=_FRAME,
            policy=EgoTrajectoryContextPolicy(
                clock="test_clock", representation_version=1, cadence_period_ns=50, max_delta_ns=10
            ),
        )


@pytest.mark.parametrize(
    "build_context",
    [build_ego_trajectory_absolute_poses, build_ego_trajectory_summary],
)
def test_nearest_pose_delta_is_inclusive_at_twenty_milliseconds(
    tmp_path: Path,
    build_context: EgoContextBuilder,
) -> None:
    """Exactly 20 ms qualifies, while one nanosecond beyond it is an alignment item error."""
    passing_payload = _mcap(tmp_path, [(1, 20_000_000, 1.0)])
    build_context(
        passing_payload,
        episode_start_ns=0,
        exclusive_end_ns=20_000_001,
        topic=_TOPIC,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        frame=_FRAME,
        policy=EgoTrajectoryContextPolicy(
            clock="test_clock",
            representation_version=1,
            cadence_period_ns=50_000_000,
            max_delta_ns=EGO_CONTEXT_MAX_NEAREST_POSE_DELTA_NS,
        ),
    )

    failing_payload = _mcap(tmp_path, [(1, 20_000_001, 1.0)])
    with pytest.raises(AlignmentError, match="max_delta_ns=20000000 exceeded"):
        build_context(
            failing_payload,
            episode_start_ns=0,
            exclusive_end_ns=20_000_002,
            topic=_TOPIC,
            schema_name=_SCHEMA_NAME,
            protobuf_mapping=_MAPPING,
            frame=_FRAME,
            policy=EgoTrajectoryContextPolicy(
                clock="test_clock",
                representation_version=1,
                cadence_period_ns=50_000_000,
                max_delta_ns=EGO_CONTEXT_MAX_NEAREST_POSE_DELTA_NS,
            ),
        )


def test_maximum_duration_has_twenty_samples_and_pinned_size(tmp_path: Path) -> None:
    """The fixed cadence alone bounds a ten-second episode to 20 samples."""
    samples = [(index * 500_000_000, index * 500_000_000 + 1, float(index)) for index in range(20)]
    context_bytes, _ = build_ego_trajectory_absolute_poses(
        _mcap(tmp_path, samples),
        episode_start_ns=0,
        exclusive_end_ns=10_000_000_000,
        topic=_TOPIC,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        frame=_FRAME,
        policy=EgoTrajectoryContextPolicy(
            clock="test_clock",
            representation_version=1,
            cadence_period_ns=500_000_000,
            max_delta_ns=EGO_CONTEXT_MAX_NEAREST_POSE_DELTA_NS,
        ),
    )
    assert context_bytes.count(b"requested_align_timestamp_ns") == 20
    assert len(context_bytes) == 2_916


def _adapter_batch(
    *,
    start_ns: int = 0,
    exclusive_end_ns: int = 10,
    media_location: str = "/ego.mcap",
    media_size_bytes: int = 1,
    media_sha256: str = "a" * 64,
) -> pa.Table:
    return pa.Table.from_pylist(
        [
            {
                "episode": {
                    "timestamp_clock": "test_clock",
                    "sensor_media": [
                        {
                            "sensor_key": "ego",
                            "sensor_type": "egotrajectory",
                            "media_location": media_location,
                            "channel_id": 1,
                        }
                    ],
                },
                "episode_id": "episode",
                "start_ns": start_ns,
                "exclusive_end_ns": exclusive_end_ns,
                "ego_sensor_key": "ego",
                "ego_media_location": media_location,
                "ego_media_size_bytes": media_size_bytes,
                "ego_media_sha256": media_sha256,
                "video_data_url": "data:video/mp4;base64,AAAA",
                "download_error_type": None,
                "download_error_message": None,
            }
        ],
        schema=pa.schema(
            [
                pa.field(
                    "episode",
                    pa.struct(
                        [
                            pa.field("timestamp_clock", pa.string()),
                            pa.field(
                                "sensor_media",
                                pa.list_(
                                    pa.struct(
                                        [
                                            pa.field("sensor_key", pa.string()),
                                            pa.field("sensor_type", pa.string()),
                                            pa.field("media_location", pa.string()),
                                            pa.field("channel_id", pa.int64()),
                                        ]
                                    )
                                ),
                            ),
                        ]
                    ),
                ),
                pa.field("episode_id", pa.string(), nullable=False),
                pa.field("start_ns", pa.int64(), nullable=False),
                pa.field("exclusive_end_ns", pa.int64(), nullable=False),
                pa.field("ego_sensor_key", pa.string(), nullable=False),
                pa.field("ego_media_location", pa.large_string(), nullable=False),
                pa.field("ego_media_size_bytes", pa.int64(), nullable=False),
                pa.field("ego_media_sha256", pa.string(), nullable=False),
                pa.field("video_data_url", pa.large_string()),
                pa.field("download_error_type", pa.string()),
                pa.field("download_error_message", pa.large_string()),
            ]
        ),
    )


@pytest.mark.parametrize(
    "error",
    [
        ItemMediaError("missing"),
        AlignmentError(AlignmentFailureReason.EGO_TRAJECTORY_MAX_DELTA_EXCEEDED, "unsupported"),
        TypeError("decode type"),
    ],
)
def test_adapter_translates_deterministic_item_errors(
    error: Exception,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expected item/decode/alignment failures reuse the inference-error columns."""
    build_context = build_ego_trajectory_absolute_poses
    if isinstance(error, ItemMediaError):
        monkeypatch.setattr(
            ego_context_adapter,
            "read_and_validate_media",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(error),
        )
    else:
        monkeypatch.setattr(ego_context_adapter, "read_and_validate_media", lambda *_args, **_kwargs: b"unused")

        def raise_error(*_args: object, **_kwargs: object) -> tuple[bytes, str]:
            raise error

        build_context = raise_error
    result = append_ego_context_batch(
        _adapter_batch(),
        storage_profile="default",
        attempts=1,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        topic=_TOPIC,
        frame=_FRAME,
        policy=EgoTrajectoryContextPolicy(
            clock="test_clock", representation_version=1, cadence_period_ns=5, max_delta_ns=5
        ),
        prompt_template="context={ego_trajectory_context}",
        build_context=build_context,
    ).to_pylist()[0]
    assert result["download_error_type"] == type(error).__name__
    assert result["rendered_prompt"] is None
    assert result["context_digest"] is None


def test_adapter_translates_duplicate_alignment_timestamps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caption builder's strict-order ValueError becomes one item terminal error."""
    payload = _mcap(tmp_path, [(1_000, 100, 1.0), (2_000, 100, 2.0)])
    batch = _adapter_batch()
    batch = batch.set_column(
        batch.schema.get_field_index("ego_media_size_bytes"),
        "ego_media_size_bytes",
        pa.array([len(payload)], type=pa.int64()),
    ).set_column(
        batch.schema.get_field_index("ego_media_sha256"),
        "ego_media_sha256",
        pa.array([sha256(payload).hexdigest()], type=pa.string()),
    )
    monkeypatch.setattr(ego_context_adapter, "read_and_validate_media", lambda *_args, **_kwargs: payload)

    result = append_ego_context_batch(
        batch,
        storage_profile="default",
        attempts=1,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        topic=_TOPIC,
        frame=_FRAME,
        policy=EgoTrajectoryContextPolicy(
            clock="test_clock", representation_version=1, cadence_period_ns=5, max_delta_ns=5
        ),
        prompt_template="context={ego_trajectory_context}",
        build_context=build_ego_trajectory_absolute_poses,
    ).to_pylist()[0]

    assert result["download_error_type"] == "ValueError"
    assert result["download_error_message"] == "Failed to decode Ego trajectory (ValueError)"
    assert result["rendered_prompt"] is None
    assert result["context_digest"] is None


def test_adapter_skips_prior_camera_failure_and_propagates_shared_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Camera item failures skip Ego reads, while shared storage still fails Phase A."""
    batch = _adapter_batch()
    failed = batch.set_column(
        batch.schema.get_field_index("download_error_type"),
        "download_error_type",
        pa.array(["ItemMediaError"]),
    )
    monkeypatch.setattr(
        ego_context_adapter,
        "read_and_validate_media",
        lambda *_args, **_kwargs: pytest.fail("a failed camera must not read Ego media"),
    )
    skipped = append_ego_context_batch(
        failed,
        storage_profile="default",
        attempts=1,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        topic=_TOPIC,
        frame=_FRAME,
        policy=EgoTrajectoryContextPolicy(
            clock="test_clock", representation_version=1, cadence_period_ns=5, max_delta_ns=5
        ),
        prompt_template="context={ego_trajectory_context}",
        build_context=build_ego_trajectory_absolute_poses,
    )
    assert skipped.select(["rendered_prompt", "context_digest"]).to_pylist() == [
        {"rendered_prompt": None, "context_digest": None}
    ]

    monkeypatch.setattr(
        ego_context_adapter,
        "read_and_validate_media",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(MediaSystemicError("credentials")),
    )
    with pytest.raises(MediaSystemicError, match="credentials"):
        append_ego_context_batch(
            batch,
            storage_profile="default",
            attempts=1,
            schema_name=_SCHEMA_NAME,
            protobuf_mapping=_MAPPING,
            topic=_TOPIC,
            frame=_FRAME,
            policy=EgoTrajectoryContextPolicy(
                clock="test_clock", representation_version=1, cadence_period_ns=5, max_delta_ns=5
            ),
            prompt_template="context={ego_trajectory_context}",
            build_context=build_ego_trajectory_absolute_poses,
        )


@pytest.mark.parametrize("shared_mcap", [False, True], ids=["single-sensor", "shared-mcap"])
def test_adapter_success_preserves_camera_buffer_and_exact_prompt(tmp_path: Path, *, shared_mcap: bool) -> None:
    """The real adapter path reads, validates, decodes, renders, and preserves camera Arrow storage."""
    payload = _mcap(tmp_path, [(900, 90, 9.0), (1_400, 140, 14.0), (2_000, 200, 20.0), (2_600, 260, 26.0)])
    media_path = tmp_path / "adapter-success.mcap"
    media_path.write_bytes(payload)
    policy = EgoTrajectoryContextPolicy(
        clock="test_clock", representation_version=1, cadence_period_ns=50, max_delta_ns=60
    )
    prompt_template = "before {unrelated}\n{ego_trajectory_context}\nafter"
    batch = _adapter_batch(
        start_ns=100,
        exclusive_end_ns=250,
        media_location=str(media_path),
        media_size_bytes=len(payload),
        media_sha256=sha256(payload).hexdigest(),
    )
    if shared_mcap:
        rows = batch.to_pylist()
        descriptor = rows[0]["episode"]["sensor_media"][0]
        rows[0]["episode"]["sensor_media"] = [
            {**descriptor, "sensor_key": "imu", "sensor_type": "imu", "channel_id": 2},
            {**descriptor, "sensor_type": "imu", "channel_id": 3},
            {**descriptor, "sensor_key": "other_ego", "channel_id": 4},
            descriptor,
        ]
        batch = pa.Table.from_pylist(rows, schema=batch.schema)
    expected_context, expected_digest = build_ego_trajectory_absolute_poses(
        payload,
        episode_start_ns=100,
        exclusive_end_ns=250,
        topic=_TOPIC,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        frame=_FRAME,
        policy=policy,
    )
    original_buffer = batch.column("video_data_url").chunk(0).buffers()[2]
    assert original_buffer is not None

    result = append_ego_context_batch(
        batch,
        storage_profile="default",
        attempts=1,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        topic=_TOPIC,
        frame=_FRAME,
        policy=policy,
        prompt_template=prompt_template,
        build_context=build_ego_trajectory_absolute_poses,
    )
    row = result.to_pylist()[0]
    result_buffer = result.column("video_data_url").chunk(0).buffers()[2]

    assert row["download_error_type"] is None
    assert row["download_error_message"] is None
    assert row["rendered_prompt"] == prompt_template.replace(
        "{ego_trajectory_context}", expected_context.decode("utf-8"), 1
    )
    assert row["context_digest"] == expected_digest
    assert row["video_data_url"] == "data:video/mp4;base64,AAAA"
    assert result_buffer is not None
    assert (result_buffer.address, result_buffer.size) == (original_buffer.address, original_buffer.size)

    expected_summary, expected_summary_digest = build_ego_trajectory_summary(
        payload,
        episode_start_ns=100,
        exclusive_end_ns=250,
        topic=_TOPIC,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        frame=_FRAME,
        policy=policy,
    )
    summary_result = append_ego_context_batch(
        batch,
        storage_profile="default",
        attempts=1,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        topic=_TOPIC,
        frame=_FRAME,
        policy=policy,
        prompt_template=prompt_template,
        build_context=build_ego_trajectory_summary,
    ).to_pylist()[0]
    assert summary_result["rendered_prompt"] == prompt_template.replace(
        "{ego_trajectory_context}", expected_summary.decode("utf-8"), 1
    )
    assert summary_result["context_digest"] == expected_summary_digest

    empty = append_ego_context_batch(
        batch.slice(0, 0),
        storage_profile="default",
        attempts=1,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        topic=_TOPIC,
        frame=_FRAME,
        policy=policy,
        prompt_template=prompt_template,
        build_context=build_ego_trajectory_absolute_poses,
    )
    assert empty.schema.field("download_error_type").type == pa.string()
    assert empty.schema.field("download_error_message").type == pa.large_string()
    assert empty.schema.field("rendered_prompt").type == pa.large_string()
    assert empty.schema.field("context_digest").type == pa.string()


def test_ego_context_composes_through_shared_engine_and_canonicalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real Ego bindings carry only source evidence and digest across the shared engine."""
    monkeypatch.setattr(
        pipeline,
        "prepare_camera_context_batch",
        lambda batch, *, storage_profile, attempts, ego_stage, **_kwargs: ego_stage(
            batch, storage_profile=storage_profile, attempts=attempts
        ),
    )
    ego_payload = _mcap(tmp_path, [(900, 90, 9.0), (1_400, 140, 14.0), (2_000, 200, 20.0)])
    ego_path = tmp_path / "composed-ego.mcap"
    ego_path.write_bytes(ego_payload)
    video_payload = b"synthetic mp4 bytes"
    video_path = tmp_path / "composed-video.mp4"
    video_path.write_bytes(video_payload)

    definition = resolve_context_definition("ego_trajectory_absolute_poses")
    ego = resolve_ego_identity(definition, sensor_key="ego", topic=_TOPIC, frame=_FRAME, clock="test_clock")
    assert ego is not None
    prompt = "context={ego_trajectory_context}; keep {unrelated}"
    model = resolve_model("cosmos3_nano")
    digest = caption_contract_digest(
        model, "front_wide", definition, ego, prompt, "composed", camera_max_delta_ns=50_000_000
    )
    caption_name, metadata_name = result_field_names(definition.variant, "composed", model.key)
    input_bindings, context_stage, carried = pipeline._resolve_input_runtime(
        definition,
        ego,
        camera_key="front_wide",
        prompt_template=prompt,
        mapping=pipeline._load_ego_mapping(),
        config=ResolvedMultimodalCaptionConfig.resolve_data(
            {
                "schema_version": 1,
                "kind": "multimodal-caption",
                "input": {"episodes_lance_uri": str(tmp_path / "episodes.lance")},
                "context": {
                    "variant": "ego_trajectory_absolute_poses",
                    "camera_key": "front_wide",
                    "ego": {"sensor_key": "ego", "topic": _TOPIC, "frame": _FRAME, "clock": "test_clock"},
                },
                "inference": {"prompt": {"mode": "default"}},
            }
        ),
    )
    assert context_stage is not None
    assert carried == ("context_digest",)
    result_bindings = CaptionResultBindings(
        caption_field_name=caption_name,
        metadata_field_name=metadata_name,
        fields=result_fields(definition.variant, "composed", model.key, ego=ego, digest=digest),
        staged_schema=staged_result_schema(definition.variant, "composed", model.key, ego=ego, digest=digest),
        digest=digest,
        build_terminal_row=partial(
            build_terminal_result_row,
            model=model,
            definition=definition,
            ego=ego,
            prompt_template=prompt,
            result_key="composed",
            digest=digest,
        ),
        validate_terminal_value=lambda *_args, **_kwargs: None,
        validate_staged_row=lambda *_args, **_kwargs: None,
        carried_result_columns=carried,
    )
    bindings = CaptionRunBindings(
        input=input_bindings,
        result=result_bindings,
        publication=CaptionPublicationBindings(
            validate_base_schema=lambda *_args, **_kwargs: None,
            protected_field_names=(),
            base_field_owner="multimodal-split",
            transaction_properties={},
        ),
        prompt_template=prompt,
        inference=caption_inference_bindings(model.key),
        context_stage=context_stage,
    )
    mapped = pa.Table.from_pylist(
        [
            {
                "episode": {
                    "timestamp_clock": "test_clock",
                    "sensor_media": [
                        {
                            "sensor_key": "ego",
                            "sensor_type": "egotrajectory",
                            "media_location": str(ego_path),
                            "channel_id": 1,
                        }
                    ],
                },
                "fragment_id": 0,
                "row_offset": 0,
                "episode_id": "episode",
                "materialization_digest": "materialization",
                "timestamp_source": "sensor",
                "start_ns": 100,
                "exclusive_end_ns": 250,
                "camera_key": "front_wide",
                "media_location": str(video_path),
                "media_size_bytes": len(video_payload),
                "media_sha256": sha256(video_payload).hexdigest(),
                "ego_sensor_key": "ego",
                "ego_sensor_type": "egotrajectory",
                "ego_media_location": str(ego_path),
                "ego_media_size_bytes": len(ego_payload),
                "ego_media_sha256": sha256(ego_payload).hexdigest(),
            }
        ],
        schema=input_bindings.mapped_schema,
    )
    fetched = fetch_media_batch(mapped, media=input_bindings.media, storage_profile="default", attempts=1)
    contextual = context_stage(fetched, storage_profile="default", attempts=1)
    engine_row = contextual.to_pylist()[0]
    context_digest = engine_row["context_digest"]
    request = caption_llm_preprocess(
        engine_row,
        assistant_prefill=bindings.inference.assistant_prefill,
        prompt_template=bindings.prompt_template,
        request_mm_processor_kwargs=bindings.inference.request_mm_processor_kwargs,
        sampling_params={"max_tokens": 10},
    )
    rendered = request["messages"][0]["content"][1]["text"]
    assert rendered.startswith("context={")
    assert rendered.endswith("; keep {unrelated}")
    assert request["messages"][1] == {"role": "assistant", "content": "<think></think>"}

    postprocessed = caption_llm_postprocess(
        engine_row | {"generated_text": "caption", "num_input_tokens": 4, "num_generated_tokens": 8},
        staged_binding_columns=input_bindings.staged_binding_columns,
        carried_result_columns=carried,
    )
    assert postprocessed["context_digest"] == context_digest
    assert "rendered_prompt" not in postprocessed
    assert "video_data_url" not in postprocessed
    terminal = canonicalize_llm_batch(pa.Table.from_pylist([postprocessed]), request=caption_request(bindings))
    assert terminal.schema.equals(result_bindings.staged_schema, check_metadata=True)
    terminal_row = terminal.to_pylist()[0]
    assert terminal_row["timestamp_source"] == "sensor"
    assert terminal_row[caption_name] == "caption"
    assert terminal_row[metadata_name]["context_digest"] == context_digest


def test_adapter_translates_malformed_mcap_without_parser_payload(tmp_path: Path) -> None:
    """Malformed containers become safe adapter item errors rather than failing Phase A."""
    payload = b"not an mcap"
    media_path = tmp_path / "malformed.mcap"
    media_path.write_bytes(payload)
    batch = _adapter_batch(
        media_location=str(media_path),
        media_size_bytes=len(payload),
        media_sha256=sha256(payload).hexdigest(),
    )

    row = append_ego_context_batch(
        batch,
        storage_profile="default",
        attempts=1,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        topic=_TOPIC,
        frame=_FRAME,
        policy=EgoTrajectoryContextPolicy(
            clock="test_clock", representation_version=1, cadence_period_ns=5, max_delta_ns=5
        ),
        prompt_template="context={ego_trajectory_context}",
        build_context=build_ego_trajectory_absolute_poses,
    ).to_pylist()[0]

    assert row["download_error_type"] == "ValueError"
    assert row["download_error_message"] == "Failed to decode Ego MCAP container (InvalidMagic)"
    assert "not an mcap" not in row["download_error_message"]
    assert row["rendered_prompt"] is None
    assert row["context_digest"] is None


def test_adapter_translates_empty_in_span_context(tmp_path: Path) -> None:
    """A valid MCAP with no pose in the episode span becomes adapter item-error output."""
    payload = _mcap(tmp_path, [(100, 1_000, 1.0), (200, 2_000, 2.0)])
    media_path = tmp_path / "empty-in-span.mcap"
    media_path.write_bytes(payload)
    batch = _adapter_batch(
        start_ns=0,
        exclusive_end_ns=10,
        media_location=str(media_path),
        media_size_bytes=len(payload),
        media_sha256=sha256(payload).hexdigest(),
    )

    row = append_ego_context_batch(
        batch,
        storage_profile="default",
        attempts=1,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        topic=_TOPIC,
        frame=_FRAME,
        policy=EgoTrajectoryContextPolicy(
            clock="test_clock", representation_version=1, cadence_period_ns=5, max_delta_ns=5
        ),
        prompt_template="context={ego_trajectory_context}",
        build_context=build_ego_trajectory_absolute_poses,
    ).to_pylist()[0]

    assert row["download_error_type"] == "ValueError"
    assert row["download_error_message"] == "ego-trajectory context requires at least one recorded in-span pose"
    assert row["rendered_prompt"] is None
    assert row["context_digest"] is None


@pytest.mark.parametrize("recorded_size", [0, -1])
def test_adapter_labels_invalid_ego_recorded_size(recorded_size: int) -> None:
    """Invalid MCAP sizes use the same item-error path as invalid camera descriptors."""
    row = append_ego_context_batch(
        _adapter_batch(media_size_bytes=recorded_size),
        storage_profile="default",
        attempts=1,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        topic=_TOPIC,
        frame=_FRAME,
        policy=EgoTrajectoryContextPolicy(
            clock="test_clock", representation_version=1, cadence_period_ns=5, max_delta_ns=5
        ),
        prompt_template="context={ego_trajectory_context}",
        build_context=build_ego_trajectory_absolute_poses,
    ).to_pylist()[0]

    assert row["download_error_type"] == "ItemMediaError"
    assert row["download_error_message"] == f"Ego MCAP: recorded size must be positive, got {recorded_size} bytes"
    assert row["rendered_prompt"] is None
    assert row["context_digest"] is None


def test_adapter_labels_ego_integrity_failure(tmp_path: Path) -> None:
    """Ego descriptor failures identify MCAP media without changing camera diagnostics."""
    media_path = tmp_path / "integrity.mcap"
    media_path.write_bytes(b"x")
    batch = _adapter_batch(media_location=str(media_path), media_size_bytes=2)

    row = append_ego_context_batch(
        batch,
        storage_profile="default",
        attempts=1,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        topic=_TOPIC,
        frame=_FRAME,
        policy=EgoTrajectoryContextPolicy(
            clock="test_clock", representation_version=1, cadence_period_ns=5, max_delta_ns=5
        ),
        prompt_template="context={ego_trajectory_context}",
        build_context=build_ego_trajectory_absolute_poses,
    ).to_pylist()[0]

    assert row["download_error_type"] == "ItemMediaError"
    assert row["download_error_message"] == (
        f"Ego MCAP: Media size mismatch for {media_path}: expected 2 bytes, received 1"
    )
    assert row["rendered_prompt"] is None
    assert row["context_digest"] is None


@pytest.mark.parametrize(
    ("media_location", "expected_message"),
    [
        ("/does/not/exist.mcap", "media object is missing"),
        ("https://example.com/ego.mcap", "unsupported local media URI scheme 'https'"),
    ],
)
def test_adapter_labels_ego_read_failures(media_location: str, expected_message: str) -> None:
    """Missing and unsupported Ego locations retain the MCAP media identity."""
    row = append_ego_context_batch(
        _adapter_batch(media_location=media_location),
        storage_profile="default",
        attempts=1,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        topic=_TOPIC,
        frame=_FRAME,
        policy=EgoTrajectoryContextPolicy(
            clock="test_clock", representation_version=1, cadence_period_ns=5, max_delta_ns=5
        ),
        prompt_template="context={ego_trajectory_context}",
        build_context=build_ego_trajectory_absolute_poses,
    ).to_pylist()[0]

    assert row["download_error_type"] == "ItemMediaError"
    assert row["download_error_message"].startswith("Ego MCAP: ")
    assert expected_message in row["download_error_message"]
    assert media_location in row["download_error_message"]
    assert row["rendered_prompt"] is None
    assert row["context_digest"] is None


def test_adapter_sanitizes_alignment_error_source_timestamps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Durable alignment errors keep policy diagnostics but omit private clocks."""
    monkeypatch.setattr(ego_context_adapter, "read_and_validate_media", lambda *_args, **_kwargs: b"unused")

    def fail_alignment(*_args: object, **_kwargs: object) -> tuple[bytes, str]:
        raise AlignmentError(
            AlignmentFailureReason.EGO_TRAJECTORY_MAX_DELTA_EXCEEDED,
            "max delta was 11 ns for requested=123456789, source=987654321",
            align_timestamps_ns=np.array([123456789], dtype=np.int64),
            sensor_timestamps_ns=np.array([777777777], dtype=np.int64),
            known_source_timestamps_ns=np.array([987654321], dtype=np.int64),
            delta_ns=11,
            max_delta_ns=10,
        )

    row = append_ego_context_batch(
        _adapter_batch(),
        storage_profile="default",
        attempts=1,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        topic=_TOPIC,
        frame=_FRAME,
        policy=EgoTrajectoryContextPolicy(
            clock="test_clock", representation_version=1, cadence_period_ns=5, max_delta_ns=5
        ),
        prompt_template="context={ego_trajectory_context}",
        build_context=fail_alignment,
    ).to_pylist()[0]

    assert row["download_error_type"] == "AlignmentError"
    assert row["download_error_message"] == ("ego_trajectory_max_delta_exceeded: delta_ns=11, max_delta_ns=10")
    assert all(value not in row["download_error_message"] for value in ("123456789", "777777777", "987654321"))


def test_adapter_sanitizes_decoder_source_values(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Durable decoder errors retain a stable category but omit source values."""
    private_source_value = "123456789"

    def fail_decode(*_args: object, **_kwargs: object) -> EgoTrajectory:
        msg = f"invalid embedded timestamp {private_source_value}"
        raise ValueError(msg)

    monkeypatch.setattr(ego_context.ProtobufDecoder, "decode", fail_decode)
    payload = _mcap(tmp_path, [(1_000, 1, 1.0)])
    monkeypatch.setattr(ego_context_adapter, "read_and_validate_media", lambda *_args, **_kwargs: payload)

    row = append_ego_context_batch(
        _adapter_batch(),
        storage_profile="default",
        attempts=1,
        schema_name=_SCHEMA_NAME,
        protobuf_mapping=_MAPPING,
        topic=_TOPIC,
        frame=_FRAME,
        policy=EgoTrajectoryContextPolicy(
            clock="test_clock", representation_version=1, cadence_period_ns=5, max_delta_ns=5
        ),
        prompt_template="context={ego_trajectory_context}",
        build_context=build_ego_trajectory_absolute_poses,
    ).to_pylist()[0]

    assert row["download_error_type"] == "ValueError"
    assert row["download_error_message"] == "Failed to decode Ego trajectory (ValueError)"
    assert private_source_value not in row["download_error_message"]
