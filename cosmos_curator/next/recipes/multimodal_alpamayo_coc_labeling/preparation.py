# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CoC preparation adapter over canonical indexed multimodal episodes.

Episode row -> 10 Hz motion -> coc_labeling.api.prepare_coc_events -> requested frame
positions/decoding -> chat messages. Pure functions plus explicit checks; no inference.
"""

import io
import math
import struct
from collections import Counter
from contextlib import closing
from functools import lru_cache
from typing import Any, cast

import av
import lance
import numpy as np
from coc_labeling import api  # type: ignore[import-untyped]
from mcap.exceptions import DecoderNotFoundError, McapError, UnsupportedCompressionError
from mcap.reader import make_reader
from numpy.typing import NDArray
from zstandard import ZstdError

from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.config import ResolvedConfig
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.contracts import (
    EVENT_VIDEO,
    MIN_FORWARD_PROJECTION,
    MOTION_HZ,
    SUPPORTED_MEDIA_CONTRACT,
    SUPPORTED_RECORD_SCHEMA,
    TICK_NS,
)
from cosmos_curator.next.recipes.multimodal_caption.episode_input import validate_ego_episode_input
from cosmos_curator.next.recipes.multimodal_split.index_input import read_episode_sensor_index
from cosmos_curator.next.recipes.multimodal_split.output_index import (
    CameraIndex,
    recorded_camera_index,
    require_episode_index,
)
from cosmos_curator.next.recipes.multimodal_split.records import resolve_camera_media
from cosmos_curator.next.utils.media_reader import MediaObjectReader, MediaSizeLimitError
from cosmos_curator.sensors.clock_config import ClockMappingConfig, build_clock_mappings
from cosmos_curator.sensors.clocks import ClockMapping
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mp4.container import Mp4Container
from cosmos_curator.sensors.data._validation import require_strictly_increasing
from cosmos_curator.sensors.data.camera import CameraData
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder, MissingVideoFrameError
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from cosmos_curator.sensors.sampling.ego_trajectory import EgoTrajectorySampler
from cosmos_curator.sensors.sampling.grid import SamplingGrid, make_ts_grid
from cosmos_curator.sensors.sampling.nearest import NearestTimestampSampler, nearest_timestamp_indices
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy
from cosmos_curator.sensors.sampling.spec import SamplingSpec
from cosmos_curator.sensors.sensor import Sensor

MIN_MOTION_TICKS = 2


class CameraCoverageError(ValueError):
    """A planned event's requested frame lies outside qualified camera coverage."""


class PreparationLimitError(RuntimeError):
    """A tunable execution guard was exceeded; retain recovery state."""


class EpisodePreparationError(ValueError):
    """Deterministically invalid episode content, distinct from a runtime/setup failure."""


def ensure_event_encoder(*, selected_actions: list[str] | None = None) -> None:
    """Fail startup before touching results when event encoding is unavailable."""
    if selected_actions == []:
        return
    try:
        av.codec.Codec(EVENT_VIDEO["codec"], "w")
    except av.codec.codec.UnknownCodecError as exc:
        msg = f"CoC event preparation requires the normal runtime's {EVENT_VIDEO['codec']} encoder"
        raise RuntimeError(msg) from exc


def validate_input(dataset: lance.LanceDataset, *, config: ResolvedConfig, inputs: dict[str, Any]) -> None:
    """Apply captioning's indexed episode guards, then CoC motion-grid readiness."""
    validate_ego_episode_input(
        dataset,
        uri=config.input.episodes_lance_uri,
        camera_key=config.context.camera_key,
        sensor_key=config.context.ego.sensor_key,
        max_episode_duration_ns=2**63 - 1,
    )
    for batch in dataset.scanner(
        columns=[
            "episode_id",
            "record_schema_version",
            "media_contract_version",
            "timestamp_source",
            "start_ns",
            "exclusive_end_ns",
            "timestamp_clock",
        ]
    ).to_batches():
        for row in batch.to_pylist():
            validate_row(row, inputs)


def validate_row(row: dict[str, Any], _inputs: dict[str, Any]) -> None:
    """Enforce the supported record contract and pinned clock policy."""
    if (
        row["record_schema_version"] != SUPPORTED_RECORD_SCHEMA
        or row["media_contract_version"] != SUPPORTED_MEDIA_CONTRACT
    ):
        msg = "unsupported record/media contract"
        raise ValueError(msg)
    if not row.get("timestamp_clock"):
        msg = "CoC requires the episode timestamp_clock"
        raise ValueError(msg)
    start, end = row["start_ns"], row["exclusive_end_ns"]
    if end <= start:
        msg_0 = "exclusive_end_ns must exceed start_ns"
        raise ValueError(msg_0)
    _, _, motion_grid = make_ts_grid(start, exclusive_end_ns=end, sample_rate_hz=MOTION_HZ)
    if len(motion_grid) < MIN_MOTION_TICKS:
        msg_0 = "CoC requires at least two motion ticks"
        raise ValueError(msg_0)


@lru_cache(maxsize=4)
def _media_reader(storage_profile: str, max_attempts: int) -> MediaObjectReader:
    """Reuse transport clients within a worker, with a bounded profile cache."""
    return MediaObjectReader(storage_profile=storage_profile, max_attempts=max_attempts)


def _verified_bytes(descriptor: dict[str, Any], inputs: dict[str, Any]) -> bytes:
    expected_size = int(descriptor["media_size_bytes"])
    if expected_size <= 0:
        msg = "media_size_bytes must be positive"
        raise EpisodePreparationError(msg)
    execution = inputs["media_execution"]
    if expected_size > execution["max_media_bytes"]:
        msg = "artifact exceeds execution.max_media_bytes"
        raise PreparationLimitError(msg)
    reader = _media_reader(execution["storage_profile"], execution["media_attempts"])
    try:
        return reader.read(
            str(descriptor["media_location"]),
            max_bytes=expected_size,
            expected_size=expected_size,
            expected_sha256=str(descriptor["media_sha256"]),
        )
    except MediaSizeLimitError as exc:
        msg = "artifact exceeds its immutable descriptor size"
        raise EpisodePreparationError(msg) from exc


def selected_clock_mapping(inputs: dict[str, Any], name: str | None) -> ClockMapping | None:
    """Resolve one explicitly selected mapping from the run's bound configuration."""
    if name is None:
        return None
    specs = {key: ClockMappingConfig.model_validate(value) for key, value in inputs["clock_mappings"].items()}
    return build_clock_mappings(specs)[name]


def prepare_motion(row: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    """Return xy/heading/velocity on the episode's 10 Hz grid (tick 0 = start_ns)."""
    cfg = inputs["ego_config"]
    (ego,) = [
        s
        for s in row["sensor_media"]
        if s["sensor_key"] == inputs["ego_sensor_key"] and s["sensor_type"] == "egotrajectory"
    ]
    payload = _verified_bytes(ego, inputs)
    _, _, ticks_ns = make_ts_grid(row["start_ns"], exclusive_end_ns=row["exclusive_end_ns"], sample_rate_hz=MOTION_HZ)
    mapping = selected_clock_mapping(inputs, cfg.get("clock_mapping"))
    try:
        index, axis = read_episode_sensor_index(
            row,
            ego,
            reader=_media_reader(
                inputs["media_execution"]["storage_profile"], inputs["media_execution"]["media_attempts"]
            ),
            max_bytes=inputs["media_execution"]["max_media_bytes"],
            clock_mapping=mapping,
        )
        if cfg.get("clock") is not None and cfg["clock"] != axis.clock:
            msg = "Configured trajectory clock differs from its measurement index"
            raise ValueError(msg)  # noqa: TRY301 -- translate source validation into an episode error.
        metadata = index.stream_indexes[ego["channel_id"]].metadata
        if metadata.name != cfg["topic"] or (
            cfg["schema_name"] is not None and metadata.schema_name != cfg["schema_name"]
        ):
            msg = "Trajectory channel differs from the configured topic or schema"
            raise ValueError(msg)  # noqa: TRY301 -- translate source validation into an episode error.
        require_strictly_increasing(
            "source.sensor_timestamps_ns", index.stream_indexes[ego["channel_id"]].timestamps_ns(axis)
        )
        with io.BytesIO(payload) as stream, McapContainer(stream, index=index) as container:
            # An external measurement index bypasses the container's normal footer validation.
            make_reader(io.BytesIO(payload)).get_summary()
            trajectory = Sensor(
                packets=container.packets(channel_id=ego["channel_id"]),
                decoder=ProtobufDecoder(
                    cfg["protobuf_mapping"], data_type=EgoTrajectory, time_axes=(axis,), frame=cfg["frame"]
                ),
                time_axis=axis,
                clock_mapping=mapping,
                sampler=EgoTrajectorySampler(),
            )
            with closing(trajectory.read(row["start_ns"], row["exclusive_end_ns"])) as batches:
                for batch in batches:
                    if not batch.pose_valid.all():
                        msg = "invalid decoded pose"
                        raise ValueError(msg)  # noqa: TRY301 -- translate pose invalidity into an episode error.
            duration = row["exclusive_end_ns"] - row["start_ns"]
            spec = SamplingSpec(
                SamplingGrid(
                    start_ns=row["start_ns"],
                    exclusive_end_ns=row["exclusive_end_ns"],
                    timestamps_ns=ticks_ns,
                    stride_ns=duration,
                    duration_ns=duration,
                )
            )
            with closing(
                trajectory.sample(spec, policy=NearestTimestampPolicy(max_delta_ns=inputs["max_pose_delta_ns"]))
            ) as batches:
                (selected,) = batches
    except (ValueError, KeyError, EOFError, McapError, struct.error, ZstdError, RuntimeError) as exc:
        # Missing support stays fatal; lz4.frame uses plain RuntimeError for malformed or incomplete frames.
        if isinstance(exc, (DecoderNotFoundError, UnsupportedCompressionError)) or (
            isinstance(exc, RuntimeError)
            and not str(exc).startswith(("LZ4F_", "Frame incomplete. LZ4F_decompress returned:"))
        ):
            raise
        msg = f"invalid indexed ego MCAP ({type(exc).__name__}): {exc}"
        raise EpisodePreparationError(msg) from exc
    if not selected.pose_valid.all():
        msg = "invalid selected pose"
        raise EpisodePreparationError(msg)
    sensor_ns = selected.sensor_timestamps_ns.astype(np.int64)
    if np.any(np.diff(sensor_ns) <= 0):
        msg = "repeated or non-increasing selected poses"
        raise EpisodePreparationError(msg)
    poses = selected.as_homogeneous_matrices()
    forward = poses[:, :3, :3] @ np.asarray(cfg["body_forward_xyz"], dtype=np.float64)
    if np.any(np.linalg.norm(forward[:, :2], axis=1) < MIN_FORWARD_PROJECTION):
        msg = "degenerate forward projection"
        raise EpisodePreparationError(msg)
    heading = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    xy = poses[:, :2, 3].astype(np.float64)
    seconds = (sensor_ns - sensor_ns[0]) / 1e9
    velocity_xy = np.gradient(xy, seconds, axis=0)
    return {
        "xy": xy,
        "heading": heading,
        "velocity_xy": velocity_xy,
        "ticks_ns": ticks_ns,
        "num_ticks": len(ticks_ns),
        "max_pose_gap_ns": int(np.abs(sensor_ns - ticks_ns).max()),
    }


def resolved_upper_bound(selection: dict[str, Any], num_ticks: int) -> int:
    """Resolve the documented per-episode upper selection bound."""
    upper = selection.get("max_start_tick")
    return max(selection["min_start_tick"], num_ticks - 1) if upper is None else int(upper)


def plan_events(motion: dict[str, Any], inputs: dict[str, Any]) -> api.CocEpisodePlan:
    """Plan CoC events from sampled ego motion."""
    sel = inputs["selection"]
    return api.prepare_coc_events(
        motion["xy"],
        motion["heading"],
        motion["velocity_xy"],
        selected_actions=sel["selected_actions"],
        min_duration_ticks=sel["min_duration_ticks"],
        min_start_tick=sel["min_start_tick"],
        max_start_tick=resolved_upper_bound(sel, motion["num_ticks"]),
    )


def check_plan(plan: api.CocEpisodePlan, n: int, inputs: dict[str, Any]) -> dict[str, Any]:
    """Every selected candidate appears exactly once in events or exclusions; context bounds hold."""
    sel = inputs["selection"]
    selected = set(api.EGO_META_ACTIONS if sel["selected_actions"] is None else sel["selected_actions"])
    spans = plan.longitudinal_spans + plan.lateral_spans
    candidates = Counter(
        (s.action, s.start_tick, s.end_tick)
        for s in spans
        if s.action in selected
        and s.end_tick - s.start_tick >= sel["min_duration_ticks"]
        and sel["min_start_tick"] <= s.start_tick <= resolved_upper_bound(sel, n)
    )
    observed = Counter((e.action, e.start_tick, e.end_tick) for e in plan.events)
    observed.update((s.action, s.start_tick, s.end_tick) for s in plan.excluded_candidates)
    errors = []
    if observed != candidates:
        errors.append(f"accounting mismatch: candidates={sum(candidates.values())} observed={sum(observed.values())}")
    for event in plan.events:
        errors.extend(_event_context_errors(event, plan.timing, n))
    t = plan.timing
    errors.extend(
        f"excluded candidate has complete context: {span.action}@{span.start_tick}"
        for span in plan.excluded_candidates
        if t.history_ticks <= span.start_tick and span.start_tick + t.future_ticks < n
    )
    key = lambda x: (x.start_tick, x.end_tick, x.action)  # noqa: E731
    if list(plan.events) != sorted(plan.events, key=key) or list(plan.excluded_candidates) != sorted(
        plan.excluded_candidates, key=key
    ):
        errors.append("ordering is not (start_tick, end_tick, action)")
    return {
        "candidates": sum(candidates.values()),
        "events": len(plan.events),
        "excluded": len(plan.excluded_candidates),
        "errors": errors,
    }


def _event_context_errors(event: api.CocEventRequest, timing: api.EventTiming, n: int) -> list[str]:
    start = event.start_tick
    errors = []
    if not (timing.history_ticks <= start and start + timing.future_ticks < n):
        errors.append(f"event outside complete context: {event.action}@{start}")
    frames = tuple(range(start - timing.history_ticks, start + timing.future_ticks, timing.sample_interval_ticks))
    speed = (*frames, start + timing.future_ticks)
    if event.frame_ticks != frames or len(event.frame_ticks) != timing.num_frames:
        errors.append(f"frame ticks mismatch: {event.action}@{start}")
    if event.speed_ticks != speed or len(event.speed_ticks) != timing.num_speed_samples:
        errors.append(f"speed ticks mismatch: {event.action}@{start}")
    if min(event.frame_ticks) < 0 or max(event.speed_ticks) >= n:
        errors.append(f"padding/out-of-range ticks: {event.action}@{start}")
    return errors


def read_camera_media(row: dict[str, Any], inputs: dict[str, Any]) -> tuple[CameraIndex, bytes]:
    """Verify one episode's camera bytes and supplied index once before event selection."""
    descriptor = resolve_camera_media(row, inputs["camera_key"])
    payload = _verified_bytes(descriptor, inputs)
    mapping = selected_clock_mapping(inputs, inputs.get("camera_clock_mapping"))
    try:
        index = require_episode_index(
            row,
            inputs["camera_key"],
            storage_profile=inputs["media_execution"]["storage_profile"],
            clock_mapping=mapping,
            media_payload=payload,
        )
    except ValueError as exc:
        msg = f"invalid camera index: {exc}"
        raise EpisodePreparationError(msg) from exc
    return index, payload


def frame_positions(
    row: dict[str, Any], ticks: tuple[int, ...], inputs: dict[str, Any], *, camera_index: CameraIndex | None = None
) -> dict[str, Any]:
    """Match ticks to indexed measurement times in the episode clock; ties choose earlier frames."""
    mapping = selected_clock_mapping(inputs, inputs.get("camera_clock_mapping"))
    if camera_index is None:
        camera_index, _ = read_camera_media(row, inputs)
    grid = np.asarray(camera_index.provenance["source_timestamps_ns"][0].as_py(), dtype=np.int64)
    if mapping is not None:
        grid = mapping.map(grid)
    requested = row["start_ns"] + np.asarray(ticks, dtype=np.int64) * TICK_NS
    positions = nearest_timestamp_indices(grid, requested)
    distances = np.abs(grid[positions] - requested)
    if np.any(distances > inputs["max_frame_delta_ns"]):
        msg = "frame mapping outside tolerance"
        raise CameraCoverageError(msg)
    return {"positions": positions, "source_ns": grid[positions]}


def capped_frame_size(height: int, width: int, policy: dict[str, Any]) -> tuple[int, int]:
    """Shrink only above the transport cap, flooring to the profile's patch grid."""
    if height * width > policy["max_pixels_per_frame"]:
        scale = math.sqrt(policy["max_pixels_per_frame"] / (height * width))
        multiple = policy["multiple"]
        height = math.floor(height * scale / multiple) * multiple
        width = math.floor(width * scale / multiple) * multiple
    if height <= 0 or width <= 0 or height % 2 or width % 2:
        msg = "event video requires positive, even prepared frame dimensions"
        raise EpisodePreparationError(msg)
    return height, width


def decode_positions(  # noqa: PLR0913 -- reuse verified media/index across event selections.
    row: dict[str, Any],
    positions: NDArray[np.int64],
    inputs: dict[str, Any],
    *,
    frame_policy: dict[str, Any],
    camera_index: CameraIndex | None = None,
    payload: bytes | None = None,
) -> dict[int, NDArray[np.uint8]]:
    """Verify the MP4 and decode presentation frames, retaining only requested positions."""
    if camera_index is None or payload is None:
        camera_index, payload = read_camera_media(row, inputs)
    mapping = selected_clock_mapping(inputs, inputs.get("camera_clock_mapping"))
    video_index, axis = recorded_camera_index(camera_index)
    times = video_index.timestamps_ns(axis)
    if mapping is not None:
        times = mapping.map(times)
    frames = {}
    decoded_bytes = 0
    prepared_size: tuple[int, int] | None = None
    try:
        with io.BytesIO(payload) as source, Mp4Container(source, index=video_index) as container:
            camera_sensor: Sensor[object, CameraData] = Sensor(
                packets=container.packets(track_id=video_index.video.metadata.track_id),
                decoder=CpuVideoDecoder(),
                time_axis=axis,
                clock_mapping=mapping,
                sampler=NearestTimestampSampler(),
            )
            positions = np.unique(positions)
            requested = times[positions]
            duration = int(requested[-1]) + 1 - int(requested[0])
            spec = SamplingSpec(
                SamplingGrid(
                    start_ns=int(requested[0]),
                    exclusive_end_ns=int(requested[-1]) + 1,
                    timestamps_ns=requested,
                    stride_ns=duration,
                    duration_ns=duration,
                )
            )
            batches = camera_sensor.sample(spec, policy=NearestTimestampPolicy(max_delta_ns=0))
            unique = {int(value) for value in positions}
            with closing(batches):
                (batch,) = batches
                with closing(batch.frames()) as decoded:
                    for position, (_, _, pixels) in zip(positions, decoded, strict=True):
                        height, width = capped_frame_size(pixels.shape[0], pixels.shape[1], frame_policy)
                        if prepared_size is not None and prepared_size != (height, width):
                            msg = "camera MP4 retained frames have inconsistent prepared dimensions"
                            raise EpisodePreparationError(msg)
                        prepared_size = (height, width)
                        converted = av.VideoFrame.from_ndarray(pixels, format="rgb24").reformat(
                            width=width,
                            height=height,
                            format="rgb24",
                            interpolation=frame_policy["interpolation"].upper(),
                        )
                        prepared_pixels = cast("NDArray[np.uint8]", converted.to_ndarray())
                        decoded_bytes += prepared_pixels.nbytes
                        if decoded_bytes > inputs["media_execution"]["max_decoded_bytes"]:
                            msg = "decoded frames exceed execution.max_decoded_bytes"
                            raise PreparationLimitError(msg)
                        frames[int(position)] = prepared_pixels
    except (av.error.InvalidDataError, av.error.EOFError, MissingVideoFrameError) as exc:
        msg = f"invalid camera MP4 ({type(exc).__name__}): {exc}"
        raise EpisodePreparationError(msg) from exc
    if set(frames) != unique:
        msg = "decoded positions differ from the supplied camera index"
        raise EpisodePreparationError(msg)
    return frames


def encode_event_video(frames: list[NDArray[np.uint8]], fps: float) -> bytes:
    """Encode the event's frames as an MP4 played at the package's sampled fps (one frame per sample)."""
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format=EVENT_VIDEO["format"]) as container:
        assert isinstance(container, av.container.OutputContainer)
        stream = container.add_stream(EVENT_VIDEO["codec"], rate=int(fps))
        assert isinstance(stream, av.video.stream.VideoStream)
        height, width = frames[0].shape[:2]
        stream.width, stream.height, stream.pix_fmt = width, height, EVENT_VIDEO["pixel_format"]
        stream.bit_rate = EVENT_VIDEO["bit_rate"]
        for pixels in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


def to_chat_messages(messages: tuple[dict[str, Any], ...], video_block: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert package messages: one system message, then one user message with ordered content blocks.

    Preserves order and text exactly and binds the single unbound video slot.
    """
    if [m["role"] for m in messages][:1] != ["system"] or any(m["role"] != "user" for m in messages[1:]):
        msg = "expected one system entry followed by user entries"
        raise ValueError(msg)
    slots = [m for m in messages if m["m_type"] == "video"]
    if len(slots) != 1 or slots[0]["content"] is not None:
        msg = "expected exactly one unbound video slot"
        raise ValueError(msg)
    blocks = []
    for m in messages[1:]:
        if m["m_type"] == "video":
            blocks.append(video_block)
        elif m["m_type"] == "text" and isinstance(m["content"], str):
            blocks.append({"type": "text", "text": m["content"]})
        else:
            msg = f"unsupported message entry {m['m_type']!r}"
            raise ValueError(msg)
    return [{"role": "system", "content": messages[0]["content"]}, {"role": "user", "content": blocks}]
