# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CoC preparation adapter over canonical aligned multimodal episodes.

Episode row -> 10 Hz motion -> coc_labeling.api.prepare_coc_events -> requested frame
positions/decoding -> chat messages. Pure functions plus explicit checks; no inference.
"""

import io
import math
import struct
from collections import Counter
from functools import lru_cache
from typing import Any, cast

import av
import lance
import numpy as np
from coc_labeling import api  # type: ignore[import-untyped]
from mcap.exceptions import DecoderNotFoundError, McapError, UnsupportedCompressionError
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
from cosmos_curator.next.recipes.multimodal_split.records import resolve_camera_media
from cosmos_curator.next.utils.ego_trajectory import read_ego_trajectory
from cosmos_curator.next.utils.media_reader import MediaObjectReader, MediaSizeLimitError
from cosmos_curator.sensors.data._validation import require_nondecreasing, require_strictly_increasing
from cosmos_curator.sensors.sampling.ego_trajectory import align_ego_trajectory_nearest
from cosmos_curator.sensors.sampling.grid import make_ts_grid
from cosmos_curator.sensors.sampling.nearest import nearest_timestamp_indices
from cosmos_curator.sensors.sampling.policy import NearestTimestampPolicy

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
    """Apply captioning's aligned identity/descriptor guards, then CoC grid readiness."""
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
            "sampling_fps",
            "row_count",
        ]
    ).to_batches():
        for row in batch.to_pylist():
            validate_row(row, inputs)


def validate_row(row: dict[str, Any], inputs: dict[str, Any]) -> None:
    """Enforce the supported record contract and pinned clock policy."""
    if (
        row["record_schema_version"] != SUPPORTED_RECORD_SCHEMA
        or row["media_contract_version"] != SUPPORTED_MEDIA_CONTRACT
    ):
        msg = "unsupported record/media contract"
        raise ValueError(msg)
    if row["timestamp_source"] != "sensor":
        msg_0 = "CoC requires a qualified sensor/log-time common clock"
        raise ValueError(msg_0)
    start, end = row["start_ns"], row["exclusive_end_ns"]
    if end <= start:
        msg_0 = "exclusive_end_ns must exceed start_ns"
        raise ValueError(msg_0)
    _, _, motion_grid = make_ts_grid(start, exclusive_end_ns=end, sample_rate_hz=MOTION_HZ)
    if len(motion_grid) < MIN_MOTION_TICKS:
        msg_0 = "CoC requires at least two motion ticks"
        raise ValueError(msg_0)
    fps = row["sampling_fps"]
    if not isinstance(fps, int) or fps <= 0:
        msg_0 = "sampling_fps must be positive"
        raise ValueError(msg_0)
    _, _, grid = make_ts_grid(start, exclusive_end_ns=end, sample_rate_hz=fps)
    if len(grid) != row["row_count"] or np.any(np.diff(grid) <= 0):
        msg_0 = "row_count must match the strictly increasing presentation grid"
        raise ValueError(msg_0)
    # Extend beyond this clip to test every 10 Hz phase independently of boundary coverage.
    _, _, extended = make_ts_grid(0, exclusive_end_ns=2_000_000_000, sample_rate_hz=fps)
    phases = np.arange(MOTION_HZ, dtype=np.int64) * TICK_NS + 500_000_000
    nearest = nearest_timestamp_indices(extended, phases)
    if np.any(np.abs(extended[nearest] - phases) > inputs["max_frame_delta_ns"]):
        msg_0 = "camera rate cannot cover every 10 Hz phase within tolerance"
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


def prepare_motion(row: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    """Return xy/heading/velocity on the episode's 10 Hz grid (tick 0 = start_ns)."""
    cfg = inputs["ego_config"]
    (ego,) = [
        s
        for s in row["sensor_media"]
        if s["sensor_key"] == inputs["ego_sensor_key"] and s["sensor_type"] == "egotrajectory"
    ]
    payload = _verified_bytes(ego, inputs)
    try:
        trajectory = read_ego_trajectory(
            payload,
            topic=cfg["topic"],
            schema_name=cfg["schema_name"],
            protobuf_mapping=cfg["protobuf_mapping"],
            frame=cfg["frame"],
        )
    except (ValueError, EOFError, McapError, struct.error, ZstdError, RuntimeError) as exc:
        # Missing support stays fatal; lz4.frame uses plain RuntimeError for malformed or incomplete frames.
        if isinstance(exc, (DecoderNotFoundError, UnsupportedCompressionError)) or (
            isinstance(exc, RuntimeError)
            and not str(exc).startswith(("LZ4F_", "Frame incomplete. LZ4F_decompress returned:"))
        ):
            raise
        msg = f"invalid ego MCAP ({type(exc).__name__}): {exc}"
        raise EpisodePreparationError(msg) from exc
    try:
        # CoC requires an unambiguous timeline even when the decoder preserves duplicates or resets.
        require_strictly_increasing("source.align_timestamps_ns", trajectory.align_timestamps_ns)
        require_nondecreasing("source.sensor_timestamps_ns", trajectory.sensor_timestamps_ns)
    except ValueError as exc:
        msg = f"non-monotonic ego timeline: {exc}"
        raise EpisodePreparationError(msg) from exc
    if not trajectory.pose_valid.all():
        msg = "invalid decoded pose"
        raise EpisodePreparationError(msg)
    if np.any(trajectory.align_timestamps_ns >= row["exclusive_end_ns"]):
        msg = "ego clip contains observations after its half-open episode boundary"
        raise EpisodePreparationError(msg)
    if np.count_nonzero(trajectory.align_timestamps_ns < row["start_ns"]) > 1:
        msg = "ego clip contains more than the retained predecessor before its episode boundary"
        raise EpisodePreparationError(msg)
    _, _, ticks_ns = make_ts_grid(row["start_ns"], exclusive_end_ns=row["exclusive_end_ns"], sample_rate_hz=MOTION_HZ)
    selected = align_ego_trajectory_nearest(
        trajectory, ticks_ns, policy=NearestTimestampPolicy(max_delta_ns=inputs["max_pose_delta_ns"])
    )
    if not selected.pose_valid.all():
        msg = "invalid selected pose"
        raise EpisodePreparationError(msg)
    sensor_ns = selected.sensor_timestamps_ns.astype(np.int64)
    if np.any(np.diff(sensor_ns) <= 0):
        msg = "repeated or non-increasing selected poses"
        raise EpisodePreparationError(msg)
    # EgoTrajectory validates finite positions and finite unit quaternions during
    # read_ego_trajectory, whose ValueErrors become EpisodePreparationError above.
    poses = selected.as_homogeneous_matrices()
    forward = poses[:, :3, :3] @ np.asarray(cfg["body_forward_xyz"], dtype=np.float64)
    horizontal = np.linalg.norm(forward[:, :2], axis=1)
    if np.any(horizontal < MIN_FORWARD_PROJECTION):
        msg = "degenerate forward projection"
        raise EpisodePreparationError(msg)
    heading = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    xy = poses[:, :2, 3].astype(np.float64)
    seconds = (sensor_ns - sensor_ns[0]) / 1e9
    velocity_xy = np.gradient(xy, seconds, axis=0)
    # Test-only diagnostic comparing selected embedded timestamps with the requested grid;
    # it is not published or used to validate the common-clock assumption.
    gaps = np.abs(sensor_ns - ticks_ns)
    return {
        "xy": xy,
        "heading": heading,
        "velocity_xy": velocity_xy,
        "ticks_ns": ticks_ns,
        "num_ticks": len(ticks_ns),
        "max_pose_gap_ns": int(gaps.max()),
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


def frame_positions(row: dict[str, Any], ticks: tuple[int, ...], inputs: dict[str, Any]) -> dict[str, Any]:
    """Match requested ticks to the qualified presentation grid; ties choose earlier frames."""
    _, _, grid = make_ts_grid(
        row["start_ns"], exclusive_end_ns=row["exclusive_end_ns"], sample_rate_hz=row["sampling_fps"]
    )
    if len(grid) != row["row_count"]:
        msg = "camera frame count differs from derived grid"
        raise ValueError(msg)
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


def decode_positions(
    row: dict[str, Any], positions: NDArray[np.int64], inputs: dict[str, Any], *, frame_policy: dict[str, Any]
) -> dict[int, NDArray[np.uint8]]:
    """Verify the MP4 and decode presentation frames, retaining only requested positions."""
    camera = resolve_camera_media(row, inputs["camera_key"])
    payload = _verified_bytes(camera, inputs)
    unique = {int(position) for position in positions}
    frames = {}
    count = 0
    decoded_bytes = 0
    prepared_size: tuple[int, int] | None = None
    try:
        with av.open(io.BytesIO(payload)) as container:
            assert isinstance(container, av.container.InputContainer)
            if not container.streams.video:
                msg = "camera MP4 has no video stream"
                raise EpisodePreparationError(msg)
            for count, frame in enumerate(container.decode(video=0), 1):
                if count - 1 in unique:
                    height, width = capped_frame_size(frame.height, frame.width, frame_policy)
                    if prepared_size is not None and prepared_size != (height, width):
                        msg = "camera MP4 retained frames have inconsistent prepared dimensions"
                        raise EpisodePreparationError(msg)
                    prepared_size = (height, width)
                    converted = frame.reformat(
                        width=width, height=height, format="rgb24", interpolation=frame_policy["interpolation"].upper()
                    )
                    pixels = cast("NDArray[np.uint8]", converted.to_ndarray())
                    decoded_bytes += pixels.nbytes
                    if decoded_bytes > inputs["media_execution"]["max_decoded_bytes"]:
                        msg = "decoded frames exceed execution.max_decoded_bytes"
                        raise PreparationLimitError(msg)
                    frames[count - 1] = pixels
    except (av.error.InvalidDataError, av.error.EOFError) as exc:
        msg = f"invalid camera MP4 ({type(exc).__name__}): {exc}"
        raise EpisodePreparationError(msg) from exc
    if count != row["row_count"] or set(frames) != unique:
        msg = "decoded frame count or positions differ from episode grid"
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
