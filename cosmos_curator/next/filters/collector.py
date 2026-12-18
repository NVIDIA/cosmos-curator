# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Collect frame-filter samples inside a host's existing decode pass.

A host that already decodes a media item (for example, a source decoded for scene detection) should not decode it
again for each filter. The collector plans, before decoding starts, exactly which frames each plugin needs, then
takes those frames from the host's own decode loop as they go by, so every filter adds no decode and no frame is
kept beyond what its plugin asked for.

::

    PacketIndex + duration
          |  __init__: per plugin, choose target frames + weights (a sampling grid, or every display frame)
          v
    host, before decode: configure_decoder(codec_context) -> record the stream codec and enable declared side data
          |
          v
    host decode loop:   if wants(pts): offer(pts, frame) -> plugin.prepare(FilterFrame), stored per plugin
          |
          v
    finish()            every target must have been decoded, else InvalidMediaError
          |
          +--> cpu_results(block)      CPU plugins evaluate here, in the host process
          +--> gpu_frames(results)     GPU plugins' frames leave for one actor stage each

Planning, per plugin:

1. Rate. ``sample_fps`` is the base rate. ``min_samples`` raises it so a short media item still yields that many grid
   points, measured over the span the frames actually cover. A held last frame does not widen the span, otherwise it
   would lower the rate the floor demands.
2. Grid. Grid timestamps start at the first display timestamp and reach the probed duration, so a tail the frames
   do not cover is still scored. Each grid point selects its nearest display frame.
3. Distinct frames and weights. Many grid points can land on one frame (a low frame rate or a held last frame). Each
   distinct frame is decoded and prepared once and carries a weight, the number of grid points that selected it, so
   the media item's score still averages over the whole grid. Past the last frame every further grid point selects that
   same frame, so those points are counted arithmetically rather than materialized.

A plugin without a ``RateSampledFilterConfig`` takes every display frame once with weight 1, and
``finish`` then requires every display frame to have been decoded.

Matching uses two timelines. Selection runs on the packet index's presented frames (``display_pts_ns``), but a decoded
frame is matched by its raw stream PTS (``display_pts_stream``), the value the decoder reports. A selected
frame the decoder never produces means the container index and the packet stream disagree, which ``finish`` treats as
invalid media and not as a partial filter result.

Per-device retention: a CPU plugin keeps only the small value ``prepare`` returns. A GPU plugin keeps its prepared
frames in one preallocated uint8 buffer, which ``gpu_frames`` hands to a later stage. CPU plugins must precede GPU
plugins in a block, so evaluation of the CPU prefix can reject a source before any frame is transported.

See ``docs/curator/design/curator-next-filters.md``.
"""

from collections import defaultdict
from collections.abc import Sequence
from typing import Any, cast

import av
import numpy as np
import numpy.typing as npt

from cosmos_curator.next.filters.base import FilterFrame, FrameFilter, FrameSample
from cosmos_curator.next.filters.config import FilterBlockConfig
from cosmos_curator.next.filters.config_base import RateSampledFilterConfig
from cosmos_curator.next.filters.contracts import FilterResult
from cosmos_curator.next.filters.decision import should_evaluate
from cosmos_curator.next.filters.frames import GpuFrames
from cosmos_curator.next.media.failures import InvalidMediaError, UnsupportedMediaError
from cosmos_curator.next.media.packet_index import PacketIndex
from cosmos_curator.next.media.spans import validate_display_extent
from cosmos_curator.sensors.sampling.grid import make_ts_grid, ts_grid_timestamp_count
from cosmos_curator.sensors.sampling.nearest import nearest_timestamp_indices


def _make_filter_grid(
    start_ns: int,
    *,
    sample_rate_hz: float,
    exclusive_end_ns: int,
) -> tuple[int, int, npt.NDArray[np.int64]]:
    try:
        return make_ts_grid(start_ns, sample_rate_hz=sample_rate_hz, exclusive_end_ns=exclusive_end_ns)
    except ValueError as exc:
        # RateSampledFilterConfig.sample_fps caps the base grid at a 2 ns step, which
        # make_ts_grid resolves for any grid small enough to allocate. Both callers
        # pass a positive rate and an end past the start, so a ValueError here comes
        # from a min_samples floor or display timestamps near the signed int64
        # nanosecond limit; both belong to this media item.
        msg = f"Filter sampling grid cannot be represented as distinct signed int64 nanosecond timestamps: {exc}"
        raise UnsupportedMediaError(msg) from exc


def _plan_rate_sampled_frames(
    timeline_ns: npt.NDArray[np.int64], duration_ns: int, sample_fps: float
) -> tuple[npt.NDArray[np.signedinteger[Any]], npt.NDArray[np.signedinteger[Any]]]:
    """Plan distinct display frame indices and their grid weights."""
    # Half a sample interval past the last timestamp keeps that frame
    # inside the grid. The probed end still applies when timestamps
    # stop earlier; ending at the last timestamp would leave that tail
    # unscored. round() ties to even, so from sample_fps 1e9 up the half
    # interval rounds to 0 and the half-open grid would end at, and so
    # exclude, the last timestamp; 1 ns is the smallest step that keeps it.
    # The base rate is capped at 500 MHz, so only a min_samples floor
    # reaches these rates; the clamp stays for it.
    half_step_ns = max(1, round(500_000_000 / sample_fps))
    selection_exclusive_end_ns = int(timeline_ns[-1]) + half_step_ns
    exclusive_end_ns = max(selection_exclusive_end_ns, int(timeline_ns[0]) + duration_ns)
    grid_start_ns = int(timeline_ns[0])
    tail_grid_points = 0
    if exclusive_end_ns > selection_exclusive_end_ns:
        tail_grid_points = ts_grid_timestamp_count(
            grid_start_ns,
            sample_rate_hz=sample_fps,
            exclusive_end_ns=exclusive_end_ns,
        ) - ts_grid_timestamp_count(
            grid_start_ns,
            sample_rate_hz=sample_fps,
            exclusive_end_ns=selection_exclusive_end_ns,
        )
    if tail_grid_points > 0:
        # Past the last-frame selection boundary every further grid point
        # snaps to the same display frame; score them by weight instead
        # of materializing the rest of the full-duration grid. make_ts_grid
        # derives each point from its index alone, so this shorter grid is
        # exactly the full grid's head.
        _, _, grid_ns = _make_filter_grid(
            grid_start_ns,
            sample_rate_hz=sample_fps,
            exclusive_end_ns=selection_exclusive_end_ns,
        )
        selected = nearest_timestamp_indices(timeline_ns, grid_ns)
        unique, weights = np.unique(selected, return_counts=True)
        last_frame_index = len(timeline_ns) - 1
        last_unique = int(np.searchsorted(unique, last_frame_index))
        if last_unique == len(unique) or unique[last_unique] != last_frame_index:
            unique = np.append(unique, last_frame_index)
            weights = np.append(weights, tail_grid_points)
        else:
            weights = weights.copy()
            weights[last_unique] += tail_grid_points
    else:
        _, _, grid_ns = _make_filter_grid(
            grid_start_ns,
            sample_rate_hz=sample_fps,
            exclusive_end_ns=exclusive_end_ns,
        )
        selected = nearest_timestamp_indices(timeline_ns, grid_ns)
        unique, weights = np.unique(selected, return_counts=True)
    return unique, weights


class FilterFrameCollector:
    """Prepare selected native-resolution frames during one host decode.

    Each plugin selects against the packet index's presented frames. Decoded
    frames match those targets by exact stream PTS. CPU plugins retain only
    prepared values; GPU plugins retain only their selected prepared frames.
    """

    def __init__(self, plugins: Sequence[FrameFilter[Any]], index: PacketIndex, duration_ns: int) -> None:
        """Plan every plugin's distinct target frames before decoding starts.

        A plugin without a ``RateSampledFilterConfig`` plans every display frame with weight 1.

        Args:
            plugins: Built plugins in their block's order, CPU plugins first.
            index: Packet index of the media item; grids sample its presented frames, and decoded frames match
                their stream PTS.
            duration_ns: Probed media duration. It bounds the span ``min_samples`` is spread over and extends the
                grid to the first display timestamp plus this duration, but never stops the grid before the last
                display frame. Construction refuses a display span past this duration, so each rate-sampled plugin
                plans within ``RateSampledFilterConfig.distinct_frame_ceiling(max_duration_ns)`` whenever
                ``duration_ns`` is at most that method's ``max_duration_ns`` argument.

        Raises:
            InvalidMediaError: If the display timeline is empty or its first-to-last span exceeds ``duration_ns``.
            UnsupportedMediaError: If a ``min_samples`` floor makes rounded grid timestamps collide, or if display
                timestamps make the planned grid leave the signed int64 nanosecond range.

        """
        validate_display_extent(index.display_pts_ns, duration_ns)
        self._plugins = tuple(plugins)
        self._side_data_kinds = {kind for plugin in self._plugins for kind in plugin.config.side_data}
        self._codec: str | None = None
        self._samples: list[FrameSample] = []
        self._cpu_prepared: dict[int, list[Any]] = {}
        self._gpu_frames: dict[int, npt.NDArray[np.uint8]] = {}
        self._targets: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)

        timeline_ns = index.display_pts_ns
        if len(timeline_ns) == 1:
            sampling_span_ns: float = duration_ns
        else:
            # Add one representative frame interval without treating a held
            # last frame as part of the span used to satisfy min_samples.
            median_interval_ns = float(np.median(np.diff(timeline_ns)))
            sampling_span_ns = min(
                duration_ns,
                int(timeline_ns[-1]) - int(timeline_ns[0]) + median_interval_ns,
            )
        for position, plugin in enumerate(self._plugins):
            if isinstance(plugin.config, RateSampledFilterConfig):
                sample_fps = plugin.config.sample_rate_hz(sampling_span_ns)
                unique, weights = _plan_rate_sampled_frames(timeline_ns, duration_ns, sample_fps)
            else:
                unique = np.arange(len(timeline_ns))
                weights = np.ones(len(timeline_ns), dtype=np.int64)
            # One decoded frame per distinct selection. On a grid the weight is
            # how many grid points landed on it, so a held frame still counts
            # for the tail without being decoded once per grid point.
            sample = FrameSample(
                pts_ns=timeline_ns[unique].astype(np.int64, copy=False),
                weights=weights.astype(np.int64, copy=False),
            )
            self._samples.append(sample)
            if plugin.config.device == "cpu":
                self._cpu_prepared[position] = [None] * len(unique)
            for unique_position, frame_position in enumerate(unique):
                stream_pts = int(index.display_pts_stream[frame_position])
                self._targets[stream_pts].append((position, unique_position))

    def configure_decoder(self, codec_context: av.codec.context.CodecContext) -> None:
        """Record the stream's libavcodec name for the plugins and enable the side data they declare.

        Call before the first decode: a codec exports side data only when its flag is set before it opens.
        """
        if self._side_data_kinds:
            codec_context.options["export_side_data"] = "+".join(sorted(self._side_data_kinds))
        self._codec = codec_context.name

    def wants(self, frame_pts: int) -> bool:
        """Return whether any plugin selected this raw stream PTS."""
        return frame_pts in self._targets

    def offer(self, frame_pts: int, frame: av.VideoFrame) -> None:
        """Prepare one decoded frame for every plugin that selected it.

        Those plugins share one ``FilterFrame``, so the frame is converted to RGB at most once.

        Raises:
            RuntimeError: If a plugin declares side data and the host has not configured the decoder.
            ValueError: If a GPU plugin prepares a frame with a non-uint8 dtype.
            InvalidMediaError: If a GPU plugin prepares a frame with a different shape than earlier samples.

        """
        if self._side_data_kinds and self._codec is None:
            msg = "Call configure_decoder(codec_context) before the first decode when a filter declares side data."
            raise RuntimeError(msg)
        filter_frame = FilterFrame(frame, self._codec)
        for position, unique_position in self._targets.pop(frame_pts):
            prepared = self._plugins[position].prepare(filter_frame)
            if position in self._cpu_prepared:
                self._cpu_prepared[position][unique_position] = prepared
                continue
            prepared_frame = cast("npt.NDArray[np.uint8]", prepared)
            # The collector buffer and Arrow transport carry uint8 bytes only;
            # another dtype would be converted or misread without an error.
            if prepared_frame.dtype != np.uint8:
                msg = (
                    f"filter {self._plugins[position].config.name!r} prepared frame must be uint8, "
                    f"got {prepared_frame.dtype}"
                )
                raise ValueError(msg)
            frames = self._gpu_frames.get(position)
            if frames is None:
                frames = np.empty((len(self._samples[position].weights), *prepared_frame.shape), dtype=np.uint8)
                self._gpu_frames[position] = frames
            elif prepared_frame.shape != frames.shape[1:]:
                # A plugin may size its buffer from each decoded frame; a resolution change within the media item
                # is invalid media, not a task failure like a wrong dtype on one plugin.
                msg = (
                    f"filter {self._plugins[position].config.name!r} prepared frame shape {prepared_frame.shape} "
                    f"differs from earlier frames {frames.shape[1:]}"
                )
                raise InvalidMediaError(msg)
            frames[unique_position] = prepared_frame

    def finish(self) -> None:
        """Refuse sampled PTS values that the decoder never produced.

        A missing target is invalid media, not a skipped filter: the container
        index and the packet stream disagree.
        """
        if self._targets:
            missing = sorted(self._targets)
            msg = (
                f"{len(missing)} sampled frame(s) not found in decoded frames; the container index may not match "
                f"the packet stream. Missing pts_stream: {missing[:5]}"
            )
            raise InvalidMediaError(msg)

    def cpu_results(self, block: FilterBlockConfig) -> list[FilterResult]:
        """Evaluate admitted CPU plugins in configured order.

        CPU plugins are a prefix. The first GPU plugin ends this pass; its
        frames leave through ``gpu_frames`` for a later actor stage.
        """
        results: list[FilterResult] = []
        for position, plugin in enumerate(self._plugins):
            # The block validator rejects a CPU plugin after a GPU plugin, so
            # the first GPU plugin is the end of this prefix.
            if plugin.config.device != "cpu":
                break
            if should_evaluate(plugin.config, results, block):
                results.append(plugin.evaluate(self._cpu_prepared[position], self._samples[position]))
        return results

    def gpu_frames(self, results: Sequence[FilterResult], block: FilterBlockConfig) -> dict[str, GpuFrames]:
        """Return distinct frames for each GPU plugin that still owes a result.

        Plugins the CPU results already made unnecessary are omitted, so the
        host does not transport their frames.
        """
        return {
            self._plugins[position].config.name: GpuFrames(
                frames=frames,
                pts_ns=self._samples[position].pts_ns,
                weights=self._samples[position].weights,
            )
            for position, frames in self._gpu_frames.items()
            if should_evaluate(self._plugins[position].config, results, block)
        }
