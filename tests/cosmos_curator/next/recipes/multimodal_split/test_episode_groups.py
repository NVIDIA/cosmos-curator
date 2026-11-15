# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded episode groups share reads without sharing completion or retry outcomes."""

import json
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import av
import pyarrow as pa
import pytest
import tenacity
from botocore.exceptions import EndpointConnectionError

from cosmos_curator.core.sensors.utils import video
from cosmos_curator.next.recipes.multimodal_split import output_index, processing, split, storage
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.plan import (
    EPISODE_GROUP_SCHEMA,
    PLANNING_RESULT_SCHEMA,
    group_episode_plans,
    plan_episodes_batch,
    span_planner,
)
from cosmos_curator.next.recipes.multimodal_split.reports import InputDataError

from .conftest import LocalPipeline


@pytest.fixture
def four_episodes(
    tmp_path: Path, make_session: Callable[..., Path], make_config: Callable[..., ResolvedMultimodalSplitConfig]
) -> tuple[ResolvedMultimodalSplitConfig, pa.Table]:
    """Four one-second clips with decode windows overlapping at GOP boundaries."""
    session = make_session(tmp_path / "input", "session", frames=120, gop_size=45)
    config = make_config(session.parent, tmp_path / "grouped")
    plans = span_planner({"source_session_id": session.name, "session_uri": str(session)}, config=config)
    assert len(plans) == 4
    return config, pa.Table.from_pylist(plans, schema=PLANNING_RESULT_SCHEMA)


def test_planning_emits_partial_groups_without_crossing_sessions_sources_or_gaps(
    tmp_path: Path, make_session: Callable[..., Path], make_config: Callable[..., ResolvedMultimodalSplitConfig]
) -> None:
    """Session tails are emitted immediately and retain every episode exactly once."""
    root = tmp_path / "input"
    sessions = [make_session(root, name, frames=frames) for name, frames in (("first", 150), ("second", 60))]
    config = make_config(root, tmp_path / "output")
    table = pa.Table.from_pylist([{"source_session_id": s.name, "session_uri": str(s)} for s in sessions])
    groups = [group for group in plan_episodes_batch(table, config=config)["episode_plans"].to_pylist() if group]
    assert [len(group) for group in groups] == [4, 1, 2]
    assert all(len({p["source_session_id"] for p in group}) == 1 for group in groups)
    assert len({p["episode_id"] for group in groups for p in group}) == 7
    first = groups[0]
    gap = pa.Table.from_pylist([first[0], first[2]], schema=PLANNING_RESULT_SCHEMA)
    assert [len(g) for g in group_episode_plans(gap)["episode_plans"].to_pylist()] == [1, 1]
    first[1]["sources"][0]["timeline_sha256"] = "0" * 64
    changed = pa.Table.from_pylist(first[:3], schema=PLANNING_RESULT_SCHEMA)
    assert [len(g) for g in group_episode_plans(changed)["episode_plans"].to_pylist()] == [1, 1, 1]
    assert group_episode_plans(PLANNING_RESULT_SCHEMA.empty_table()).num_rows == 0


def test_grouping_reads_fewer_packets_with_one_stream_and_decoder(
    four_episodes: tuple[ResolvedMultimodalSplitConfig, pa.Table],
    monkeypatch: pytest.MonkeyPatch,
    record_property: Callable[[str, object], None],
) -> None:
    """Real decode/encode output is unchanged with one planned source and decoder per group."""
    config, plans = four_episodes
    reads: Counter[str] = Counter()
    source = processing.open_range_reader
    packets = video.iter_indexed_video_packets
    lookup = Mock(wraps=output_index.find_output_index)
    monkeypatch.setattr(output_index, "find_output_index", lookup)
    monkeypatch.setattr(processing, "find_output_index", lookup)

    @contextmanager
    def counted_source(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- preserve planned source options
        reads["opens"] += 1
        with source(*args, **kwargs) as stream:
            yield stream

    def counted_packets(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- preserve indexed packet options
        reads["decoders"] += 1
        return packets(*args, **kwargs)

    monkeypatch.setattr(processing, "open_range_reader", counted_source)
    monkeypatch.setattr(video, "iter_indexed_video_packets", counted_packets)
    baseline_config = config.model_copy(
        update={"output": config.output.model_copy(update={"path": config.output.path + "-baseline"})}
    )
    baseline = [
        LocalPipeline(config=baseline_config)(
            group_episode_plans(pa.Table.from_pylist([p], schema=PLANNING_RESULT_SCHEMA))
        ).to_pylist()[0]
        for p in plans.to_pylist()
    ]
    independent_reads = reads.copy()
    reads.clear()
    lookup.reset_mock()
    result = LocalPipeline(config=config)(group_episode_plans(plans)).to_pylist()
    assert independent_reads["opens"] == independent_reads["decoders"] == 4
    assert reads["opens"] == reads["decoders"] == 1
    assert lookup.call_count == 4  # One reuse check per camera clip; successful commits need no readback.
    record_property("independent_streams", independent_reads["opens"])
    record_property("grouped_streams", reads["opens"])
    for actual, expected in zip(result, baseline, strict=True):
        assert actual["episode_id"] == expected["episode_id"]
        assert actual["assembly_status"] == "complete"
        a, e = actual["camera_media"][0], expected["camera_media"][0]
        assert Path(a["media_location"]).read_bytes() == Path(e["media_location"]).read_bytes()
        assert a["media_sha256"] == e["media_sha256"]


@pytest.mark.parametrize("defect", ["empty", "oversized", "gap", "source", "session"])
def test_actor_rejects_invalid_groups_before_creating_artifacts(
    four_episodes: tuple[ResolvedMultimodalSplitConfig, pa.Table], monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    """A malformed group cannot read another session's camera under the wrong episode identity."""
    config, plans = four_episodes
    rows = plans.to_pylist()
    if defect == "empty":
        rows = []
    elif defect == "oversized":
        rows += rows[:1]
    elif defect == "gap":
        rows = [rows[0], rows[2]]
    elif defect == "source":
        rows[1]["sources"][0]["sensor_uri"] += ".different"
    else:
        rows[1]["source_session_id"] = "another-session"
    create = Mock(side_effect=AssertionError("created artifacts for an invalid group"))
    monkeypatch.setattr(processing.EpisodeSplitter, "_read", create)
    groups = pa.Table.from_pylist([{"episode_plans": rows}], schema=EPISODE_GROUP_SCHEMA)
    with pytest.raises(ValueError, match="adjacent episodes"):
        LocalPipeline(config=config)(groups)
    create.assert_not_called()


def test_group_replay_uses_receipts_without_encoding_again(
    four_episodes: tuple[ResolvedMultimodalSplitConfig, pa.Table], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replaying a group preserves each clip's identity and reuses completed media."""
    config, plans = four_episodes
    actor = LocalPipeline(config=config)
    groups = group_episode_plans(plans)
    expected = actor(groups)
    encode = Mock(side_effect=AssertionError("encoded an existing clip"))
    monkeypatch.setattr(processing, "encode_frames_to_path", encode)
    assert actor(groups).equals(expected)
    encode.assert_not_called()


def test_decode_failure_reopens_for_later_episodes_without_repeating_successes(
    four_episodes: tuple[ResolvedMultimodalSplitConfig, pa.Table],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A packet decode failure drops its episode and preserves earlier and later outputs."""
    config, plans = four_episodes
    packets = video.iter_indexed_video_packets
    interrupted = False
    starts = []
    encodes = Counter()
    encode = processing.encode_frames_to_path

    def disconnect(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- inject a packet-read outage
        nonlocal interrupted
        starts.append(int(args[1].offset[kwargs["start_decode_index"]]))
        for index, packet in packets(*args, **kwargs):
            if index == 65 and not interrupted:
                interrupted = True
                message = "bad indexed frame"
                raise av.error.InvalidDataError(22, message)
            yield index, packet

    def observed_encode(frames: Any, path: Path, **kwargs: Any) -> int:  # noqa: ANN401 -- observe encoder retries
        encodes[path.stem] += 1
        return encode(frames, path, **kwargs)

    monkeypatch.setattr(video, "iter_indexed_video_packets", disconnect)
    monkeypatch.setattr(processing, "encode_frames_to_path", observed_encode)
    monkeypatch.setattr(storage, "_STORAGE_RETRY_WAIT", tenacity.wait_none())
    rows = LocalPipeline(config=config)(group_episode_plans(plans)).to_pylist()
    expected = ["complete", "complete", "dropped", "complete"]
    assert [r["assembly_status"] for r in rows] == expected
    assert len(starts) == 2
    assert starts[0] < starts[1]
    assert [encodes[p["episode"]["clip_id"]] for p in plans.to_pylist()] == [1, 1, 1, 1]
    assert "sample_and_encode" in capfd.readouterr().err


@pytest.mark.parametrize("failure", ["camera", "manifest"])
def test_one_failed_episode_preserves_earlier_and_later_siblings(
    four_episodes: tuple[ResolvedMultimodalSplitConfig, pa.Table],
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    failure: str,
) -> None:
    """An exhausted clip retry or manifest failure does not erase another episode's artifacts."""
    config, plans = four_episodes
    failed_id = plans.to_pylist()[1]["episode"]["clip_id"]
    process = processing.EpisodeSplitter._encode_camera
    manifest = split.write_clip_manifest
    attempts = 0

    def unavailable_clip(
        self: processing.EpisodeSplitter,
        window: processing.StreamingCameraData,
        entry: dict[str, Any],
        source: dict[str, Any],
    ) -> Any:  # noqa: ANN401 -- inject an encode failure
        nonlocal attempts
        if entry["clip_id"] == failed_id:
            attempts += 1
            message = "controlled encoder failure"
            raise InputDataError(message)
        return process(self, window, entry, source)

    def unavailable_manifest(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401 -- inject a manifest outage
        nonlocal attempts
        if args[1] == failed_id:
            attempts += 1
            raise EndpointConnectionError(endpoint_url="https://unavailable.example")
        manifest(*args, **kwargs)

    monkeypatch.setattr(storage, "_STORAGE_RETRY_WAIT", tenacity.wait_none())
    if failure == "camera":
        monkeypatch.setattr(processing.EpisodeSplitter, "_encode_camera", unavailable_clip)
    else:
        monkeypatch.setattr(split, "write_clip_manifest", unavailable_manifest)
    if failure == "manifest":
        with pytest.raises(EndpointConnectionError):
            LocalPipeline(config=config)(group_episode_plans(plans))
        assert attempts == 3
        assert "Storage operation failed" in capfd.readouterr().err
        return
    rows = LocalPipeline(config=config)(group_episode_plans(plans)).to_pylist()
    expected = ["complete", "dropped", "complete", "complete"]
    assert [r["assembly_status"] for r in rows] == expected
    assert attempts == (1 if failure == "camera" else 3)
    assert rows[0]["failures_json"] is None
    for row in rows:
        if row["assembly_status"] == "complete":
            assert Path(row["camera_media"][0]["media_location"]).is_file()
    assert json.loads(rows[1]["failures_json"])
    assert ("sample_and_encode" if failure == "camera" else "Storage operation failed") in capfd.readouterr().err


@pytest.mark.parametrize("defect", ["offset", "empty_packet"])
def test_invalid_later_read_range_preserves_the_groups_readable_prefix(
    four_episodes: tuple[ResolvedMultimodalSplitConfig, pa.Table],
    monkeypatch: pytest.MonkeyPatch,
    defect: str,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Upfront range validation isolates the bad episode rather than dropping the whole group."""
    import lance  # noqa: PLC0415 -- only this test edits the input manifest

    config, plans = four_episodes
    dataset = lance.dataset(config.input.mp4_index_uri)
    rows = dataset.to_table().to_pylist()
    if defect == "offset":
        rows[0]["frames"][90]["offset"] = rows[0]["media_size_bytes"]
    else:
        rows[0]["frames"][90]["size"] = 0
    lance.write_dataset(pa.Table.from_pylist(rows, schema=dataset.schema), config.input.mp4_index_uri, mode="overwrite")
    encode = Mock(wraps=processing.encode_frames_to_path)
    monkeypatch.setattr(processing, "encode_frames_to_path", encode)
    result = LocalPipeline(config=config)(group_episode_plans(plans)).to_pylist()
    assert [r["assembly_status"] for r in result] == ["complete", "complete", "complete", "dropped"]
    assert encode.call_count == 3
    expected = "range" if defect == "offset" else "empty packet"
    assert expected in json.loads(result[-1]["failures_json"])[0]["message"]
    assert "Failed session" in capfd.readouterr().err
