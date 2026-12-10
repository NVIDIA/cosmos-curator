# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU smoke test through actual FFmpeg, clip upload, and atomic Lance enrichment."""

import shutil
import subprocess
from pathlib import Path
from typing import Any

import lance
import pyarrow as pa
import pytest

from cosmos_curator.next.enrichment.execution import selection_datasource
from cosmos_curator.next.enrichment.inputs import open_enrichment_input
from cosmos_curator.next.media.fetch import FetchMediaBytes
from cosmos_curator.next.media.ffmpeg import assert_video_encoder_available, probe_video_path
from cosmos_curator.next.recipes.video_cut import fixed_stride
from cosmos_curator.next.recipes.video_cut.config import ResolvedVideoCutConfig
from cosmos_curator.next.recipes.video_cut.contracts import INPUT_SCHEMA, expand_sources, make_source_id, make_span_id
from cosmos_curator.next.recipes.video_transcode import processing
from cosmos_curator.next.recipes.video_transcode.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_transcode.config import ResolvedVideoTranscodeConfig
from cosmos_curator.next.recipes.video_transcode.contracts import READ_COLUMNS
from tests.cosmos_curator.next.enrichment.helpers import attempt_all, publish_attempt


@pytest.mark.integration
def test_real_ffmpeg_clips_publish_and_probe(
    config: ResolvedVideoTranscodeConfig, dataset: lance.LanceDataset, source_path: Path, fetch_source: FetchMediaBytes
) -> None:
    """A four-second MP4 becomes four readable clips while span rows stay unchanged."""
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None, "FFmpeg is not installed"
    assert_video_encoder_available("libopenh264")
    subprocess.run(  # noqa: S603 -- fixed test generator and an explicitly resolved executable
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:size=64x64:rate=10:duration=4",
            "-c:v",
            "libopenh264",
            "-b:v",
            "100K",
            str(source_path),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    spans = dataset.to_table()
    index = spans.schema.get_field_index("source_size_bytes")
    spans = spans.set_column(index, spans.schema.field(index), pa.array([source_path.stat().st_size] * spans.num_rows))
    original = lance.write_dataset(
        spans, dataset.uri, mode="overwrite", data_storage_version="2.2", max_rows_per_file=2
    )
    attempt = attempt_all(open_enrichment_input(resolve_bindings(config)))
    result_schema = attempt.input.bindings.spec.result_schema
    datasource = selection_datasource(attempt, columns=READ_COLUMNS)
    inputs = pa.concat_tables([batch for task in datasource.get_read_tasks(2) for batch in task()])
    downloaded = fetch_source(processing.group_source_spans(inputs).to_pylist()[0])
    encoded = pa.Table.from_pylist(list(processing.transcode_source(downloaded, config=config)))
    results = processing.upload_clips(encoded, config=config, result_schema=result_schema)
    assert results.schema.equals(result_schema, check_metadata=True)
    completed = publish_attempt(results, attempt).dataset
    assert completed.version == original.version + 1
    assert completed.count_rows() == 4
    for row in completed.to_table(columns=["clip_uri", "clip_size_bytes", "clip_duration_ns"]).to_pylist():
        clip = Path(row["clip_uri"])
        assert clip.stat().st_size == row["clip_size_bytes"]
        metadata = probe_video_path(clip)
        assert metadata.duration_ns == row["clip_duration_ns"] == 1_000_000_000
        assert metadata.video_codec == "h264"


@pytest.mark.integration
def test_real_ffmpeg_skips_a_span_without_frame_starts(
    config: ResolvedVideoTranscodeConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finish a span inside a variable-rate frame gap without an FFmpeg output."""
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None, "FFmpeg is not installed"
    assert_video_encoder_available("libopenh264")
    source_path = tmp_path / "gap.mp4"
    subprocess.run(  # noqa: S603 -- fixed test generator and an explicitly resolved executable
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=10:duration=4",
            "-vf",
            "select='not(between(n,10,29))'",
            "-fps_mode:v",
            "passthrough",
            "-enc_time_base:v",
            "filter",
            "-c:v",
            "libopenh264",
            "-b:v",
            "100K",
            str(source_path),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    source_id = make_source_id(str(source_path))
    spans = [
        {
            "span_id": make_span_id(source_id, 0, 1_000_000_000),
            "fragment_id": 0,
            "row_offset": 0,
            "start_ns": 0,
            "end_ns": 1_000_000_000,
        },
        {
            "span_id": make_span_id(source_id, 1_200_000_000, 2_800_000_000),
            "fragment_id": 0,
            "row_offset": 1,
            "start_ns": 1_200_000_000,
            "end_ns": 2_800_000_000,
        },
    ]
    encoded_spans: list[tuple[int, int]] = []
    encode = processing._encode

    def record_encode(
        source: Path,
        outputs: tuple,
        settings: object,
        *,
        timeline: object,
        config: ResolvedVideoTranscodeConfig,
    ) -> None:
        encoded_spans.extend((span.start_ns, span.end_ns) for span, _ in outputs)
        encode(source, outputs, settings, timeline=timeline, config=config)

    monkeypatch.setattr(processing, "_encode", record_encode)
    rows = list(
        processing.transcode_source(
            {
                "source_id": source_id,
                "source_frame_rate": 10.0,
                "spans": spans,
                "media_bytes": source_path.read_bytes(),
            },
            config=config,
        )
    )
    assert len(rows) == 2
    by_span_id = {row["span_id"]: row for row in rows}
    success = by_span_id[spans[0]["span_id"]]
    terminal = by_span_id[spans[1]["span_id"]]
    assert encoded_spans == [(0, 1_000_000_000)]
    assert probe_video_path(_write_clip(tmp_path / "success.mp4", success["clip_bytes"])).frame_count == 10
    assert terminal["transcode_error_type"] == "no_frames"
    assert terminal["clip_bytes"] is None


@pytest.mark.integration
@pytest.mark.parametrize(
    ("input_rate", "expected_error"),
    [(15.0, "unsupported_frame_rate"), (90_000.0, "unsupported_frame_rate"), (29.97, None)],
)
def test_integer_transcode_rejects_gross_source_frame_rate_mismatch(
    config: ResolvedVideoTranscodeConfig,
    span_rows: list[dict[str, Any]],
    fetch_source: FetchMediaBytes,
    input_rate: float,
    expected_error: str | None,
) -> None:
    """Reject only a rate that would put a 30 fps source on a different integer grid."""
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None, "FFmpeg is not installed"
    span = dict(span_rows[0], fragment_id=0, row_offset=0)
    source_path = Path(span["source_uri"])
    generator = "color=c=blue:size=64x64:rate=30:duration=4"
    subprocess.run(  # noqa: S603 -- fixed test generator and an explicitly resolved executable
        [ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", generator, "-c:v", "libopenh264", str(source_path)],
        check=True,
        capture_output=True,
        timeout=30,
    )
    metadata = probe_video_path(source_path)
    assert metadata.frame_rate == 30
    span["source_size_bytes"] = source_path.stat().st_size
    span["source_frame_rate"] = metadata.frame_rate
    span["source_frame_count"] = metadata.frame_count
    source = processing.group_source_spans(pa.Table.from_pylist([span])).to_pylist()[0]
    source["source_frame_rate"] = input_rate
    config = config.model_copy(update={"transcode": config.transcode.model_copy(update={"integer_frame_rate": True})})

    (row,) = processing.transcode_source(fetch_source(source), config=config)

    assert row["transcode_error_type"] == expected_error, f"Clip duration: {row['clip_duration_ns']} ns"
    if expected_error is None:
        assert row["clip_duration_ns"] == 1_000_000_000
    else:
        assert row["clip_bytes"] is None


@pytest.mark.integration
def test_integer_transcode_rejects_cutter_rate_from_incomplete_hybrid_index(
    config: ResolvedVideoTranscodeConfig, source_path: Path, fetch_source: FetchMediaBytes
) -> None:
    """Reject the classic sample table's 90,000 fps when the whole hybrid track averages 30 fps."""
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None, "FFmpeg is not installed"
    generator = "testsrc2=size=64x64:rate=30"
    ticks = "settb=1/90000,setpts='if(lt(N,8),N,N*3000)'"
    input_args = ["-v", "error", "-y", "-f", "lavfi", "-i", generator, "-frames:v", "12"]
    encode_args = ["-c:v", "libopenh264", "-g", "4", "-vf", ticks, "-enc_time_base:v", "filter"]
    timing_args = ["-fps_mode:v", "passthrough", "-video_track_timescale", "90000"]
    fragment_args = ["-movflags", "+frag_keyframe+global_sidx+default_base_moof"]
    subprocess.run(  # noqa: S603 -- fixed test generator and an explicitly resolved executable
        [ffmpeg, *input_args, *encode_args, *timing_args, *fragment_args, str(source_path)],
        check=True,
        capture_output=True,
        timeout=30,
    )
    uri = str(source_path)
    cut = ResolvedVideoCutConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "video-cut",
            "input": {"uris": [uri]},
            "output": {"media_root": str(source_path.parent / "cut")},
            "split": {"duration_s": 1, "stride_s": 1, "min_duration_s": 0.001},
        }
    )
    sources = pa.Table.from_pylist([{"source_uri": uri, "source_id": make_source_id(uri)}], schema=INPUT_SCHEMA)
    plan = fixed_stride.plan_sources(sources, split=cut.split, execution=cut.execution)
    span = pa.concat_tables(list(expand_sources(plan))).to_pylist()[0]
    assert span["source_frame_rate"] == 90_000.0
    work = processing.group_source_spans(pa.Table.from_pylist([dict(span, fragment_id=0, row_offset=0)]))
    config = config.model_copy(update={"transcode": config.transcode.model_copy(update={"integer_frame_rate": True})})

    (row,) = processing.transcode_source(fetch_source(work.to_pylist()[0]), config=config)

    assert row["transcode_error_type"] == "unsupported_frame_rate"
    assert row["clip_bytes"] is None


def _write_clip(path: Path, payload: bytes) -> Path:
    """Write one encoded payload for a real probe assertion."""
    path.write_bytes(payload)
    return path
