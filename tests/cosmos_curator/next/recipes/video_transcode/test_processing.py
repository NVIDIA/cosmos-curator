# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Download reuse, FFmpeg batching, and media durability before checkpointing."""

from collections.abc import Callable
from contextlib import closing
from fractions import Fraction
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import attrs
import pyarrow as pa
import pytest

from cosmos_curator.core.utils.misc import retry_utils
from cosmos_curator.next.enrichment import inputs
from cosmos_curator.next.enrichment.execution import selection_datasource
from cosmos_curator.next.media import video_timeline
from cosmos_curator.next.media.failures import InvalidMediaError, ProbeError, UnsupportedMediaError
from cosmos_curator.next.media.fetch import FetchMediaBytes
from cosmos_curator.next.media.ffmpeg import TranscodeError, VideoMetadata
from cosmos_curator.next.media.spans import Span, SpanTimeline
from cosmos_curator.next.media.video_timeline import IndexedSpanTimeline, ProbedVideo
from cosmos_curator.next.recipes.video_cut.contracts import make_span_id
from cosmos_curator.next.recipes.video_transcode import processing
from cosmos_curator.next.recipes.video_transcode.config import ResolvedVideoTranscodeConfig, UnsupportedFrameRateError
from cosmos_curator.next.recipes.video_transcode.contracts import (
    CLIP_FIELDS,
    READ_COLUMNS,
    TranscodeErrorType,
    make_transcode_error_result,
)
from cosmos_curator.next.utils.media_reader import MediaIntegrityError, MediaObjectReader, MediaTransportError
from tests.cosmos_curator.next.enrichment.helpers import attempt_all

_CLIP_BYTES = pa.field("clip_bytes", pa.large_binary(), nullable=False)
_TIMELINE = IndexedSpanTimeline(
    start_ns=0,
    time_base=Fraction(1, 90_000),
    keyframe_ticks=(0,),
    display_pts_stream=(0, 90_000, 180_000, 270_000),
)
_PROBED = ProbedVideo(timeline=_TIMELINE, video_codec="h264", video_bit_rate=1_000_000)
_CLIP_METADATA = VideoMetadata(1_000_000_000, 64, 64, 10.0, 10, "h264")


def _write_stub_clips(
    _source: Path,
    outputs: tuple[tuple[Span, Path], ...],
    _settings: object,
    *,
    timeline: SpanTimeline,
    config: object,  # noqa: ARG001
) -> None:
    assert timeline == _TIMELINE
    for _, path in outputs:
        path.write_bytes(b"clip")


def _stub_transcode(
    monkeypatch: pytest.MonkeyPatch,
    *,
    source_probe: ProbedVideo | Callable[[Path], ProbedVideo] = _PROBED,
    encode: Callable[..., None] = _write_stub_clips,
    clip_probe: Callable[..., VideoMetadata] | None = None,
) -> None:
    monkeypatch.setattr(processing, "assert_video_encoder_available", lambda _: None)
    monkeypatch.setattr(processing, "probe_video", source_probe if callable(source_probe) else lambda _: source_probe)
    monkeypatch.setattr(processing, "_encode", encode)
    monkeypatch.setattr(
        processing,
        "probe_video_path",
        clip_probe if clip_probe is not None else lambda *_args, **_kwargs: _CLIP_METADATA,
    )


def _read_spans(enrichment_input: inputs.EnrichmentInput) -> pa.Table:
    """Read every pending span with row addresses, as the checkpointed plan does, without Ray."""
    datasource = selection_datasource(attempt_all(enrichment_input), columns=READ_COLUMNS)
    return pa.concat_tables([table for task in datasource.get_read_tasks(2) for table in task()])


def _source_after_last_frame(fetch_source: FetchMediaBytes, enrichment_input: inputs.EnrichmentInput) -> dict[str, Any]:
    """Build one source row whose span starts after the indexed display timeline."""
    spans = _read_spans(enrichment_input)
    row = spans.to_pylist()[0]
    row["start_ns"] = 4_000_000_000
    row["end_ns"] = 5_000_000_000
    row["span_id"] = make_span_id(row["source_id"], row["start_ns"], row["end_ns"])
    table = pa.Table.from_pylist([row], schema=spans.schema)
    return fetch_source(processing.group_source_spans(table).to_pylist()[0])


def test_group_source_spans_requires_consistent_source_metadata(
    enrichment_input: inputs.EnrichmentInput,
) -> None:
    """Each grouped download row carries one frame rate for the source."""
    spans = _read_spans(enrichment_input)
    row = processing.group_source_spans(spans).to_pylist()[0]
    assert row["source_frame_rate"] == 10.0
    bad = spans.set_column(
        spans.schema.get_field_index("source_frame_rate"),
        spans.schema.field("source_frame_rate"),
        pa.array([20.0 if index == 0 else 10.0 for index in range(spans.num_rows)]),
    )
    with pytest.raises(ValueError, match="frame rate"):
        processing.group_source_spans(bad)


def test_download_once_and_stream_bounded_clips(
    fetch_source: FetchMediaBytes,
    config: ResolvedVideoTranscodeConfig,
    enrichment_input: inputs.EnrichmentInput,
    source_path: Path,
    result_schema: pa.Schema,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A downloaded source crosses the stage boundary without relying on its original path."""
    spans = _read_spans(enrichment_input)
    calls = []
    download = MediaObjectReader._download

    def download_once(reader: MediaObjectReader, source: str) -> bytes:
        calls.append("download")
        return download(reader, source)

    def encode(
        _source: Path,
        outputs: tuple,
        _settings: object,
        *,
        timeline: SpanTimeline,
        config: object,  # noqa: ARG001
    ) -> None:
        assert _source.read_bytes() == b"source-video"
        assert timeline == _TIMELINE
        calls.append(f"encode-{len(outputs)}")
        for _, path in outputs:
            path.write_bytes(b"encoded-clip")

    monkeypatch.setattr(MediaObjectReader, "_download", download_once)
    _stub_transcode(monkeypatch, encode=encode)
    downloaded = fetch_source(processing.group_source_spans(spans).to_pylist()[0])
    assert calls == ["download"]
    source_path.unlink()
    iterator = processing.transcode_source(downloaded, config=config)
    first = next(iterator)
    assert calls == ["download", "encode-2"]
    assert "media_bytes" not in downloaded
    rows = [first, *iterator]
    assert calls == ["download", "encode-2", "encode-2"]
    assert len(rows) == 4
    terminal = processing.upload_clips(pa.Table.from_pylist(rows), config=config, result_schema=result_schema)
    assert terminal.schema.equals(result_schema, check_metadata=True)
    for uri in terminal["clip_uri"].to_pylist():
        assert Path(uri).read_bytes() == b"encoded-clip"


@pytest.mark.parametrize("num_clips", [0, 1, 4])
def test_upload_batch_preserves_result_schema(
    config: ResolvedVideoTranscodeConfig, results: pa.Table, result_schema: pa.Schema, num_clips: int
) -> None:
    """Empty and inferred batches normalize field types, metadata, and span addresses."""
    expected = results.slice(0, num_clips)
    field = result_schema.field("clip_frame_count")
    expected = expected.set_column(expected.schema.get_field_index(field.name), field, pa.nulls(num_clips, field.type))
    payloads = [bytes([index]) * 50 for index in range(num_clips)]
    batch = expected.append_column(_CLIP_BYTES, pa.array(payloads, type=pa.large_binary()))
    if num_clips:
        batch = pa.Table.from_pylist(batch.to_pylist())
    uploaded = processing.upload_clips(batch, config=config, result_schema=result_schema)
    assert uploaded.schema.equals(result_schema, check_metadata=True)
    assert uploaded.equals(expected)
    for uri, payload in zip(uploaded["clip_uri"].to_pylist(), payloads, strict=True):
        assert Path(uri).read_bytes() == payload


@pytest.mark.parametrize("include_success", [False, True])
def test_upload_passes_terminal_rows_without_media(
    config: ResolvedVideoTranscodeConfig,
    results: pa.Table,
    result_schema: pa.Schema,
    monkeypatch: pytest.MonkeyPatch,
    *,
    include_success: bool,
) -> None:
    """Preserve all-terminal and mixed schemas without uploading terminal rows."""
    rows = results.slice(0, 2).to_pylist()
    terminal = {
        **make_transcode_error_result(
            rows[0],
            contract_id=config.transcode.contract_id,
            error_type=TranscodeErrorType.NO_FRAMES,
            error_message="Span contains no frame start",
        ),
        "clip_bytes": None,
    }
    batch_rows = [terminal]
    if include_success:
        rows[1]["clip_bytes"] = b"x" * 50
        batch_rows.append(rows[1])
    upload = Mock()
    monkeypatch.setattr(processing, "upload_bytes", upload)
    uploaded = processing.upload_clips(pa.Table.from_pylist(batch_rows), config=config, result_schema=result_schema)
    assert uploaded.schema.equals(result_schema, check_metadata=True)
    assert uploaded["transcode_error_type"][0].as_py() == TranscodeErrorType.NO_FRAMES
    assert upload.call_count == int(include_success)


def test_span_after_last_frame_yields_no_frames_result(
    fetch_source: FetchMediaBytes,
    config: ResolvedVideoTranscodeConfig,
    enrichment_input: inputs.EnrichmentInput,
    monkeypatch: pytest.MonkeyPatch,
    loguru_records: list[dict[str, Any]],
) -> None:
    """Yield one complete no_frames row without encoding an out-of-range span."""
    source = _source_after_last_frame(fetch_source, enrichment_input)
    encode = Mock()
    _stub_transcode(monkeypatch, encode=encode)
    rows = list(processing.transcode_source(source, config=config))
    assert len(rows) == 1
    row = rows[0]
    assert row["transcode_error_type"] == TranscodeErrorType.NO_FRAMES
    assert row["transcode_error_message"]
    assert all(row[field.name] is None for field in CLIP_FIELDS if field.name.startswith("clip_"))
    assert row["clip_bytes"] is None
    (warning,) = [record["message"] for record in loguru_records if record["level"].name == "WARNING"]
    assert "contains no frame start" in warning
    encode.assert_not_called()


def test_refused_source_yields_one_terminal_result_per_span(
    fetch_source: FetchMediaBytes,
    config: ResolvedVideoTranscodeConfig,
    enrichment_input: inputs.EnrichmentInput,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finish every span when the staged source has a permanent media failure."""
    spans = _read_spans(enrichment_input)
    source = fetch_source(processing.group_source_spans(spans).to_pylist()[0])
    source_id = source["source_id"]
    span_count = len(source["spans"])
    refusal = InvalidMediaError("duplicate presentation timestamps")
    encode = Mock()
    log = Mock()

    _stub_transcode(monkeypatch, source_probe=Mock(side_effect=refusal), encode=encode)
    monkeypatch.setattr(processing, "logger", log)
    rows = list(processing.transcode_source(source, config=config))

    assert len(rows) == span_count
    assert {row["span_id"] for row in rows} == set(spans["span_id"].to_pylist())
    for row in rows:
        assert row["transcode_error_type"] == TranscodeErrorType.INVALID_SOURCE
        assert source_id in row["transcode_error_message"]
        assert "InvalidMediaError: duplicate presentation timestamps" in row["transcode_error_message"]
        assert all(row[field.name] is None for field in CLIP_FIELDS if field.name.startswith("clip_"))
        assert row["clip_bytes"] is None
    log.warning.assert_called_once_with(
        "video_transcode source {} refused for {} spans by {}: {}",
        source_id,
        span_count,
        "InvalidMediaError",
        refusal,
    )
    encode.assert_not_called()


@pytest.mark.parametrize(
    ("ticks_per_second", "pts", "frame_rate", "accepted"),
    [
        pytest.param(1_000, [round(k * Fraction(2_000, 49)) for k in range(245)], 24, True, id="cfr-24.5"),
        pytest.param(90_000, [round(k * Fraction(180_000, 47)) for k in range(701)], 23, True, id="cfr-23.5"),
        pytest.param(90_000, [round(k * Fraction(180_000, 59)) for k in range(40)], 29, True, id="cfr-29.5"),
        pytest.param(
            90_000,
            [*range(0, 60_000, 3_000), *range(60_000, 66_300, 630), *range(68_670, 116_670, 3_000)],
            35,
            True,
            id="vfr-46-frames",
        ),
        pytest.param(1_000, [0, 17, 33], 60, True, id="cfr-60-three-frames"),
        pytest.param(90_000, list(range(0, 360_000, 3_000)), 29, False, id="cfr-30-refuses-29"),
        pytest.param(90_000, list(range(0, 360_000, 3_000)), 31, False, id="cfr-30-refuses-31"),
        pytest.param(90_000, list(range(0, 360_000, 3_000)), 90_000, False, id="cfr-30-refuses-90000"),
        pytest.param(
            90_000,
            [*range(0, 450_000, 3_000), *range(720_000, 1_170_000, 3_000)],
            20,
            False,
            id="cfr-30-mid-pause-refuses-20",
        ),
    ],
)
def test_integer_frame_rate_matches_displayed_frames(
    ticks_per_second: int, pts: list[int], frame_rate: int, *, accepted: bool
) -> None:
    """Accept quantized frame rates without treating a midstream pause as a final hold."""
    timeline = IndexedSpanTimeline(
        start_ns=0, time_base=Fraction(1, ticks_per_second), keyframe_ticks=(pts[0],), display_pts_stream=tuple(pts)
    )
    if not accepted:
        with pytest.raises(UnsupportedFrameRateError, match=rf"rounds to {frame_rate}, outside"):
            processing._validate_integer_frame_rate(frame_rate, float(frame_rate), timeline)
        return
    processing._validate_integer_frame_rate(frame_rate, float(frame_rate), timeline)


@pytest.mark.parametrize("source_frame_rate", [0.25, 0.5])
def test_slow_source_finishes_all_spans_without_encoding(
    config: ResolvedVideoTranscodeConfig,
    span_rows: list[dict[str, Any]],
    fetch_source: FetchMediaBytes,
    monkeypatch: pytest.MonkeyPatch,
    loguru_records: list[dict[str, Any]],
    source_frame_rate: float,
) -> None:
    """Refuse the integer rendition for every span, even one without an indexed frame."""
    config = config.model_copy(update={"transcode": config.transcode.model_copy(update={"integer_frame_rate": True})})
    spans = [
        {**row, "source_frame_rate": source_frame_rate, "fragment_id": index, "row_offset": 0}
        for index, row in enumerate(span_rows[:2])
    ]
    source = fetch_source(processing.group_source_spans(pa.Table.from_pylist(spans)).to_pylist()[0])
    timeline = attrs.evolve(_TIMELINE, display_pts_stream=(0,))
    probed = attrs.evolve(_PROBED, timeline=timeline)
    encode = Mock()
    _stub_transcode(monkeypatch, source_probe=probed, encode=encode)

    rows = list(processing.transcode_source(source, config=config))
    for span, row in zip(spans, rows, strict=True):
        assert all(row[name] == span[name] for name in ("span_id", "fragment_id", "row_offset"))
        assert row["transcode_contract_id"] == config.transcode.contract_id
        assert row["transcode_error_type"] == "unsupported_frame_rate"
        assert str(source_frame_rate) in row["transcode_error_message"]
        assert all(row[field.name] is None for field in CLIP_FIELDS if field.name.startswith("clip_"))
        assert row["clip_bytes"] is None
    (warning,) = [record["message"] for record in loguru_records if record["level"].name == "WARNING"]
    assert "rounds to 0" in warning
    encode.assert_not_called()


def test_missing_encoder_stops_before_source_probe(
    config: ResolvedVideoTranscodeConfig,
    enrichment_input: inputs.EnrichmentInput,
    fetch_source: FetchMediaBytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Surface an unavailable worker encoder without probing the source."""
    source = fetch_source(processing.group_source_spans(_read_spans(enrichment_input)).to_pylist()[0])
    probe = Mock(return_value=_PROBED)
    monkeypatch.setattr(processing, "probe_video", probe)
    monkeypatch.setattr(
        processing, "assert_video_encoder_available", Mock(side_effect=RuntimeError("required video encoder is absent"))
    )

    with pytest.raises(RuntimeError, match="required video encoder is absent"):
        list(processing.transcode_source(source, config=config))
    probe.assert_not_called()


def test_source_probe_error_propagates(
    fetch_source: FetchMediaBytes,
    config: ResolvedVideoTranscodeConfig,
    enrichment_input: inputs.EnrichmentInput,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep an unclassified source probe failure retryable."""
    spans = _read_spans(enrichment_input)
    source = fetch_source(processing.group_source_spans(spans).to_pylist()[0])
    encode = Mock()
    failure = ProbeError("temporary source probe failure")

    _stub_transcode(monkeypatch, source_probe=Mock(side_effect=failure), encode=encode)
    with pytest.raises(ProbeError, match="temporary source probe failure"):
        list(processing.transcode_source(source, config=config))
    encode.assert_not_called()


def test_source_index_plain_value_error_propagates(
    fetch_source: FetchMediaBytes,
    config: ResolvedVideoTranscodeConfig,
    enrichment_input: inputs.EnrichmentInput,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Abort the run on a plain indexing ValueError without classifying the source."""
    spans = _read_spans(enrichment_input)
    source = fetch_source(processing.group_source_spans(spans).to_pylist()[0])
    monkeypatch.setattr(video_timeline, "_first_frame_time", lambda _path: (0, Fraction(1, 90_000)))
    monkeypatch.setattr(processing, "assert_video_encoder_available", Mock())
    monkeypatch.setattr(processing, "_encode", Mock())

    def fail_bug(*_args: object, **_kwargs: object) -> object:
        msg = "internal bug"
        raise ValueError(msg)

    monkeypatch.setattr(video_timeline, "make_index_and_metadata", fail_bug)
    with pytest.raises(ValueError, match="internal bug"):
        list(processing.transcode_source(dict(source), config=config))


def test_download_rejects_changed_source(
    fetch_source: FetchMediaBytes, enrichment_input: inputs.EnrichmentInput, source_path: Path
) -> None:
    """A size mismatch fails in the download stage before scheduling any encoding."""
    spans = _read_spans(enrichment_input)
    source_path.write_bytes(b"changed")
    with pytest.raises(MediaIntegrityError, match="Media size mismatch"):
        fetch_source(processing.group_source_spans(spans).to_pylist()[0])


def test_download_failure_produces_no_source(
    fetch_source: FetchMediaBytes, enrichment_input: inputs.EnrichmentInput, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exhausted source read cannot reach transcoding or a durable checkpoint."""
    spans = _read_spans(enrichment_input)

    def fail(*_args: object, **_kwargs: object) -> bytes:
        message = "download unavailable"
        raise MediaTransportError(message)

    monkeypatch.setattr(MediaObjectReader, "_download", fail)
    with pytest.raises(MediaTransportError, match="download unavailable"):
        fetch_source(processing.group_source_spans(spans).to_pylist()[0])


def test_upload_failure_produces_no_result(
    config: ResolvedVideoTranscodeConfig, results: pa.Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial batch upload cannot return metadata for a failed or unattempted clip."""
    batch = results.append_column(_CLIP_BYTES, pa.array([b"x" * 50] * results.num_rows, type=pa.large_binary()))
    upload = processing.upload_bytes
    uris = results["clip_uri"].to_pylist()

    def fail(payload: bytes, uri: str, *, storage_profile: str) -> None:
        if uri == uris[1]:
            message = "upload unavailable"
            raise OSError(message)
        upload(payload, uri, storage_profile=storage_profile)

    monkeypatch.setattr(processing, "upload_bytes", fail)
    with pytest.raises(OSError, match="upload unavailable"):
        processing.upload_clips(batch, config=config, result_schema=results.schema)
    assert Path(uris[0]).read_bytes() == b"x" * 50
    assert all(not Path(uri).exists() for uri in uris[1:])


def test_failed_ffmpeg_batch_falls_back_to_individual_spans(
    fetch_source: FetchMediaBytes,
    config: ResolvedVideoTranscodeConfig,
    enrichment_input: inputs.EnrichmentInput,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-output FFmpeg failures are retried per span without losing identity."""
    spans = _read_spans(enrichment_input)
    sizes = []

    def encode(
        _source: Path,
        outputs: tuple,
        _settings: object,
        *,
        timeline: SpanTimeline,
        config: object,  # noqa: ARG001
    ) -> None:
        assert timeline == _TIMELINE
        sizes.append(len(outputs))
        if len(outputs) > 1:
            message = "batch failed"
            raise TranscodeError(message)
        outputs[0][1].write_bytes(b"clip")

    _stub_transcode(monkeypatch, encode=encode)
    downloaded = fetch_source(processing.group_source_spans(spans).to_pylist()[0])
    output = pa.Table.from_pylist(list(processing.transcode_source(downloaded, config=config)))
    assert sizes == [2, 1, 1, 2, 1, 1]
    assert set(output["span_id"].to_pylist()) == set(spans["span_id"].to_pylist())
    assert set(CLIP_FIELDS.names).issubset(output.column_names)
    assert output["clip_bytes"].to_pylist() == [b"clip"] * 4


def test_failed_individual_fallback_aborts_the_attempt(
    fetch_source: FetchMediaBytes,
    config: ResolvedVideoTranscodeConfig,
    enrichment_input: inputs.EnrichmentInput,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Abort the attempt when a per-span fallback also fails."""
    spans = _read_spans(enrichment_input)
    output_counts = []

    def fail_encode(
        _source: Path,
        outputs: tuple,
        _settings: object,
        *,
        timeline: SpanTimeline,
        config: object,  # noqa: ARG001
    ) -> None:
        assert timeline == _TIMELINE
        output_counts.append(len(outputs))
        message = "individual fallback failed" if len(outputs) == 1 else "batch failed"
        raise TranscodeError(message)

    _stub_transcode(monkeypatch, encode=fail_encode)
    source = fetch_source(processing.group_source_spans(spans).to_pylist()[0])
    with pytest.raises(TranscodeError, match="individual fallback failed"):
        next(processing.transcode_source(source, config=config))
    assert output_counts == [2, 1]


def test_source_metadata_reaches_settings_resolution(
    fetch_source: FetchMediaBytes,
    config: ResolvedVideoTranscodeConfig,
    enrichment_input: inputs.EnrichmentInput,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass timeline codec and bit rate plus row frame rate to source settings unchanged."""
    spans = _read_spans(enrichment_input)
    resolved: dict[str, object] = {}
    resolve = config.transcode.resolve_for_source

    def record_resolution(_self: object, **kwargs: object) -> object:
        resolved.update(kwargs)
        return resolve(**kwargs)

    monkeypatch.setattr(type(config.transcode), "resolve_for_source", record_resolution)
    _stub_transcode(monkeypatch, source_probe=attrs.evolve(_PROBED, video_codec="av1"))
    source = fetch_source(processing.group_source_spans(spans).to_pylist()[0])
    next(processing.transcode_source(source, config=config))
    assert resolved == {
        "source_frame_rate": 10.0,
        "source_video_codec": "av1",
        "source_video_bit_rate": 1_000_000,
    }


def test_streamless_clip_probe_names_the_indexed_span(
    fetch_source: FetchMediaBytes,
    config: ResolvedVideoTranscodeConfig,
    enrichment_input: inputs.EnrichmentInput,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Name the indexed span and bounds when its encoded clip has no video stream."""
    spans = _read_spans(enrichment_input)
    _stub_transcode(monkeypatch, clip_probe=Mock(side_effect=UnsupportedMediaError("No video stream found")))
    source = fetch_source(processing.group_source_spans(spans).to_pylist()[0])
    first_span = spans.to_pylist()[0]
    with pytest.raises(
        UnsupportedMediaError,
        match=rf"{first_span['span_id']} \[{first_span['start_ns']}, {first_span['end_ns']}\) ns",
    ):
        next(processing.transcode_source(source, config=config))


@pytest.mark.parametrize("ffmpeg_batch_size", [1, 2])
@pytest.mark.parametrize("probe_recovers", [True, False])
def test_clip_probe_retries_reuse_encoded_media(
    fetch_source: FetchMediaBytes,
    config: ResolvedVideoTranscodeConfig,
    enrichment_input: inputs.EnrichmentInput,
    monkeypatch: pytest.MonkeyPatch,
    ffmpeg_batch_size: int,
    *,
    probe_recovers: bool,
) -> None:
    """Retry inspection without re-encoding; exhausted probes must not yield a clip."""
    config = config.model_copy(
        update={
            "execution": config.execution.model_copy(
                update={"ffmpeg_batch_size": ffmpeg_batch_size, "probe_attempts": 2}
            )
        }
    )
    spans = _read_spans(enrichment_input)
    probed_paths: list[Path] = []
    encoded_paths: list[Path] = []

    def encode(
        _source: Path,
        outputs: tuple,
        _settings: object,
        *,
        timeline: SpanTimeline,
        config: object,  # noqa: ARG001
    ) -> None:
        assert timeline == _TIMELINE
        for _, path in outputs:
            encoded_paths.append(path)
            path.write_bytes(b"clip")

    def probe(path: Path, **_kwargs: object) -> VideoMetadata:
        probed_paths.append(path)
        assert path.read_bytes() == b"clip"
        if len(probed_paths) == 1 or not probe_recovers:
            message = "temporary probe failure"
            raise ProbeError(message)
        return VideoMetadata(1_000_000_000, 64, 64, 10.0, None, "h264")

    monkeypatch.setattr(retry_utils.time, "sleep", lambda _: None)
    monkeypatch.setattr(retry_utils, "logger", Mock())
    _stub_transcode(monkeypatch, encode=encode, clip_probe=probe)
    source = fetch_source(processing.group_source_spans(spans).to_pylist()[0])
    with closing(processing.transcode_source(source, config=config)) as clips:
        if probe_recovers:
            clip = next(clips)
            assert clip["clip_bytes"] == b"clip"
            assert clip["clip_frame_count"] is None
        else:
            with pytest.raises(ProbeError, match="temporary probe failure"):
                next(clips)
    assert len(encoded_paths) == ffmpeg_batch_size
    assert probed_paths == [encoded_paths[0], encoded_paths[0]]
    assert all(not path.exists() for path in encoded_paths)


def test_transcode_source_without_row_addresses_and_with_source_bytes(
    config: ResolvedVideoTranscodeConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Append-mode callers can omit fragment_id/row_offset and hand off source_bytes directly."""
    _stub_transcode(monkeypatch)
    source_id = "src-1"
    good_span = {"span_id": make_span_id(source_id, 0, 1_000_000_000), "start_ns": 0, "end_ns": 1_000_000_000}
    empty_span = {
        "span_id": make_span_id(source_id, 4_000_000_000, 5_000_000_000),
        "start_ns": 4_000_000_000,
        "end_ns": 5_000_000_000,
    }
    source = {
        "source_id": source_id,
        "source_frame_rate": 10.0,
        "source_bytes": b"source-video",
        "spans": [good_span, empty_span],
    }

    rows = list(processing.transcode_source(source, config=config))

    assert "source_bytes" not in source
    assert len(rows) == 2
    by_span = {row["span_id"]: row for row in rows}
    assert "fragment_id" not in by_span[good_span["span_id"]]
    assert "row_offset" not in by_span[good_span["span_id"]]
    assert by_span[good_span["span_id"]]["clip_bytes"] == b"clip"
    assert by_span[empty_span["span_id"]]["transcode_error_type"] == TranscodeErrorType.NO_FRAMES
    assert "fragment_id" not in by_span[empty_span["span_id"]]
    assert "row_offset" not in by_span[empty_span["span_id"]]

    # Refused sources also omit row addresses when absent.
    _stub_transcode(monkeypatch, source_probe=Mock(side_effect=InvalidMediaError("corrupt")))
    refused = list(
        processing.transcode_source(
            {"source_id": source_id, "source_frame_rate": 10.0, "source_bytes": b"bad", "spans": [good_span]},
            config=config,
        )
    )
    assert len(refused) == 1
    assert refused[0]["transcode_error_type"] == TranscodeErrorType.INVALID_SOURCE
    assert "fragment_id" not in refused[0]
    assert "row_offset" not in refused[0]

    # Empty span list returns nothing and drops buffered bytes.
    empty_source = {"source_id": source_id, "source_frame_rate": 10.0, "source_bytes": None, "spans": []}
    assert list(processing.transcode_source(empty_source, config=config)) == []
    assert "source_bytes" not in empty_source

    for missing_payload in (
        {"source_id": source_id, "source_frame_rate": 10.0, "source_bytes": None, "spans": [good_span]},
        {"source_id": source_id, "source_frame_rate": 10.0, "spans": [good_span]},
    ):
        with pytest.raises(ValueError, match=source_id):
            list(processing.transcode_source(missing_payload, config=config))

    # Half-addressed span rows fail loudly.
    _stub_transcode(monkeypatch)
    with pytest.raises(ValueError, match="requires both fragment_id and row_offset"):
        list(
            processing.transcode_source(
                {
                    "source_id": source_id,
                    "source_frame_rate": 10.0,
                    "source_bytes": b"src",
                    "spans": [{**good_span, "fragment_id": 0}],
                },
                config=config,
            )
        )


def test_upload_clips_skips_non_clip_rows_and_retains_clip_bytes_and_passthrough(
    config: ResolvedVideoTranscodeConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Append-mode upload_clips skips non-clip rows and retains clip_bytes zero-copy plus passthrough columns."""
    nullable_clip_fields = [field.with_nullable(nullable=True) for field in CLIP_FIELDS]
    clip_bytes_field = pa.field("clip_bytes", pa.large_binary())
    result_schema = pa.schema(
        [
            pa.field("source_id", pa.string(), nullable=False),
            pa.field("span_id", pa.string()),
            pa.field("total_spans", pa.int64(), nullable=False),
            *nullable_clip_fields,
            clip_bytes_field,
        ]
    )
    payload = b"x" * 64
    clip_uri = str(tmp_path / "clips" / "c1.mp4")
    clip_bytes_array = pa.array([payload, None, None], type=pa.large_binary())
    batch = pa.Table.from_pylist(
        [
            {
                "source_id": "s1",
                "span_id": "sp1",
                "total_spans": 2,
                "transcode_contract_id": config.transcode.contract_id,
                "clip_id": "c1",
                "clip_uri": clip_uri,
                "clip_size_bytes": len(payload),
                "clip_duration_ns": 1_000_000_000,
                "clip_width": 64,
                "clip_height": 64,
                "clip_frame_rate": 10.0,
                "clip_frame_count": 10,
                "clip_video_codec": "h264",
                "transcode_error_type": None,
                "transcode_error_message": None,
            },
            {
                "source_id": "s1",
                "span_id": "sp2",
                "total_spans": 2,
                "transcode_contract_id": config.transcode.contract_id,
                "clip_id": None,
                "clip_uri": None,
                "clip_size_bytes": None,
                "clip_duration_ns": None,
                "clip_width": None,
                "clip_height": None,
                "clip_frame_rate": None,
                "clip_frame_count": None,
                "clip_video_codec": None,
                "transcode_error_type": TranscodeErrorType.NO_FRAMES,
                "transcode_error_message": "no frames",
            },
            {
                "source_id": "s2",
                "span_id": None,
                "total_spans": 0,
                "transcode_contract_id": None,
                "clip_id": None,
                "clip_uri": None,
                "clip_size_bytes": None,
                "clip_duration_ns": None,
                "clip_width": None,
                "clip_height": None,
                "clip_frame_rate": None,
                "clip_frame_count": None,
                "clip_video_codec": None,
                "transcode_error_type": None,
                "transcode_error_message": None,
            },
        ],
        schema=result_schema.remove(result_schema.get_field_index("clip_bytes")),
    ).append_column(clip_bytes_field, clip_bytes_array)
    upload = Mock(wraps=processing.upload_bytes)
    monkeypatch.setattr(processing, "upload_bytes", upload)

    uploaded = processing.upload_clips(batch, config=config, result_schema=result_schema)

    assert upload.call_count == 1
    assert Path(clip_uri).read_bytes() == payload
    assert uploaded.schema.equals(result_schema, check_metadata=True)
    assert uploaded["source_id"].to_pylist() == ["s1", "s1", "s2"]
    assert uploaded["total_spans"].to_pylist() == [2, 2, 0]
    assert uploaded["clip_bytes"].to_pylist() == [payload, None, None]
    assert uploaded["clip_bytes"].chunk(0).buffers()[2].address == clip_bytes_array.buffers()[2].address

    # All-non-clip batches with all-null inferred clip_bytes cast cleanly and perform no uploads.
    upload.reset_mock()
    non_clip_only = pa.Table.from_pylist(
        [
            {
                "source_id": "s2",
                "span_id": None,
                "total_spans": 0,
                **dict.fromkeys([field.name for field in CLIP_FIELDS]),
                "clip_bytes": None,
            }
        ]
    )
    uploaded_non_clip = processing.upload_clips(non_clip_only, config=config, result_schema=result_schema)
    assert upload.call_count == 0
    assert uploaded_non_clip.schema.equals(result_schema, check_metadata=True)
    assert uploaded_non_clip["clip_bytes"].to_pylist() == [None]
