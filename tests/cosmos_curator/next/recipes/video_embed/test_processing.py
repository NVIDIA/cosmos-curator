# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-card temporal sampling and object/shared failure boundaries."""

import io
from collections.abc import Buffer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import av
import numpy as np
import pyarrow as pa
import pytest

from cosmos_curator.next.core.ray_checkpoints import read_staged_table, write_staged_table
from cosmos_curator.next.recipes.video_embed import processing
from cosmos_curator.next.recipes.video_embed.contracts import ModelSpec, validate_terminal_batch
from cosmos_curator.next.recipes.video_embed.processing import (
    VideoEmbedder,
    download_clip,
    sample_indices,
    sample_video,
)
from cosmos_curator.next.utils.media_reader import (
    MediaObjectError,
    MediaObjectReader,
    MediaSystemicError,
    MediaTransportError,
)


def video_bytes(
    frame_count: int, *, width: int = 64, height: int = 48, codec: str = "mpeg4", container_format: str = "mp4"
) -> bytes:
    """Encode distinguishable nonsquare frames with B frames to exercise display order."""
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format=container_format) as container:
        stream = container.add_stream(codec, rate=8)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.codec_context.max_b_frames = 2
        for index in range(frame_count):
            pixels = np.full((height, width, 3), index * 10, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("frame_count", "expected"),
    [(1, [0] * 8), (3, [0, 0, 0, 0, 1, 1, 1, 2]), (8, list(range(8))), (15, list(range(0, 15, 2)))],
)
def test_sampling_matches_model_card(frame_count: int, expected: list[int]) -> None:
    """Retain both endpoints and repeated frames for clips shorter than the model window."""
    np.testing.assert_array_equal(sample_indices(frame_count), expected)


def test_bad_video_is_an_object_fault() -> None:
    """Undecodable and empty clips are terminal media failures, not fake vectors."""
    with pytest.raises(MediaObjectError, match="bitstream"):
        sample_video(b"not a video")
    with pytest.raises(MediaObjectError, match="no video frames"):
        sample_indices(0)


def test_truncated_decode_is_an_object_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    """A decoder that drops declared frames cannot silently change the temporal sample."""
    monkeypatch.setattr(processing.VideoDecoder, "decode", lambda *_: iter(()))
    with pytest.raises(MediaObjectError, match="Decoded 0 frames but MP4 declares 3"):
        sample_video(video_bytes(3))


def test_gpu_failures_propagate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unclassified CUDA/decoder failures must not permanently quarantine a valid clip."""

    def fail(*_args: object) -> None:
        msg = "CUDA device unavailable"
        raise RuntimeError(msg)

    monkeypatch.setattr(processing.VideoDecoder, "decode", fail)
    with pytest.raises(RuntimeError, match="CUDA device unavailable"):
        sample_video(video_bytes(3))


def test_download_size_and_missing_errors(work_rows: list[dict[str, Any]]) -> None:
    """Preserve keyed error rows for unavailable and changed clip objects."""
    row = work_rows[0]
    assert download_clip(row, max_attempts=1)["clip_bytes"] == b"mp4"
    changed = download_clip(row | {"clip_size_bytes": 4}, max_attempts=1)
    assert changed["clip_id"] == row["clip_id"]
    assert changed["error_type"] == "MediaIntegrityError"
    assert changed["clip_bytes"] is None
    Path(row["clip_uri"]).unlink()
    missing = download_clip(row, max_attempts=1)
    assert missing["error_type"] == "MediaObjectError"


@pytest.mark.parametrize("error", [MediaSystemicError, MediaTransportError])
def test_shared_faults_propagate(
    work_rows: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    error: type[Exception],
) -> None:
    """Credential failures and exhausted transport retries never become terminal clip errors."""

    def fail(*_args: object, **_kwargs: object) -> bytes:
        msg = "storage unavailable"
        raise error(msg)

    monkeypatch.setattr(MediaObjectReader, "read", fail)
    with pytest.raises(error, match="storage unavailable"):
        download_clip(work_rows[0], max_attempts=1)


def test_nullable_vectors_survive_checkpoint_staging(tmp_path: Path, results: pa.Table, spec: ModelSpec) -> None:
    """Staging keeps null error vectors in the canonical fixed-dimension type."""
    path = str(tmp_path / "results.arrow")
    write_staged_table(results, path)
    restored = read_staged_table(path)
    assert restored.equals(results, check_metadata=True)
    canonical = restored.select(spec.fields.names)
    assert canonical[spec.vector_field].null_count == 1
    for batch in canonical.to_batches():
        validate_terminal_batch(batch, spec)


class _FakeCudaTensor:
    """Minimal CPU stand-in matching the CUDA tensor attributes VideoEmbedder inspects."""

    def __init__(self, shape: tuple[int, ...], *, dtype: object) -> None:
        self.shape = shape
        self.dtype = dtype
        self.is_cuda = True

    def to(self, *, dtype: object) -> "_FakeCudaTensor":
        return _FakeCudaTensor(self.shape, dtype=dtype)


def _stub_embedder(spec: ModelSpec, result_schema: pa.Schema) -> tuple[VideoEmbedder, Mock, Mock]:
    """Construct a CPU-testable VideoEmbedder without loading CUDA weights."""
    import torch  # noqa: PLC0415

    embedder = object.__new__(VideoEmbedder)
    embedder._spec = spec
    embedder._result_schema = result_schema
    embedder._decoder = Mock()

    def process(*, videos: object) -> dict[str, _FakeCudaTensor]:
        del videos
        return {"videos": _FakeCudaTensor((1, 8, 3, spec.resolution, spec.resolution), dtype=torch.float32)}

    processor = Mock(side_effect=process)
    embedder._processor = processor

    def forward(*, videos: list[_FakeCudaTensor]) -> SimpleNamespace:
        batch_size = len(videos)
        unit = np.zeros((batch_size, spec.dimension), dtype=np.float32)
        unit[:, 0] = 1.0
        return SimpleNamespace(visual_proj=torch.from_numpy(unit))

    model = Mock()
    model.get_video_embeddings = Mock(side_effect=forward)
    embedder._model = model
    return embedder, processor, model


def test_video_embedder_append_mode_zero_copy_passthrough_and_non_clip_rows(
    spec: ModelSpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Append mode keeps passthrough columns and clip_bytes zero-copy and passes non-clip rows as null."""
    import torch  # noqa: PLC0415

    clip_bytes_field = pa.field("clip_bytes", pa.large_binary())
    result_schema = pa.schema(
        [
            pa.field("source_id", pa.string(), nullable=False),
            pa.field("span_id", pa.string()),
            pa.field("clip_id", pa.string()),
            # Video-cut carries error_message without download_clip's error_type.
            pa.field("error_message", pa.string()),
            *spec.fields,
            clip_bytes_field,
        ]
    )
    embedder, processor, model = _stub_embedder(spec, result_schema)
    seen_payloads: list[bytes] = []

    def fake_sample(payload: Buffer, *, decoder: object) -> Mock:
        del decoder
        raw = bytes(payload)
        seen_payloads.append(raw)
        if raw == b"corrupt-mp4":
            msg = "corrupt clip"
            raise MediaObjectError(msg)
        return Mock(unsqueeze=Mock(return_value=raw))

    monkeypatch.setattr(processing, "sample_video", fake_sample)
    monkeypatch.setattr(torch, "cat", list)

    chunk_a = pa.array([b"good-mp4-bytes" * 8, b"corrupt-mp4"], type=pa.large_binary())
    chunk_b = pa.array([None, None], type=pa.large_binary())
    batch = pa.table(
        {
            "source_id": pa.array(["s1", "s1", "s2", "s3"], type=pa.string()),
            "span_id": pa.array(["sp1", "sp2", "sp3", None], type=pa.string()),
            "clip_id": pa.array(["c1", "c2", None, None], type=pa.string()),
            "error_message": pa.array([None, None, None, "probe failed"], type=pa.string()),
            "clip_bytes": pa.chunked_array([chunk_a, chunk_b]),
        }
    )

    output = embedder(batch)

    assert output.schema.equals(result_schema, check_metadata=True)
    assert seen_payloads == [b"good-mp4-bytes" * 8, b"corrupt-mp4"]
    assert processor.call_count == 1
    assert model.get_video_embeddings.call_count == 1
    # clip_bytes and passthrough columns stay zero-copy across chunks.
    assert output["clip_bytes"].chunk(0).buffers()[2].address == chunk_a.buffers()[2].address
    assert output["source_id"].chunk(0).buffers()[2].address == batch["source_id"].chunk(0).buffers()[2].address
    rows = output.drop_columns(["clip_bytes"]).to_pylist()
    assert rows[0][spec.metadata_field]["status"] == "success"
    assert rows[0][spec.vector_field][0] == 1.0
    assert rows[1][spec.metadata_field]["status"] == "error"
    assert rows[1][spec.metadata_field]["error_type"] == "MediaObjectError"
    assert rows[1][spec.vector_field] is None
    # Non-clip rows (transcode error and source outcome) have null vector AND null metadata.
    assert rows[2][spec.vector_field] is None
    assert rows[2][spec.metadata_field] is None
    assert rows[3][spec.vector_field] is None
    assert rows[3][spec.metadata_field] is None
    assert rows[3]["error_message"] == "probe failed"


def test_video_embedder_all_non_clip_batch_skips_model_and_drops_unrequested_clip_bytes(
    spec: ModelSpec,
) -> None:
    """An all-non-clip batch skips inference and respects result_schema without clip_bytes."""
    result_schema = pa.schema(
        [
            pa.field("source_id", pa.string(), nullable=False),
            pa.field("clip_id", pa.string()),
            *spec.fields,
        ]
    )
    embedder, processor, model = _stub_embedder(spec, result_schema)
    batch = pa.Table.from_pylist(
        [
            {"source_id": "s1", "clip_id": None, "clip_bytes": None},
            {"source_id": "s2", "clip_id": None, "clip_bytes": None},
        ]
    )

    output = embedder(batch)

    assert output.schema.equals(result_schema, check_metadata=True)
    assert "clip_bytes" not in output.column_names
    assert output[spec.vector_field].to_pylist() == [None, None]
    assert output[spec.metadata_field].to_pylist() == [None, None]
    processor.assert_not_called()
    model.get_video_embeddings.assert_not_called()


def test_video_embedder_rejects_clip_missing_clip_bytes(spec: ModelSpec) -> None:
    """A real clip without an upstream download error must provide non-null clip_bytes."""
    result_schema = pa.schema([pa.field("clip_id", pa.string()), *spec.fields])
    embedder, _, _ = _stub_embedder(spec, result_schema)
    batch = pa.Table.from_pylist([{"clip_id": "c1", "clip_bytes": None}])

    with pytest.raises(ValueError, match="missing clip_bytes"):
        embedder(batch)
