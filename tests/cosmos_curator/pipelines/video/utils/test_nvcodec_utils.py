# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for GPU video frame decoding in nvcodec_utils."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cosmos_curator.core.utils.data.bytes_transport import bytes_to_numpy
from cosmos_curator.pipelines.video.clipping.frame_extraction_stages import VideoFrameExtractionStage
from cosmos_curator.pipelines.video.utils import nvcodec_utils
from cosmos_curator.pipelines.video.utils.data_model import SplitPipeTask, Video
from cosmos_curator.pipelines.video.utils.nvcodec_utils import NvVideoDecoder, PyNvcFrameExtractor


class _CpuTensorStub:
    """Minimal stand-in for a CUDA uint8 tensor so unit tests run without a GPU."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape

    def cuda(self, _device_id: int) -> "_CpuTensorStub":
        return self


class _FakeDecodedFrame:
    """Stub DecodedFrame whose deprecated nvcv_image() fails if called."""

    def nvcv_image(self) -> object:
        msg = "deprecated nvcv_image() must not be called"
        raise AssertionError(msg)


class _FakeDemuxer:
    """Stateful packet iterator mimicking PyNvDemuxer."""

    def __init__(self, _path: str) -> None:
        self._packets = iter([0, 1])

    def __iter__(self) -> object:
        return self._packets

    def GetNvCodecId(self) -> str:  # noqa: N802
        return "h264"

    def Width(self) -> int:  # noqa: N802
        return 640

    def Height(self) -> int:  # noqa: N802
        return 480


class _FakeDecoder:
    """Stub decoder returning pre-built fake frames across two packets."""

    def __init__(self, frames: list[_FakeDecodedFrame]) -> None:
        self._frames = frames

    def Decode(self, packet: int) -> list[_FakeDecodedFrame]:  # noqa: N802
        return self._frames[:2] if packet == 0 else self._frames[2:]

    def GetPixelFormat(self) -> str:  # noqa: N802
        return "NV12"


def test_nv_video_decoder_wraps_decoded_frame_directly_without_nvcv_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """NvVideoDecoder wraps DecodedFrame directly via DLPack instead of calling deprecated nvcv_image()."""
    frames = [_FakeDecodedFrame(), _FakeDecodedFrame(), _FakeDecodedFrame()]
    as_image_calls: list[tuple[object, object]] = []
    reformat_calls: list[tuple[object, object, object]] = []

    fake_nvc = SimpleNamespace(
        PyNvDemuxer=_FakeDemuxer,
        CreateDecoder=lambda **_kwargs: _FakeDecoder(frames),
    )

    def _fake_as_image(buf: object, fmt: object) -> SimpleNamespace:
        as_image_calls.append((buf, fmt))
        return SimpleNamespace(buf=buf, fmt=fmt)

    def _fake_as_tensor(obj: object, layout: str | None = None) -> SimpleNamespace:
        if layout is None:
            return SimpleNamespace(layout="NCHW", shape=(1, 1, 720, 640), src=obj)
        return SimpleNamespace(layout=layout, shape=obj.shape, src=obj)  # type: ignore[attr-defined]

    def _fake_reformat_into(dst: object, src: object, *, stream: object) -> None:
        reformat_calls.append((dst, src, stream))

    fake_cvcuda = SimpleNamespace(
        Format=SimpleNamespace(U8="U8"),
        as_image=_fake_as_image,
        as_tensor=_fake_as_tensor,
        reformat_into=_fake_reformat_into,
    )

    monkeypatch.setattr(nvcodec_utils, "Nvc", fake_nvc)
    monkeypatch.setattr(nvcodec_utils, "cvcuda", fake_cvcuda)
    monkeypatch.setattr(torch, "empty", lambda shape, **_kwargs: _CpuTensorStub(shape))

    stream = SimpleNamespace(handle=1234)
    decoder = NvVideoDecoder("video.mp4", device_id=0, batch_size=2, cvcuda_stream=stream)

    batch1 = decoder.generate_decoded_frames()
    batch2 = decoder.generate_decoded_frames()
    batch3 = decoder.generate_decoded_frames()

    assert [t.shape for t in batch1] == [(1, 720, 640, 1), (1, 720, 640, 1)]
    assert [t.shape for t in batch2] == [(1, 720, 640, 1)]
    assert batch3 == []
    assert as_image_calls == [(frame, "U8") for frame in frames]
    assert len(reformat_calls) == len(frames)
    assert all(call[2] is stream for call in reformat_calls)


@pytest.mark.env("default")
def test_pynvc_frame_extractor_decodes_real_clip(tmp_path: Path, sample_clip_data: bytes) -> None:
    """PyNvcFrameExtractor decodes all batches of an H.264 clip on GPU using cvcuda."""
    clip_path = tmp_path / "test_clip_10s.mp4"
    clip_path.write_bytes(sample_clip_data)

    extractor = PyNvcFrameExtractor(width=48, height=27, batch_size=64)
    frames = extractor(clip_path).cpu().numpy().astype(np.uint8)

    assert frames.shape == (240, 27, 48, 3)
    assert frames.dtype == np.uint8
    assert frames.std() > 0.0
    assert not np.array_equal(frames[0], frames[-1])


@pytest.mark.env("default")
def test_video_frame_extraction_stage_pynvc_without_cpu_fallback(sample_clip_data: bytes) -> None:
    """VideoFrameExtractionStage succeeds in pynvc mode with CPU fallback disabled."""
    video = Video(
        input_video=Path("test_clip_10s.mp4"),
        encoded_data=bytes_to_numpy(sample_clip_data),
    )
    video.populate_metadata()
    task = SplitPipeTask(session_id="test-session", video=video)

    stage = VideoFrameExtractionStage(
        decoder_mode="pynvc",
        raise_on_pynvc_error_without_cpu_fallback=True,
    )
    stage.stage_setup()
    result = stage.process_data([task])

    assert result is not None
    frames = result[0].video.frame_array.resolve()
    assert frames is not None
    assert frames.shape == (240, 27, 48, 3)
    assert frames.dtype == np.uint8
