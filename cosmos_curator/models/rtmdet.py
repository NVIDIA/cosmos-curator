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
#
# Portions derived from OpenMMLab MMDetection 3.3.0 and MMCV 2.1.0 (Apache-2.0),
# Copyright (c) OpenMMLab; modified: inference only, no registry or config system,
# NMS from torchvision.

"""RTMDet-m, a COCO object detector, in plain PyTorch.

An inference-only port of mmdetection 3.3.0's RTMDet-m. Module and attribute names
match mmdetection's, so OpenMMLab's COCO checkpoint loads with ``strict=True``.
Callers own every decision and any score threshold at or above the reference
postprocessing cutoff.

::

    RGB frame --> resize_for_rtmdet --> pad + normalize --> RTMDetM --> postprocess --> Detections
                  (keep-ratio BGR)      (RTMDetDetector.detect)        (score filter, per-level
                                                                        top-k, decode, NMS)

Every reference setting is a module constant, here or in ``rtmdet_identity``, taken from
mmdetection 3.3.0's ``rtmdet_m_8xb32-300e_coco.py`` and the ``rtmdet_l_8xb32-300e_coco.py`` it inherits.
The module sets no precision flags: inference runs under PyTorch's defaults, which at
torch 2.14 allow TF32 in cuDNN convolutions on GPU and not in matmuls.

The model registry does not list the checkpoint, so ``model-download`` does not fetch it.
An operator copies the official file into ``rtmdet_m_coco/`` under the model weight root,
and ``open_rtmdet_checkpoint`` checks its content against the pinned sha256 before
yielding that same open file for loading.
"""

import hashlib
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO

import attrs
import cv2
import numpy as np
import torch
import torchvision  # type: ignore[import-untyped]
from numpy._core.multiarray import _reconstruct, scalar
from numpy.typing import NDArray
from torch import nn

from cosmos_curator.core.utils import environment
from cosmos_curator.core.utils.model.model_checksums import ChecksumVerificationError
from cosmos_curator.models.rtmdet_identity import (
    COCO_CLASSES,
    RTMDET_CHECKPOINT_FILE,
    RTMDET_CHECKPOINT_SHA256,
    RTMDET_INPUT_SIZE,
    RTMDET_MODEL_KEY,
    RTMDET_SCORE_THRESHOLD,
)

# The test_pipeline Resize scale, RTMDET_INPUT_SIZE, lives in rtmdet_identity so
# configuration can size its frame budget without importing torch.

# test_pipeline Resize sets no interpolation, so mmcv's default, bilinear, applies.
_INTERPOLATION = cv2.INTER_LINEAR
# test_pipeline Pad pad_val, below and right of the resized frame.
_PAD_VALUE = 114
# data_preprocessor mean and std, applied to BGR channels (bgr_to_rgb=False).
_MEAN_BGR = (103.53, 116.28, 123.675)
_STD_BGR = (57.375, 57.12, 58.395)
# model.test_cfg nms_pre, min_bbox_size, nms.iou_threshold and max_per_img.
# Its public score_thr lives in rtmdet_identity so dependency-light callers can
# validate their own thresholds without importing torch.
_NMS_PRE = 30000
_MIN_BBOX_SIZE = 0
_NMS_IOU = 0.65
_MAX_PER_IMG = 300
# bbox_head.anchor_generator strides: the head scales each level's distances by its
# stride, and the post-processing places that level's priors on a grid of this pitch.
_STRIDES = (8, 16, 32)
# The config's norm_cfg is SyncBN without an eps, so mmcv's build_norm_layer default
# applies, not the 0.001 the CSPNeXt modules declare for their own default norm_cfg.
_BN_EPS = 1e-5
# CSPNeXt P5 stages before scaling: in channels, out channels, blocks, identity shortcut, SPP.
_CSPNEXT_P5 = (
    (64, 128, 3, True, False),
    (128, 256, 6, True, False),
    (256, 512, 6, True, False),
    (512, 1024, 3, False, True),
)
_SPP_KERNEL_SIZES = (5, 9, 13)
_BGR_CHANNELS = 3
_FRAMES_NDIM = 4
# mmengine saves its data preprocessor's mean and std buffers beside the weights; the
# port normalizes with _MEAN_BGR and _STD_BGR instead, so only these two keys are dropped.
_PREPROCESSOR_KEYS = ("data_preprocessor.mean", "data_preprocessor.std")


class _DiscardedTrainingState:
    """Receive mmengine's pickled training-log buffers, which inference never reads.

    Registered under mmengine's class name, so the checkpoint loads without mmengine
    installed. It holds whatever state the unpickler assigns and runs no code of its own.
    """

    # Overriding __init__ lets object.__new__ accept the arguments the pickle passes to the
    # class; the unpickler never calls __init__ itself.
    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs


# The globals the official checkpoint's pickle names, beyond torch's own weights_only set.
# The numpy names are numpy 1's, under which the file was saved; numpy 2 moved them to
# numpy._core, so each is registered under its pickled name.
_CHECKPOINT_GLOBALS: list[Callable[..., Any] | tuple[Callable[..., Any], str]] = [
    (_DiscardedTrainingState, "mmengine.logging.history_buffer.HistoryBuffer"),
    (_reconstruct, "numpy.core.multiarray._reconstruct"),
    (np.ndarray, "numpy.ndarray"),
    (np.dtype, "numpy.dtype"),
    np.dtypes.Float64DType,
    np.dtypes.Int64DType,
    (scalar, "numpy.core.multiarray.scalar"),
]


def rtmdet_input_size(width: int, height: int) -> tuple[int, int]:
    """Return the (width, height) a frame is resized to before padding, keeping its aspect ratio.

    The long side becomes ``RTMDET_INPUT_SIZE``, rounded as mmcv's ``rescale_size`` does, and no
    side is below one pixel. The floor changes no size mmcv 2.1.0 can resize to: past a 1280:1
    aspect ratio mmcv rounds the short side to zero, and its resize then fails.
    """
    factor = RTMDET_INPUT_SIZE / max(width, height)
    return max(1, int(width * factor + 0.5)), max(1, int(height * factor + 0.5))


def resize_for_rtmdet(frame_rgb: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Return an (height, width, 3) RGB frame as BGR at ``rtmdet_input_size``, ready for ``detect``."""
    height, width = frame_rgb.shape[:2]
    resized = cv2.resize(frame_rgb, rtmdet_input_size(width, height), interpolation=_INTERPOLATION)
    frame_bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
    # Kept in the frame's own dtype: a cast would turn a float or 16-bit frame into uint8
    # values detect accepts, where the frame itself is one detect refuses.
    return np.asarray(frame_bgr)


@attrs.frozen(eq=False)
class Detections:
    """The detections in one frame, best first.

    Attributes:
        boxes: (n, 4) float32 x1, y1, x2, y2 in pixels of the frame given to ``detect``.
            Boxes are clamped to the padded network input, so a box may extend past a
            frame's short side into the padding.
        scores: (n,) float32 confidences, descending.
        labels: (n,) int64 indices into ``COCO_CLASSES``.

    """

    boxes: NDArray[np.float32]
    scores: NDArray[np.float32]
    labels: NDArray[np.int64]

    def count(self, labels: NDArray[np.int64], min_score: float) -> int:
        """Count detections with a matching COCO label index and a score strictly above ``min_score``."""
        return int(np.count_nonzero(np.isin(self.labels, labels) & (self.scores > min_score)))


class _ConvModule(nn.Module):
    """mmcv's ConvModule as RTMDet configures it: a bias-free conv, BatchNorm, then SiLU."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, *, stride: int = 1, groups: int = 1
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels, eps=_BN_EPS)
        self.activate = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the activated, normalized convolution of ``x``."""
        out: torch.Tensor = self.activate(self.bn(self.conv(x)))
        return out


class _DepthwiseSeparableConvModule(nn.Module):
    """mmcv's DepthwiseSeparableConvModule: a depthwise then a pointwise ConvModule."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.depthwise_conv = _ConvModule(in_channels, in_channels, kernel_size, groups=in_channels)
        self.pointwise_conv = _ConvModule(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pointwise convolution of the depthwise convolution of ``x``."""
        out: torch.Tensor = self.pointwise_conv(self.depthwise_conv(x))
        return out


class _ChannelAttention(nn.Module):
    """mmdetection's ChannelAttention: scale each channel by a gate computed from its mean."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, 1)
        self.act = nn.Hardsigmoid(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``x`` with each channel scaled by its gate."""
        gates: torch.Tensor = self.act(self.fc(self.global_avgpool(x)))
        return x * gates


class _CSPNeXtBlock(nn.Module):
    """mmdetection's CSPNeXtBlock: a 3x3 ConvModule and a 5x5 depthwise-separable one."""

    def __init__(self, channels: int, *, add_identity: bool) -> None:
        super().__init__()
        self.conv1 = _ConvModule(channels, channels, 3)
        self.conv2 = _DepthwiseSeparableConvModule(channels, channels, 5)
        self.add_identity = add_identity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the block's output, plus ``x`` when the block has an identity shortcut."""
        out: torch.Tensor = self.conv2(self.conv1(x))
        return out + x if self.add_identity else out


class _CSPLayer(nn.Module):
    """mmdetection's CSPLayer with CSPNeXt blocks: a block chain beside a 1x1 shortcut, fused."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        num_blocks: int,
        add_identity: bool,
        channel_attention: bool,
    ) -> None:
        super().__init__()
        # CSPNeXt and CSPNeXtPAFPN both build their CSP layers with expand_ratio 0.5.
        mid_channels = out_channels // 2
        self.main_conv = _ConvModule(in_channels, mid_channels, 1)
        self.short_conv = _ConvModule(in_channels, mid_channels, 1)
        self.final_conv = _ConvModule(2 * mid_channels, out_channels, 1)
        self.blocks = nn.Sequential(
            *(_CSPNeXtBlock(mid_channels, add_identity=add_identity) for _ in range(num_blocks))
        )
        self.attention = _ChannelAttention(2 * mid_channels) if channel_attention else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the fused block-chain and shortcut features of ``x``."""
        fused = torch.cat((self.blocks(self.main_conv(x)), self.short_conv(x)), dim=1)
        if self.attention is not None:
            fused = self.attention(fused)
        out: torch.Tensor = self.final_conv(fused)
        return out


class _SPPBottleneck(nn.Module):
    """mmdetection's SPPBottleneck: max pools at several sizes, concatenated and fused."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        mid_channels = in_channels // 2
        self.conv1 = _ConvModule(in_channels, mid_channels, 1)
        self.poolings = nn.ModuleList(nn.MaxPool2d(size, stride=1, padding=size // 2) for size in _SPP_KERNEL_SIZES)
        self.conv2 = _ConvModule(mid_channels * (len(_SPP_KERNEL_SIZES) + 1), out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the fused multi-scale pooling of ``x``."""
        reduced = self.conv1(x)
        out: torch.Tensor = self.conv2(torch.cat([reduced, *(pooling(reduced) for pooling in self.poolings)], dim=1))
        return out


class _CSPNeXt(nn.Module):
    """mmdetection's CSPNeXt P5 backbone, returning its stage 2, 3 and 4 features."""

    def __init__(self, *, deepen_factor: float, widen_factor: float) -> None:
        super().__init__()
        stem_out = int(_CSPNEXT_P5[0][0] * widen_factor)
        stem_mid = int(_CSPNEXT_P5[0][0] * widen_factor // 2)
        self.stem = nn.Sequential(
            _ConvModule(_BGR_CHANNELS, stem_mid, 3, stride=2),
            _ConvModule(stem_mid, stem_mid, 3),
            _ConvModule(stem_mid, stem_out, 3),
        )
        stages = []
        for base_in, base_out, base_blocks, add_identity, use_spp in _CSPNEXT_P5:
            in_channels = int(base_in * widen_factor)
            out_channels = int(base_out * widen_factor)
            layers: list[nn.Module] = [_ConvModule(in_channels, out_channels, 3, stride=2)]
            if use_spp:
                layers.append(_SPPBottleneck(out_channels, out_channels))
            layers.append(
                _CSPLayer(
                    out_channels,
                    out_channels,
                    num_blocks=max(round(base_blocks * deepen_factor), 1),
                    add_identity=add_identity,
                    channel_attention=True,
                )
            )
            stages.append(nn.Sequential(*layers))
        self.stage1, self.stage2, self.stage3, self.stage4 = stages

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the stride 8, 16 and 32 features of ``images``."""
        stride8 = self.stage2(self.stage1(self.stem(images)))
        stride16 = self.stage3(stride8)
        stride32 = self.stage4(stride16)
        return stride8, stride16, stride32


class _CSPNeXtPAFPN(nn.Module):
    """mmdetection's CSPNeXtPAFPN: a top-down then a bottom-up path over the backbone features."""

    def __init__(self, in_channels: Sequence[int], out_channels: int, *, num_csp_blocks: int) -> None:
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.reduce_layers = nn.ModuleList()
        self.top_down_blocks = nn.ModuleList()
        for index in range(len(in_channels) - 1, 0, -1):
            self.reduce_layers.append(_ConvModule(in_channels[index], in_channels[index - 1], 1))
            self.top_down_blocks.append(
                _CSPLayer(
                    in_channels[index - 1] * 2,
                    in_channels[index - 1],
                    num_blocks=num_csp_blocks,
                    add_identity=False,
                    channel_attention=False,
                )
            )
        self.downsamples = nn.ModuleList()
        self.bottom_up_blocks = nn.ModuleList()
        for index in range(len(in_channels) - 1):
            self.downsamples.append(_ConvModule(in_channels[index], in_channels[index], 3, stride=2))
            self.bottom_up_blocks.append(
                _CSPLayer(
                    in_channels[index] * 2,
                    in_channels[index + 1],
                    num_blocks=num_csp_blocks,
                    add_identity=False,
                    channel_attention=False,
                )
            )
        self.out_convs = nn.ModuleList(_ConvModule(channels, out_channels, 3) for channels in in_channels)

    def forward(self, features: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """Return one fused feature per input level, finest first."""
        # Top-down: each coarser feature is reduced, kept in place of its input for the
        # bottom-up path, upsampled and fused with the next finer backbone feature.
        inner = [features[-1]]
        for step, index in enumerate(range(len(features) - 1, 0, -1)):
            reduced = self.reduce_layers[step](inner[0])
            inner[0] = reduced
            inner.insert(0, self.top_down_blocks[step](torch.cat([self.upsample(reduced), features[index - 1]], 1)))
        # Bottom-up: each output is downsampled and fused with the next coarser top-down feature.
        outs = [inner[0]]
        for index in range(len(features) - 1):
            downsampled = self.downsamples[index](outs[-1])
            outs.append(self.bottom_up_blocks[index](torch.cat([downsampled, inner[index + 1]], 1)))
        return [conv(out) for conv, out in zip(self.out_convs, outs, strict=True)]


class _RTMDetSepBNHead(nn.Module):
    """mmdetection's RTMDetSepBNHead: per-level towers with shared convs and separate BatchNorm."""

    def __init__(self, *, num_classes: int, in_channels: int, feat_channels: int, stacked_convs: int) -> None:
        super().__init__()
        cls_towers = [self._tower(in_channels, feat_channels, stacked_convs) for _ in _STRIDES]
        reg_towers = [self._tower(in_channels, feat_channels, stacked_convs) for _ in _STRIDES]
        # share_conv=True: every level uses level 0's convolutions but keeps its own
        # BatchNorm, which is why the checkpoint holds per-level bn statistics.
        for towers in (cls_towers, reg_towers):
            for tower in towers[1:]:
                for module, shared in zip(tower, towers[0], strict=True):
                    module.conv = shared.conv
        self.cls_convs = nn.ModuleList(nn.Sequential(*tower) for tower in cls_towers)
        self.reg_convs = nn.ModuleList(nn.Sequential(*tower) for tower in reg_towers)
        self.rtm_cls = nn.ModuleList(nn.Conv2d(feat_channels, num_classes, 1) for _ in _STRIDES)
        self.rtm_reg = nn.ModuleList(nn.Conv2d(feat_channels, 4, 1) for _ in _STRIDES)

    @staticmethod
    def _tower(in_channels: int, feat_channels: int, stacked_convs: int) -> list[_ConvModule]:
        return [
            _ConvModule(in_channels if index == 0 else feat_channels, feat_channels, 3)
            for index in range(stacked_convs)
        ]

    def forward(self, features: Sequence[torch.Tensor]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Return per-level class logits and left, top, right, bottom box distances in pixels."""
        cls_scores: list[torch.Tensor] = []
        bbox_preds: list[torch.Tensor] = []
        for level, (feature, stride) in enumerate(zip(features, _STRIDES, strict=True)):
            cls_scores.append(self.rtm_cls[level](self.cls_convs[level](feature)))
            # exp_on_reg=True: distances are predicted in log space, in units of the stride.
            bbox_preds.append(self.rtm_reg[level](self.reg_convs[level](feature)).exp() * stride)
        return cls_scores, bbox_preds


class RTMDetM(nn.Module):
    """RTMDet-m: the CSPNeXt backbone, PAFPN neck and separate-BatchNorm head at the m scale.

    The attribute names are mmdetection's, so its checkpoints' ``state_dict`` keys load
    unchanged. ``forward`` takes normalized (n, 3, 640, 640) BGR images and returns each
    level's (n, classes, h, w) logits and (n, 4, h, w) box distances.
    """

    def __init__(self, *, num_classes: int) -> None:
        """Build the network with a classification head for ``num_classes`` classes."""
        super().__init__()
        self.backbone = _CSPNeXt(deepen_factor=0.67, widen_factor=0.75)
        self.neck = _CSPNeXtPAFPN((192, 384, 768), 192, num_csp_blocks=2)
        self.bbox_head = _RTMDetSepBNHead(num_classes=num_classes, in_channels=192, feat_channels=192, stacked_convs=2)

    def forward(self, images: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Return per-level class logits and box distances for a batch of normalized images."""
        outputs: tuple[list[torch.Tensor], list[torch.Tensor]] = self.bbox_head(self.neck(self.backbone(images)))
        return outputs


def _image_detections(cls_levels: Sequence[torch.Tensor], reg_levels: Sequence[torch.Tensor]) -> Detections:
    """Turn one image's per-level (classes, h, w) logits and (4, h, w) distances into detections."""
    level_scores: list[torch.Tensor] = []
    level_labels: list[torch.Tensor] = []
    level_boxes: list[torch.Tensor] = []
    for cls_score, bbox_pred, stride in zip(cls_levels, reg_levels, _STRIDES, strict=True):
        num_classes, _, width = cls_score.shape
        probabilities = cls_score.permute(1, 2, 0).reshape(-1, num_classes).sigmoid()
        distances = bbox_pred.permute(1, 2, 0).reshape(-1, 4)
        # Each level keeps its own best (prior, class) pairs above the threshold.
        priors, classes = torch.nonzero(probabilities > RTMDET_SCORE_THRESHOLD, as_tuple=True)
        candidate_scores, order = probabilities[priors, classes].sort(descending=True)
        kept = order[:_NMS_PRE]
        priors, classes = priors[kept], classes[kept]
        # Priors are numbered row by row, so prior p sits at column p % width and row p // width.
        prior_x = ((priors % width) * stride).float()
        prior_y = ((priors // width) * stride).float()
        left, top, right, bottom = distances[priors].unbind(dim=1)
        level_scores.append(candidate_scores[:_NMS_PRE])
        level_labels.append(classes)
        level_boxes.append(torch.stack((prior_x - left, prior_y - top, prior_x + right, prior_y + bottom), dim=1))
    scores = torch.cat(level_scores)
    labels = torch.cat(level_labels)
    # Clamped to the padded input, as mmdetection clamps to its post-Pad image shape.
    boxes = torch.cat(level_boxes).clamp(min=0, max=RTMDET_INPUT_SIZE)
    sized = (boxes[:, 2] - boxes[:, 0] > _MIN_BBOX_SIZE) & (boxes[:, 3] - boxes[:, 1] > _MIN_BBOX_SIZE)
    boxes, scores, labels = boxes[sized], scores[sized], labels[sized]
    keep = torchvision.ops.batched_nms(boxes, scores, labels, _NMS_IOU)[:_MAX_PER_IMG]
    return Detections(
        boxes=boxes[keep].cpu().numpy(),
        scores=scores[keep].cpu().numpy(),
        labels=labels[keep].cpu().numpy(),
    )


def _postprocess(cls_scores: Sequence[torch.Tensor], bbox_preds: Sequence[torch.Tensor]) -> list[Detections]:
    """Turn a batch's per-level (n, classes, h, w) logits and (n, 4, h, w) distances into detections."""
    return [
        _image_detections([level[image] for level in cls_scores], [level[image] for level in bbox_preds])
        for image in range(cls_scores[0].shape[0])
    ]


def _load_checkpoint(source: Path | BinaryIO) -> dict[str, Any]:
    """Load an mmengine checkpoint with ``weights_only=True``, so no code from the file runs.

    The allowlist is process-wide state, so this call leaves it as it found it: keeping the
    checkpoint's entries would widen every later ``weights_only`` load in the process, and
    removing one another caller had registered would break that caller's loads. A caller-owned
    binary handle remains open; passing a path keeps ``torch.load``'s existing ownership.
    """
    # At torch 2.14, safe_globals removes every entry it was given when it exits, even one
    # registered before it was entered, so it is given only the entries not yet registered.
    registered = set(torch.serialization.get_safe_globals())
    missing = [entry for entry in _CHECKPOINT_GLOBALS if entry not in registered]
    with torch.serialization.safe_globals(missing):
        checkpoint: dict[str, Any] = torch.load(source, map_location="cpu", weights_only=True)
    return checkpoint


def _check_frames(frames_bgr: NDArray[np.uint8], batch_size: int) -> None:
    """Refuse inputs that ``detect`` would otherwise turn silently into wrong detections."""
    if batch_size < 1:
        msg = f"batch_size must be at least 1, got {batch_size}"
        raise ValueError(msg)
    if frames_bgr.dtype != np.uint8:
        msg = f"frames must be uint8, got {frames_bgr.dtype}"
        raise ValueError(msg)
    if frames_bgr.ndim != _FRAMES_NDIM or frames_bgr.shape[3] != _BGR_CHANNELS:
        msg = f"frames must be (n, height, width, 3) BGR, got shape {frames_bgr.shape}"
        raise ValueError(msg)
    if max(frames_bgr.shape[1:3]) != RTMDET_INPUT_SIZE:
        msg = (
            f"frames must come from resize_for_rtmdet, with a long side of {RTMDET_INPUT_SIZE}, "
            f"got {frames_bgr.shape[2]}x{frames_bgr.shape[1]}"
        )
        raise ValueError(msg)


@contextmanager
def open_rtmdet_checkpoint() -> Iterator[BinaryIO]:
    """Yield the staged checkpoint after hashing its open file against the pinned sha256.

    The yielded handle is rewound to offset zero and remains the same filesystem object
    that was hashed. This context owns and closes the handle.

    Raises:
        FileNotFoundError: If nothing is staged at the path; the message names the path to copy it to.
        ChecksumVerificationError: If the staged file's sha256 is not ``RTMDET_CHECKPOINT_SHA256``.
        OSError: If anything else stops the open, such as a directory at the path; it propagates unchanged.

    """
    path = environment.CONTAINER_PATHS_MODEL_WEIGHT_CACHE_DIR / RTMDET_MODEL_KEY / RTMDET_CHECKPOINT_FILE
    try:
        checkpoint = path.open("rb")
    except FileNotFoundError:
        msg = (
            f"RTMDet checkpoint not staged at {path}: copy the official {RTMDET_CHECKPOINT_FILE} there; "
            "model-download does not fetch it"
        )
        raise FileNotFoundError(msg) from None

    with checkpoint:
        digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
        if digest != RTMDET_CHECKPOINT_SHA256:
            msg = f"{path} has sha256 {digest}, not the official RTMDet-m COCO checkpoint's {RTMDET_CHECKPOINT_SHA256}"
            raise ChecksumVerificationError(msg)
        checkpoint.seek(0)
        yield checkpoint


class RTMDetDetector:
    """RTMDet-m with OpenMMLab's COCO weights, on one device.

    The checkpoint source comes from the caller; ``open_rtmdet_checkpoint``
    yields the staged official checkpoint from the same descriptor whose sha256 it verifies.
    Loading uses ``weights_only=True`` and a strict key match; only mmengine's two preprocessor
    buffers are dropped first.
    """

    def __init__(self, checkpoint: Path | BinaryIO, *, device: str = "cuda") -> None:
        """Load the checkpoint into RTMDet-m on ``device``, in eval mode.

        Raises:
            RuntimeError: If the checkpoint's weights do not match the model's keys and shapes.
            pickle.UnpicklingError: If the checkpoint holds an object outside the allowlist.

        """
        state = dict(_load_checkpoint(checkpoint)["state_dict"])
        for key in _PREPROCESSOR_KEYS:
            state.pop(key, None)
        model = RTMDetM(num_classes=len(COCO_CLASSES))
        model.load_state_dict(state, strict=True)
        self._device = torch.device(device)
        self._model = model.to(self._device).eval()
        self._mean = torch.tensor(_MEAN_BGR, dtype=torch.float32, device=self._device).view(1, -1, 1, 1)
        self._std = torch.tensor(_STD_BGR, dtype=torch.float32, device=self._device).view(1, -1, 1, 1)

    def detect(self, frames_bgr: NDArray[np.uint8], *, batch_size: int) -> list[Detections]:
        """Return the detections in each frame, in frame order.

        Args:
            frames_bgr: (n, height, width, 3) uint8 BGR frames of one source, each the
                output of ``resize_for_rtmdet``.
            batch_size: Frames per forward pass.

        Raises:
            ValueError: If ``batch_size`` is below one, or the frames are not uint8 BGR
                frames whose long side is ``RTMDET_INPUT_SIZE``.

        """
        _check_frames(frames_bgr, batch_size)
        count, height, width = frames_bgr.shape[:3]
        detections: list[Detections] = []
        with torch.inference_mode():
            for start in range(0, count, batch_size):
                chunk = frames_bgr[start : start + batch_size]
                padded = np.full((len(chunk), RTMDET_INPUT_SIZE, RTMDET_INPUT_SIZE, 3), _PAD_VALUE, dtype=np.uint8)
                padded[:, :height, :width] = chunk
                # Contiguous NCHW, the layout mmdetection hands its model; a permuted view
                # would be channels-last and can select different convolution kernels.
                images = torch.from_numpy(padded).permute(0, 3, 1, 2).contiguous().to(self._device).float()
                cls_scores, bbox_preds = self._model((images - self._mean) / self._std)
                detections.extend(_postprocess(cls_scores, bbox_preds))
        return detections
