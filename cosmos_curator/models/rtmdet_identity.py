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

"""Import-light RTMDet-m COCO identity and public inference contract.

Configuration code reads this module for the checkpoint identity, label indices,
retained-score cutoff and input size, so it imports only the standard library: not torch,
the detector in ``rtmdet.py``, nor the model checksum code and its HTTP client. The staged
checkpoint is opened and verified by ``rtmdet.open_rtmdet_checkpoint``.
"""

from collections.abc import Sequence

# Names the checkpoint, and the folder that holds it under the model weight root. When hosting
# adds a model registry entry for it, keep this key and RTMDET_CHECKPOINT_SHA256 unchanged so the
# checkpoint's identity stays the same and only the lookup in rtmdet.open_rtmdet_checkpoint moves.
RTMDET_MODEL_KEY = "rtmdet_m_coco"
RTMDET_CHECKPOINT_FILE = "rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth"
# The official file's content; OpenMMLab names the file after the first eight digits of this hash.
RTMDET_CHECKPOINT_SHA256 = "229f527ca88498e8894a778a62a878a322b4a3ea2cae09ea537d34b7e907792b"
# mmdetection's model.test_cfg score_thr. Postprocessing retains scores strictly above it,
# so a caller threshold below this value cannot change a decision.
RTMDET_SCORE_THRESHOLD = 0.001
# mmdetection's test_pipeline Resize scale, keep_ratio=True; Pad then fills the square to this size.
RTMDET_INPUT_SIZE = 640

# The checkpoint's label table (mmdetection 3.3.0 CocoDataset classes) in training order:
# entry i names the head's output channel i, so reordering it relabels every detection.
COCO_CLASSES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)


def coco_label_indices(names: Sequence[str]) -> tuple[int, ...]:
    """Return the detector label index of each COCO class name, in the order given.

    Raises:
        ValueError: If any name is not one of the checkpoint's COCO classes; the
            message lists every such name.

    """
    unknown = sorted(set(names) - set(COCO_CLASSES))
    if unknown:
        msg = f"Not COCO classes the RTMDet-m checkpoint detects: {unknown}"
        raise ValueError(msg)
    return tuple(COCO_CLASSES.index(name) for name in names)
