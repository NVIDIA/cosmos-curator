# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the same encoded aesthetic samples for both filter hosts."""

from pathlib import Path

import av
import numpy as np


def write_aesthetic_video(path: Path) -> None:
    """Encode three distinct 1 Hz selections and intervening frames at 2 fps.

    Non-square frames exercise both resize and center crop in the scorer.
    """
    height, width = 240, 320
    y, x = np.indices((height, width))
    y = y * 255 // (height - 1)
    x = x * 255 // (width - 1)
    scenes = (
        np.stack((x, y, (x + y) // 2), axis=-1),
        np.stack((255 - y, (x // 14 % 2) * 255, x), axis=-1),
        np.stack(((x // 8 + y // 8) % 2 * 255, x, 255 - y), axis=-1),
    )
    black = np.zeros_like(scenes[0])
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libopenh264", rate=2)
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        for scene in scenes:
            for rgb in (scene, black):
                container.mux(stream.encode(av.VideoFrame.from_ndarray(rgb.astype(np.uint8), format="rgb24")))
        container.mux(stream.encode())
