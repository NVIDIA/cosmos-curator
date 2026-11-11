# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate sample data against caller-supplied source bounds before expansion."""

from cosmos_curator.core.sensors.mp4.errors import InvalidFrameByteRangeError


def check_sample_data_range(offset: int, length: int, file_size: int) -> None:
    """Reject an impossible sample run before iterating over its samples."""
    if offset < 0 or offset > file_size or length < 0 or length > file_size - offset:
        msg = f"Sample data range [{offset}, {offset + length}) outside media size {file_size}"
        raise InvalidFrameByteRangeError(msg)
