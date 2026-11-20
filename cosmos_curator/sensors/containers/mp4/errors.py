# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MP4 parsing and index validation failures."""


class UnindexableVideoError(ValueError):
    """A video cannot be read by this package's readers, for any reason -- not a bug in the caller."""


class InvalidFrameByteRangeError(UnindexableVideoError):
    """An indexed frame or sample run's byte range lies outside the source media."""
