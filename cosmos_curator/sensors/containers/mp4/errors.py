# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared ``UnindexableVideoError`` base, frame byte-range refusal, and PyAV stream refusals.

Holds the stream refusals raised for any container that libav opens, by this package's PyAV readers and by
callers indexing their probes; box-parser refusals stay beside the parser that raises them.
"""


class UnindexableVideoError(ValueError):
    """A video cannot be read by this package's readers, for any reason -- not a bug in the caller."""


class InvalidFrameByteRangeError(UnindexableVideoError):
    """An indexed frame or sample run's byte range lies outside the source media."""


class NoVideoStreamError(UnindexableVideoError):
    """The container holds no video stream."""


class MissingTimeBaseError(UnindexableVideoError):
    """The video stream declares no time base."""


class InvalidVideoDimensionsError(UnindexableVideoError):
    """The video stream declares a non-positive width or height."""


class NoValidPtsError(UnindexableVideoError):
    """The video stream contains no packets with a valid presentation timestamp."""


class NoKeyframeError(UnindexableVideoError):
    """The video stream contains no keyframes."""


class DuplicatePtsError(UnindexableVideoError):
    """The video stream contains packets with duplicate presentation timestamps."""
