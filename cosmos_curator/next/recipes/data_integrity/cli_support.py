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

"""Exit codes, Ctrl-C handling and the odd shared helper for the ``di`` tool.

What is *not* here is a policy or input flag of any kind. Everything a run measures
comes from the config (:mod:`.config`), which the pipeline reads too, so there is no
second surface to keep in step; see :mod:`.session_cli` for the few remaining flags,
all of which shape output rather than measurement.

The compute this wraps lives in
:mod:`cosmos_curator.sensors.data_integrity.engine`, and the URI-level IO in
:mod:`.sources`.
"""

import argparse
import io
import signal
import sys
import threading
import types
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from typing import BinaryIO, cast

from cosmos_curator.core.utils.storage_cli import StorageCliError
from cosmos_curator.next.recipes.mp4_index.index_lookup import Mp4IndexLookup

# Kept together so a wrapper can depend on one contract: PASS / FAIL / ERROR /
# interrupted, never two variants of the same status.
# INTERRUPTED = 128 + SIGINT: the shell convention for "terminated by Ctrl-C".
# Distinct from ERROR so a wrapper can tell an operator abort from a genuine failure to evaluate.
PASS_EXIT_CODE = 0
FAIL_EXIT_CODE = 1
ERROR_EXIT_CODE = 2
INTERRUPTED_EXIT_CODE = 130


def non_negative_int(raw: str) -> int:
    """Argparse ``type=`` for flags that must be a non-negative integer (rejects negatives that would wrap)."""
    msg = f"expected a non-negative integer, got {raw!r}"
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(msg) from None
    if value < 0:
        raise argparse.ArgumentTypeError(msg)
    return value


@contextmanager
def interrupt_guard() -> Generator[threading.Event]:
    """Turn SIGINT into a cooperative stop request, yielding the event that carries it.

    The first Ctrl-C only sets the event; it deliberately does not raise. Python's
    default handler raises ``KeyboardInterrupt`` wherever the interpreter happens to
    be, and under this CLI that is usually inside one of libav's IO callbacks -- which
    cannot carry a Python exception back out. What the operator gets instead is a
    swallowed exception printed as a traceback, followed by libav either relabelling
    the abort as an ``InvalidDataError`` (blaming the file) or recovering and finishing
    the run as though nothing had been asked of it. Neither is an interruption.

    So the stop is cooperative: readers abandon their source at the next boundary they
    control (:func:`cancellable_reader`) and callers consult the event to decide the
    outcome. Nothing is raised through libav, so nothing is printed by it.

    A second Ctrl-C raises ``KeyboardInterrupt`` in the classic way, on the assumption
    that an operator pressing it again wants out regardless of the mess -- the escape
    hatch for anything that never reaches a read, such as a stalled bucket listing.

    An event rather than a flag because worker threads read it too: only the main
    thread receives the signal. The previous handler is restored on exit, keeping this
    usable inside a library caller's process, and installation is only valid on the
    main thread, which is where :mod:`signal` permits it.
    """
    interrupted = threading.Event()

    def _on_sigint(_signum: int, _frame: types.FrameType | None) -> None:
        if interrupted.is_set():
            raise KeyboardInterrupt
        interrupted.set()

    previous = signal.signal(signal.SIGINT, _on_sigint)
    try:
        yield interrupted
    finally:
        signal.signal(signal.SIGINT, previous)


def raise_if_interrupted(cancel: threading.Event | None) -> None:
    """Raise ``KeyboardInterrupt`` when a cooperative stop has been requested.

    Call after a unit of work so a swallowed abort is not mistaken for a finished
    run: libav can absorb the signal and return successfully on a truncated source.
    ``None`` is a no-op so library callers that never install a handler stay quiet.
    """
    if cancel is not None and cancel.is_set():
        raise KeyboardInterrupt


def report_interrupted() -> int:
    """Write the operator-abort message to stderr and return :data:`INTERRUPTED_EXIT_CODE`.

    No report body is emitted: a partial or truncated verdict would be easy to
    misread as the real answer. The leading newline clears the terminal's echoed
    ``^C`` (and any progress line left mid-redraw).
    """
    sys.stderr.write("\ninterrupted: no report written\n")
    return INTERRUPTED_EXIT_CODE


def report_error(message: str) -> int:
    """Write a one-line operator-facing error to stderr and return :data:`ERROR_EXIT_CODE`.

    Shared so the ``error: `` prefix that wrappers grep for stays identical across every
    failure mode. Callers pass only the description; what could not be done belongs at
    the call site, which knows what it was attempting.
    """
    sys.stderr.write(f"error: {message}\n")
    return ERROR_EXIT_CODE


class _CancellableReader(io.BufferedIOBase):
    """Binary stream wrapper that reads as an exhausted source once a cancel event is set.

    A thread blocked in libav cannot be preempted, so a cancellation is only as prompt
    as the next boundary the reader itself controls. Checking one flag before each read
    turns an abandoned session's tail from "as long as the largest in-flight file still
    needs" into a single read's worth of latency. The check precedes the call so no
    further range request is issued; the read already in progress still has to return.

    Cancellation surfaces as end-of-file rather than as an exception because libav
    cannot carry a Python exception out of its read callback: raising leaves the process
    printing an unraisable-exception traceback for every abandoned stream, whereas a
    short read is something a demuxer already knows how to end on. Reporting a source
    as shorter than it is would be dangerous if anyone trusted the resulting index, so
    it is safe only because the caller re-checks the same event and discards the result
    (see :func:`~cosmos_curator.next.recipes.data_integrity.session_runner.run_session`).

    ``read1`` / ``readinto`` route through ``read`` so the check holds whichever access
    pattern PyAV uses, ``readable`` / ``seekable`` report the wrapped stream's own
    capabilities rather than asserting both, and ``close`` is left alone because the
    wrapped stream belongs to :func:`~.sources.open_source`'s context manager.
    """

    def __init__(self, raw: BinaryIO, cancel: threading.Event) -> None:
        super().__init__()
        self._raw = raw
        self._cancel = cancel

    def read(self, size: int | None = -1) -> bytes:
        if self._cancel.is_set():
            return b""
        return self._raw.read(size if size is not None else -1)

    def read1(self, size: int = -1) -> bytes:
        return self.read(size)

    def readinto(self, b: "memoryview | bytearray") -> int:  # type: ignore[override]
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if self._cancel.is_set():
            # Skipped, not forwarded: on a cloud source a seek opens a fresh ranged GET,
            # which is the very round trip the cancellation is trying to avoid. The
            # honest current position is returned so the demuxer sees the seek fail
            # rather than being told it landed somewhere it did not.
            return self._raw.tell()
        return self._raw.seek(offset, whence)

    def tell(self) -> int:
        return self._raw.tell()

    # Delegated rather than hardcoded to True: the sensor library rejects a stream that is
    # not readable and seekable, and claiming both would smuggle an unusable stream past
    # that guard into an opaque failure inside libav instead of the clear one up front.
    def seekable(self) -> bool:
        return self._raw.seekable()

    def readable(self) -> bool:
        return self._raw.readable()


def cancellable_reader(stream: BinaryIO, cancel: threading.Event) -> BinaryIO:
    """Wrap ``stream`` so it reads as an empty source once ``cancel`` is set."""
    return cast("BinaryIO", _CancellableReader(stream, cancel))


def open_index_manifests(
    manifest_uris: Iterable[str],
    *,
    s3_profile_name: str | None,
    endpoint_url: str | None,
) -> dict[str, Mp4IndexLookup]:
    """Open each ``container.index_uri`` manifest, keyed by URI.

    Raises :class:`StorageCliError` if a manifest cannot be opened or holds no
    manifest, so the failure is reported against the manifest rather than the video.
    """
    lookups: dict[str, Mp4IndexLookup] = {}
    for uri in manifest_uris:
        try:
            lookup = Mp4IndexLookup.open(uri, s3_profile_name=s3_profile_name, endpoint_url=endpoint_url)
        except Exception as exc:
            msg = f"container.index_uri {uri} could not be read: {exc}"
            raise StorageCliError(msg) from exc
        if lookup is None:
            msg = (
                f"container.index_uri {uri} holds no mp4-index manifest; build it with the "
                f"mp4-index recipe, or unset container.index_uri and add edited_pts_ns to "
                f"container.timestamp_fields to read the videos directly"
            )
            raise StorageCliError(msg)
        lookups[uri] = lookup
    return lookups
