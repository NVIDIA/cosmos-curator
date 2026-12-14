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

"""Media reads and worker-local file staging with one retry and failure policy.

Reuse a ``MediaObjectReader`` within a worker. Read small objects into bytes,
optionally checking their immutable descriptor::

    payload = reader.read(uri, max_bytes=64 * 1024**2, expected_size=size, expected_sha256=digest)

For FFmpeg and other seekable-file consumers, borrow a local file or download a
remote object into a temporary directory::

    with reader.local_path(uri, directory=scratch_directory) as path:
        metadata = probe_video_path(path)

Consume the path inside the context on the same worker. The reader removes its
remote staging files, including after a failure; it never deletes local sources.
S3 file downloads retain the storage client's multipart transfer.

A metadata lookup precedes transfer, even when the caller knows the expected
size. Limits are checked again on delivered bytes. This rejects most oversized
objects before allocating their payload, but is not a hard heap/disk quota when
metadata is missing or an object changes during transfer. Inputs are assumed
immutable; expected sizes and checksums validate that assumption.

``MediaObjectError`` identifies an unusable item. ``MediaTransportError`` alone
consumes the bounded retry budget. ``MediaSystemicError`` stops immediately.
Recipes own terminal-row policy: a source size limit can fail an attempt while a
clip size limit can reject one item. Specialized access paths, such as remote
probes, use ``classify_media_error`` to share the same failure vocabulary.

S3 bare 404s require a successful HeadBucket before they become object errors.
An unavailable bucket, denied bucket probe, or HEAD 403 fails the run instead of
persisting missing-object rows. This deliberately requires bucket visibility to
confirm ambiguous absence. Named missing/archived object errors need no probe.

``transport_stats`` separates delivered transfers from retry/backoff cost.
Use ``MediaObjectReaderReport`` to log those figures with periodic work totals.
Credential profiles, clients, and statistics are worker-local; the reader is
picklable and replacement workers rebuild their clients. URI parsing and
single-shot storage operations remain in ``local_uri`` and ``storage``.
"""

import errno
import stat
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final, Literal
from urllib.parse import urlsplit

import attrs
import tenacity
from azure.core.exceptions import ClientAuthenticationError, ResourceNotFoundError
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError
from loguru import logger

from cosmos_curator.core.utils.storage.storage_client import StorageClient
from cosmos_curator.core.utils.storage.storage_utils import (
    get_storage_client,
    is_missing_object_error,
    is_remote_path,
    path_to_prefix,
)
from cosmos_curator.next.utils.local_uri import local_media_path
from cosmos_curator.next.utils.storage import s3_client

# Errno values that report the URI itself is unusable as a location, rather than
# a transfer that went wrong: too long to be a path, a path component that is
# not a directory, a shape the syscall rejects outright. Selected by errno and
# never by ``OSError``, because a transient network fault is an ``OSError`` too.
_UNUSABLE_LOCATION_ERRNOS: Final = frozenset({errno.ENAMETOOLONG, errno.ENOTDIR, errno.EINVAL})

# A bare HEAD 404 can also mean a missing bucket. Confirm the bucket before
# treating it as an object outcome; named GET errors need no extra request.
_OBJECT_S3_ERROR_CODES: Final = frozenset({"NoSuchKey", "NoSuchObject", "InvalidObjectState"})
_AMBIGUOUS_S3_ERROR_CODES: Final = frozenset({"404", "NotFound"})

# S3 error codes that describe the whole request path rather than one key:
# rejected or expired credentials, a bucket that does not exist, a disabled
# account. Retrying any of them re-sends an identically doomed request.
_SYSTEMIC_S3_ERROR_CODES: Final = frozenset(
    {
        "403",
        "AccessDenied",
        "AllAccessDisabled",
        "AuthorizationHeaderMalformed",
        "ExpiredToken",
        "InvalidAccessKeyId",
        "InvalidToken",
        "NoSuchBucket",
        "SignatureDoesNotMatch",
        "UnrecognizedClientException",
    }
)

# Azure distinguishes a missing blob from a missing container with the error
# code on ResourceNotFoundError. A code-less exception keeps the Azure client's
# established missing-object fallback; only the explicit container code is
# systemic.
_OBJECT_AZURE_ERROR_CODES: Final = frozenset({"BlobNotFound"})
_SYSTEMIC_AZURE_ERROR_CODES: Final = frozenset({"ContainerNotFound"})

# Backoff for transport faults only. The schedule is not a contract: a caller
# observes how many attempts a read got and how long the waiting between them
# cost in total, never which interval was spent where.
_TRANSPORT_RETRY_MULTIPLIER_S: Final = 0.5
_TRANSPORT_RETRY_MAX_WAIT_S: Final = 8.0


# Which subclass a failure gets is a correctness boundary, not a diagnostic
# nicety. Classify a failure as an object fault only when repeating the read
# cannot change the answer for THIS object, and as systemic only when it is
# true of every object. Draw systemic too wide and one corrupt clip fails the
# run; draw it too narrow and one rejected credential becomes a permanent error
# row per object, which fails silently because a re-run skips every row that
# already carries a verdict. A caller may also record the subclass NAME in a
# stored error column, so renaming one of these edits already-written data
# rather than refactoring code: rows saved either side of the rename describe
# one condition under two names, and neither knows about the other.
class MediaReadError(Exception):
    """Base class for a media read that produced no usable bytes.

    The three subclasses partition every read failure by how it must be handled,
    which is the only distinction a caller needs: one is deterministic for this
    object, one is worth another attempt, one is true of every object. Consumers
    map them onto their own domain vocabulary rather than re-deriving the
    classification from backend exception types.
    """


class MediaObjectError(MediaReadError):
    """Refuse one object deterministically, so a retry would fail identically."""


class MediaSizeLimitError(MediaObjectError):
    """The object exceeds the caller's limit; source recipes may raise instead of recording a terminal row."""


class MediaIntegrityError(MediaObjectError):
    """Complete bytes disagree with an immutable media descriptor."""

    def __init__(self, message: str, code: Literal["size_mismatch", "sha256_mismatch"]) -> None:
        """Expose a stable reason for recipes that distinguish descriptor failures."""
        super().__init__(message)
        self.code = code

    def __reduce__(self) -> tuple[type[Exception], tuple[str, str]]:
        """Carry both message and reason through Ray's exception serialization."""
        return type(self), (str(self), self.code)


class MediaTransportError(MediaReadError):
    """The transfer failed for a reason another attempt may not hit."""


class MediaSystemicError(MediaReadError):
    """The read path itself is unusable, so every object would fail the same way."""


@attrs.frozen
class MediaTransportStats:
    """What one reader's reads have cost, as of the instant it was asked.

    Splits each call's wall time into the attempt that delivered bytes and
    everything else, which is the split a caller wrapping :meth:`read` cannot
    make for itself: a clip that succeeded on its third attempt spent most of
    that call waiting, and folding the waiting into the transport rate makes a
    degraded store look like a slow one.

    Attributes:
        delivered_bytes: Bytes returned by the reads that succeeded.
        transport_durations: One entry per delivered read, in completion order,
            covering that attempt alone - its metadata lookup and its transfer.
            Left unreduced so each caller picks its own summary and so several
            readers' sequences concatenate into a corpus-wide one; the cost is
            one float retained per delivered read, which only the caller's own
            read rate and reader lifetime bound.
        attempts: Attempts consumed by every read, delivered or not. A corpus
            that quietly costs three transfers per clip is visible here and
            nowhere else.
        undelivered_seconds: Time in those calls that produced no bytes: every
            attempt that raised, plus the backoff waited between them.

    """

    delivered_bytes: int = 0
    transport_durations: tuple[float, ...] = ()
    attempts: int = 0
    undelivered_seconds: float = 0.0


@attrs.frozen
class MediaTransportTotals:
    """The scalars of :class:`MediaTransportStats`, read without copying its per-read sequence.

    Attributes:
        delivered_reads: Reads that succeeded; the length of ``transport_durations``.
        transport_seconds: The running total of those reads' transport durations.

    """

    delivered_bytes: int = 0
    delivered_reads: int = 0
    transport_seconds: float = 0.0
    attempts: int = 0
    undelivered_seconds: float = 0.0


class _TransportMeter:
    """Accumulate one reader's transport measurements under concurrent reads.

    Mutable, which is exactly why it is not the type handed out:
    :meth:`snapshot` copies into a frozen :class:`MediaTransportStats` so a
    caller can neither mutate the totals nor watch them move underneath it.
    """

    def __init__(self) -> None:
        # Guards every accumulation below, and is NOT redundant with the GIL.
        # ``x += n`` on an attribute is a load-modify-store rather than one
        # bytecode, and the GIL serialises bytecodes individually: two threads
        # finishing together can both load the same total and one write is then
        # lost, silently and with no error anywhere. The known consumer calls
        # ``read`` from a ThreadPoolExecutor, so that is the normal case rather
        # than a rare one.
        self._lock = threading.Lock()
        self._attempts = 0
        self._delivered_bytes = 0
        self._undelivered_seconds = 0.0
        self._transport_seconds = 0.0
        # A list, though the snapshot publishes a tuple: appending to a tuple
        # rebuilds it, which would make a reader's Nth read cost O(N).
        #
        # Deliberately uncapped. A window here would make this layer choose the
        # summary it exists to leave open, and would desynchronize the scalar
        # totals beside it from the sequence a caller sums, so two figures on
        # one line would describe different populations. A caller for whom the
        # retention is material bounds it in its own summary, where its read
        # rate and reader lifetime are both known.
        self._transport_durations: list[float] = []

    def record_failed_attempt(self) -> None:
        """Charge one attempt that ran and delivered nothing."""
        with self._lock:
            self._attempts += 1

    def record_delivered(self, *, nbytes: int, transport_seconds: float, undelivered_seconds: float) -> None:
        """Charge the one attempt that delivered ``nbytes``, plus that call's other time."""
        with self._lock:
            self._attempts += 1
            self._delivered_bytes += nbytes
            self._transport_durations.append(transport_seconds)
            self._transport_seconds += transport_seconds
            self._undelivered_seconds += undelivered_seconds

    def record_undelivered(self, *, seconds: float) -> None:
        """Charge a whole call that ended with no bytes, whose attempts are already counted."""
        with self._lock:
            self._undelivered_seconds += seconds

    def snapshot(self) -> MediaTransportStats:
        """Return the totals so far as a value later reads cannot change."""
        with self._lock:
            return MediaTransportStats(
                delivered_bytes=self._delivered_bytes,
                # Copied, not aliased: handing out the live list would let a
                # caller's summary change under it mid-computation, and let a
                # later read rewrite a snapshot already taken. The copy is O(N)
                # in delivered reads; callers that compute a distribution can
                # also pay to sort the sequence.
                transport_durations=tuple(self._transport_durations),
                attempts=self._attempts,
                undelivered_seconds=self._undelivered_seconds,
            )

    def totals(self) -> MediaTransportTotals:
        """Return the scalar totals so far, at a cost that does not grow with delivered reads."""
        with self._lock:
            return MediaTransportTotals(
                delivered_bytes=self._delivered_bytes,
                delivered_reads=len(self._transport_durations),
                transport_seconds=self._transport_seconds,
                attempts=self._attempts,
                undelivered_seconds=self._undelivered_seconds,
            )


@attrs.frozen
class MediaObjectReader:
    """Read media bytes or stage a source file with preflight size checks.

    Owns the transport for one storage profile: it resolves a storage client per
    backend, caches it for its own lifetime, refuses an oversized object before
    the bytes are pulled in, retries only transient transport faults, reports
    every failure as one of the three :class:`MediaReadError` subclasses, and
    measures what the reads cost (:meth:`transport_stats`).

    A reader is picklable whether or not it has already read: the client cache
    and the accumulated measurements are both excluded from the pickled state and
    restored empty. For the cache that costs nothing, because every process
    rebuilds it on demand from the profile; for the measurements it is the
    intended reading, since each worker then reports the transport IT saw rather
    than a total carrying whatever the process that shipped it had already done.

    One reader may be shared across threads. Both mutable holders are guarded -
    the client cache on its miss path, the measurements on every accumulation -
    so concurrent first use resolves each backend once rather than once per
    thread, and reads finishing together lose no samples. :meth:`warm_client` is
    therefore an optimisation and a determinism aid, not a safety prerequisite.

    Attributes:
        storage_profile: Credential profile used for remote reads.
        max_attempts: Total attempts allowed per read, including the first. Only
            :class:`MediaTransportError` consumes one; a deterministic object
            fault and an unusable read path both raise on the first attempt,
            because repeating either only multiplies the wasted transfer.

    """

    storage_profile: str = "default"
    max_attempts: int = attrs.field(default=1, validator=attrs.validators.ge(1))
    # A dict is the mutable holder a frozen class needs for a lazy cache. Excluded
    # from equality, repr, and the pickled state: it is derived state, and two
    # readers configured identically are interchangeable however many backends
    # each has touched.
    _clients: dict[str, StorageClient] = attrs.field(factory=dict, init=False, eq=False, repr=False)
    # Guards the MISS path of ``_client`` so a shared reader resolves each backend
    # once. A hit never takes it.
    _client_lock: threading.Lock = attrs.field(factory=threading.Lock, init=False, eq=False, repr=False)
    # Per-process transport measurements, excluded from equality and repr for the
    # same reason as the cache: two readers configured identically are
    # interchangeable however many bytes each has already moved.
    _meter: _TransportMeter = attrs.field(factory=_TransportMeter, init=False, eq=False, repr=False)

    # Both hooks below must stay, and neither may be deleted as redundant. attrs
    # generates a getstate/setstate PAIR for every slotted class, and declaring
    # either one suppresses BOTH generated methods, not just the one declared.
    # Keeping only __getstate__ therefore leaves no setstate at all, and pickle's
    # fallback assigns the state into __dict__, which a slotted class does not
    # have, so the unpickle itself fails.

    def __getstate__(self) -> dict[str, object]:
        """Return every configuration field, and no derived state."""
        return {
            field.name: getattr(self, field.name)
            for field in attrs.fields(type(self))
            # All three are rebuilt by ``__setstate__``. The cache and the meter
            # are process-local derived state, and neither a bare lock nor the
            # meter holding one can be pickled.
            if field.name not in {"_clients", "_client_lock", "_meter"}
        }

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore the configuration from ``state`` and rebuild the derived state."""
        # A frozen class rejects plain assignment, so the slots are written
        # through the same escape hatch attrs' own generated setstate uses.
        for name, value in state.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_clients", {})
        object.__setattr__(self, "_client_lock", threading.Lock())
        object.__setattr__(self, "_meter", _TransportMeter())

    def warm_client(self, uri: str) -> None:
        """Resolve and cache this URI's backend client without reading the object.

        Lets a caller that reads a batch concurrently resolve every backend it
        will touch from one thread first. This makes an unresolvable profile
        raise once and deterministically instead of racing in every worker, and
        keeps client construction off the worker threads. The guarded cache miss
        in :meth:`_client` makes concurrent :meth:`read` safe even without this
        warm-up.

        A local path is a no-op because it reaches no client at all.

        Args:
            uri: A URI this reader may later be asked to read.

        Raises:
            MediaSystemicError: If the profile resolves to no usable client.

        """
        if is_remote_path(uri):
            self._client(uri)

    def transport_stats(self) -> MediaTransportStats:
        """Return what this reader's reads have cost so far in this process.

        A fresh value each call, so a caller may hold one reading beside a later
        one and compare them.
        """
        return self._meter.snapshot()

    def transport_totals(self) -> MediaTransportTotals:
        """Return :meth:`transport_stats` without its per-read sequence, for a caller that only logs totals."""
        return self._meter.totals()

    def read(
        self,
        uri: str,
        *,
        max_bytes: int,
        expected_size: int | None = None,
        expected_sha256: str | None = None,
    ) -> bytes:
        """Return the object's complete bytes, recording what the read cost.

        Args:
            uri: Local path, ``file://``, ``s3://``, or ``az://`` object URI.
            max_bytes: Ceiling on the object's size.
            expected_size: Exact byte count from an immutable descriptor, when known.
                This is checked after reading and does not replace the preflight stat.
            expected_sha256: SHA-256 of the complete bytes, when known.

        Returns:
            The object's bytes, at least one and at most ``max_bytes``.

        Raises:
            ValueError: If ``max_bytes`` is less than one, so no object could
                satisfy it.
            MediaObjectError: If the object is missing, empty, larger than
                ``max_bytes``, or named by a URI this reader cannot turn into a
                readable object - an unsupported or malformed scheme included.
            MediaTransportError: If every attempt failed with a transient fault.
            MediaSystemicError: If a remote backend rejected the credentials,
                the bucket or container does not exist, the account is disabled,
                the storage profile resolved to no client at all, or a local
                path was denied without proof the denial is this object's.

        """
        # Deliberately NOT a MediaReadError: no object is at fault, and every
        # object would be refused identically. Classified as an object fault it
        # would reach the caller as a per-row terminal verdict, and a re-run
        # skips rows that already carry one - so a caller's bad argument would
        # mark the whole corpus permanently unreadable while the run exits
        # cleanly. Raising here fails the batch instead, which is the only
        # proportionate answer to a limit no object can satisfy. Checked before
        # the retry wrapper so an unsatisfiable limit costs no round trip.
        if max_bytes < 1:
            msg = f"max_bytes must be at least 1, got {max_bytes}"
            raise ValueError(msg)
        if expected_size is not None and expected_size < 1:
            msg = f"expected_size must be at least 1, got {expected_size}"
            raise ValueError(msg)

        def read_once() -> bytes:
            data = self._read_once(uri, max_bytes=max_bytes)
            if expected_size is not None and len(data) != expected_size:
                msg = f"Media size mismatch for {uri}: expected {expected_size} bytes, received {len(data)}"
                raise MediaIntegrityError(msg, code="size_mismatch")
            if expected_sha256 is not None and sha256(data).hexdigest() != expected_sha256:
                msg = f"Media SHA-256 differs from the expected digest for {uri}"
                raise MediaIntegrityError(msg, code="sha256_mismatch")
            return data

        return self._transfer(read_once, size_bytes=len)

    @contextmanager
    def local_path(
        self, uri: str, *, max_bytes: int | None = None, directory: str | Path | None = None
    ) -> Iterator[Path]:
        """Borrow a local source or stage a remote source for the duration of the context.

        Remote downloads use the storage client's file transfer (multipart on S3)
        and the same retry and failure policy as ``read``. Temporary files are
        removed on success or failure. Local files are validated and borrowed,
        never copied or deleted. Paths must be consumed in the same worker.

        ``max_bytes=None`` allows large disk-backed sources without a byte cap.
        A cap is checked before and after a download; it is not a disk quota.
        Local borrowed files do not contribute to transport statistics.
        """
        if max_bytes is not None and max_bytes < 1:
            msg = f"max_bytes must be at least 1, got {max_bytes}"
            raise ValueError(msg)
        if not is_remote_path(uri):
            size = self._size_bytes(uri)
            if size is not None:
                _require_usable_size(uri, size, max_bytes)
            yield local_media_path(uri)
            return

        with TemporaryDirectory(prefix="curator_media_", dir=directory) as temporary:
            path = Path(temporary) / "media"

            def download_once() -> int:
                size = self._size_bytes(uri)
                if size is not None:
                    _require_usable_size(uri, size, max_bytes)
                try:
                    self._client(uri).download_to_path(path_to_prefix(uri), path)
                except Exception as exc:
                    path.unlink(missing_ok=True)
                    failure = classify_media_error(uri, exc, storage_profile=self.storage_profile)
                    if (
                        isinstance(exc, OSError)
                        and isinstance(failure, MediaObjectError)
                        and _client_error_of(exc) is None
                        and _resource_not_found_error_of(exc) is None
                    ):
                        # A local destination failure cannot establish that the remote object is missing.
                        msg = f"Could not stage media from {uri} at {path}: {exc}"
                        raise MediaSystemicError(msg) from exc
                    raise failure from exc
                try:
                    delivered_size = path.stat().st_size
                except OSError as exc:
                    msg = f"Could not inspect staged media from {uri} at {path}: {exc}"
                    raise MediaSystemicError(msg) from exc
                _require_usable_size(uri, delivered_size, max_bytes)
                return delivered_size

            self._transfer(download_once, size_bytes=lambda size: size)
            yield path

    def _transfer[T](self, operation: Callable[[], T], *, size_bytes: Callable[[T], int]) -> T:
        """Retry and measure a byte read or file download with one shared policy."""
        retrying = tenacity.Retrying(
            stop=tenacity.stop_after_attempt(self.max_attempts),
            wait=tenacity.wait_exponential(
                multiplier=_TRANSPORT_RETRY_MULTIPLIER_S,
                max=_TRANSPORT_RETRY_MAX_WAIT_S,
            ),
            retry=tenacity.retry_if_exception_type(MediaTransportError),
            reraise=True,
        )

        def timed_attempt() -> tuple[T, float]:
            started = time.monotonic()
            try:
                result = operation()
            except Exception:
                self._meter.record_failed_attempt()
                raise
            return result, time.monotonic() - started

        started = time.monotonic()
        try:
            result, transport_seconds = retrying(timed_attempt)
        except Exception:
            self._meter.record_undelivered(seconds=time.monotonic() - started)
            raise
        self._meter.record_delivered(
            nbytes=size_bytes(result),
            transport_seconds=transport_seconds,
            undelivered_seconds=time.monotonic() - started - transport_seconds,
        )
        return result

    def _read_once(self, uri: str, *, max_bytes: int) -> bytes:
        """Perform one full attempt: size check, then transfer, then verify."""
        size_bytes = self._size_bytes(uri)
        if size_bytes is not None:
            # The cap is enforced HERE, off the store's own metadata, so a
            # mis-populated URI naming a whole source recording is refused for a
            # few hundred bytes of round trip. Checking it after the transfer
            # would let that one row exhaust the worker's heap, and an
            # OOM-killed worker costs every other row it was holding.
            _require_usable_size(uri, size_bytes, max_bytes)
        data = self._download(uri)
        # Re-checked against the delivered bytes because the size above is
        # advisory: a backend may omit it, and the object may have been replaced
        # between the metadata lookup and the transfer.
        _require_usable_size(uri, len(data), max_bytes)
        return data

    def _size_bytes(self, uri: str) -> int | None:
        """Return the object's size from one metadata lookup, or ``None`` if unreported."""
        if is_remote_path(uri):
            client = self._client(uri)
            try:
                return client.stat(path_to_prefix(uri)).size_bytes
            except Exception as e:
                raise classify_media_error(uri, e, storage_profile=self.storage_profile) from e
        try:
            metadata = local_media_path(uri).stat()
        except Exception as e:
            raise classify_media_error(uri, e, storage_profile=self.storage_profile) from e
        if not stat.S_ISREG(metadata.st_mode):
            msg = f"media URI does not name a regular file: {uri}"
            raise MediaObjectError(msg)
        return metadata.st_size

    def _download(self, uri: str) -> bytes:
        """Transfer the object's bytes, classifying any failure."""
        if is_remote_path(uri):
            client = self._client(uri)
            try:
                return client.download_object_as_bytes(path_to_prefix(uri))
            except Exception as e:
                raise classify_media_error(uri, e, storage_profile=self.storage_profile) from e
        try:
            return local_media_path(uri).read_bytes()
        except Exception as e:
            raise classify_media_error(uri, e, storage_profile=self.storage_profile) from e

    def _client(self, uri: str) -> StorageClient:
        """Return the cached client for this URI's backend, building it on first use."""
        key = _backend_key(uri)
        cached = self._clients.get(key)
        if cached is not None:
            return cached
        # The build runs INSIDE the lock rather than under a double-check that
        # releases it first. That serializes concurrent first use of one backend,
        # which is the intent: the alternative resolves the same credentials once
        # per waiting thread and reports one systemic misconfiguration as many.
        # The cost is bounded to the first miss per backend per process.
        with self._client_lock:
            cached = self._clients.get(key)
            if cached is not None:
                return cached
            # Resolution sits OUTSIDE the per-object fault handling on purpose: a
            # profile with no matching credentials is wrong for every object, so
            # it must be reported as systemic rather than retried per object.
            try:
                client = get_storage_client(uri, profile_name=self.storage_profile)
            except Exception as e:
                msg = f"storage profile {self.storage_profile!r} could not be resolved for {uri}: {e}"
                raise MediaSystemicError(msg) from e
            if client is None:
                msg = f"no storage client available for {uri} under profile {self.storage_profile!r}"
                raise MediaSystemicError(msg)
            self._clients[key] = client
            return client


# Use work time so log volume follows total work, not cluster size.
# Counting calls can leave workers that handle only a few slow calls silent.
_READER_REPORT_INTERVAL_S: Final = 60.0


class MediaObjectReaderReport:
    """Log a media reader's cumulative transport beside per-call work totals.

    Read through ``reader`` and cache one report per worker process: the
    logged reader totals cover every read made through that reader, while
    call, row and wall totals cover only the calls recorded here. A call that
    raises still counts, with no rows. Idle time does not count, and the last
    partial interval is not logged.

    Like its reader, one report may be shared across threads and is picklable:
    a pickled report keeps its reader, label and interval, and starts its
    totals empty, as the reader restores its measurements. Wall time sums
    each call's own duration, so calls recorded concurrently overlap in it.
    """

    def __init__(self, *, reader: MediaObjectReader, label: str, interval_s: float = _READER_REPORT_INTERVAL_S) -> None:
        """Bind the reader, the label used in log lines, and the recorded work seconds between lines."""
        self._reader = reader
        self._label = label
        self._interval_s = interval_s
        # Guards every total below: ``+=`` is not atomic under the GIL, for the
        # reason the reader's ``_TransportMeter`` lock states.
        self._lock = threading.Lock()
        self._calls = 0
        self._rows = 0
        self._wall_s = 0.0
        self._wall_s_since_report = 0.0

    def __getstate__(self) -> dict[str, object]:
        """Return the reader, label and interval, and no totals or lock."""
        return {"reader": self._reader, "label": self._label, "interval_s": self._interval_s}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Rebind the settings in ``state`` with empty totals and a new lock."""
        MediaObjectReaderReport.__init__(self, **state)

    @property
    def reader(self) -> MediaObjectReader:
        """Return the reader whose transport this report logs."""
        return self._reader

    @contextmanager
    def record_call(self, *, rows: int) -> Iterator[None]:
        """Time one call over ``rows`` rows and record it on exit."""
        started = time.perf_counter()
        completed_rows = 0
        # The reader totals include failed calls' reads, so count their calls
        # and wall time too. Only their rows are omitted because none are returned.
        try:
            yield
            completed_rows = rows
        finally:
            self._record(rows=completed_rows, wall_s=time.perf_counter() - started)

    def _record(self, *, rows: int, wall_s: float) -> None:
        """Count one call and log if enough work time has accumulated."""
        with self._lock:
            self._calls += 1
            self._rows += rows
            self._wall_s += wall_s
            self._wall_s_since_report += wall_s
            if self._wall_s_since_report < self._interval_s:
                return

            self._wall_s_since_report = 0.0
            stats = self._reader.transport_totals()
            work = f"{self._label} transport after {self._calls} calls, {self._rows} rows"
            # Borrowed local files are not metered, so a reader with no attempts has no transport to report.
            if stats.attempts == 0:
                logger.info(f"{work}: no remote reads; {self._wall_s:.3f} wall s")
                return
            logger.info(
                f"{work}: {stats.delivered_bytes / (1 << 20):.2f} MiB delivered in "
                f"{stats.transport_seconds:.3f} transport s; {self._wall_s:.3f} wall s, {stats.attempts} attempts, "
                f"{stats.delivered_reads} delivered reads, {stats.undelivered_seconds:.3f} undelivered s"
            )


def _require_usable_size(uri: str, size_bytes: int, max_bytes: int | None) -> None:
    """Raise :class:`MediaObjectError` unless the size is within (0, ``max_bytes``]."""
    if size_bytes <= 0:
        msg = f"media object is empty: {uri}"
        raise MediaObjectError(msg)
    if max_bytes is not None and size_bytes > max_bytes:
        msg = f"media object is {size_bytes} bytes, above the {max_bytes}-byte limit: {uri}"
        raise MediaSizeLimitError(msg)


def classify_media_error(  # noqa: PLR0911 -- explicit precedence across storage failure classes
    uri: str, error: Exception, *, storage_profile: str = "default"
) -> MediaReadError:
    """Map a backend exception onto the object / transport / systemic trichotomy.

    Ordering is part of the contract: local permissions, remote authorization,
    provider resource codes, generic missing objects, unusable locations, then
    unknown transport faults.

    An unrecognized failure is reported as transport. After retries are
    exhausted, :meth:`MediaObjectReader.read` raises
    :class:`MediaTransportError`; callers decide whether that propagated error
    ends an attempt or receives another policy. This reader never creates a
    terminal row.
    """
    if isinstance(error, MediaReadError):
        return error
    credential_error = _credential_error_of(error)
    if credential_error is not None:
        return _classified_credential_error(uri, credential_error)

    client_error = _client_error_of(error)
    azure_error = _resource_not_found_error_of(error)
    provider_failure = _classified_provider_resource(uri, client_error, azure_error, storage_profile=storage_profile)
    if provider_failure is not None:
        return provider_failure

    # A recognized provider exception with an unknown resource code must reach
    # the transport fallback, even when a wrapper happens to inherit from
    # FileNotFoundError. Otherwise an unrecognized bucket/account response would
    # be persisted as a terminal row-local verdict.
    if client_error is None and azure_error is None and is_missing_object_error(error):
        msg = f"media object is missing: {uri}"
        return MediaObjectError(msg)
    if isinstance(error, IsADirectoryError):
        msg = f"media URI names a directory, not an object: {uri}"
        return MediaObjectError(msg)

    # A URI that names no readable object at all - an unsupported or malformed
    # scheme, a location the syscall refuses outright - is charged to the ROW and
    # is terminal. One unusable location must cost one refused object rather than
    # the run, and the answer is a property of the URI, so another attempt
    # re-sends an identically doomed request and buys nothing but backoff.
    # This check sits BELOW the credential, bucket, and account checks above, and
    # must stay there: those faults are true of every object, and reporting one of
    # them per object would hand the caller a verdict for every row it holds.
    # Where a stored verdict is what marks a row done, that is the silent
    # failure - the run reports success, and the re-run after the fix has nothing
    # left that still looks unprocessed.
    if _names_no_readable_object(error):
        msg = f"media URI does not name a readable object: {uri} ({type(error).__name__}: {error})"
        return MediaObjectError(msg)
    msg = f"media read failed transiently for {uri}: {type(error).__name__}: {error}"
    return MediaTransportError(msg)


def _classified_credential_error(
    uri: str,
    error: PermissionError | NoCredentialsError | ClientAuthenticationError,
) -> MediaReadError:
    """Return the fault class for a local permission or remote credential error.

    A local ``PermissionError`` reaches the same verdict as a remote credential
    failure: neither exception carries a signal that the denial is one object's.
    """
    # PermissionError names a denial, not which inode caused it. A parent
    # directory, mount, or process identity that cannot read any object raises
    # the same exception as a single file's mode bits, so a row-local verdict
    # here would stamp every clip sharing the unusable path and the re-run after
    # the fix would find nothing left that still looks unprocessed. A successful
    # stat() earlier in the attempt does NOT narrow it: stat() needs only search
    # permission on the parents, so a mount option or a process identity that
    # denies reading every file in the tree still stats every one of them.
    # Split this only for a signal true of this entry and false of its siblings.
    return MediaSystemicError(f"media read was not authorized: {uri} ({error})")


def _classified_provider_resource(
    uri: str,
    client_error: ClientError | None,
    azure_error: ResourceNotFoundError | None,
    *,
    storage_profile: str,
) -> MediaReadError | None:
    """Return the classification for a recognized provider resource code."""
    if client_error is not None:
        code = client_error.response.get("Error", {}).get("Code")
        if code in _SYSTEMIC_S3_ERROR_CODES:
            msg = f"media read rejected with {code} for {uri}; the read path itself is unusable"
            return MediaSystemicError(msg)
        if code in _OBJECT_S3_ERROR_CODES:
            msg = f"media object is missing or archived: {uri} (S3 {code})"
            return MediaObjectError(msg)
        if code in _AMBIGUOUS_S3_ERROR_CODES:
            return _classify_s3_not_found(uri, storage_profile=storage_profile)

    if azure_error is not None:
        code = getattr(azure_error, "error_code", None)
        if code in _SYSTEMIC_AZURE_ERROR_CODES:
            msg = f"media read rejected with {code} for {uri}; the read path itself is unusable"
            return MediaSystemicError(msg)
        if code is None or code in _OBJECT_AZURE_ERROR_CODES:
            detail = "without an error code" if code is None else str(code)
            msg = f"media object is missing: {uri} (Azure {detail})"
            return MediaObjectError(msg)
    return None


def _classify_s3_not_found(uri: str, *, storage_profile: str) -> MediaReadError:
    """Require positive bucket evidence before a bare 404 becomes terminal data."""
    bucket = urlsplit(uri).netloc
    try:
        client = s3_client(storage_profile)
    except Exception as exc:  # noqa: BLE001 -- profile resolution is a systemic setup failure
        return MediaSystemicError(
            f"Could not resolve storage profile {storage_profile!r} to check bucket {bucket!r}: {exc}"
        )
    try:
        client.s3.head_bucket(Bucket=bucket)
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        message = f"Cannot establish object absence in bucket {bucket!r}: HeadBucket returned {code}"
        if code in _SYSTEMIC_S3_ERROR_CODES | _AMBIGUOUS_S3_ERROR_CODES:
            return MediaSystemicError(message)
        return MediaTransportError(message)
    except (BotoCoreError, OSError) as exc:
        # Bucket probing is optional evidence. A failed probe must never turn
        # the original ambiguous object response into a permanent row error.
        credential_error = _credential_error_of(exc)
        if credential_error is not None:
            return _classified_credential_error(uri, credential_error)
        return MediaTransportError(f"Could not check bucket {bucket!r}: {exc}")
    return MediaObjectError(f"media object is missing: {uri} (S3 404; bucket exists)")


def _names_no_readable_object(error: Exception) -> bool:
    """Return whether the failure reports the URI itself as unusable as a location."""
    if isinstance(error, ValueError):
        return True
    return isinstance(error, OSError) and error.errno in _UNUSABLE_LOCATION_ERRNOS


def _direct_and_chained_errors(error: BaseException) -> tuple[BaseException | None, ...]:
    """Return the outer error followed by its direct cause and context."""
    return error, error.__cause__, error.__context__


def _credential_error_of(
    error: BaseException,
) -> PermissionError | NoCredentialsError | ClientAuthenticationError | None:
    """Return a credential error, unwrapping one level of chaining."""
    for candidate in _direct_and_chained_errors(error):
        if isinstance(candidate, PermissionError | NoCredentialsError | ClientAuthenticationError):
            return candidate
    return None


def _client_error_of(error: BaseException) -> ClientError | None:
    """Return the ``ClientError`` behind ``error``, unwrapping one level of chaining.

    Storage clients surface a boto failure directly, but a wrapper (smart_open,
    a retry helper) may re-raise it as a plain ``OSError`` and keep the original
    only on the cause chain, which is where the code that decides the fault class
    lives.
    """
    for candidate in _direct_and_chained_errors(error):
        if isinstance(candidate, ClientError):
            return candidate
    return None


def _resource_not_found_error_of(error: BaseException) -> ResourceNotFoundError | None:
    """Return an Azure resource error, unwrapping one level of chaining."""
    for candidate in _direct_and_chained_errors(error):
        if isinstance(candidate, ResourceNotFoundError):
            return candidate
    return None


def _backend_key(uri: str) -> str:
    """Return the cache key identifying one storage backend (scheme plus authority)."""
    parsed = urlsplit(uri)
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
