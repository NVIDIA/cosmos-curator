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

"""``MediaObjectReader`` contracts: the byte cap, the retry budget, the fault class.

Covers the decisions a caller depends on:

* the size ceiling is enforced before the transfer, and again on the delivered
  bytes when the store reports no size;
* a transport fault spends the whole attempt budget, while an object fault and a
  credential fault each stop after one attempt;
* which of the three ``MediaReadError`` subclasses a given backend failure
  becomes, since that choice decides drop-the-row versus fail-the-run;
* a reader survives a pickle round-trip after it has read, and the copy still
  reads, because Ray pickles one to reach a worker;
* what the reads cost: the delivering attempt's own duration kept apart from the
  failed attempts and the backoff, the attempts consumed whether or not any
  delivered, an immutable snapshot, and no sample dropped when several threads
  read at once.

Every remote branch is exercised through a fake storage client, so no test needs
network or credentials.
"""

import pathlib
import pickle
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from types import SimpleNamespace
from typing import Any, Final, Never

import attrs
import botocore.session
import pytest
import tenacity
from azure.core.exceptions import ClientAuthenticationError, ResourceNotFoundError
from botocore.exceptions import ClientError, NoCredentialsError
from botocore.parsers import ResponseParserFactory

from cosmos_curator.core.utils.storage.storage_client import StoragePrefix, StorageStat
from cosmos_curator.next.utils import media_reader

# Bytes the scripted client delivers, and the size its metadata reports.
_SCRIPTED_OBJECT_BYTES: Final = b"abc"

# Threads and reads for the concurrency test. Every read yields inside the
# accumulator (see ``_YieldingSeconds``), so a handful per thread is enough and
# the count is kept low to keep the suite quick.
_CONCURRENT_READERS: Final = 8
_READS_PER_THREAD: Final = 25

# Long enough that the sleeping thread certainly loses the GIL to a waiting one
# rather than merely offering to.
_GIL_HANDOFF_S: Final = 5e-4

# One step per clock reading. The value is arbitrary; what matters is that the
# reader's four readings per call make the recorded terms whole multiples of it.
_CLOCK_STEP_S: Final = 1.0

# Transport and retry seconds one read records against ``_PerThreadClock``:
# the delivering attempt spans one reading pair, the whole call spans three.
_STEPS_PER_TRANSPORT: Final = 1
_STEPS_PER_RETRY: Final = 2


class _FakeMediaClient:
    """Storage client for the reader: one metadata answer, one transfer answer.

    Both answers may be an exception instance, which the fake raises instead of
    returning, so a test can drive each fault class without a backend. Call
    counts are recorded because the retry contract is about how many attempts a
    fault gets, not about the delay between them.

    Attributes:
        stat_calls: Number of ``stat`` calls.
        download_calls: Number of ``download_object_as_bytes`` calls.

    """

    def __init__(self, *, stat_result: StorageStat | Exception, download_result: bytes | Exception) -> None:
        self._stat_result = stat_result
        self._download_result = download_result
        # Holds a lock so the fake is as unpicklable as the clients it stands in
        # for, which carry connection-pool locks and SSL contexts. Without it a
        # fake pickles cleanly, and a test asserting that a reader survives the
        # round-trip would pass whether or not the reader excludes its cache.
        self._connection_lock = threading.Lock()
        self.stat_calls = 0
        self.download_calls = 0

    def stat(self, _dest: StoragePrefix) -> StorageStat:
        self.stat_calls += 1
        if isinstance(self._stat_result, Exception):
            raise self._stat_result
        return self._stat_result

    def download_object_as_bytes(self, _uri: StoragePrefix, _chunk_size_bytes: int = 0) -> bytes:
        self.download_calls += 1
        if isinstance(self._download_result, Exception):
            raise self._download_result
        return self._download_result


class _FakeClock:
    """Monotonic clock a test advances by hand.

    Stands in for the ``time`` module inside the reader, so every duration the
    reader records is a number this test chose rather than one it measured.
    Asserting the transport term against a literal is the whole point: a
    tolerance wide enough for a real clock is also wide enough to hide a retry
    interval that leaked into the transfer.
    """

    def __init__(self) -> None:
        self._now = 0.0

    def monotonic(self) -> float:
        """Return the current reading."""
        return self._now

    def advance(self, seconds: float) -> None:
        """Move the clock forward, never back."""
        self._now += seconds


class _ScriptedTransferClient:
    """Storage client whose transfers each take a scripted slice of a fake clock.

    Every ``download_object_as_bytes`` consumes the next script entry: the clock
    jumps by that many seconds, then the entry's outcome is raised or returned.
    The metadata lookup deliberately costs nothing, so each second the reader
    reports is attributable to exactly one scripted transfer.

    Attributes:
        download_calls: Transfers attempted, so a test can confirm the script
            was consumed as far as it expected rather than short.

    """

    def __init__(self, clock: _FakeClock, *, transfers: list[tuple[float, bytes | Exception]]) -> None:
        self._clock = clock
        self._transfers = list(transfers)
        self.download_calls = 0

    def stat(self, _dest: StoragePrefix) -> StorageStat:
        # Advances no clock, so the scripted transfer seconds are the only ones
        # an assertion below has to account for.
        return StorageStat(size_bytes=len(_SCRIPTED_OBJECT_BYTES))

    def download_object_as_bytes(self, _uri: StoragePrefix, _chunk_size_bytes: int = 0) -> bytes:
        seconds, outcome = self._transfers[self.download_calls]
        self.download_calls += 1
        self._clock.advance(seconds)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _YieldingSeconds(float):
    """A duration whose accumulation hands the GIL to another thread.

    Widens the meter's load-modify-store window on purpose, because at its
    natural width that window is a small fraction of one read and an unguarded
    accumulator survives the concurrency test below. Measured: 0 detections in
    10 runs of 1,600 reads across 8 threads, with the interpreter's switch
    interval already shortened to a microsecond and every thread released from
    its transfer by a shared barrier. A test that green-lights the broken
    version is not evidence, so the window is widened until a lost update is
    the expected outcome rather than a rare one.

    Python tries the reflected operation first when the right operand's type is
    a proper subclass overriding it, so ``plain_total += duration`` routes into
    ``__radd__`` here.
    """

    def __sub__(self, other: float) -> "_YieldingSeconds":
        # Keeps the yielding type through the reader's own arithmetic, which
        # derives every duration it records by subtracting two clock readings.
        return _YieldingSeconds(float(self) - float(other))

    def __radd__(self, other: float) -> float:
        time.sleep(_GIL_HANDOFF_S)
        return float(self) + float(other)


class _PerThreadClock:
    """Monotonic clock advancing one fixed step per call, counted per thread.

    Thread-local, so what one read measures does not depend on how the threads
    interleaved: each read takes four readings from its own sequence and so
    records exactly one step of transport and two of retry whatever else is
    running. That is what lets the concurrent test assert an exact total rather
    than an inequality, and an exact total is what a lost update violates.
    """

    def __init__(self) -> None:
        self._readings = threading.local()

    def monotonic(self) -> _YieldingSeconds:
        reading = getattr(self._readings, "elapsed", 0.0) + _CLOCK_STEP_S
        self._readings.elapsed = reading
        return _YieldingSeconds(reading)


class _StatelessTransferClient:
    """Storage client with no mutable state, for the concurrent-read test.

    Counts nothing deliberately: a harness counter would need a lock of its own
    to avoid losing updates exactly as the subject is being tested for losing
    them, and the read total here is fixed by construction anyway.
    """

    def stat(self, _dest: StoragePrefix) -> StorageStat:
        return StorageStat(size_bytes=len(_SCRIPTED_OBJECT_BYTES))

    def download_object_as_bytes(self, _uri: StoragePrefix, _chunk_size_bytes: int = 0) -> bytes:
        return _SCRIPTED_OBJECT_BYTES


type InstallStatErrorClient = Callable[[Exception], _FakeMediaClient]
type InstallScriptedTransfers = Callable[[list[tuple[float, bytes | Exception]]], _ScriptedTransferClient]
type WrapProviderError = Callable[[Exception], Exception]


def _direct_error(error: Exception) -> Exception:
    """Return a provider error without a wrapper."""
    return error


def _one_level_chained_error(error: Exception) -> Exception:
    """Return a missing-object wrapper whose direct cause is ``error``."""
    wrapper = FileNotFoundError("storage wrapper reported a missing object")
    wrapper.__cause__ = error
    return wrapper


def _s3_client_error(code: str) -> ClientError:
    """Build an S3 ``ClientError`` carrying one provider code."""
    return ClientError(
        {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": 404}},
        "HeadObject",
    )


def _azure_resource_not_found_error(code: str | None) -> ResourceNotFoundError:
    """Build an Azure resource error with an optional provider code."""
    error = ResourceNotFoundError(message=f"Azure resource missing: {code}")
    if code is not None:
        error.error_code = code
    return error


@pytest.fixture
def instant_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Collapse tenacity's backoff to nothing for the retry-budget tests.

    The reader's contract is the number of attempts a transport fault gets; the
    schedule between them is deliberately not a contract, so waiting through it
    would only make the suite slow.
    """
    monkeypatch.setattr(tenacity.nap.time, "sleep", lambda _seconds: None)


@pytest.fixture
def install_stat_error_client(monkeypatch: pytest.MonkeyPatch) -> InstallStatErrorClient:
    """Install a fake remote client whose metadata lookup raises the supplied error."""

    def install(error: Exception) -> _FakeMediaClient:
        client = _FakeMediaClient(stat_result=error, download_result=b"unused")
        monkeypatch.setattr(media_reader, "get_storage_client", lambda *_a, **_k: client)
        return client

    return install


@pytest.fixture
def install_scripted_transfers(monkeypatch: pytest.MonkeyPatch) -> InstallScriptedTransfers:
    """Install a fake remote client and a hand-advanced clock in place of the reader's.

    Also redirects tenacity's backoff into the same clock, so a retry wait
    costs the suite nothing while still moving the reading the reader
    subtracts. That matters: the backoff has to land in the retry term, and a
    test that skipped it entirely could not tell whether it did.
    """

    def install(transfers: list[tuple[float, bytes | Exception]]) -> _ScriptedTransferClient:
        clock = _FakeClock()
        client = _ScriptedTransferClient(clock, transfers=transfers)
        # Patched on the module that READS ``time.monotonic``, so a rename or a
        # move of that call fails here loudly instead of leaving a real clock in
        # place and the assertions measuring wall time.
        monkeypatch.setattr(media_reader, "time", clock)
        monkeypatch.setattr(tenacity.nap.time, "sleep", clock.advance)
        monkeypatch.setattr(media_reader, "get_storage_client", lambda *_a, **_k: client)
        return client

    return install


@pytest.fixture
def contended_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install a per-thread clock whose durations yield the GIL while being accumulated.

    Together these make a dropped sample the expected outcome of an unguarded
    accumulator and an exactly predictable total for a guarded one.
    """
    monkeypatch.setattr(media_reader, "time", _PerThreadClock())
    monkeypatch.setattr(media_reader, "get_storage_client", lambda *_a, **_k: _StatelessTransferClient())


def test_media_object_reader_returns_a_local_object_verbatim(tmp_path: pathlib.Path) -> None:
    """A readable object within the cap yields its exact bytes."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x01\x02")

    assert media_reader.MediaObjectReader().read(str(clip), max_bytes=16) == b"\x00\x01\x02"


def test_media_object_reader_refuses_an_oversized_object_before_transferring_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The cap is enforced off the metadata, so the oversized bytes are never pulled in.

    Reading first and checking after would let one mis-populated URI naming a
    whole source recording exhaust the worker's heap, which costs every other row
    the worker was holding rather than just this one.
    """
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"0123456789")

    def fail_if_read(_self: pathlib.Path) -> bytes:
        message = "the object was transferred despite exceeding the cap"
        raise RuntimeError(message)

    monkeypatch.setattr(pathlib.Path, "read_bytes", fail_if_read)

    with pytest.raises(media_reader.MediaObjectError, match="above the 4-byte limit"):
        media_reader.MediaObjectReader().read(str(clip), max_bytes=4)


@pytest.mark.parametrize("cap", [0, -1])
def test_media_object_reader_refuses_a_cap_no_object_could_satisfy(cap: int, tmp_path: pathlib.Path) -> None:
    """A non-positive cap is the caller's fault, never the object's.

    The classification is the whole point, not the message: as a
    ``MediaObjectError`` this reaches the caller as a terminal per-row verdict,
    and a re-run skips rows already carrying one - so one bad argument would
    mark every clip permanently unreadable while the run exited cleanly.
    """
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x01\x02")

    with pytest.raises(ValueError, match="max_bytes must be at least 1"):
        media_reader.MediaObjectReader().read(str(clip), max_bytes=cap)


def test_media_object_reader_refuses_an_unsatisfiable_cap_before_touching_the_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The cap is judged before any metadata lookup, so an impossible limit costs no round trip."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x01\x02")
    resolutions: list[str] = []

    def record_resolution(uri: str) -> pathlib.Path:
        resolutions.append(uri)
        return pathlib.Path(uri)

    monkeypatch.setattr(media_reader, "local_media_path", record_resolution)

    with pytest.raises(ValueError, match="max_bytes must be at least 1"):
        media_reader.MediaObjectReader().read(str(clip), max_bytes=0)

    assert resolutions == []


def test_media_object_reader_reports_a_missing_object_as_an_object_fault(tmp_path: pathlib.Path) -> None:
    """An absent clip is deterministic for that clip alone, never a run failure."""
    with pytest.raises(media_reader.MediaObjectError, match="is missing"):
        media_reader.MediaObjectReader().read(str(tmp_path / "absent.mp4"), max_bytes=16)


def test_local_metadata_permission_error_is_systemic(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """A local metadata permission failure is an unusable read path, not one object."""
    clip = tmp_path / "clip.mp4"
    original_stat = pathlib.Path.stat

    def deny_stat(path: pathlib.Path, *, follow_symlinks: bool = True) -> object:
        if path == clip:
            message = "metadata access denied"
            raise PermissionError(message)
        return original_stat(path, follow_symlinks=follow_symlinks)

    with monkeypatch.context() as scoped_patch:
        scoped_patch.setattr(pathlib.Path, "stat", deny_stat)
        with pytest.raises(media_reader.MediaSystemicError, match="not authorized"):
            media_reader.MediaObjectReader().read(str(clip), max_bytes=16)


def test_local_download_permission_error_is_systemic(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """A local byte-read permission failure is an unusable read path, not one object."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"abc")

    def deny_read(_path: pathlib.Path) -> Never:
        message = "content access denied"
        raise PermissionError(message)

    monkeypatch.setattr(pathlib.Path, "read_bytes", deny_read)

    with pytest.raises(media_reader.MediaSystemicError, match="not authorized"):
        media_reader.MediaObjectReader().read(clip.as_uri(), max_bytes=16)


def test_media_object_reader_reports_a_zero_byte_object_as_an_object_fault(tmp_path: pathlib.Path) -> None:
    """A present but empty clip is unusable, and no retry can make it usable."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"")

    with pytest.raises(media_reader.MediaObjectError, match="is empty"):
        media_reader.MediaObjectReader().read(str(clip), max_bytes=16)


def test_media_object_reader_reports_an_unsupported_scheme_as_an_unreadable_object() -> None:
    """A scheme no backend claims costs the one row that carries it, never the run.

    Refusing it as systemic would trade a published error row for every other
    pending row in the table, and nothing about the URI makes the other rows
    unreadable.

    Which object-fault branch answers is pinned because it is not the obvious
    one: nothing claims ``gs://``, so the local-path boundary refuses the scheme
    with a ``ValueError`` instead of coercing it to a bogus relative path. That
    lands in the URI-shape branch, which names an unreadable location, rather
    than the missing-object branch - a terminal, row-local ``MediaObjectError``
    either way.
    """
    with pytest.raises(media_reader.MediaObjectError, match="does not name a readable object"):
        media_reader.MediaObjectReader().read("gs://bucket/clips/a.mp4", max_bytes=16)


def test_media_object_reader_reports_a_one_slash_file_uri_as_an_unreadable_object() -> None:
    """A malformed local URI remains a row-local object fault at the reader boundary."""
    with pytest.raises(media_reader.MediaObjectError, match="does not name a readable object"):
        media_reader.MediaObjectReader().read("file:/abs/path.mp4", max_bytes=16)


def test_media_object_reader_reports_a_malformed_uri_as_an_object_fault() -> None:
    """A URI the syscall refuses outright is this object's fault, not the transfer's.

    The embedded null is the case that separates the location verdict from the
    transport one: a plain unknown scheme already stats as absent, whereas this
    reaches the syscall and is rejected there, so only the location branch can
    keep it out of the retryable class.
    """
    with pytest.raises(media_reader.MediaObjectError, match="does not name a readable object"):
        media_reader.MediaObjectReader().read("gs://bucket/clip\x00.mp4", max_bytes=16)


@pytest.mark.usefixtures("instant_retry_sleep")
def test_media_object_reader_does_not_retry_a_malformed_uri(monkeypatch: pytest.MonkeyPatch) -> None:
    """A URI that cannot name an object consumes one attempt, not the whole budget."""
    resolutions: list[str] = []
    resolve = media_reader.local_media_path

    def counting_resolve(uri: str) -> pathlib.Path:
        resolutions.append(uri)
        return resolve(uri)

    monkeypatch.setattr(media_reader, "local_media_path", counting_resolve)

    with pytest.raises(media_reader.MediaObjectError, match="does not name a readable object"):
        media_reader.MediaObjectReader(max_attempts=3).read("gs://bucket/clip\x00.mp4", max_bytes=16)

    assert len(resolutions) == 1


def test_media_object_reader_reports_an_unresolvable_profile_as_a_systemic_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A profile that builds no client is a configuration fault, not a per-clip one."""
    monkeypatch.setattr(media_reader, "get_storage_client", lambda *_a, **_k: None)

    with pytest.raises(media_reader.MediaSystemicError, match="no storage client available"):
        media_reader.MediaObjectReader().read("s3://bucket/clips/a.mp4", max_bytes=16)


@pytest.mark.usefixtures("instant_retry_sleep")
def test_media_object_reader_spends_its_whole_budget_on_a_transport_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    """A transient transfer failure is retried up to the budget, then surfaces."""
    client = _FakeMediaClient(
        stat_result=StorageStat(size_bytes=3),
        download_result=ConnectionResetError("connection reset by peer"),
    )
    monkeypatch.setattr(media_reader, "get_storage_client", lambda *_a, **_k: client)

    with pytest.raises(media_reader.MediaTransportError, match="media read failed transiently"):
        media_reader.MediaObjectReader(max_attempts=3).read("s3://bucket/clips/a.mp4", max_bytes=16)

    assert client.download_calls == 3


@pytest.mark.usefixtures("instant_retry_sleep")
def test_media_object_reader_does_not_retry_a_credential_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rejected credentials fail on the first attempt: a retry sends an identically doomed request."""
    client = _FakeMediaClient(
        stat_result=ClientError(
            {"Error": {"Code": "AccessDenied"}, "ResponseMetadata": {"HTTPStatusCode": 403}},
            "HeadObject",
        ),
        download_result=b"unused",
    )
    monkeypatch.setattr(media_reader, "get_storage_client", lambda *_a, **_k: client)

    with pytest.raises(media_reader.MediaSystemicError, match="rejected with AccessDenied"):
        media_reader.MediaObjectReader(max_attempts=3).read("s3://bucket/clips/a.mp4", max_bytes=16)

    assert client.stat_calls == 1


def test_credential_error_precedes_a_chained_missing_object_code(
    install_stat_error_client: InstallStatErrorClient,
) -> None:
    """Keep a credential failure systemic when its cause looks object-local."""
    error = ClientAuthenticationError(message="credential rejected")
    error.__cause__ = _s3_client_error("NoSuchKey")
    client = install_stat_error_client(error)

    with pytest.raises(media_reader.MediaSystemicError, match="not authorized"):
        media_reader.MediaObjectReader().read("s3://bucket/clips/a.mp4", max_bytes=16)

    assert client.stat_calls == 1


@pytest.mark.parametrize(
    ("credential_error", "uri"),
    [
        (PermissionError("permission rejected"), "s3://bucket/clips/a.mp4"),
        (PermissionError("permission rejected"), "az://container/clips/a.mp4"),
        (NoCredentialsError(), "s3://bucket/clips/a.mp4"),
        (ClientAuthenticationError(message="credential rejected"), "az://container/clips/a.mp4"),
    ],
    ids=["s3-permission", "azure-permission", "s3-credentials", "azure-authentication"],
)
def test_chained_credential_error_precedes_a_missing_object_wrapper(
    credential_error: Exception,
    uri: str,
    install_stat_error_client: InstallStatErrorClient,
) -> None:
    """Keep a wrapped credential failure systemic instead of persisting one row verdict."""
    client = install_stat_error_client(_one_level_chained_error(credential_error))

    with pytest.raises(media_reader.MediaSystemicError, match="not authorized"):
        media_reader.MediaObjectReader().read(uri, max_bytes=16)

    assert client.stat_calls == 1


@pytest.mark.parametrize("code", ["NoSuchKey", "NoSuchObject", "InvalidObjectState"])
@pytest.mark.parametrize(
    "wrap_error",
    [_direct_error, _one_level_chained_error],
    ids=["direct", "one-level-chained"],
)
def test_s3_missing_object_code_is_object_local(
    code: str,
    wrap_error: WrapProviderError,
    install_stat_error_client: InstallStatErrorClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refuse only the row carrying an S3 missing-key code."""
    client = install_stat_error_client(wrap_error(_s3_client_error(code)))
    monkeypatch.setattr(media_reader, "s3_client", lambda _: pytest.fail("named object errors need no bucket probe"))

    with pytest.raises(media_reader.MediaObjectError, match=rf"is missing.*S3 {code}"):
        media_reader.MediaObjectReader().read("s3://bucket/clips/a.mp4", max_bytes=16)

    assert client.stat_calls == 1
    assert client.download_calls == 0


@pytest.mark.parametrize(
    "wrap_error",
    [_direct_error, _one_level_chained_error],
    ids=["direct", "one-level-chained"],
)
def test_s3_missing_bucket_code_is_systemic(
    wrap_error: WrapProviderError,
    install_stat_error_client: InstallStatErrorClient,
) -> None:
    """Fail the read path for a missing S3 bucket, including through a wrapper."""
    client = install_stat_error_client(wrap_error(_s3_client_error("NoSuchBucket")))

    with pytest.raises(media_reader.MediaSystemicError, match="NoSuchBucket"):
        media_reader.MediaObjectReader().read("s3://bucket/clips/a.mp4", max_bytes=16)

    assert client.stat_calls == 1


@pytest.mark.parametrize(
    "wrap_error",
    [_direct_error, _one_level_chained_error],
    ids=["direct", "one-level-chained"],
)
def test_azure_missing_blob_code_is_object_local(
    wrap_error: WrapProviderError,
    install_stat_error_client: InstallStatErrorClient,
) -> None:
    """Refuse only the row carrying a missing Azure blob URI."""
    client = install_stat_error_client(wrap_error(_azure_resource_not_found_error("BlobNotFound")))

    with pytest.raises(media_reader.MediaObjectError, match=r"is missing.*Azure BlobNotFound"):
        media_reader.MediaObjectReader().read("az://container/clips/a.mp4", max_bytes=16)

    assert client.stat_calls == 1


@pytest.mark.parametrize(
    "wrap_error",
    [_direct_error, _one_level_chained_error],
    ids=["direct", "one-level-chained"],
)
def test_azure_missing_container_code_is_systemic(
    wrap_error: WrapProviderError,
    install_stat_error_client: InstallStatErrorClient,
) -> None:
    """Fail the read path for a missing Azure container, including through a wrapper."""
    client = install_stat_error_client(wrap_error(_azure_resource_not_found_error("ContainerNotFound")))

    with pytest.raises(media_reader.MediaSystemicError, match="ContainerNotFound"):
        media_reader.MediaObjectReader().read("az://container/clips/a.mp4", max_bytes=16)

    assert client.stat_calls == 1


@pytest.mark.parametrize(
    "wrap_error",
    [_direct_error, _one_level_chained_error],
    ids=["direct", "one-level-chained"],
)
def test_azure_resource_error_without_code_keeps_object_local_fallback(
    wrap_error: WrapProviderError,
    install_stat_error_client: InstallStatErrorClient,
) -> None:
    """Keep the established row-local fallback for an Azure resource error without a code."""
    client = install_stat_error_client(wrap_error(_azure_resource_not_found_error(None)))

    with pytest.raises(media_reader.MediaObjectError, match=r"is missing.*without an error code"):
        media_reader.MediaObjectReader().read("az://container/clips/a.mp4", max_bytes=16)

    assert client.stat_calls == 1


@pytest.mark.usefixtures("instant_retry_sleep")
@pytest.mark.parametrize(
    "wrap_error",
    [_direct_error, _one_level_chained_error],
    ids=["direct", "one-level-chained"],
)
def test_unknown_s3_provider_code_is_retried_as_transport(
    wrap_error: WrapProviderError,
    install_stat_error_client: InstallStatErrorClient,
) -> None:
    """Retry an unknown S3 provider code instead of persisting a missing-object verdict."""
    client = install_stat_error_client(wrap_error(_s3_client_error("UnexpectedProviderCode")))

    with pytest.raises(media_reader.MediaTransportError, match="failed transiently"):
        media_reader.MediaObjectReader(max_attempts=3).read("s3://bucket/clips/a.mp4", max_bytes=16)

    assert client.stat_calls == 3


@pytest.mark.usefixtures("instant_retry_sleep")
@pytest.mark.parametrize(
    "wrap_error",
    [_direct_error, _one_level_chained_error],
    ids=["direct", "one-level-chained"],
)
def test_unknown_azure_provider_code_is_retried_as_transport(
    wrap_error: WrapProviderError,
    install_stat_error_client: InstallStatErrorClient,
) -> None:
    """Retry an unknown Azure provider code instead of persisting a missing-object verdict."""
    client = install_stat_error_client(wrap_error(_azure_resource_not_found_error("UnexpectedProviderCode")))

    with pytest.raises(media_reader.MediaTransportError, match="failed transiently"):
        media_reader.MediaObjectReader(max_attempts=3).read("az://container/clips/a.mp4", max_bytes=16)

    assert client.stat_calls == 3


@pytest.mark.usefixtures("instant_retry_sleep")
def test_media_object_reader_does_not_retry_an_object_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing object consumes one attempt, not the whole budget."""
    client = _FakeMediaClient(
        stat_result=StorageStat(size_bytes=3),
        download_result=FileNotFoundError("s3://bucket/clips/a.mp4"),
    )
    monkeypatch.setattr(media_reader, "get_storage_client", lambda *_a, **_k: client)

    with pytest.raises(media_reader.MediaObjectError, match="is missing"):
        media_reader.MediaObjectReader(max_attempts=3).read("s3://bucket/clips/a.mp4", max_bytes=16)

    assert client.download_calls == 1


def test_media_object_reader_caps_delivered_bytes_when_the_store_reports_no_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backend that omits the size still cannot smuggle an oversized object through.

    The metadata check is the cheap path, not the guarantee: the size is optional
    on the stat result, and the object can also be replaced between the lookup and
    the transfer.
    """
    client = _FakeMediaClient(stat_result=StorageStat(), download_result=b"0123456789")
    monkeypatch.setattr(media_reader, "get_storage_client", lambda *_a, **_k: client)

    with pytest.raises(media_reader.MediaObjectError, match="above the 4-byte limit"):
        media_reader.MediaObjectReader().read("s3://bucket/clips/a.mp4", max_bytes=4)


def test_media_object_reader_builds_one_client_per_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """The client is resolved once and reused, so a batch pays for one handshake."""
    client = _FakeMediaClient(stat_result=StorageStat(size_bytes=3), download_result=b"abc")
    resolutions: list[str] = []

    def resolve(uri: str, **_kwargs: object) -> _FakeMediaClient:
        resolutions.append(uri)
        return client

    monkeypatch.setattr(media_reader, "get_storage_client", resolve)
    reader = media_reader.MediaObjectReader()

    reader.read("s3://bucket/clips/a.mp4", max_bytes=16)
    reader.read("s3://bucket/clips/b.mp4", max_bytes=16)

    assert len(resolutions) == 1


def test_media_object_reader_survives_pickling_after_it_has_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """A reader that already holds a resolved client still pickles.

    Ray pickles a reader to reach a worker, and nothing orders that hop before
    the reader's first read. Carrying the cache would make the hop fail on
    whichever client the reader happened to resolve first.
    """
    client = _FakeMediaClient(stat_result=StorageStat(size_bytes=3), download_result=b"abc")
    monkeypatch.setattr(media_reader, "get_storage_client", lambda *_a, **_k: client)
    reader = media_reader.MediaObjectReader(storage_profile="prod", max_attempts=3)
    reader.read("s3://bucket/clips/a.mp4", max_bytes=16)

    # The cache is excluded from equality, so this compares the configuration
    # the copy must arrive with.
    assert pickle.loads(pickle.dumps(reader)) == reader  # noqa: S301


def test_media_object_reader_rebuilds_its_client_after_unpickling(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unpickled reader resolves a client again and reads.

    Excluding the cache is only safe if it regenerates, so the copy is required
    to read rather than merely to unpickle.
    """
    client = _FakeMediaClient(stat_result=StorageStat(size_bytes=3), download_result=b"abc")
    resolutions: list[str] = []

    def resolve(uri: str, **_kwargs: object) -> _FakeMediaClient:
        resolutions.append(uri)
        return client

    monkeypatch.setattr(media_reader, "get_storage_client", resolve)
    reader = media_reader.MediaObjectReader()
    reader.read("s3://bucket/clips/a.mp4", max_bytes=16)

    copy = pickle.loads(pickle.dumps(reader))  # noqa: S301

    assert copy.read("s3://bucket/clips/b.mp4", max_bytes=16) == b"abc"
    assert len(resolutions) == 2


def test_a_delivered_read_records_its_bytes_and_one_attempt(tmp_path: pathlib.Path) -> None:
    """A read that succeeds first time is one attempt carrying one transport sample."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x01\x02")
    reader = media_reader.MediaObjectReader()

    reader.read(str(clip), max_bytes=16)

    stats = reader.transport_stats()
    assert stats.delivered_bytes == 3
    assert stats.attempts == 1
    assert len(stats.transport_durations) == 1


def test_a_read_that_succeeds_after_two_faults_keeps_the_retry_time_out_of_the_transport_term(
    install_scripted_transfers: InstallScriptedTransfers,
) -> None:
    """The delivering attempt is measured alone; the failed ones and the backoff are not.

    This is the quantity a caller wrapping ``read`` cannot obtain. Two 4 s
    failures precede a 0.5 s success, so a timer around the whole call would
    report 8.5 s of "transport" for a transfer that took 0.5 s - and on a
    degraded store that is the difference between diagnosing the store and
    diagnosing the network.

    The strict inequality is what pins the backoff: the two failed attempts are
    exactly 8.0 s between them, so anything above that is the waiting. A
    residual computed from the failed attempts alone would land on 8.0 s
    exactly and turn this red.
    """
    client = install_scripted_transfers(
        [
            (4.0, ConnectionResetError("connection reset by peer")),
            (4.0, ConnectionResetError("connection reset by peer")),
            (0.5, _SCRIPTED_OBJECT_BYTES),
        ]
    )
    reader = media_reader.MediaObjectReader(max_attempts=3)

    assert reader.read("s3://bucket/clips/a.mp4", max_bytes=16) == _SCRIPTED_OBJECT_BYTES

    assert client.download_calls == 3
    stats = reader.transport_stats()
    assert stats.transport_durations == pytest.approx((0.5,))
    assert stats.undelivered_seconds > 8.0


def test_a_read_that_succeeds_after_two_faults_charges_three_attempts(
    install_scripted_transfers: InstallScriptedTransfers,
) -> None:
    """Every attempt is counted, so a corpus quietly costing three transfers per clip shows up.

    The attempt count is visible nowhere else: ``read`` returns the bytes and
    raises nothing, so a caller that only sees a successful call cannot tell a
    healthy store from one answering two requests in three.
    """
    install_scripted_transfers(
        [
            (4.0, ConnectionResetError("connection reset by peer")),
            (4.0, ConnectionResetError("connection reset by peer")),
            (0.5, _SCRIPTED_OBJECT_BYTES),
        ]
    )
    reader = media_reader.MediaObjectReader(max_attempts=3)

    reader.read("s3://bucket/clips/a.mp4", max_bytes=16)

    stats = reader.transport_stats()
    assert stats.attempts == 3
    assert stats.delivered_bytes == len(_SCRIPTED_OBJECT_BYTES)


def test_an_exhausted_read_records_its_attempts_and_no_transport_sample(
    install_scripted_transfers: InstallScriptedTransfers,
) -> None:
    """A read that never delivers contributes attempts and waiting, never a transfer rate.

    Folding a failed call's duration into the transport samples is the specific
    error this design exists to prevent: those seconds are an attempt budget,
    so a store failing every request would report itself as merely slow.
    """
    client = install_scripted_transfers([(2.0, ConnectionResetError("connection reset by peer")) for _ in range(3)])
    reader = media_reader.MediaObjectReader(max_attempts=3)

    with pytest.raises(media_reader.MediaTransportError, match="media read failed transiently"):
        reader.read("s3://bucket/clips/a.mp4", max_bytes=16)

    assert client.download_calls == 3
    stats = reader.transport_stats()
    assert stats.transport_durations == ()
    assert stats.delivered_bytes == 0
    assert stats.attempts == 3
    assert stats.undelivered_seconds > 6.0


def test_a_later_read_does_not_change_an_earlier_transport_stats_snapshot(tmp_path: pathlib.Path) -> None:
    """A snapshot is a copy of the totals, not a live view of them.

    Handing out the accumulator itself would let a caller's summary shift
    mid-computation, and would make two readings taken minutes apart report the
    same numbers - which is the one thing a caller takes two readings for.
    """
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x01\x02")
    reader = media_reader.MediaObjectReader()
    reader.read(str(clip), max_bytes=16)
    first = reader.transport_stats()

    reader.read(str(clip), max_bytes=16)

    assert len(first.transport_durations) == 1
    assert first.delivered_bytes == 3
    assert len(reader.transport_stats().transport_durations) == 2
    assert reader.transport_stats().delivered_bytes == 6


def test_a_transport_stats_snapshot_cannot_be_mutated(tmp_path: pathlib.Path) -> None:
    """Neither the value nor its duration sequence can be written through.

    Both halves matter: a frozen wrapper around a list would still let a caller
    append to the reader's own samples, and a mutable wrapper would let one
    consumer's bookkeeping rewrite what every other consumer reads.
    """
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x01\x02")
    reader = media_reader.MediaObjectReader()
    reader.read(str(clip), max_bytes=16)

    stats = reader.transport_stats()

    assert isinstance(stats.transport_durations, tuple)
    with pytest.raises(attrs.exceptions.FrozenInstanceError):
        stats.delivered_bytes = 0


@pytest.mark.usefixtures("contended_transport")
def test_concurrent_reads_lose_no_transport_samples() -> None:
    """Reads running together all land in the totals, none overwritten by another thread.

    The reader's known consumer fans its reads out over a thread pool, and
    ``x += n`` on an attribute is a load-modify-store rather than one bytecode:
    the GIL serialises bytecodes individually, so without the meter's lock two
    threads read the same total and one write disappears with no error anywhere.

    The seconds total carries the power, which is why the clock is worth its
    machinery: every read contributes exactly two clock steps, so the expected
    figure is a literal a single lost update violates. ``list.append`` is one
    operation and survives an unguarded accumulator, and the integer totals are
    only probabilistically affected at this scale - so asserting them alone
    would be the passing-against-broken-code trap rather than a check on it.
    """
    reader = media_reader.MediaObjectReader()

    def read_repeatedly() -> None:
        for _ in range(_READS_PER_THREAD):
            reader.read("s3://bucket/clips/a.mp4", max_bytes=16)

    with ThreadPoolExecutor(max_workers=_CONCURRENT_READERS) as pool:
        submitted = [pool.submit(read_repeatedly) for _ in range(_CONCURRENT_READERS)]
        for future in submitted:
            # Re-raises whatever a worker raised, so a read that failed is a
            # failed test rather than a total that quietly counted fewer reads.
            future.result()

    expected_reads = _CONCURRENT_READERS * _READS_PER_THREAD
    stats = reader.transport_stats()
    assert stats.undelivered_seconds == pytest.approx(expected_reads * _STEPS_PER_RETRY * _CLOCK_STEP_S)
    assert stats.transport_durations == pytest.approx((_STEPS_PER_TRANSPORT * _CLOCK_STEP_S,) * expected_reads)
    assert stats.attempts == expected_reads
    assert stats.delivered_bytes == expected_reads * len(_SCRIPTED_OBJECT_BYTES)


@pytest.mark.usefixtures("instant_retry_sleep")
@pytest.mark.parametrize("object_status", [403, 404])
@pytest.mark.parametrize("bucket_status", [200, 403, 404, 503])
def test_bodiless_s3_head_errors_require_bucket_evidence(
    object_status: int, bucket_status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use botocore's real parser: HEAD has no XML resource code to classify."""
    model = botocore.session.get_session().get_service_model("s3").operation_model("HeadObject")
    parser = ResponseParserFactory().create_parser("rest-xml")
    response = parser.parse({"status_code": object_status, "headers": {}, "body": b""}, model.output_shape)
    assert response["Error"]["Code"] == str(object_status)
    client = _FakeMediaClient(stat_result=ClientError(response, "HeadObject"), download_result=b"unused")
    monkeypatch.setattr(media_reader, "get_storage_client", lambda *_a, **_k: client)
    bucket_calls = []

    def head_bucket(**kwargs: object) -> None:
        bucket_calls.append(kwargs)
        if bucket_status != 200:
            raise _s3_client_error(str(bucket_status))

    profiles = []

    def s3_client(profile: str) -> object:
        profiles.append(profile)
        return SimpleNamespace(s3=SimpleNamespace(head_bucket=head_bucket))

    monkeypatch.setattr(media_reader, "s3_client", s3_client)
    if object_status == 403 or bucket_status in {403, 404}:
        error_type = media_reader.MediaSystemicError
    elif bucket_status == 200:
        error_type = media_reader.MediaObjectError
    else:
        error_type = media_reader.MediaTransportError
    with pytest.raises(error_type):
        media_reader.MediaObjectReader(storage_profile="sources", max_attempts=3).read(
            "s3://bucket/a.mp4", max_bytes=16
        )
    attempts = 3 if error_type is media_reader.MediaTransportError else 1
    assert client.stat_calls == attempts
    assert client.download_calls == 0
    assert bucket_calls == ([{"Bucket": "bucket"}] * attempts if object_status == 404 else [])
    assert profiles == (["sources"] * attempts if object_status == 404 else [])


def test_media_descriptor_validation(tmp_path: pathlib.Path) -> None:
    """Byte-count and checksum checks are shared with every caller and use the delivered bytes."""
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"clip")
    reader = media_reader.MediaObjectReader()
    assert reader.read(str(path), max_bytes=8, expected_size=4, expected_sha256=sha256(b"clip").hexdigest()) == b"clip"
    with pytest.raises(media_reader.MediaIntegrityError) as failure:
        reader.read(str(path), max_bytes=8, expected_size=5)
    assert failure.value.code == "size_mismatch"
    with pytest.raises(media_reader.MediaIntegrityError) as failure:
        reader.read(str(path), max_bytes=8, expected_sha256=sha256(b"other").hexdigest())
    assert failure.value.code == "sha256_mismatch"
    restored = pickle.loads(pickle.dumps(failure.value))  # noqa: S301 -- local exception round-trip, as on Ray
    assert isinstance(restored, media_reader.MediaIntegrityError)
    assert str(restored) == str(failure.value)
    assert restored.code == "sha256_mismatch"


@pytest.mark.parametrize("as_uri", [False, True])
def test_local_path_borrows_and_preserves_local_sources(tmp_path: pathlib.Path, *, as_uri: bool) -> None:
    """Consumers may fail without deleting a borrowed local source."""
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"clip")
    uri = source.as_uri() if as_uri else str(source)
    reader = media_reader.MediaObjectReader()

    def consume() -> None:
        with reader.local_path(uri) as local:
            assert local == source
            message = "consumer failed"
            raise RuntimeError(message)

    with pytest.raises(RuntimeError, match="consumer failed"):
        consume()
    assert source.read_bytes() == b"clip"
    with pytest.raises(media_reader.MediaSizeLimitError), reader.local_path(uri, max_bytes=1):
        pytest.fail("oversized source was yielded")
    with pytest.raises(media_reader.MediaObjectError), reader.local_path(str(tmp_path)):
        pytest.fail("directory was yielded as a file")


@pytest.mark.usefixtures("instant_retry_sleep")
@pytest.mark.parametrize("consumer_fails", [False, True])
def test_remote_local_path_retries_streams_and_cleans_up(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, consumer_fails: bool
) -> None:
    """File staging does not buffer whole sources and never exposes a failed transfer."""
    paths = []

    def download(_prefix: object, destination: pathlib.Path) -> None:
        assert not destination.exists()
        paths.append(destination)
        if len(paths) == 1:
            destination.write_bytes(b"partial")
            message = "interrupted transfer"
            raise ConnectionError(message)
        destination.write_bytes(b"complete")

    client = SimpleNamespace(stat=lambda _: StorageStat(size_bytes=8), download_to_path=download)
    monkeypatch.setattr(media_reader, "get_storage_client", lambda *_a, **_k: client)
    reader = media_reader.MediaObjectReader(max_attempts=3)

    def consume() -> None:
        with reader.local_path("s3://bucket/a.mp4", max_bytes=8, directory=tmp_path) as local:
            assert local.read_bytes() == b"complete"
            if consumer_fails:
                message = "consumer failed"
                raise RuntimeError(message)

    if consumer_fails:
        with pytest.raises(RuntimeError, match="consumer failed"):
            consume()
    else:
        consume()
    assert len(paths) == 2
    assert list(tmp_path.iterdir()) == []
    stats = reader.transport_stats()
    assert stats.attempts == 2
    assert stats.delivered_bytes == 8
    assert len(stats.transport_durations) == 1


@pytest.mark.parametrize("reported_size", [100, None])
def test_file_staging_enforces_preflight_and_delivered_limits(
    reported_size: int | None, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An oversized file is rejected and cleaned up even when metadata omits its size."""
    downloads = []

    def download(_prefix: object, path: pathlib.Path) -> None:
        downloads.append(path)
        path.write_bytes(b"too large")

    client = SimpleNamespace(stat=lambda _: StorageStat(size_bytes=reported_size), download_to_path=download)
    monkeypatch.setattr(media_reader, "get_storage_client", lambda *_a, **_k: client)
    with (
        pytest.raises(media_reader.MediaSizeLimitError),
        media_reader.MediaObjectReader().local_path("s3://bucket/clip.mp4", max_bytes=4, directory=tmp_path),
    ):
        pytest.fail("oversized file was yielded")
    assert len(downloads) == (0 if reported_size else 1)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.usefixtures("instant_retry_sleep")
@pytest.mark.parametrize("failure", ["transport", "missing_destination", "no_file"])
def test_failed_staging_never_turns_destination_failures_into_missing_sources(
    failure: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exhausted transfers clean partial files; scratch failures propagate without terminal object errors."""
    downloads = []

    def download(_prefix: object, path: pathlib.Path) -> None:
        downloads.append(path)
        if failure == "no_file":
            return
        path.write_bytes(b"partial")
        if failure == "missing_destination":
            message = "staging directory disappeared"
            raise FileNotFoundError(message)
        message = "connection reset"
        raise ConnectionError(message)

    client = SimpleNamespace(stat=lambda _: StorageStat(size_bytes=8), download_to_path=download)
    monkeypatch.setattr(media_reader, "get_storage_client", lambda *_a, **_k: client)
    expected = media_reader.MediaTransportError if failure == "transport" else media_reader.MediaSystemicError
    reader = media_reader.MediaObjectReader(max_attempts=3)
    with pytest.raises(expected), reader.local_path("s3://bucket/clip.mp4", directory=tmp_path):
        pytest.fail("failed staging was yielded")
    assert len(downloads) == (3 if failure == "transport" else 1)
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def advance_report_clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """Advance the report's clock by a test-selected duration."""
    now = 0.0
    monkeypatch.setattr(media_reader.time, "perf_counter", lambda: now)

    def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    return advance


def test_transport_report_logs_cumulative_totals_once_at_interval(
    monkeypatch: pytest.MonkeyPatch,
    loguru_records: list[dict[str, Any]],
    advance_report_clock: Callable[[float], None],
) -> None:
    """Wait for a full interval before reading the cumulative reader totals and logging them once."""
    totals_reads = []
    stats = media_reader.MediaTransportTotals(
        delivered_bytes=5 << 19, delivered_reads=2, transport_seconds=0.75, attempts=3, undelivered_seconds=0.125
    )

    def fake_transport_totals(_reader: media_reader.MediaObjectReader) -> media_reader.MediaTransportTotals:
        totals_reads.append(stats)
        return stats

    monkeypatch.setattr(media_reader.MediaObjectReader, "transport_totals", fake_transport_totals)
    report = media_reader.MediaObjectReaderReport(reader=media_reader.MediaObjectReader(), label="Test media")

    with report.record_call(rows=3):
        advance_report_clock(59.0)
    assert loguru_records == []
    assert totals_reads == []

    with report.record_call(rows=4):
        advance_report_clock(1.0)
    assert totals_reads == [stats]
    assert [(record["level"].name, record["message"]) for record in loguru_records] == [
        (
            "INFO",
            "Test media transport after 2 calls, 7 rows: 2.50 MiB delivered in 0.750 transport s; "
            "60.000 wall s, 3 attempts, 2 delivered reads, 0.125 undelivered s",
        )
    ]


def test_transport_report_requires_another_full_interval(
    loguru_records: list[dict[str, Any]], advance_report_clock: Callable[[float], None]
) -> None:
    """Start the next interval after the previous line, even if the batch overshot."""
    report = media_reader.MediaObjectReaderReport(reader=media_reader.MediaObjectReader(), label="Test media")

    with report.record_call(rows=3):
        advance_report_clock(75.0)
    assert len(loguru_records) == 1

    with report.record_call(rows=2):
        advance_report_clock(45.0)
    assert len(loguru_records) == 1

    with report.record_call(rows=4):
        advance_report_clock(15.0)
    assert len(loguru_records) == 2
    assert loguru_records[-1]["message"] == (
        "Test media transport after 3 calls, 9 rows: no remote reads; 135.000 wall s"
    )


def test_reader_report_counts_raising_call_time_but_no_rows(
    loguru_records: list[dict[str, Any]], advance_report_clock: Callable[[float], None]
) -> None:
    """Record the duration of a failed call without swallowing its exception."""
    report = media_reader.MediaObjectReaderReport(reader=media_reader.MediaObjectReader(), label="Test media")
    message = "fixture call failed"

    def fail() -> None:
        advance_report_clock(60.0)
        raise RuntimeError(message)

    with pytest.raises(RuntimeError, match=message), report.record_call(rows=3):
        fail()

    assert [record["message"] for record in loguru_records] == [
        "Test media transport after 1 calls, 0 rows: no remote reads; 60.000 wall s"
    ]


def test_reader_report_logs_the_transport_of_the_reader_it_is_given(
    tmp_path: pathlib.Path, loguru_records: list[dict[str, Any]], advance_report_clock: Callable[[float], None]
) -> None:
    """Report the reads made through the caller's reader, including those made before the report existed."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(_SCRIPTED_OBJECT_BYTES)
    reader = media_reader.MediaObjectReader()
    reader.read(str(clip), max_bytes=16)
    report = media_reader.MediaObjectReaderReport(reader=reader, label="Test media")

    with report.record_call(rows=1):
        advance_report_clock(60.0)

    assert len(loguru_records) == 1
    assert "1 attempts, 1 delivered reads" in loguru_records[0]["message"]


def test_reader_report_logs_running_totals_without_copying_per_read_durations(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    loguru_records: list[dict[str, Any]],
    advance_report_clock: Callable[[float], None],
) -> None:
    """Log the snapshot's count and total of delivered reads without the snapshot, whose copy grows per read."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(_SCRIPTED_OBJECT_BYTES)
    reader = media_reader.MediaObjectReader()
    for _ in range(2):
        reader.read(str(clip), max_bytes=16)
    expected = reader.transport_stats()

    def refuse_snapshot(_meter: object) -> Never:
        pytest.fail("the report copied the per-read transport durations")

    monkeypatch.setattr(media_reader._TransportMeter, "snapshot", refuse_snapshot)
    report = media_reader.MediaObjectReaderReport(reader=reader, label="Test media")
    with report.record_call(rows=1):
        advance_report_clock(60.0)

    (record,) = loguru_records
    assert f"in {sum(expected.transport_durations):.3f} transport s;" in record["message"]
    assert "2 attempts, 2 delivered reads" in record["message"]


def test_reader_report_logs_at_the_interval_its_caller_sets(
    loguru_records: list[dict[str, Any]], advance_report_clock: Callable[[float], None]
) -> None:
    """Log once the caller's interval of work has accumulated, not the default one."""
    report = media_reader.MediaObjectReaderReport(
        reader=media_reader.MediaObjectReader(), label="Test media", interval_s=10.0
    )

    with report.record_call(rows=1):
        advance_report_clock(9.0)
    assert loguru_records == []

    with report.record_call(rows=1):
        advance_report_clock(1.0)
    assert [record["message"] for record in loguru_records] == [
        "Test media transport after 2 calls, 2 rows: no remote reads; 10.000 wall s"
    ]


def test_reader_report_shared_across_threads_loses_no_calls(
    monkeypatch: pytest.MonkeyPatch, loguru_records: list[dict[str, Any]]
) -> None:
    """Count every call recorded concurrently, so the line fires once the totals reach the interval.

    Each call measures exactly one clock step on its own thread, and adding a
    ``_YieldingSeconds`` hands the GIL to another thread mid-update, so one
    lost update keeps the totals below the interval and the line never fires.
    """
    monkeypatch.setattr(media_reader.time, "perf_counter", _PerThreadClock().monotonic)
    expected_calls = _CONCURRENT_READERS * _READS_PER_THREAD
    report = media_reader.MediaObjectReaderReport(
        reader=media_reader.MediaObjectReader(), label="Test media", interval_s=expected_calls * _CLOCK_STEP_S
    )

    def record_repeatedly() -> None:
        for _ in range(_READS_PER_THREAD):
            with report.record_call(rows=1):
                pass

    with ThreadPoolExecutor(max_workers=_CONCURRENT_READERS) as pool:
        submitted = [pool.submit(record_repeatedly) for _ in range(_CONCURRENT_READERS)]
        for future in submitted:
            future.result()

    assert [record["message"] for record in loguru_records] == [
        f"Test media transport after {expected_calls} calls, {expected_calls} rows: no remote reads; "
        f"{expected_calls * _CLOCK_STEP_S:.3f} wall s"
    ]


def test_unpickled_reader_report_keeps_its_settings_but_not_its_totals(
    loguru_records: list[dict[str, Any]], advance_report_clock: Callable[[float], None]
) -> None:
    """Restore the label and interval, and start the totals empty like the restored reader's meter."""
    report = media_reader.MediaObjectReaderReport(
        reader=media_reader.MediaObjectReader(), label="Test media", interval_s=10.0
    )
    with report.record_call(rows=4):
        advance_report_clock(5.0)

    restored = pickle.loads(pickle.dumps(report))  # noqa: S301
    with restored.record_call(rows=2):
        advance_report_clock(10.0)

    assert [record["message"] for record in loguru_records] == [
        "Test media transport after 1 calls, 2 rows: no remote reads; 10.000 wall s"
    ]
