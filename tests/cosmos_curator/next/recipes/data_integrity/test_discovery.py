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

"""Unit tests for listing a session and matching declared sources."""

import pathlib

import pytest

from cosmos_curator.core.utils import storage_cli
from cosmos_curator.next.recipes.data_integrity import discovery
from cosmos_curator.next.recipes.data_integrity.config import SourceConfig
from cosmos_curator.next.recipes.data_integrity.discovery import (
    list_session_files,
    listing_suffixes,
    match_source,
    missing_source_path,
    session_has_files,
)


def _touch(path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def _source(*globs: str, exclude: tuple[str, ...] = ()) -> SourceConfig:
    return SourceConfig(glob=globs, exclude_glob=exclude)


def _matched(session: pathlib.Path, source: SourceConfig) -> list[str]:
    files = list_session_files(str(session))
    return [pathlib.Path(file).relative_to(session).as_posix() for file in match_source(files, str(session), source)]


def test_a_local_session_lists_every_file_recursively_and_sorted(tmp_path: pathlib.Path) -> None:
    """Every file, whatever its suffix: sources decide what is a stream."""
    _touch(tmp_path / "recorder-01" / "b.mkv")
    _touch(tmp_path / "recorder-00" / "a.mp4")
    _touch(tmp_path / "rig_meta.json")

    assert list_session_files(str(tmp_path)) == sorted(
        str(tmp_path / name) for name in ("recorder-00/a.mp4", "recorder-01/b.mkv", "rig_meta.json")
    )


def test_a_session_that_is_not_a_directory_raises(tmp_path: pathlib.Path) -> None:
    """A missing or single-file session is a config mistake."""
    _touch(tmp_path / "front.mp4")
    for path in (tmp_path / "missing", tmp_path / "front.mp4"):
        with pytest.raises(FileNotFoundError, match="not a directory"):
            list_session_files(str(path))


def test_globs_keep_only_the_named_subprefixes(tmp_path: pathlib.Path) -> None:
    """A session holding copies of its cameras measures only the ones the globs name."""
    for name in (
        "recorder-00/front.mp4",
        "recorder-10/front.mp4",
        "__original/front.mp4",
        "triage/recorder-00/front.mp4",
    ):
        _touch(tmp_path / name)

    assert _matched(tmp_path, _source("recorder-*/front.mp4")) == ["recorder-00/front.mp4", "recorder-10/front.mp4"]


def test_globs_are_anchored_at_the_session_and_can_span_subdirectories(tmp_path: pathlib.Path) -> None:
    """``*`` stops at ``/``; ``**`` spans subdirectories, including none."""
    for name in ("front.mp4", "a/front.mp4", "a/b/front.mp4"):
        _touch(tmp_path / name)

    assert _matched(tmp_path, _source("*/front.mp4")) == ["a/front.mp4"]
    assert _matched(tmp_path, _source("**/front.mp4")) == ["a/b/front.mp4", "a/front.mp4", "front.mp4"]


def test_exclude_globs_drop_matches(tmp_path: pathlib.Path) -> None:
    """``exclude_glob`` removes what ``glob`` matched, e.g. derived copies."""
    for name in ("recorder-00/gps.mcap", "derived/gps.mcap"):
        _touch(tmp_path / name)

    assert _matched(tmp_path, _source("**/gps.mcap", exclude=("derived/*",))) == ["recorder-00/gps.mcap"]


def test_several_globs_are_a_union(tmp_path: pathlib.Path) -> None:
    """Any glob may match."""
    for name in ("front.mp4", "rear.mov", "notes.txt"):
        _touch(tmp_path / name)

    assert _matched(tmp_path, _source("*.mp4", "*.mov")) == ["front.mp4", "rear.mov"]


def test_a_relative_session_path_still_matches(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Matching is on the path below the session, however the session was spelled."""
    _touch(tmp_path / "session" / "recorder-00" / "front.mp4")
    monkeypatch.chdir(tmp_path)

    files = list_session_files("session")
    assert match_source(files, "session", _source("recorder-*/*")) == ["session/recorder-00/front.mp4"]


@pytest.mark.parametrize("scheme", ["s3", "az"])
def test_a_cloud_session_is_listed_once_and_matched_below_its_prefix(
    monkeypatch: pytest.MonkeyPatch, scheme: str
) -> None:
    """Every object under the prefix is listed; sources filter below it."""
    calls: list[str] = []

    def _fake_list(prefix: str, **kwargs: object) -> list[str]:
        calls.append(prefix)
        assert kwargs.get("suffixes") is None
        return [f"{scheme}://b/clips/x/recorder-00/front.mp4", f"{scheme}://b/clips/x/__original/front.mp4"]

    monkeypatch.setattr(discovery, "list_storage_objects", _fake_list)
    session = f"{scheme}://b/clips/x"

    files = list_session_files(session)

    assert calls == [session]
    assert match_source(files, session, _source("recorder-*/*")) == [f"{scheme}://b/clips/x/recorder-00/front.mp4"]


def test_a_sibling_prefix_sharing_the_session_name_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    """A prefix listing of ``clips/abc`` also answers with ``clips/abc-backup``, which is another session."""
    monkeypatch.setattr(
        discovery,
        "list_storage_objects",
        lambda *_a, **_k: ["s3://b/clips/abc/front.mp4", "s3://b/clips/abc-backup/front.mp4"],
    )

    assert list_session_files("s3://b/clips/abc") == ["s3://b/clips/abc/front.mp4"]


def test_a_missing_source_is_named_by_its_first_glob() -> None:
    """The errored stream's source says where the sensor was looked for."""
    assert missing_source_path("s3://b/clips/x/", _source("recorder-*/gps.mcap", "gps.mcap")) == (
        "s3://b/clips/x/recorder-*/gps.mcap"
    )


def test_sources_ending_in_extensions_narrow_the_listing_to_them() -> None:
    """A suffix-filtered Azure listing keeps zero-byte blobs, which an unfiltered one drops."""
    assert listing_suffixes([_source("recorder-*/*.MP4", "front.mp4"), _source("recorder-*/gps.mcap")]) == (
        ".mcap",
        ".mp4",
    )
    assert listing_suffixes([_source("recorder-*/*.mp4"), _source("recorder-*/*")]) is None


def test_a_cloud_listing_is_handed_the_suffixes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The suffixes reach the backend listing."""
    seen: dict[str, object] = {}

    def _fake_list(_prefix: str, **kwargs: object) -> list[str]:
        seen.update(kwargs)
        return []

    monkeypatch.setattr(discovery, "list_storage_objects", _fake_list)

    list_session_files("az://c/clips/x", suffixes=(".mp4",))

    assert seen["suffixes"] == (".mp4",)


def test_a_directory_placeholder_does_not_hide_a_sessions_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """S3 lists the ``<session>/`` placeholder first; it is dropped without costing the file behind it."""

    class _Client:
        def list_recursive_directory(self, _root: object, limit: int = 0) -> list[str]:
            keys = [
                "s3://example-bucket/clips/x/",
                "s3://example-bucket/clips/x/recorder-00/",
                "s3://example-bucket/clips/x/notes.json",
            ]
            return keys[:limit] if limit else keys

    monkeypatch.setattr(storage_cli, "make_storage_client", lambda *_a, **_k: _Client())

    assert session_has_files("s3://example-bucket/clips/x")


def test_a_session_of_only_placeholders_has_no_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """Placeholders are not files."""

    class _Client:
        def list_recursive_directory(self, _root: object, _limit: int = 0) -> list[str]:
            return ["s3://example-bucket/clips/x/", "s3://example-bucket/clips/x/recorder-00/"]

    monkeypatch.setattr(storage_cli, "make_storage_client", lambda *_a, **_k: _Client())

    assert not session_has_files("s3://example-bucket/clips/x")
