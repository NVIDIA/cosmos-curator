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

"""Unit tests for session stream discovery."""

import pathlib

import pytest

from cosmos_curator.next.recipes.data_integrity import discovery
from cosmos_curator.next.recipes.data_integrity.discovery import discover_streams, missing_gps_source


def _touch(path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def test_local_dir_finds_videos_recursively_and_ignores_side_files(tmp_path: pathlib.Path) -> None:
    """Discovery recurses recorder-XX subdirs for videos and skips rig JSON / markers."""
    _touch(tmp_path / "recorder-00" / "a.mp4")
    _touch(tmp_path / "recorder-01" / "b.mkv")
    _touch(tmp_path / "rig_meta.json")
    _touch(tmp_path / "_UPLOADED_TS")
    _touch(tmp_path / "notes.txt")

    found = discover_streams(str(tmp_path))

    assert found == sorted([str(tmp_path / "recorder-00" / "a.mp4"), str(tmp_path / "recorder-01" / "b.mkv")])


def test_local_dir_limit_caps_and_takes_sorted_prefix(tmp_path: pathlib.Path) -> None:
    """limit>0 returns the first N in sorted order."""
    for name in ("c.mp4", "a.mp4", "b.mp4"):
        _touch(tmp_path / name)

    found = discover_streams(str(tmp_path), limit=2)

    assert found == [str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")]


def test_local_stream_globs_keep_only_the_named_subprefixes(tmp_path: pathlib.Path) -> None:
    """A session holding copies of its cameras measures only the ones the globs name."""
    _touch(tmp_path / "recorder-00" / "front.mp4")
    _touch(tmp_path / "recorder-10" / "front.mp4")
    _touch(tmp_path / "__original" / "front.mp4")
    _touch(tmp_path / "triage" / "recorder-00" / "front.mp4")
    _touch(tmp_path / "derived" / "front.mp4")

    found = discover_streams(str(tmp_path), stream_globs=("recorder-*/*",))

    assert found == sorted([str(tmp_path / "recorder-00" / "front.mp4"), str(tmp_path / "recorder-10" / "front.mp4")])


def test_local_stream_globs_are_anchored_at_the_session(tmp_path: pathlib.Path) -> None:
    """The pattern matches the whole session-relative path, so a nested copy is excluded."""
    _touch(tmp_path / "triage" / "recorder-00" / "front.mp4")

    assert discover_streams(str(tmp_path), stream_globs=("recorder-*/*",)) == []


def test_local_stream_globs_accept_several_patterns(tmp_path: pathlib.Path) -> None:
    """Streams matching any one of the globs are kept, so mixed layouts stay expressible."""
    _touch(tmp_path / "recorder-00" / "front.mp4")
    _touch(tmp_path / "rear.mp4")
    _touch(tmp_path / "derived" / "front.mp4")

    found = discover_streams(str(tmp_path), stream_globs=("recorder-*/*", "*.mp4"))

    assert found == sorted([str(tmp_path / "recorder-00" / "front.mp4"), str(tmp_path / "rear.mp4")])


def test_local_stream_globs_can_span_subdirectories(tmp_path: pathlib.Path) -> None:
    """'**' spans depth, for a recorder that nests its cameras further down."""
    _touch(tmp_path / "recorder-00" / "cam" / "front.mp4")
    _touch(tmp_path / "derived" / "front.mp4")

    found = discover_streams(str(tmp_path), stream_globs=("recorder-*/**",))

    assert found == [str(tmp_path / "recorder-00" / "cam" / "front.mp4")]


def test_local_stream_globs_cap_after_filtering(tmp_path: pathlib.Path) -> None:
    """Limit counts kept streams, so a cap is not spent on excluded copies."""
    _touch(tmp_path / "__original" / "a.mp4")
    _touch(tmp_path / "__original" / "b.mp4")
    _touch(tmp_path / "recorder-00" / "c.mp4")

    found = discover_streams(str(tmp_path), limit=2, stream_globs=("recorder-*/*",))

    assert found == [str(tmp_path / "recorder-00" / "c.mp4")]


def test_relative_session_path_with_globs_still_matches(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A session named '.' walks to paths without that prefix; matching is on the relative path."""
    _touch(tmp_path / "recorder-00" / "front.mp4")
    monkeypatch.chdir(tmp_path)

    assert discover_streams(".", stream_globs=("recorder-*/*",)) == [str(pathlib.Path("recorder-00/front.mp4"))]


def test_single_file_ignores_stream_globs(tmp_path: pathlib.Path) -> None:
    """An explicitly named file is already a selection of one; the globs do not re-filter it."""
    video = tmp_path / "solo.mp4"
    _touch(video)
    assert discover_streams(str(video), stream_globs=("recorder-*/*",)) == [str(video)]


def test_single_file_returns_one_element(tmp_path: pathlib.Path) -> None:
    """A lone file path is returned as a single-element list."""
    video = tmp_path / "solo.mp4"
    _touch(video)
    assert discover_streams(str(video)) == [str(video)]


def test_single_non_video_file_is_filtered_out(tmp_path: pathlib.Path) -> None:
    """An explicit non-video file (e.g. rig_meta.json) is filtered, not returned as a bogus stream."""
    side = tmp_path / "rig_meta.json"
    _touch(side)
    assert discover_streams(str(side)) == []


def test_negative_limit_raises(tmp_path: pathlib.Path) -> None:
    """A negative limit is rejected at the discovery boundary, consistently across backends."""
    with pytest.raises(ValueError, match="limit"):
        discover_streams(str(tmp_path), limit=-1)


def test_missing_local_path_raises(tmp_path: pathlib.Path) -> None:
    """A nonexistent local path raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        discover_streams(str(tmp_path / "nope"))


@pytest.mark.parametrize("scheme", ["s3", "az"])
def test_cloud_prefix_delegates_to_listing_with_video_suffixes(monkeypatch: pytest.MonkeyPatch, scheme: str) -> None:
    """Both cloud schemes reach list_storage_objects with the video suffix filter and limit, sorted."""
    captured: dict[str, object] = {}
    prefix = f"{scheme}://b/clips/u/"

    def _fake_list(listed_prefix: str, **kwargs: object) -> list[str]:
        captured["prefix"] = listed_prefix
        captured.update(kwargs)
        return [f"{prefix}recorder-01/b.mp4", f"{prefix}recorder-00/a.mp4"]

    monkeypatch.setattr(discovery, "list_storage_objects", _fake_list)

    found = discover_streams(prefix, limit=5, s3_profile_name="test-profile", endpoint_url="https://endpoint.io")

    assert found == [f"{prefix}recorder-00/a.mp4", f"{prefix}recorder-01/b.mp4"]
    assert captured["prefix"] == prefix
    assert captured["limit"] == 5
    assert captured["suffixes"] == discovery.VIDEO_SUFFIXES
    assert captured["endpoint_url"] == "https://endpoint.io"
    assert captured["s3_profile_name"] == "test-profile"


@pytest.mark.parametrize("scheme", ["s3", "az"])
def test_cloud_stream_globs_filter_the_listing(monkeypatch: pytest.MonkeyPatch, scheme: str) -> None:
    """Cloud discovery keeps only the named subprefixes, and lists uncapped so the cap survives it."""
    captured: dict[str, object] = {}
    prefix = f"{scheme}://b/clips/u/"

    def _fake_list(listed_prefix: str, **kwargs: object) -> list[str]:
        captured["prefix"] = listed_prefix
        captured.update(kwargs)
        return [
            f"{prefix}__original/front.mp4",
            f"{prefix}recorder-00/front.mp4",
            f"{prefix}recorder-10/front.mp4",
            f"{prefix}triage/recorder-00/front.mp4",
        ]

    monkeypatch.setattr(discovery, "list_storage_objects", _fake_list)

    found = discover_streams(prefix, limit=1, stream_globs=("recorder-*/*",))

    # The cap is spent on a kept stream, not on the copies that sort ahead of it.
    assert found == [f"{prefix}recorder-00/front.mp4"]
    assert captured["limit"] == 0


def test_cloud_prefix_without_trailing_slash_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    """A session prefix is written both ways by hand; both make the same relative paths."""
    monkeypatch.setattr(
        discovery,
        "list_storage_objects",
        lambda *_a, **_k: ["s3://b/clips/u/recorder-00/front.mp4", "s3://b/clips/u/derived/front.mp4"],
    )

    found = discover_streams("s3://b/clips/u", stream_globs=("recorder-*/*",))

    assert found == ["s3://b/clips/u/recorder-00/front.mp4"]


def test_stream_outside_the_session_is_dropped_with_a_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """A listing that escapes the session cannot be judged against the globs, so it is not kept."""
    monkeypatch.setattr(
        discovery,
        "list_storage_objects",
        lambda *_a, **_k: ["s3://b/elsewhere/recorder-00/front.mp4"],
    )

    assert discover_streams("s3://b/clips/u/", stream_globs=("recorder-*/*",)) == []


def test_a_named_cloud_video_resolves_to_that_object_rather_than_a_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A named video is one object, and both backends would list it as a prefix.

    ``camera.mp4.backup.mp4`` starts with the key that was asked for and ends in a
    video suffix, so a listing cannot tell it from the video itself and would measure
    it as a second stream of this session. Resolving the object directly is also what
    keeps a single-file check from needing permission to list the bucket, so the
    absence of a listing is part of the contract rather than an optimisation.
    """
    captured: dict[str, object] = {}

    def _fake_exists(uri: str, **kwargs: object) -> bool:
        captured["uri"] = uri
        captured.update(kwargs)
        return True

    def _fail_if_listed(*_a: object, **_k: object) -> list[str]:
        pytest.fail("a named object must not be resolved by listing its prefix")

    monkeypatch.setattr(discovery, "storage_object_exists", _fake_exists)
    monkeypatch.setattr(discovery, "list_storage_objects", _fail_if_listed)

    found = discover_streams("s3://b/camera.mp4", s3_profile_name="test-profile", endpoint_url="https://endpoint.io")

    assert found == ["s3://b/camera.mp4"]
    assert captured["uri"] == "s3://b/camera.mp4"
    assert captured["s3_profile_name"] == "test-profile"
    assert captured["endpoint_url"] == "https://endpoint.io"


def test_a_named_cloud_video_that_is_no_object_is_listed_as_a_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing stops a prefix being named like a video, and absence is what tells them apart.

    The trailing delimiter would have said so, but ``normalize_source`` drops it before
    discovery sees the path, so the lookup is the only thing left to ask.
    """
    monkeypatch.setattr(discovery, "storage_object_exists", lambda *_a, **_k: False)
    monkeypatch.setattr(
        discovery,
        "list_storage_objects",
        lambda *_a, **_k: ["s3://b/odd.mp4/recorder-00/front.mp4"],
    )

    assert discover_streams("s3://b/odd.mp4") == ["s3://b/odd.mp4/recorder-00/front.mp4"]


def test_a_sibling_prefix_sharing_the_session_name_is_not_measured(monkeypatch: pytest.MonkeyPatch) -> None:
    """A session's name is the prefix of its neighbours' names, and listing matches prefixes.

    Without globs there was nothing between the listing and the report, so the cameras
    of ``abc123-backup`` were counted among ``abc123``'s sensors -- which the two
    cross-sensor metrics read as a wider spread and a worse overlap, inventing a
    finding out of a session nobody asked about.
    """
    monkeypatch.setattr(
        discovery,
        "list_storage_objects",
        lambda *_a, **_k: [
            "s3://b/clips/abc123-backup/recorder-00/front.mp4",
            "s3://b/clips/abc123/recorder-00/front.mp4",
            "s3://b/clips/abc1234/recorder-00/front.mp4",
        ],
    )

    found = discover_streams("s3://b/clips/abc123")

    assert found == ["s3://b/clips/abc123/recorder-00/front.mp4"]


def test_local_gps_globs_add_the_named_mcap_after_the_videos(tmp_path: pathlib.Path) -> None:
    """GPS is found only where named, and follows the cameras; other MCAP files stay out."""
    _touch(tmp_path / "recorder-00" / "front.mp4")
    _touch(tmp_path / "recorder-00" / "gps.mcap")
    _touch(tmp_path / "recorder-00" / "imu.mcap")
    _touch(tmp_path / "recorder-10" / "lidar.mcap")

    found = discover_streams(str(tmp_path), gps_globs=("recorder-*/gps.mcap",))

    assert found == [str(tmp_path / "recorder-00" / "front.mp4"), str(tmp_path / "recorder-00" / "gps.mcap")]


def test_local_gps_ignores_the_camera_filters(tmp_path: pathlib.Path) -> None:
    """stream_globs and limit pick cameras out of their copies; they neither drop nor count GPS."""
    _touch(tmp_path / "recorder-00" / "a.mp4")
    _touch(tmp_path / "recorder-00" / "b.mp4")
    _touch(tmp_path / "recorder-00" / "gps.mcap")

    found = discover_streams(
        str(tmp_path), limit=1, stream_globs=("recorder-*/*.mp4",), gps_globs=("recorder-*/gps.mcap",)
    )

    assert found == [str(tmp_path / "recorder-00" / "a.mp4"), str(tmp_path / "recorder-00" / "gps.mcap")]


def test_without_gps_globs_an_mcap_is_never_a_stream(tmp_path: pathlib.Path) -> None:
    """Cameras-only is still the default."""
    _touch(tmp_path / "recorder-00" / "gps.mcap")

    assert discover_streams(str(tmp_path)) == []


def test_a_single_video_session_looks_for_no_gps(tmp_path: pathlib.Path) -> None:
    """A path naming one video is already a selection of one."""
    _touch(tmp_path / "front.mp4")

    assert discover_streams(str(tmp_path / "front.mp4"), gps_globs=("*.mcap",)) == [str(tmp_path / "front.mp4")]


def test_a_single_mcap_session_is_its_own_gps_stream(tmp_path: pathlib.Path) -> None:
    """A path naming one MCAP file is measured as that file, the way a single video is."""
    _touch(tmp_path / "gps.mcap")

    assert discover_streams(str(tmp_path / "gps.mcap"), gps_globs=("recorder-*/gps.mcap",)) == [
        str(tmp_path / "gps.mcap")
    ]


def test_cloud_gps_globs_list_mcap_separately_and_uncapped(monkeypatch: pytest.MonkeyPatch) -> None:
    """The GPS listing asks for MCAP files only, with no cap, and keeps what the globs name."""
    prefix = "s3://b/clips/u/"
    calls: list[dict[str, object]] = []

    def _fake_list(listed_prefix: str, **kwargs: object) -> list[str]:
        calls.append({"prefix": listed_prefix, **kwargs})
        if kwargs["suffixes"] == discovery.MCAP_SUFFIXES:
            return [f"{prefix}recorder-00/imu.mcap", f"{prefix}recorder-00/gps.mcap"]
        return [f"{prefix}recorder-00/front.mp4"]

    monkeypatch.setattr(discovery, "list_storage_objects", _fake_list)

    found = discover_streams(prefix, limit=3, gps_globs=("recorder-*/gps.mcap",))

    assert found == [f"{prefix}recorder-00/front.mp4", f"{prefix}recorder-00/gps.mcap"]
    gps_call = next(call for call in calls if call["suffixes"] == discovery.MCAP_SUFFIXES)
    assert gps_call["limit"] == 0
    assert gps_call["prefix"] == prefix


def test_a_session_without_its_gps_names_the_missing_recording() -> None:
    """With GPS configured and none found, the first glob under the session stands in for it."""
    assert missing_gps_source(
        "s3://b/clips/abc/", ["s3://b/clips/abc/front.mp4"], ("recorder-*/gps.mcap", "*.mcap")
    ) == ("s3://b/clips/abc/recorder-*/gps.mcap")


@pytest.mark.parametrize(
    ("session_path", "sources", "gps_globs"),
    [
        ("s3://b/clips/abc", ["s3://b/clips/abc/front.mp4"], ()),
        ("s3://b/clips/abc", ["s3://b/clips/abc/front.mp4", "s3://b/clips/abc/r/gps.mcap"], ("r/gps.mcap",)),
        ("s3://b/clips/abc/front.mp4", ["s3://b/clips/abc/front.mp4"], ("*.mcap",)),
        ("s3://b/clips/abc/gps.mcap", [], ("r/gps.mcap",)),
        ("s3://b/clips/abc", [], ("r/gps.mcap",)),
    ],
    ids=["gps-not-checked", "gps-found", "single-video", "single-mcap", "no-cameras"],
)
def test_nothing_is_missing_when_gps_is_unchecked_found_or_not_looked_for(
    session_path: str, sources: list[str], gps_globs: tuple[str, ...]
) -> None:
    """A missing recording is reported only where discovery actually looked for one."""
    assert missing_gps_source(session_path, sources, gps_globs) is None
