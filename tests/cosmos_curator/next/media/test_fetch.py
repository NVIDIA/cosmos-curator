# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whole-object fetch contracts shared by recipes with different error policies."""

from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from cosmos_curator.next.media.fetch import FetchMediaBytes, MediaFetch
from cosmos_curator.next.utils.media_reader import MediaIntegrityError, MediaSizeLimitError


def test_fetch_verifies_named_columns_and_preserves_input(tmp_path: Path) -> None:
    """A fresh worker can consume a complete descriptor and carry arbitrary input columns."""
    path = tmp_path / "source"
    path.write_bytes(b"video")
    row = {"id": 42, "source": path.as_uri(), "bytes": 5, "digest": sha256(b"video").hexdigest(), "spans": [1, 2]}
    spec = MediaFetch(uri_column="source", expected_size_column="bytes", expected_sha256_column="digest")
    fetch = FetchMediaBytes(spec)

    assert fetch(row) == row | {"media_bytes": b"video", "media_error": None}
    assert "media_bytes" not in row
    with pytest.raises(MediaIntegrityError, match="SHA-256"):
        fetch(row | {"digest": "0" * 64})
    record = FetchMediaBytes(spec.model_copy(update={"on_object_error": "record"}))
    failed = record(row | {"digest": "0" * 64})
    assert failed["media_bytes"] is None
    assert failed["media_error"] == {
        "type": "MediaIntegrityError",
        "message": f"Media SHA-256 differs from the expected digest for {path.as_uri()}",
        "code": "sha256_mismatch",
    }


def test_recorded_size_and_execution_cap_have_distinct_failure_boundaries(tmp_path: Path) -> None:
    """Only a binding execution limit can be raised on resume."""
    path = tmp_path / "source"
    path.write_bytes(b"video")
    spec = MediaFetch(uri_column="uri", expected_size_column="size", max_bytes=4, on_object_error="record")
    fetch = FetchMediaBytes(spec)
    row = {"uri": str(path), "size": 5}
    with pytest.raises(MediaSizeLimitError, match="4-byte limit"):
        fetch(row)
    resumed = FetchMediaBytes(spec.model_copy(update={"max_bytes": 6}))
    assert resumed(row)["media_bytes"] == b"video"
    assert fetch(row | {"size": 4})["media_error"]["type"] == "MediaSizeLimitError"
    assert resumed(row | {"size": 4})["media_error"]["type"] == "MediaSizeLimitError"
    assert resumed(row | {"size": 6})["media_error"]["code"] == "size_mismatch"


def test_invalid_bindings_fail_before_io() -> None:
    """Refuse unbounded reads, malformed row descriptors, and clobbering input columns."""
    with pytest.raises(ValidationError, match="max_bytes or expected_size_column"):
        MediaFetch(uri_column="uri")
    fetch = FetchMediaBytes(MediaFetch(uri_column="uri", expected_size_column="size", expected_sha256_column="sha"))
    with pytest.raises(TypeError, match="uri must contain a media URI or local path"):
        fetch({"uri": None})
    for value in (None, 0, "5", True):
        with pytest.raises(ValueError, match=r"positive byte count for source\.mp4"):
            fetch({"uri": "source.mp4", "size": value})
    with pytest.raises(TypeError, match="SHA-256"):
        fetch({"uri": "source.mp4", "size": 5, "sha": None})
    for column in ("media_bytes", "media_error"):
        with pytest.raises(ValueError, match="reserved output column"):
            fetch({column: None})


def test_concurrency_caps_actors_with_one_read_each() -> None:
    """An explicit limit is the pool maximum while each running actor still consumes a node IO slot."""
    rows = Mock()
    rows.context.custom_execution_callback_classes = []
    fetch = MediaFetch(uri_column="uri", max_bytes=128, concurrency=3)
    assert fetch.apply(rows) is rows.map.return_value
    settings = rows.map.call_args.kwargs
    strategy = settings["compute"]
    assert strategy.min_size == strategy.initial_size == 1
    assert strategy.max_size == 3
    assert strategy.max_tasks_in_flight_per_actor == strategy.max_concurrent_calls_per_actor == 1
    assert settings["resources"] == {"curator_io": 1.0}
