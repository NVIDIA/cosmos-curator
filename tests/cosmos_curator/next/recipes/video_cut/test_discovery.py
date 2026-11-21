# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recursive S3 and local selection, deferred when recovering saved work."""

import os
from collections.abc import Iterator
from pathlib import Path

import lance
import pyarrow as pa
import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber
from pydantic import ValidationError

from cosmos_curator.core.utils.storage.s3_client import S3Client, S3ClientConfig
from cosmos_curator.next.recipes.video_cut import discovery, pipeline
from cosmos_curator.next.recipes.video_cut.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_cut.config import InputConfig, ResolvedVideoCutConfig
from cosmos_curator.next.recipes.video_cut.contracts import INPUT_SCHEMA, make_source_id
from tests.cosmos_curator.next.append.helpers import replace_ray, select, stage_results


@pytest.fixture
def storage(monkeypatch: pytest.MonkeyPatch) -> Iterator[Stubber]:
    """Exercise the shared S3 paginator against deterministic SDK responses."""
    client = S3Client(
        S3ClientConfig(aws_access_key_id="testing", aws_secret_access_key="testing", region="us-east-1")  # noqa: S106
    )
    monkeypatch.setattr(discovery, "s3_client", lambda _: client)
    with Stubber(client.s3) as stubber:
        yield stubber
        stubber.assert_no_pending_responses()


def test_explicit_sources_do_not_access_storage(
    config: ResolvedVideoCutConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit selection needs neither a listing nor extra object metadata requests."""
    monkeypatch.setattr(discovery, "s3_client", lambda _: pytest.fail("explicit sources must not access S3"))
    local = tmp_path / "missing.mp4"
    uris = ("s3://test-bucket/b.mp4", "s3://test-bucket/a.mp4", str(local), local.as_uri())
    config = config.model_copy(update={"input": InputConfig(uris=uris * 2)})
    items = discovery.discover_items(config)
    assert items.schema.equals(INPUT_SCHEMA)
    assert items.to_pylist() == [
        {"source_id": make_source_id(uri), "source_uri": uri, "listed_size_bytes": None}
        for uri in (str(local), "s3://test-bucket/a.mp4", "s3://test-bucket/b.mp4")
    ]


def test_local_root_matches_explicit_sources(
    config: ResolvedVideoCutConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recursive discovery filters files, resolves aliases, and gives explicit paths the same IDs."""
    monkeypatch.setattr(discovery, "s3_client", lambda _: pytest.fail("local discovery must not access S3"))
    root = tmp_path / "videos"
    (root / "nested").mkdir(parents=True)
    paths = [root / "a ?#%2F.mp4", root / "nested" / "z.MP4"]
    for path in paths:
        path.touch()
    (root / "readme.txt").touch()
    (root / "folder.mp4").mkdir()
    (root / "alias.mp4").symlink_to(paths[0])
    (root / "broken.mp4").symlink_to(root / "missing.mp4")
    outside = tmp_path / "videos-old"
    outside.mkdir()
    (outside / "outside.mp4").touch()
    (root / "linked-directory").symlink_to(outside, target_is_directory=True)
    config = config.model_copy(update={"input": InputConfig(root_uri=root.as_uri())})
    discovered = discovery.discover_items(config)
    assert discovered.schema.equals(INPUT_SCHEMA)
    assert discovered["source_uri"].to_pylist() == [str(path) for path in paths]
    explicit = config.model_copy(update={"input": InputConfig(uris=tuple(path.as_uri() for path in paths))})
    assert discovery.discover_items(explicit).equals(discovered)


@pytest.mark.parametrize(
    ("alias_name", "target_name", "accepted"),
    [
        ("alias.mp4", "source.dat", False),
        ("alias.mp4", "source.mov", False),
        ("alias.mp4", "source.MP4", True),
        ("alias.dat", "source.mp4", True),
    ],
)
def test_local_symlink_selection_uses_the_resolved_suffix(
    config: ResolvedVideoCutConfig,
    tmp_path: Path,
    alias_name: str,
    target_name: str,
    *,
    accepted: bool,
) -> None:
    """Discovery and explicit selection agree on symlink targets and retain reloadable source identities."""
    root = tmp_path / "videos"
    root.mkdir()
    target = tmp_path / target_name
    target.touch()
    alias = root / alias_name
    alias.symlink_to(target)
    config = config.model_copy(update={"input": InputConfig(root_uri=str(root))})
    discovered = discovery.discover_items(config)
    assert discovered.to_pylist() == (
        [{"source_id": make_source_id(str(target)), "source_uri": str(target), "listed_size_bytes": 0}]
        if accepted
        else []
    )
    for uri in (str(alias), alias.as_uri()):
        if accepted:
            explicit = config.model_copy(update={"input": InputConfig(uris=(uri,))})
            reloaded = ResolvedVideoCutConfig.model_validate_json(explicit.model_dump_json())
            assert reloaded == explicit
            assert discovery.discover_items(reloaded).equals(discovered)
        else:
            with pytest.raises(ValidationError, match="inputs must be MP4 sources"):
                InputConfig(uris=(uri,))


@pytest.mark.parametrize("root_kind", ["missing", "file", "unreadable"])
def test_local_listing_failures_propagate_before_selection(
    config: ResolvedVideoCutConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root_kind: str
) -> None:
    """Missing roots, file roots, and unreadable subdirectories cannot silently select partial work."""
    root = tmp_path / "videos"
    error_type: type[OSError] = FileNotFoundError
    if root_kind == "file":
        root.touch()
        error_type = NotADirectoryError
    elif root_kind == "unreadable":
        nested = root / "nested"
        nested.mkdir(parents=True)
        (root / "a.mp4").touch()
        scandir = os.scandir

        def scan(path: str | Path) -> Iterator[os.DirEntry[str]]:
            if Path(path) == nested:
                raise PermissionError(str(nested))
            return scandir(path)

        monkeypatch.setattr(os, "scandir", scan)
        error_type = PermissionError
    config = config.model_copy(update={"input": InputConfig(root_uri=str(root))})
    monkeypatch.setattr(pipeline, "ensure_ray_initialized", lambda **_: pytest.fail("unexpected Ray initialization"))
    with pytest.raises(error_type):
        pipeline.run_config(config)
    assert lance.dataset(config.output.spans_lance_uri).count_rows() == 0
    assert not Path(config.output.staging_root_uri).exists()


def test_empty_local_directory_selects_no_work(
    config: ResolvedVideoCutConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An accessible directory with no MP4 files completes without starting Ray."""
    root = tmp_path / "videos"
    root.mkdir()
    (root / "readme.txt").touch()
    config = config.model_copy(update={"input": InputConfig(root_uri=str(root))})
    monkeypatch.setattr(pipeline, "ensure_ray_initialized", lambda **_: pytest.fail("unexpected Ray initialization"))
    summary = pipeline.run_config(config)
    assert (summary["input_items"], summary["selected_items"], summary["remaining_items"]) == (0, 0, 0)


def test_root_selects_all_mp4_pages_and_preserves_keys(
    storage: Stubber, config: ResolvedVideoCutConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Directory boundaries, mixed-case suffixes, nested keys, and duplicates are handled."""
    storage.add_response(
        "list_objects_v2",
        {
            "IsTruncated": True,
            "NextContinuationToken": "next",
            "Contents": [{"Key": "raw/nested/z.MP4"}, {"Key": "raw/readme.txt"}, {"Key": "raw/folder.mp4/"}],
        },
        {"Bucket": "test-bucket", "Prefix": "raw/"},
    )
    storage.add_response(
        "list_objects_v2",
        {"IsTruncated": False, "Contents": [{"Key": "raw/a%2Fb//c.mp4"}, {"Key": "raw/nested/z.MP4"}]},
        {"Bucket": "test-bucket", "Prefix": "raw/", "ContinuationToken": "next"},
    )
    client = discovery.s3_client("training")
    profiles = []

    def selected_client(profile: str) -> S3Client:
        profiles.append(profile)
        return client

    monkeypatch.setattr(discovery, "s3_client", selected_client)
    config = config.model_copy(
        update={
            "input": InputConfig(root_uri="s3://test-bucket/raw/"),
            "execution": config.execution.model_copy(update={"storage_profile": "training"}),
        }
    )
    assert discovery.discover_items(config)["source_uri"].to_pylist() == [
        "s3://test-bucket/raw/a%2Fb//c.mp4",
        "s3://test-bucket/raw/nested/z.MP4",
    ]
    assert profiles == ["training"]


def test_listed_sizes_order_work_without_extra_requests(
    storage: Stubber, config: ResolvedVideoCutConfig, tmp_path: Path
) -> None:
    """S3 listings and local files supply the sizes that start the largest sources first."""
    storage.add_response(
        "list_objects_v2",
        {"IsTruncated": False, "Contents": [{"Key": "raw/a.mp4", "Size": 7}, {"Key": "raw/b.mp4", "Size": 3}]},
        {"Bucket": "test-bucket", "Prefix": "raw/"},
    )
    config = config.model_copy(update={"input": InputConfig(root_uri="s3://test-bucket/raw")})
    assert discovery.discover_items(config)["listed_size_bytes"].to_pylist() == [7, 3]
    local = tmp_path / "local.mp4"
    local.write_bytes(b"12345")
    config = config.model_copy(update={"input": InputConfig(root_uri=str(tmp_path))})
    assert discovery.discover_items(config)["listed_size_bytes"].to_pylist() == [5]


def test_bucket_root_selects_top_level_and_nested_mp4s(storage: Stubber, config: ResolvedVideoCutConfig) -> None:
    """A bucket root uses an empty listing prefix, including objects at the bucket top."""
    storage.add_response(
        "list_objects_v2",
        {"IsTruncated": False, "Contents": [{"Key": "top.mp4"}, {"Key": "nested/a.mp4"}]},
        {"Bucket": "test-bucket", "Prefix": ""},
    )
    config = config.model_copy(update={"input": InputConfig(root_uri="s3://test-bucket")})
    assert discovery.discover_items(config)["source_uri"].to_pylist() == [
        "s3://test-bucket/nested/a.mp4",
        "s3://test-bucket/top.mp4",
    ]


def test_root_rejects_sibling_objects(storage: Stubber, config: ResolvedVideoCutConfig) -> None:
    """An unexpected backend response cannot expand selection beyond the chosen root."""
    storage.add_response(
        "list_objects_v2",
        {"IsTruncated": False, "Contents": [{"Key": "raw-old/a.mp4"}]},
        {"Bucket": "test-bucket", "Prefix": "raw/"},
    )
    config = config.model_copy(update={"input": InputConfig(root_uri="s3://test-bucket/raw")})
    with pytest.raises(ValueError, match="outside"):
        discovery.discover_items(config)


def test_failed_discovery_never_initializes_ray_or_selects_work(
    storage: Stubber, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Listing failures propagate before selecting work or starting media processing."""
    expected = {"Bucket": "test-bucket", "Prefix": "raw/"}
    storage.add_client_error("list_objects_v2", service_error_code="AccessDenied", expected_params=expected)
    root = tmp_path / "output"
    config = ResolvedVideoCutConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "video-cut",
            "input": {"root_uri": "s3://test-bucket/raw"},
            "output": {"media_root": str(root)},
        }
    )
    monkeypatch.setattr(pipeline, "ensure_ray_initialized", lambda **_: pytest.fail("unexpected Ray initialization"))
    with pytest.raises(ClientError, match="AccessDenied"):
        pipeline.run_config(config)
    assert lance.dataset(config.output.spans_lance_uri).count_rows() == 0
    assert not Path(config.output.staging_root_uri).exists()


@pytest.mark.parametrize("saved", [False, True])
def test_empty_discovery_only_runs_without_a_saved_selection(
    storage: Stubber,
    config: ResolvedVideoCutConfig,
    results: pa.Table,
    monkeypatch: pytest.MonkeyPatch,
    *,
    saved: bool,
) -> None:
    """A saved selection publishes without listing; otherwise empty discovery is a no-op."""
    assert config.input.uris is not None
    if saved:
        attempt = select(resolve_bindings(config), discovery.discover_items(config))
        stage_results(attempt, results)
    settings = config.model_dump(mode="json")
    settings["input"] = {"root_uri": "s3://test-bucket/raw"}
    config = ResolvedVideoCutConfig.resolve_data(settings)
    if not saved:
        storage.add_response(
            "list_objects_v2",
            {"IsTruncated": False, "Contents": [{"Key": "raw/readme.txt"}]},
            {"Bucket": "test-bucket", "Prefix": "raw/"},
        )
    runs = replace_ray(pipeline, monkeypatch, results=None)
    summary = pipeline.run_config(config)
    assert (summary["input_items"], summary["remaining_items"]) == ((None, None) if saved else (0, 0))
    assert summary["cleanup_complete"] is True
    assert (summary["selected_items"], summary["appended_rows"]) == ((4, 8) if saved else (0, 0))
    if saved:
        assert attempt.workspace is not None
        assert not Path(attempt.workspace.root).exists()
    else:
        assert runs.calls[0][1].attempt.workspace is None
