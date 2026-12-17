# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the actual Ray checkpoint/publication plan with a CPU stand-in for vLLM."""

import base64
import json
from pathlib import Path
from typing import Any

import lance
import pyarrow as pa
import pytest
import ray
import yaml

from cosmos_curator.core.utils import environment
from cosmos_curator.next.enrichment.execution import ProcessingScope
from cosmos_curator.next.recipes.video_caption import endpoint, inference, pipeline
from cosmos_curator.next.recipes.video_caption.config import EndpointCaptionModelConfig, ResolvedVideoCaptionConfig
from cosmos_curator.next.recipes.video_caption.contracts import resolve_endpoint_spec, resolve_model_spec
from cosmos_curator.next.recipes.video_caption.inference import MediaColumns, fetch_media_batch
from tests.cosmos_curator.next.enrichment.fresh_cluster import assert_fresh_cluster_resume
from tests.cosmos_curator.next.fresh_driver import run_in_fresh_driver
from tests.cosmos_curator.next.recipes.video_caption.conftest import RECIPE, write_clips


def _log(row: dict[str, Any], name: str) -> None:
    with (Path(row["clip_uri"]).parent.parent / name).open("a") as log:
        log.write(json.dumps(row["clip_id"]) + "\n")


def recording_fetch(batch: pa.Table, *, media: MediaColumns, storage_profile: str, attempts: int) -> pa.Table:
    """Record actual media reads to prove checkpoint filtering happens before download."""
    assert ray.get_runtime_context().get_assigned_resources()[environment.CURATOR_IO_RESOURCE_NAME] == 1
    for row in batch.to_pylist():
        _log(row, "downloads.jsonl")
    return fetch_media_batch(batch, media=media, storage_profile=storage_profile, attempts=attempts)


def _fake_generation(row: dict[str, Any]) -> dict[str, Any]:
    """Return Ray LLM's output shape: a bypassed download error, or postprocessed caption values."""
    _log(row, "inference.jsonl")
    identity = {name: row[name] for name in ("fragment_id", "row_offset", "clip_id")}
    if row["download_error_type"] is not None:
        return identity | {
            "download_error_type": row["download_error_type"],
            "__inference_error__": f"{row['download_error_type']}: {row['download_error_message']}",
        }
    assert row["video_data_url"].startswith("data:video/mp4;base64,")
    return identity | {
        "download_error_type": None,
        "__inference_error__": "",
        "caption_text": f"caption for {row['clip_id']}",
        "prompt_token_count": 4,
        "generated_token_count": 8,
    }


class CpuCaptioner:
    """Stand in for the vLLM processor while keeping its row contract."""

    def __call__(self, dataset: ray.data.Dataset) -> ray.data.Dataset:
        """Caption every fetched clip that has media."""
        return dataset.map(_fake_generation)


def assert_resume(config_json: str) -> None:
    """Resume on a fresh cluster after durable results, including a clip whose media disappeared."""
    config = ResolvedVideoCaptionConfig.model_validate_json(config_json)
    spec = resolve_model_spec(config.model.name)
    write_clips(config)
    root = Path(config.input.media_root)

    def remove_unfinished_clip() -> None:
        # One unfinished clip disappears: it still needs a terminal row and checkpoint.
        clips = lance.dataset(config.input.clips_lance_uri)
        Path(clips.get_fragment(1).to_table(columns=["clip_uri"]).column(0)[-1].as_py()).unlink()

    def work_logs() -> dict[str, list[str]]:
        return {
            name: [json.loads(line) for line in (root / name).read_text().splitlines()]
            for name in ("downloads.jsonl", "inference.jsonl")
        }

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(inference, "fetch_media_batch", recording_fetch)
        monkeypatch.setattr(inference, "_build_llm_processor", lambda *_args, **_kwargs: CpuCaptioner())
        monkeypatch.setattr(pipeline, "validate_model_directory", lambda _spec: root)
        summary = assert_fresh_cluster_resume(
            RECIPE,
            config,
            process=lambda processing, resolved: pipeline.caption_clips(processing, resolved, spec),
            work_logs=work_logs,
            num_cpus=4,
            before_resume=remove_unfinished_clip,
        )
    published = lance.dataset(config.input.clips_lance_uri)
    assert summary["clips_lance_version"] == published.version
    captions = published.to_table(columns=[spec.caption_field_name, spec.metadata_field_name])
    statuses = [metadata["status"] for metadata in captions.column(1).to_pylist()]
    assert sorted(statuses) == ["error", "success", "success", "success"]
    assert captions.column(0).null_count == 1


@pytest.mark.integration
def test_checkpoint_resume_on_fresh_cluster(config: ResolvedVideoCaptionConfig) -> None:
    """Exercise IO-limited media fetches, the inference stand-in, and checkpoint recovery."""
    run_in_fresh_driver(
        "tests.cosmos_curator.next.recipes.video_caption.test_ray_pipeline:assert_resume", config.model_dump_json()
    )


def _start_stub_endpoint_server(
    bytes_to_clip_id: dict[str, str],
    *,
    truncated_id: str,
    http_seen: list[tuple[str, str]],
) -> tuple[Any, Any, str]:
    """Start a threaded local OpenAI-compatible stub server for integration testing."""
    import threading  # noqa: PLC0415
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: PLC0415

    lock = threading.Lock()

    class _StubHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.headers.get("Authorization") == "Bearer integration-secret"
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            video_url = body["messages"][0]["content"][0]["video_url"]["url"]
            assert video_url.startswith("data:video/mp4;base64,")
            clip_id = bytes_to_clip_id[video_url.removeprefix("data:video/mp4;base64,")]
            with lock:
                http_seen.append((self.path, clip_id))
            finish_reason = "length" if clip_id == truncated_id else "stop"
            prefix = "truncated" if clip_id == truncated_id else "caption"
            resp = {
                "model": "example/nim-vlm-rev",
                "choices": [{"finish_reason": finish_reason, "message": {"content": f"{prefix} {clip_id}"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 256 if finish_reason == "length" else 12},
            }
            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, thread, f"http://{host}:{port}/v1"


def assert_endpoint_resume(config_json: str) -> None:
    """Resume endpoint captioning on fresh CPU-only Ray clusters against a real local HTTP server."""
    from tests.cosmos_curator.next.recipes.video_caption.test_conformance import ENDPOINT_RECIPE  # noqa: PLC0415

    config = ResolvedVideoCaptionConfig.model_validate_json(config_json)
    assert isinstance(config.model, EndpointCaptionModelConfig)
    spec = resolve_endpoint_spec(config.model)
    write_clips(config)
    root = Path(config.input.media_root)

    clips = lance.dataset(config.input.clips_lance_uri)
    clip_rows_table = clips.to_table(columns=["clip_id", "clip_uri", "clip_size_bytes"]).to_pylist()
    bytes_to_clip_id: dict[str, str] = {}
    for index, row in enumerate(clip_rows_table):
        clip_id = str(row["clip_id"])
        clip_bytes = f"c{index:02d}".encode("ascii")
        Path(row["clip_uri"]).write_bytes(clip_bytes)
        bytes_to_clip_id[base64.b64encode(clip_bytes).decode("ascii")] = clip_id

    http_seen: list[tuple[str, str]] = []
    server, thread, base_url = _start_stub_endpoint_server(
        bytes_to_clip_id,
        truncated_id=str(clip_rows_table[0]["clip_id"]),
        http_seen=http_seen,
    )

    def write_profiles(filename: str, url: str) -> Path:
        path = root / filename
        profile = {"base_url": url, "api_key": "integration-secret"}
        path.write_text(yaml.safe_dump({"endpoints": {"default": profile, "default_alt": profile}}), encoding="utf-8")
        return path

    # Start Ray with a valid but stale destination, then change the driver's config after initialization.
    startup_cfg = write_profiles("startup.yaml", f"{base_url}/stale")
    runtime_cfg = write_profiles("cosmos_curator.yaml", base_url)

    def process(processing: ProcessingScope, resolved: ResolvedVideoCaptionConfig) -> None:
        monkeypatch.setenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, str(runtime_cfg))
        pipeline.caption_clips_via_endpoint(processing, resolved, spec)

    def remove_unfinished_clip() -> None:
        ds = lance.dataset(config.input.clips_lance_uri)
        Path(ds.get_fragment(1).to_table(columns=["clip_uri"]).column(0)[-1].as_py()).unlink()

    def work_logs() -> dict[str, list[str]]:
        return {
            "downloads.jsonl": [json.loads(line) for line in (root / "downloads.jsonl").read_text().splitlines()],
        }

    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(endpoint, "fetch_media_batch", recording_fetch)
            monkeypatch.setenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, str(startup_cfg))
            summary = assert_fresh_cluster_resume(
                ENDPOINT_RECIPE,
                config,
                process=process,
                work_logs=work_logs,
                num_cpus=4,
                num_gpus=0,
                before_resume=remove_unfinished_clip,
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    published = lance.dataset(config.input.clips_lance_uri)
    assert summary["clips_lance_version"] == published.version
    assert len(http_seen) == 3
    assert {path for path, _ in http_seen} == {"/v1/chat/completions"}, http_seen
    assert len({clip_id for _, clip_id in http_seen}) == 3
    captions = published.to_table(columns=[spec.caption_field_name, spec.metadata_field_name])
    statuses = [metadata["status"] for metadata in captions.column(1).to_pylist()]
    assert sorted(statuses) == ["error", "success", "success", "truncated"]
    assert captions.column(0).null_count == 1


@pytest.mark.integration
def test_endpoint_checkpoint_resume_on_fresh_cluster(tmp_path: Path) -> None:
    """Exercise CPU-only endpoint captioning, real HTTP calls, and fresh-cluster checkpoint recovery."""
    endpoint_config = ResolvedVideoCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "video-caption",
            "backend": "endpoint",
            "input": {"media_root": str(tmp_path / "media")},
            "model": {
                "name": "example/nim-vlm",
                "sampling": {"max_tokens": 256, "reasoning_effort": "none"},
            },
            "execution": {
                "endpoint_profile": "default",
                "rows_per_checkpoint": 1,
                "lance_read_batch_size": 2,
                "media_batch_size": 1,
                "media_attempts": 1,
                "inference_batch_size": 2,
                "max_concurrent_requests": 2,
                "publication_memory_gib": 0.25,
            },
        }
    )
    run_in_fresh_driver(
        "tests.cosmos_curator.next.recipes.video_caption.test_ray_pipeline:assert_endpoint_resume",
        endpoint_config.model_dump_json(),
    )
