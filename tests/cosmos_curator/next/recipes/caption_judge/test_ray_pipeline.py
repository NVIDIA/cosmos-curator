# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU Ray Data and Lance integration tests for ``caption-judge``, including fresh-cluster recovery."""

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import lance
import pyarrow as pa
import pytest
import yaml

from cosmos_curator.core.utils import environment
from cosmos_curator.next.recipes.caption_judge import judge as judge_module
from cosmos_curator.next.recipes.caption_judge import pipeline
from cosmos_curator.next.recipes.caption_judge.config import ResolvedCaptionJudgeConfig
from tests.cosmos_curator.next.append.fresh_cluster import assert_fresh_cluster_resume, checkpoint_first_item
from tests.cosmos_curator.next.fresh_driver import run_in_fresh_driver
from tests.cosmos_curator.next.recipes.caption_judge.conftest import (
    CLIP_TABLE_SCHEMA,
    RECIPE,
    make_caption_meta,
    make_config,
    write_sample_clip_table,
)


def _start_stub_judge_server(
    bytes_to_clip_id: dict[str, str],
    *,
    seen_log_path: Path,
    clip_behaviors: dict[str, str] | None = None,
) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    """Start a threaded local OpenAI-compatible stub judge server for CPU integration tests."""
    lock = threading.Lock()
    behaviors = clip_behaviors or {}

    class _StubJudgeHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.headers.get("Authorization") == "Bearer judge-integration-secret"
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            assert body["model"] == "example/judge-vlm"
            assert body["reasoning_effort"] == "medium"
            video_url = body["messages"][0]["content"][0]["video_url"]["url"]
            prompt_text = body["messages"][0]["content"][1]["text"]
            assert video_url.startswith("data:video/mp4;base64,")
            assert "Caption A:" in prompt_text
            assert "Caption B:" in prompt_text
            clip_id = bytes_to_clip_id[video_url.removeprefix("data:video/mp4;base64,")]
            with lock, seen_log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(clip_id) + "\n")

            mode = behaviors.get(clip_id, "prefer_a")
            if mode == "http_413":
                self.send_response(413)
                self.end_headers()
                return
            if mode == "invalid_json":
                content = "I think Caption A is slightly better without JSON."
            else:
                winner = "b" if mode == "prefer_b" else ("tie" if mode == "tie" else "a")
                content = json.dumps(
                    {
                        "winner": winner,
                        "confidence": 0.88,
                        "reason": f"Stub verdict {winner} for {clip_id}.",
                        "a_errors": [] if winner == "a" else [f"a-issue-{clip_id}"],
                        "b_errors": [] if winner == "b" else [f"b-issue-{clip_id}"],
                    }
                )
            resp = {
                "model": "example/judge-vlm-stub",
                "choices": [{"finish_reason": "stop", "message": {"content": content}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 55},
            }
            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubJudgeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, thread, f"http://{host}:{port}/v1"


def _write_endpoint_config(path: Path, *, base_url: str) -> Path:
    payload = {"endpoints": {"default": {"base_url": base_url, "api_key": "judge-integration-secret"}}}
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def _load_bytes_index(clips_lance_uri: str) -> dict[str, str]:
    ds = lance.dataset(clips_lance_uri)
    mapping: dict[str, str] = {}
    for row in ds.to_table(columns=["clip_id", "clip_uri"]).to_pylist():
        uri = row["clip_uri"]
        if isinstance(uri, str) and Path(uri).is_file():
            mapping[base64.b64encode(Path(uri).read_bytes()).decode("ascii")] = str(row["clip_id"])
    return mapping


def _recording_fetch_actor(log_path: Path) -> type[judge_module.FetchJudgeMediaActor]:
    class _RecordingFetchActor(judge_module.FetchJudgeMediaActor):
        def fetch_row(self, row: dict[str, Any]) -> dict[str, Any]:
            if row["pre_judge_status"] == "judge_candidate":
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(str(row["clip_id"])) + "\n")
            return super().fetch_row(row)

    return _RecordingFetchActor


def _run_fresh_cluster_phase(phase: str, config_json: str, base_url: str, log_dir_str: str) -> None:
    config = ResolvedCaptionJudgeConfig.model_validate_json(config_json)
    log_dir = Path(log_dir_str)
    fetch_log = log_dir / "fetch.jsonl"
    judge_log = log_dir / "judge.jsonl"
    cfg_file = _write_endpoint_config(log_dir / "cosmos_curator.yaml", base_url=base_url)

    def _work_logs() -> dict[str, list[str]]:
        return {
            "fetch": [json.loads(line) for line in fetch_log.read_text().splitlines()] if fetch_log.exists() else [],
            "judge": [json.loads(line) for line in judge_log.read_text().splitlines()] if judge_log.exists() else [],
        }

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, str(cfg_file))
        monkeypatch.setattr(judge_module, "FetchJudgeMediaActor", _recording_fetch_actor(fetch_log))
        if phase == "checkpoint":
            checkpoint_first_item(RECIPE, config, process=pipeline.process_items, num_cpus=4)
        else:
            summary = assert_fresh_cluster_resume(
                RECIPE,
                config,
                process=pipeline.process_items,
                work_logs=_work_logs,
                num_cpus=4,
                expected_work={"fetch": ["clip-00", "clip-01"], "judge": ["clip-00", "clip-01"]},
            )
            assert summary["status_counts"] == {"input_terminal_error": 1, "judged": 2, "unchanged": 1}
            assert sum(summary["winner_counts"].values()) == 2


@pytest.mark.integration
def test_checkpoint_resume_on_fresh_cluster(tmp_path: Path) -> None:
    """Real CPU Ray Data + Lance + HTTP stub run resumes across fresh clusters without re-judging."""
    clips_uri = write_sample_clip_table(tmp_path / "input")
    config = make_config(tmp_path, clips_uri=clips_uri)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    bytes_map = _load_bytes_index(str(clips_uri))
    server, thread, base_url = _start_stub_judge_server(
        bytes_map,
        seen_log_path=log_dir / "judge.jsonl",
        clip_behaviors={"clip-00": "prefer_b", "clip-01": "prefer_a"},
    )
    try:
        target = "tests.cosmos_curator.next.recipes.caption_judge.test_ray_pipeline:_run_fresh_cluster_phase"
        run_in_fresh_driver(target, "checkpoint", config.model_dump_json(), base_url, str(log_dir))
        run_in_fresh_driver(target, "resume", config.model_dump_json(), base_url, str(log_dir))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    published = lance.dataset(config.output.judgments_lance_uri)
    rows = {row["clip_id"]: row for row in published.to_table().to_pylist()}
    assert set(rows) == {"clip-00", "clip-01", "clip-02", "clip-03"}
    assert rows["clip-00"]["status"] == "judged"
    assert rows["clip-00"]["judge_response_model_id"] == "example/judge-vlm-stub"
    assert rows["clip-01"]["status"] == "judged"
    assert rows["clip-02"]["status"] == "unchanged"
    assert rows["clip-03"]["status"] == "input_terminal_error"
    assert rows["clip-03"]["error_type"] == "InputCaptionError"


def _run_mixed_failures(config_json: str, cfg_file_str: str) -> None:
    config = ResolvedCaptionJudgeConfig.model_validate_json(config_json)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv(environment.COSMOS_CURATOR_CONFIG_FILE_ENV_VAR, cfg_file_str)
        summary = pipeline.run_config(config)
    assert summary["appended_rows"] == 6
    assert summary["errors"] == 4
    assert summary["status_counts"] == {
        "input_terminal_error": 1,
        "judge_failed": 1,
        "judge_invalid_response": 1,
        "judged": 1,
        "media_error": 1,
        "unchanged": 1,
    }
    assert summary["winner_counts"] == {"tie": 1}


@pytest.mark.integration
def test_mixed_item_failures_publish_structured_outcomes(tmp_path: Path) -> None:
    """End-to-end Ray run records media, HTTP 413, invalid JSON, and input errors as terminal Lance rows."""
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    present_ids = ("c-ok", "c-413", "c-badjson", "c-same", "c-inerr")
    paths: dict[str, tuple[str, int]] = {}
    for cid in present_ids:
        payload = f"mp4-{cid}".encode("ascii")
        p = media_dir / f"{cid}.mp4"
        p.write_bytes(payload)
        paths[cid] = (str(p), len(payload))

    rows = [
        {
            "clip_id": "c-ok",
            "clip_uri": paths["c-ok"][0],
            "clip_size_bytes": paths["c-ok"][1],
            "caption_baseline_v1": "cap a",
            "caption_baseline_v1_metadata": make_caption_meta(),
            "caption_candidate_v1": "cap b",
            "caption_candidate_v1_metadata": make_caption_meta(),
        },
        {
            "clip_id": "c-413",
            "clip_uri": paths["c-413"][0],
            "clip_size_bytes": paths["c-413"][1],
            "caption_baseline_v1": "cap a",
            "caption_baseline_v1_metadata": make_caption_meta(),
            "caption_candidate_v1": "cap b",
            "caption_candidate_v1_metadata": make_caption_meta(),
        },
        {
            "clip_id": "c-badjson",
            "clip_uri": paths["c-badjson"][0],
            "clip_size_bytes": paths["c-badjson"][1],
            "caption_baseline_v1": "cap a",
            "caption_baseline_v1_metadata": make_caption_meta(),
            "caption_candidate_v1": "cap b",
            "caption_candidate_v1_metadata": make_caption_meta(),
        },
        {
            "clip_id": "c-missing-media",
            "clip_uri": str(media_dir / "gone.mp4"),
            "clip_size_bytes": 42,
            "caption_baseline_v1": "cap a",
            "caption_baseline_v1_metadata": make_caption_meta(),
            "caption_candidate_v1": "cap b",
            "caption_candidate_v1_metadata": make_caption_meta(),
        },
        {
            "clip_id": "c-same",
            "clip_uri": paths["c-same"][0],
            "clip_size_bytes": paths["c-same"][1],
            "caption_baseline_v1": "identical",
            "caption_baseline_v1_metadata": make_caption_meta(),
            "caption_candidate_v1": "identical",
            "caption_candidate_v1_metadata": make_caption_meta(),
        },
        {
            "clip_id": "c-inerr",
            "clip_uri": paths["c-inerr"][0],
            "clip_size_bytes": paths["c-inerr"][1],
            "caption_baseline_v1": None,
            "caption_baseline_v1_metadata": make_caption_meta(
                status="error", error_type="ItemMediaError", error_message="bad clip"
            ),
            "caption_candidate_v1": "cap b",
            "caption_candidate_v1_metadata": make_caption_meta(),
        },
    ]
    clips_uri = tmp_path / "clips.lance"
    lance.write_dataset(pa.Table.from_pylist(rows, schema=CLIP_TABLE_SCHEMA), str(clips_uri))
    config = make_config(tmp_path, clips_uri=clips_uri)
    bytes_map = _load_bytes_index(str(clips_uri))
    server, thread, base_url = _start_stub_judge_server(
        bytes_map,
        seen_log_path=tmp_path / "seen.jsonl",
        clip_behaviors={"c-ok": "tie", "c-413": "http_413", "c-badjson": "invalid_json"},
    )
    cfg_file = _write_endpoint_config(tmp_path / "cosmos_curator.yaml", base_url=base_url)
    try:
        run_in_fresh_driver(
            "tests.cosmos_curator.next.recipes.caption_judge.test_ray_pipeline:_run_mixed_failures",
            config.model_dump_json(),
            str(cfg_file),
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    published = {row["clip_id"]: row for row in lance.dataset(config.output.judgments_lance_uri).to_table().to_pylist()}
    assert published["c-ok"]["winner"] == "tie"
    assert published["c-413"]["status"] == "judge_failed"
    assert published["c-413"]["error_type"] == "PayloadTooLargeError"
    assert published["c-badjson"]["status"] == "judge_invalid_response"
    assert "without JSON" in published["c-badjson"]["raw_judge_response"]
    assert published["c-missing-media"]["status"] == "media_error"
    assert published["c-missing-media"]["error_type"] == "MediaObjectError"
    assert published["c-same"]["status"] == "unchanged"
    assert published["c-inerr"]["status"] == "input_terminal_error"
    # Verify credentials and endpoint URL never leaked into durable Lance rows.
    dumped = json.dumps(published)
    assert "judge-integration-secret" not in dumped
    assert "127.0.0.1" not in dumped
