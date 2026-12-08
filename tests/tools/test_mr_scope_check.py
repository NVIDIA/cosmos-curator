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

"""Tests for tools/mr_scope_check.py."""

import io
import json
import subprocess
import urllib.error
import urllib.request
from email.message import Message
from http.client import IncompleteRead
from pathlib import Path

import pytest

from tools import mr_scope_check as tool

_PUBLIC_MR_ARGS = ("--target", "nvidia/main", "--title", "feat: add big")


def _git(repo: Path, *args: str) -> str:
    command = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false", *args]
    return subprocess.run(command, cwd=repo, check=True, capture_output=True, text=True).stdout.strip()  # noqa: S603


def _commit(repo: Path, files: dict[str, str]) -> str:
    for path, content in files.items():
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--no-verify", "-m", "change")
    return _git(repo, "rev-parse", "HEAD")


def _lines(count: int, prefix: str) -> str:
    return "".join(f"{prefix} {index}\n" for index in range(count))


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return an empty git repository that is also the working directory."""
    _git(tmp_path, "init", "-q")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(tool.API_KEY_ENV, "test-key")
    return tmp_path


@pytest.fixture
def over_guideline_base(repo: Path) -> str:
    """Commit a change larger than the size guideline and return the commit it builds on."""
    base = _commit(repo, {"pkg/small.py": "a = 1\n"})
    _commit(repo, {"pkg/big.py": _lines(tool.GUIDELINE_LINES + 1, "line")})
    return base


def _serve_answers(monkeypatch: pytest.MonkeyPatch, answers: object) -> list[urllib.request.Request]:
    """Serve fixed answers in place of the decision model and return the requests it receives."""
    requests: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, **_kwargs: object) -> io.BytesIO:
        requests.append(request)
        return io.BytesIO(json.dumps({"answers": answers}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return requests


def _answers(**probabilities: float) -> dict[str, dict[str, str | float]]:
    """Build a valid answer for every question, with unspecified probabilities set to zero."""
    return {name: {"type": "noul", "noul": probabilities.get(name, 0.0)} for name in tool.QUESTIONS}


def test_guideline_size_ignores_generated_files_tests_and_pure_renames(repo: Path) -> None:
    """Only reviewable non-test lines count toward the size guideline."""
    base = _commit(
        repo,
        {
            ".gitattributes": "pixi.lock linguist-generated=true\n",
            "pixi.lock": _lines(50, "old"),
            "tests/moved.py": _lines(401, "unchanged"),
            "pkg/code.py": "a = 1\n",
        },
    )
    (repo / "tests/moved.py").rename(repo / "pkg/renamed.py")
    _commit(
        repo,
        {
            "pixi.lock": _lines(80, "new"),
            "tests/test_code.py": _lines(40, "test"),
            "pkg/code.py": "a = 2\nb = 3\n",
        },
    )

    files = {file.path: file for file in tool.changed_files(base)}

    assert files["pixi.lock"].generated
    assert (files["pkg/renamed.py"].added, files["pkg/renamed.py"].deleted) == (0, 0)
    assert tool.guideline_size(list(files.values())) == (2, 3)


def test_reviewable_diff_omits_generated_files_and_bounds_long_files(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model sees generated files by name only and long files in part."""
    base = _commit(repo, {"pixi.lock": "old\n"})
    _commit(
        repo,
        {
            ".gitattributes": "pixi.lock linguist-generated\n",
            "pixi.lock": "new-lock-content\n",
            "pkg/big.py": _lines(50, "line"),
        },
    )
    monkeypatch.setattr(tool, "MAX_FILE_DIFF_LINES", 20)
    _git(repo, "config", "diff.external", "false")

    files = tool.changed_files(base)
    diff = tool.reviewable_diff(base)

    assert "new-lock-content" not in diff
    assert "\nindex " not in diff
    assert "+line 0\n" in diff
    assert "+line 49\n" not in diff
    assert "more lines of this file omitted" in diff
    assert "pixi.lock [generated, diff omitted]" in tool.build_state("feat: add big", files, diff)


def test_model_request_ignores_generated_line_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Changing only the generated-file counts leaves the serialized request identical."""
    requests = _serve_answers(monkeypatch, _answers())
    manifest = tool.FileChange("pixi.toml", 1, 1, generated=False)
    for added, deleted in ((10, 8), (11, 9)):
        lockfile = tool.FileChange("pixi.lock", added, deleted, generated=True)
        state = tool.build_state("Update dependencies", [manifest, lockfile], '-example = "1"\n+example = "2"\n')
        tool.ask(state, "test-key")

    first, second = requests
    assert first.data == second.data


def test_main_scores_ci_only_changes_since_the_target_merge_base(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A split trigger flags the checked-out changes, CI configuration included."""
    base = _commit(repo, {"README.md": "Example\n"})
    target = _commit(repo, {"target-only.py": "target_change = True\n"})
    _git(repo, "update-ref", "refs/remotes/origin/nvidia/main", target)
    _git(repo, "checkout", "-q", "--detach", base)
    _commit(
        repo,
        {".gitlab-ci.yml": "include: .gitlab/jobs.yml\n", ".gitlab/jobs.yml": _lines(tool.GUIDELINE_LINES, "# job")},
    )
    requests = _serve_answers(monkeypatch, _answers(bundles_independent_outcomes=0.95))

    assert tool.main([*_PUBLIC_MR_ARGS]) == 1

    output = capsys.readouterr().out
    assert "0.95  bundles_independent_outcomes  <- flagged" in output
    assert tool.QUESTIONS["bundles_independent_outcomes"].advice in output
    body = json.loads(requests[0].data)
    assert body["model"] == tool.DECISIONS_MODEL
    assert set(body["questions"]) == set(tool.QUESTIONS)
    assert "Merge request title: feat: add big" in body["state"]
    assert ".gitlab-ci.yml +1 -0" in body["state"]
    assert f".gitlab/jobs.yml +{tool.GUIDELINE_LINES} -0" in body["state"]
    assert "+include: .gitlab/jobs.yml\n" in body["state"]
    assert "+# job 0\n" in body["state"]
    assert "target-only.py" not in body["state"]
    assert requests[0].get_header("Authorization") == "Bearer test-key"


def test_main_skips_other_targets_even_with_an_explicit_base(
    over_guideline_base: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A key and an oversized diff are insufficient to submit changes targeting another branch."""
    requests = _serve_answers(monkeypatch, _answers(bundles_independent_outcomes=0.95))
    assert tool.main(["--target", "other-branch", "--title", "feat: add big", "--base", over_guideline_base]) == 0
    assert not requests
    assert "only merge requests targeting nvidia/main" in capsys.readouterr().out


def test_main_does_not_ask_the_model_within_the_guideline(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A small diff passes without sending anything to the model."""
    base = _commit(repo, {"pkg/small.py": "a = 1\n"})
    _commit(repo, {"pkg/small.py": "a = 2\n"})
    requests = _serve_answers(monkeypatch, _answers(bundles_independent_outcomes=0.95))

    assert tool.main([*_PUBLIC_MR_ARGS, "--base", base]) == 0

    assert not requests
    assert "Within the guideline" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        pytest.param(
            urllib.error.URLError("connection refused"),
            "URLError: <urlopen error connection refused>",
            id="connection-refused",
        ),
        pytest.param(IncompleteRead(b'{"answers":', 10), "IncompleteRead", id="truncated-response"),
        pytest.param(
            urllib.error.HTTPError(
                tool.DECISIONS_URL,
                400,
                "Bad Request",
                Message(),
                io.BytesIO(b'{"error": "bad model"}\n'),
            ),
            'HTTPError: HTTP Error 400: Bad Request - {"error": "bad model"}',
            id="http-error-with-body",
        ),
    ],
)
def test_main_skips_when_the_model_request_fails(
    error: Exception,
    expected: str,
    over_guideline_base: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Transport, HTTP, and read failures skip so a warning always means a split is advised."""

    def fail(_request: urllib.request.Request, **_kwargs: object) -> io.BytesIO:
        raise error

    monkeypatch.setattr(urllib.request, "urlopen", fail)

    assert tool.main([*_PUBLIC_MR_ARGS, "--base", over_guideline_base]) == 0
    assert f"Skipped: the decision model is unavailable ({expected}" in capsys.readouterr().out


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param({"type": "noul"}, id="missing-probability"),
        pytest.param({"type": "noul", "noul": None}, id="null-probability"),
        pytest.param({"type": "noul", "noul": True}, id="bool-probability"),
        pytest.param({"type": "noul", "noul": float("nan")}, id="nan-probability"),
        pytest.param({"type": "noul", "noul": 2}, id="probability-above-one"),
        pytest.param({"type": "unknown"}, id="unexpected-answer-type"),
        pytest.param({"type": "refusal"}, id="refusal"),
        pytest.param(None, id="no-answer"),
    ],
)
def test_parse_answers_rejects_an_unusable_answer(answer: object) -> None:
    """Each answer must contain a valid probability."""
    with pytest.raises(tool.DecisionsUnavailableError, match="no usable answer for has_unrelated_cleanup"):
        tool._parse_answers({"answers": _answers() | {"has_unrelated_cleanup": answer}})


def test_main_skips_when_a_question_is_refused(
    over_guideline_base: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A refused question skips even when another question would trigger a warning."""
    answers = _answers(bundles_independent_outcomes=0.95) | {"has_unrelated_cleanup": {"type": "refusal"}}
    _serve_answers(monkeypatch, answers)

    assert tool.main([*_PUBLIC_MR_ARGS, "--base", over_guideline_base]) == 0
    output = capsys.readouterr().out
    assert "Skipped: the decision model is unavailable (no usable answer for has_unrelated_cleanup)." in output


def test_parse_answers_rejects_a_response_without_an_answers_mapping() -> None:
    """A response whose answers are not keyed by question is unusable."""
    with pytest.raises(tool.DecisionsUnavailableError):
        tool._parse_answers({"answers": ["bundles_independent_outcomes"]})


def test_main_trims_the_key_and_skips_without_one(
    over_guideline_base: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whitespace around the key is trimmed, and a missing key skips without calling the model."""
    requests = _serve_answers(monkeypatch, _answers(bundles_independent_outcomes=0.1))
    monkeypatch.setenv(tool.API_KEY_ENV, "trimmed-key\n")
    assert tool.main([*_PUBLIC_MR_ARGS, "--base", over_guideline_base]) == 0
    assert requests[0].get_header("Authorization") == "Bearer trimmed-key"

    monkeypatch.delenv(tool.API_KEY_ENV)
    assert tool.main([*_PUBLIC_MR_ARGS, "--base", over_guideline_base]) == 0
    assert len(requests) == 1
    assert f"Skipped: {tool.API_KEY_ENV} is not set." in capsys.readouterr().out


@pytest.mark.usefixtures("repo")
def test_main_skips_with_git_stderr_when_git_fails(capsys: pytest.CaptureFixture[str]) -> None:
    """Git errors produce a diagnosable skip instead of a warning exit code."""
    assert tool.main([*_PUBLIC_MR_ARGS, "--base", "0000000000000000000000000000000000000000"]) == 0
    output = capsys.readouterr().out
    assert "Skipped: git failed (" in output
    assert "fatal:" in output

    assert tool.main([*_PUBLIC_MR_ARGS]) == 0
    assert "Skipped: git failed (" in capsys.readouterr().out


def test_flagged_questions_flags_only_at_the_threshold() -> None:
    """A question is flagged once its probability reaches the trigger threshold."""
    probabilities = {"has_unrelated_cleanup": tool.TRIGGER_THRESHOLD, "bundles_independent_outcomes": 0.5}
    assert tool.flagged_questions(dict.fromkeys(tool.QUESTIONS, 0.0) | probabilities) == ["has_unrelated_cleanup"]
