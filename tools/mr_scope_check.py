# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001, T201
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

"""Advise splitting a merge request that bundles separable work.

Exits 1 when the diff exceeds the AGENTS.md size guideline and a decision model judges it splittable. CI runs this
as an allowed-to-fail job, so the result is a warning. Every other outcome exits 0, including an unreachable model,
so that a warning always means a split is worth considering.

The default base is the merge base of the source and target branches. To reproduce a merged-results CI job, check out
its merge commit (`CI_COMMIT_SHA`) and rerun with the same MR title and `--base` set to its
`CI_MERGE_REQUEST_TARGET_BRANCH_SHA`.
"""

import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.client import HTTPException
from typing import NoReturn

DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
DECISIONS_MODEL = "openai/gpt-6-luna-decisions"
API_KEY_ENV = "OPENROUTER_API_KEY"
PUBLIC_TARGET_BRANCH = "nvidia/main"
GENERATED_ATTRS = ("linguist-generated", "linguist-generated=true")

# AGENTS.md asks authors to propose a split above this size, counted outside tests and generated files.
GUIDELINE_FILES = 10
GUIDELINE_LINES = 400

# Bounds on one request. The changed-file list in the request always covers the whole diff.
MAX_FILE_DIFF_LINES = 600
MAX_DIFF_CHARS = 400_000

# At 0.8, a replay of 946 nvidia/main commits warned on 101 of the 255 over the size guideline.
# Scores near the threshold can move with the title or diff. Re-score history when changing a question.
TRIGGER_THRESHOLD = 0.8


@dataclass(frozen=True)
class Question:
    """A yes/no question for the decision model, answered as the probability of yes."""

    instructions: str
    yes: str
    no: str
    advice: str


QUESTIONS = {
    "bundles_independent_outcomes": Question(
        instructions=(
            "Does the diff deliver an additional, independently useful feature, fix or policy change alongside "
            "its primary outcome?"
        ),
        yes=(
            "The diff addresses two distinct needs. A reviewer could name the benefit of each and land one with "
            "working callers while deferring the other. Two separate fixes in the same subsystem can qualify."
        ),
        no=(
            "The changes are parts of one feature, migration or required upgrade, including its inputs, outputs, "
            "validation, caller updates and docs. Splitting them would add an intermediate step without delivering "
            "a second improvement."
        ),
        advice="it appears to bundle outcomes that could each be reviewed and merged on their own",
    ),
    "refactor_obscures_behavior_change": Question(
        instructions=(
            "Does this merge request mix a behavior change with enough behavior-preserving restructuring that a "
            "reviewer would struggle to pick out what changes behavior?"
        ),
        yes=(
            "Substantial renames, moves or extractions of existing code occur alongside a distinct change to "
            "runtime behavior. A reviewer could describe the behavior-preserving prep MR and the remaining "
            "functional change separately."
        ),
        no=(
            "An equivalent move or rename includes its import and caller updates. New code implementing the feature, "
            "generated output and routine tool-driven edits alone do not obscure a separate behavior change."
        ),
        advice="a behavior-preserving prep MR appears to make a separate behavior change easier to review",
    ),
    "has_unrelated_cleanup": Question(
        instructions=(
            "Can you point to a substantive, separately motivated edit that could be left out while the main "
            "change would still work, pass its checks and be fully documented?"
        ),
        yes=(
            "The diff shows a specific side edit worth reviewing on its own, such as changing an unrelated workflow, "
            "rewriting unrelated guidance, or migrating an optional consumer. Its separate purpose is visible in "
            "the changed code or text."
        ),
        no=(
            "Regenerated lockfiles, required caller migrations, compatibility fixes, lint fixes from a tool upgrade, "
            "and matching tests or docs follow the main change. An incidental line or the size of a diff is "
            "insufficient evidence of separate work."
        ),
        advice="it appears to include cleanup or a migration that could be deferred while the main change ships",
    ),
}


@dataclass(frozen=True)
class FileChange:
    """One changed file from git diff --numstat."""

    path: str
    added: int
    deleted: int
    generated: bool


class DecisionsUnavailableError(Exception):
    """The decision model could not be reached or returned an unusable response."""


def _git(*args: str) -> str:
    return subprocess.check_output(  # noqa: S603
        ["git", *args],  # noqa: S607
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
    )


def changed_files(base: str) -> list[FileChange]:
    """List the changes from base to HEAD, with a pure rename counting as zero lines."""
    # Skip rename detection when only querying generated paths; count lines with rename detection on the full diff.
    generated_pathspecs = tuple(f":(top,attr:{attr})" for attr in GENERATED_ATTRS)
    paths = _git("diff", "--name-only", "-z", "--no-renames", base, "HEAD", "--", *generated_pathspecs)
    generated_paths = set(paths.split("\0"))
    fields = iter(_git("diff", "--numstat", "-z", "-M", base, "HEAD", "--").split("\0"))
    files = []
    while record := next(fields, ""):
        added, deleted, path = record.split("\t", 2)
        if not path:
            # A rename leaves the path empty and follows with the old and new paths as separate fields.
            next(fields)
            path = next(fields)
        if added == "-":  # Git reports "-" for both line counts of a binary file.
            added = deleted = "0"
        files.append(FileChange(path, int(added), int(deleted), path in generated_paths))
    return files


def guideline_size(files: list[FileChange]) -> tuple[int, int]:
    """Return the file and changed-line counts that AGENTS.md compares against its size guideline."""
    counted = [file for file in files if not file.generated and not file.path.startswith("tests/")]
    return len(counted), sum(file.added + file.deleted for file in counted)


def reviewable_diff(base: str) -> str:
    """Return the bounded diff from base to HEAD, omitting generated files and deleted-file bodies."""
    diff = _git(
        "diff",
        "--no-ext-diff",
        "--no-color",
        "-M",
        "--irreversible-delete",
        base,
        "HEAD",
        "--",
        ":(top)",
        *(f":(top,exclude,attr:{attr})" for attr in GENERATED_ATTRS),
    )
    parts = []
    for file_diff in re.split(r"(?m)^(?=diff --git )", diff):
        # Object-hash abbreviations grow with clone depth, and scores shift with any change to the request.
        lines = [line for line in file_diff.splitlines(keepends=True) if not line.startswith("index ")]
        if len(lines) > MAX_FILE_DIFF_LINES:
            omitted = len(lines) - MAX_FILE_DIFF_LINES
            lines = [*lines[:MAX_FILE_DIFF_LINES], f"[... {omitted} more lines of this file omitted]\n"]
        parts.append("".join(lines))
    bounded = "".join(parts)
    if len(bounded) > MAX_DIFF_CHARS:
        bounded = bounded[:MAX_DIFF_CHARS] + "\n[... rest of the diff omitted]\n"
    return bounded


def build_state(title: str, files: list[FileChange], diff: str) -> str:
    """Assemble the evidence that every question is answered against."""
    listing = "\n".join(
        f"  {file.path} " + ("[generated, diff omitted]" if file.generated else f"+{file.added} -{file.deleted}")
        for file in files
    )
    return f"Merge request title: {title}\n\nChanged files:\n{listing}\n\nDiff:\n{diff}"


def _unavailable(reason: str) -> NoReturn:
    raise DecisionsUnavailableError(reason)


def _parse_answers(payload: object) -> dict[str, float]:
    if not isinstance(payload, dict) or not isinstance(payload.get("answers"), dict):
        _unavailable("response missing answers mapping")
    probabilities: dict[str, float] = {}
    for name in QUESTIONS:
        match payload["answers"].get(name):
            # The range check also rejects NaN, and matching exact types rejects bool.
            case {"type": "noul", "noul": value} if type(value) in (int, float) and 0 <= value <= 1:
                probabilities[name] = float(value)
            case _:  # Includes a refusal: every score is needed to decide.
                _unavailable(f"no usable answer for {name}")
    return probabilities


def ask(state: str, api_key: str) -> dict[str, float]:
    """Return the probability of yes for every question, or raise if any answer is unusable."""
    body = {
        "model": DECISIONS_MODEL,
        "state": state,
        "questions": {
            name: {
                "type": "noul",
                "instructions": question.instructions,
                "criteria": {"true": question.yes, "false": question.no},
            }
            for name, question in QUESTIONS.items()
        },
    }
    request = urllib.request.Request(  # noqa: S310
        DECISIONS_URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
            payload: object = json.load(response)
    except urllib.error.HTTPError as error:
        detail = ""
        with contextlib.suppress(OSError, HTTPException), error:
            detail = " ".join(error.read(200).decode("utf-8", errors="replace").split())
        reason = f"{type(error).__name__}: {error}" + (f" - {detail}" if detail else "")
        raise DecisionsUnavailableError(reason) from error
    except (OSError, HTTPException, ValueError) as error:
        reason = f"{type(error).__name__}: {error}"
        raise DecisionsUnavailableError(reason) from error
    return _parse_answers(payload)


def flagged_questions(probabilities: dict[str, float]) -> list[str]:
    """Return the questions whose probability of yes reaches the trigger threshold."""
    return [name for name in QUESTIONS if probabilities[name] >= TRIGGER_THRESHOLD]


def _build_request_state(args: argparse.Namespace) -> str | None:
    """Return the state to score, or None after printing why the diff was skipped."""
    if args.target != PUBLIC_TARGET_BRANCH:
        print(f"Skipped: only merge requests targeting {PUBLIC_TARGET_BRANCH} are eligible for OpenRouter.")
        return None
    try:
        base = args.base or _git("merge-base", f"refs/remotes/origin/{args.target}", "HEAD").strip()
        files = changed_files(base)
        file_count, line_count = guideline_size(files)
        print(f"MR scope check: {file_count} files and {line_count} lines changed outside tests and generated files.")
        if file_count <= GUIDELINE_FILES and line_count <= GUIDELINE_LINES:
            print(f"Within the guideline of {GUIDELINE_FILES} files and {GUIDELINE_LINES} lines.")
            return None
        diff = reviewable_diff(base)
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or str(error)).strip()
        print(f"Skipped: git failed ({detail}).")
        return None
    return build_state(args.title, files, diff)


def main(argv: list[str] | None = None) -> int:
    """Check one diff and return 1 to advise a split, 0 otherwise."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", required=True, help="intended MR target branch name on origin")
    parser.add_argument("--base", help="exact diff base for CI (defaults to the merge base with the target)")
    parser.add_argument("--title", required=True, help="planned or existing MR title")
    state = _build_request_state(parser.parse_args(argv))
    if state is None:
        return 0
    api_key = os.environ.get(API_KEY_ENV, "").strip()
    if not api_key:
        print(f"Skipped: {API_KEY_ENV} is not set.")
        return 0
    try:
        probabilities = ask(state, api_key)
    except DecisionsUnavailableError as error:
        print(f"Skipped: the decision model is unavailable ({error}).")
        return 0
    flagged = flagged_questions(probabilities)

    for name, probability in probabilities.items():
        print(f"  {probability:.2f}  {name}{'  <- flagged' if name in flagged else ''}")
    if not flagged:
        print("Over the size guideline, but no split suggested.")
        return 0
    print("Consider splitting this merge request:")
    for name in flagged:
        print(f"  - {QUESTIONS[name].advice}")
    print(
        "See the Merge Requests guidance in AGENTS.md. This check is advisory and never blocks a merge. If the "
        "pieces are easier to review together, say why in the description."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
