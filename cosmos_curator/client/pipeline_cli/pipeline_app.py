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

"""Config-driven pipeline commands."""

import json
import sys
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from typer import Argument, Option

from cosmos_curator.pipelines.builtin_pipeline_kinds import BUILTIN_PIPELINE_KINDS
from cosmos_curator.pipelines.pipeline_config import load_pipeline_kind_name


def _complete_pipeline_kind(incomplete: str) -> list[str]:
    return [name for name in BUILTIN_PIPELINE_KINDS.names() if name.startswith(incomplete)]


_PIPELINE_KIND_HELP = f"Pipeline kind ({', '.join(BUILTIN_PIPELINE_KINDS.names())})."
_KIND_ARGUMENT = Argument(
    help=_PIPELINE_KIND_HELP,
    metavar="KIND",
    autocompletion=_complete_pipeline_kind,
)

pipeline_app = typer.Typer(
    help="Pipeline config tooling.",
    no_args_is_help=True,
)


@pipeline_app.command(no_args_is_help=True)
def template(
    *,
    kind: Annotated[str, _KIND_ARGUMENT],
    json_output: Annotated[bool, Option("--json", help="Emit machine-readable JSON output.")] = False,
) -> None:
    """Print an editable config template for a supported pipeline kind."""
    try:
        pipeline_kind = BUILTIN_PIPELINE_KINDS.get(kind)
    except ValueError as exc:
        _fail("unknown_kind", exc, json_output=json_output)
    if json_output:
        typer.echo(json.dumps(pipeline_kind.template_payload(), indent=2))
    else:
        sys.stdout.write(pipeline_kind.template_yaml())


@pipeline_app.command(no_args_is_help=True)
def validate(
    *,
    config: Annotated[Path, Argument(help="Path to a JSON/YAML pipeline config.")],
    set_overrides: Annotated[
        list[str] | None,
        Option("--set", help="Small resolved-config override in dotted PATH=VALUE form."),
    ] = None,
    json_output: Annotated[bool, Option("--json", help="Emit machine-readable JSON output.")] = False,
) -> None:
    """Validate a config file after defaults and overrides resolve."""
    from pydantic import ValidationError  # noqa: PLC0415

    try:
        pipeline_kind = BUILTIN_PIPELINE_KINDS.get(load_pipeline_kind_name(config))
        payload = pipeline_kind.validate(config, set_overrides or [])
    except (OSError, TypeError, ValueError, ValidationError) as exc:
        _fail("invalid", exc, json_output=json_output)

    if json_output:
        typer.echo(json.dumps(payload, indent=2))
    else:
        typer.echo("valid")


@pipeline_app.command(no_args_is_help=True)
def render(
    *,
    config: Annotated[Path, Argument(help="Path to a JSON/YAML pipeline config.")],
    set_overrides: Annotated[
        list[str] | None,
        Option("--set", help="Small resolved-config override in dotted PATH=VALUE form."),
    ] = None,
    json_output: Annotated[bool, Option("--json", help="Emit machine-readable JSON output.")] = False,
) -> None:
    """Render the canonical resolved config used for execution."""
    from pydantic import ValidationError  # noqa: PLC0415

    try:
        pipeline_kind = BUILTIN_PIPELINE_KINDS.get(load_pipeline_kind_name(config))
        rendered = pipeline_kind.render(config, set_overrides or [])
    except (OSError, TypeError, ValueError, ValidationError) as exc:
        _fail("render_failed", exc, json_output=json_output)
    sys.stdout.write(rendered)


@pipeline_app.command(no_args_is_help=True)
def schema(
    *,
    kind: Annotated[str, _KIND_ARGUMENT],
    json_output: Annotated[bool, Option("--json", help="Emit machine-readable JSON output.")] = False,
) -> None:
    """Print JSON Schema for a supported pipeline config."""
    try:
        pipeline_kind = BUILTIN_PIPELINE_KINDS.get(kind)
    except ValueError as exc:
        _fail("unknown_kind", exc, json_output=json_output)
    sys.stdout.write(pipeline_kind.schema_json())


def _fail(code: str, exc: Exception, *, json_output: bool) -> NoReturn:
    if json_output:
        typer.echo(json.dumps({"ok": False, "error": code, "message": str(exc)}, indent=2), err=True)
    else:
        typer.echo(str(exc), err=True)
    raise typer.Exit(2)


if __name__ == "__main__":
    pipeline_app()
