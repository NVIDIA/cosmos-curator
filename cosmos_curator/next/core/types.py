# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""String field types for Next configuration: Arrow field names, prompt text and storage locations."""

from typing import Annotated, Final

from pydantic import AfterValidator, StringConstraints

from cosmos_curator.next.utils.uris import normalize_location

# Identifiers become Arrow struct field names, so a filter such as
# ``results.ready`` needs no quoting unless a name is also an SQL keyword,
# such as ``order``.
IDENTIFIER_PATTERN: Final = r"^[a-z][a-z0-9_]*$"
Identifier = Annotated[str, StringConstraints(pattern=IDENTIFIER_PATTERN, max_length=64)]
Text = Annotated[str, StringConstraints(min_length=1, max_length=4_096)]
Location = Annotated[str, AfterValidator(normalize_location)]
