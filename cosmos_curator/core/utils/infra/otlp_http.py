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

"""HTTP session for the in-process OTLP exporters.

Since OpenTelemetry 1.45, the OTLP/HTTP exporters put the collector CA from
``OTEL_EXPORTER_OTLP_CERTIFICATE`` on a ``requests.Session``. ``requests`` lets
``REQUESTS_CA_BUNDLE`` and ``CURL_CA_BUNDLE`` override a session-level CA. The
Helm chart sets ``REQUESTS_CA_BUNDLE`` to the system bundle, so a collector with
a private CA fails TLS verification on every export. Earlier releases passed the
CA with each request, where the environment could not override it.
:class:`OtlpHttpSession` restores that precedence.
"""

from collections.abc import Mapping, MutableMapping
from typing import override

import requests


class OtlpHttpSession(requests.Session):
    """A ``requests.Session`` whose own ``verify`` setting outranks CA-bundle environment variables.

    When a request does not pass ``verify`` and the session's ``verify`` is a CA
    path or ``False``, the session value is used instead of
    ``REQUESTS_CA_BUNDLE`` / ``CURL_CA_BUNDLE``. With the default
    ``verify=True`` the environment still selects the bundle. Proxy and
    ``.netrc`` handling are unchanged.

    Passing a session to an OTLP exporter replaces the session OpenTelemetry
    would otherwise load from an ``OTEL_PYTHON_EXPORTER_OTLP_HTTP_*CREDENTIAL_PROVIDER``
    entry point. Cosmos Curator does not configure one.
    """

    @override
    def merge_environment_settings(
        self,
        url: str | bytes | None,
        proxies: MutableMapping[str, str] | None,
        stream: bool | None,
        verify: bool | str | None,
        cert: str | tuple[str, str] | None,
    ) -> Mapping[str, object]:
        """Merge request settings with the environment, keeping an explicit session CA in force."""
        if verify is None and self.verify is not True:
            verify = self.verify
        return super().merge_environment_settings(url, proxies, stream, verify, cert)
