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

"""Tests for the OTLP exporter HTTP session (``otlp_http.py``).

Every test runs with ``REQUESTS_CA_BUNDLE`` pointing at the system bundle, as
the Helm chart sets it. No network access: settings are resolved directly, and
the exporter test stubs the HTTP adapter.
"""

import pytest
import requests
import requests.adapters
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExportResult

from cosmos_curator.core.utils.infra.otlp_http import OtlpHttpSession

_URL = "https://collector.example.com:4318/v1/traces"
_SYSTEM_BUNDLE = "/etc/ssl/certs/ca-certificates.crt"
_COLLECTOR_CA = "/etc/curator-otlp/certs/ca.crt"


@pytest.fixture(autouse=True)
def _chart_ca_bundle_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set the CA-bundle environment the Helm chart gives the container."""
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", _SYSTEM_BUNDLE)
    monkeypatch.delenv("CURL_CA_BUNDLE", raising=False)
    for var in ("OTEL_EXPORTER_OTLP_CERTIFICATE", "OTEL_EXPORTER_OTLP_TRACES_CERTIFICATE"):
        monkeypatch.delenv(var, raising=False)


def _resolved_verify(session: requests.Session, request_verify: str | None = None) -> object:
    """Return the ``verify`` value ``requests`` would use for a request to the collector."""
    return session.merge_environment_settings(_URL, {}, None, request_verify, None)["verify"]


def test_plain_session_ca_is_overridden_by_env() -> None:
    """A plain session loses its CA to ``REQUESTS_CA_BUNDLE``; this is the behavior being worked around."""
    session = requests.Session()
    session.verify = _COLLECTOR_CA
    assert _resolved_verify(session) == _SYSTEM_BUNDLE


def test_session_ca_outranks_env() -> None:
    """A CA path set on the session is used instead of ``REQUESTS_CA_BUNDLE``."""
    session = OtlpHttpSession()
    session.verify = _COLLECTOR_CA
    assert _resolved_verify(session) == _COLLECTOR_CA


def test_disabled_verification_is_not_reenabled_by_env() -> None:
    """``verify=False`` on the session stays off even though ``REQUESTS_CA_BUNDLE`` is set."""
    session = OtlpHttpSession()
    session.verify = False
    assert _resolved_verify(session) is False


def test_default_verify_still_uses_env_bundle() -> None:
    """Without an explicit CA, ``REQUESTS_CA_BUNDLE`` still selects the bundle."""
    assert _resolved_verify(OtlpHttpSession()) == _SYSTEM_BUNDLE


def test_per_request_verify_is_unchanged() -> None:
    """A ``verify`` passed with the request still wins over the session value."""
    session = OtlpHttpSession()
    session.verify = _COLLECTOR_CA
    assert _resolved_verify(session, "/other/ca.crt") == "/other/ca.crt"


def test_span_exporter_verifies_against_collector_ca(monkeypatch: pytest.MonkeyPatch) -> None:
    """The installed OTLP span exporter sends with ``OTEL_EXPORTER_OTLP_CERTIFICATE``, not the env bundle."""
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_CERTIFICATE", _COLLECTOR_CA)
    sent_verify: list[object] = []

    def _fake_send(
        _adapter: requests.adapters.HTTPAdapter,
        request: requests.PreparedRequest,
        **kwargs: object,
    ) -> requests.Response:
        sent_verify.append(kwargs.get("verify"))
        response = requests.Response()
        response.status_code = 200
        response._content = b""
        response.request = request
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", _fake_send)
    exporter = OTLPSpanExporter(endpoint=_URL, session=OtlpHttpSession())
    span = TracerProvider().get_tracer(__name__).start_span("otlp-http-test")
    span.end()

    assert exporter.export([span]) is SpanExportResult.SUCCESS
    assert sent_verify == [_COLLECTOR_CA]
