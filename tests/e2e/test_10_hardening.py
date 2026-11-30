"""Transport-level hardening: no unauthenticated docs, and malformed or oversized bodies never cause a 5xx."""

from __future__ import annotations

import socket
from urllib.parse import urlparse

import pytest

from helpers import BASE_URL


def raw_request(content_length: bytes, body: bytes = b"{}") -> int | None:
    """Send one hand-built POST and return the status code, or None if the server closed without replying."""
    url = urlparse(BASE_URL)
    head = (
        b"POST /search HTTP/1.1\r\nHost: " + (url.hostname or "localhost").encode() + b"\r\n"
        b"Content-Type: application/json\r\nConnection: close\r\nContent-Length: " + content_length + b"\r\n\r\n"
    )
    with socket.create_connection((url.hostname or "localhost", url.port or 80), timeout=10) as sock:
        sock.sendall(head + body)
        data = b""
        try:
            while b"\r\n" not in data:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
        except (ConnectionResetError, socket.timeout):
            return None
    parts = data.split(b" ", 2)
    return int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_interactive_docs_are_not_served(api, path):
    assert api.client.get(path).status_code == 404


def test_a_body_declared_far_over_the_limit_is_refused_with_413(api):
    assert raw_request(b"99999999999", body=b"{}") == 413


@pytest.mark.parametrize("bad", [b"abc", b"-1", b"\xb2", b"1 2", b"99999999999999999999999"])
def test_malformed_content_length_never_causes_a_server_error(api, bad):
    status = raw_request(bad)
    assert status is None or status < 500, f"Content-Length {bad!r} produced HTTP {status}"
    assert api.client.get("/health").status_code == 200, "the server must survive the malformed request"
