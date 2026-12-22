import httpx
import pytest

from security.ssrf import EgressPolicy, SSRFError, is_public_ip, safe_fetch, validate_url


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "224.0.0.1",
        "::1",
        "fe80::1",
        "fc00::1",
        "fd12:3456::1",
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
        "::ffff:10.0.0.5",
    ],
)
def test_non_public_ips_blocked(ip: str) -> None:
    assert not is_public_ip(ip)


@pytest.mark.parametrize("ip", ["93.184.216.34", "1.1.1.1", "2606:4700:4700::1111"])
def test_public_ips_allowed(ip: str) -> None:
    assert is_public_ip(ip)


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/file",
        "gopher://example.com/",
        "http:///no-host",
        "https://user:pass@example.com/",
        "https://example.com:8443/",
        "http://127.0.0.1/admin",
        "http://[::1]/admin",
    ],
)
def test_validate_url_rejects_bad_schemes_ports_userinfo_and_private_ips(bad_url: str) -> None:
    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"] if host == "example.com" else [host]

    with pytest.raises(SSRFError):
        validate_url(bad_url, resolver=resolver)


def test_validate_url_rejects_mixed_public_and_private_dns_records() -> None:
    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34", "10.0.0.1"]

    with pytest.raises(SSRFError):
        validate_url("https://rebind.example/page", resolver=resolver)


def test_validate_url_enforces_domain_allowlist_and_blocklist() -> None:
    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    policy = EgressPolicy(allowed_domains=frozenset({"docs.example.com"}), blocked_domains=frozenset({"evil.docs.example.com"}))
    url, ips = validate_url("https://docs.example.com/guide", policy=policy, resolver=resolver)
    assert url == "https://docs.example.com/guide"
    assert ips == ["93.184.216.34"]

    with pytest.raises(SSRFError):
        validate_url("https://other.com/", policy=policy, resolver=resolver)
    with pytest.raises(SSRFError):
        validate_url("https://evil.docs.example.com/", policy=policy, resolver=resolver)


def test_safe_fetch_revalidates_redirects_and_blocks_private_target() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "public.example":
            return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})
        return httpx.Response(200, text="secret")

    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"] if host == "public.example" else ["169.254.169.254"]

    with pytest.raises(SSRFError):
        safe_fetch("https://public.example/start", resolver=resolver, transport=httpx.MockTransport(handler))


def test_safe_fetch_blocks_redirect_when_disabled() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://other.example/next"})

    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    policy = EgressPolicy(max_redirects=0)
    with pytest.raises(SSRFError):
        safe_fetch("https://public.example/start", policy=policy, resolver=resolver, transport=httpx.MockTransport(handler))


def test_safe_fetch_enforces_max_bytes() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"x" * 200)

    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    policy = EgressPolicy(max_bytes=100)
    with pytest.raises(SSRFError):
        safe_fetch("https://public.example/big", policy=policy, resolver=resolver, transport=httpx.MockTransport(handler))


def test_safe_fetch_returns_response_for_valid_public_page() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html"}, text="<html><body>Hello world</body></html>")

    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    resp = safe_fetch("https://public.example/page", resolver=resolver, transport=httpx.MockTransport(handler))
    assert resp.status_code == 200
    assert resp.url == "https://public.example/page"
    assert "Hello world" in resp.text


def test_safe_fetch_strips_auth_headers_on_cross_origin_redirect() -> None:
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        if request.url.host == "origin.example":
            return httpx.Response(302, headers={"Location": "https://other.example/target"})
        return httpx.Response(200, text="ok")

    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    safe_fetch(
        "https://origin.example/start",
        resolver=resolver,
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer super-secret", "Cookie": "s=1", "Accept": "application/json"},
    )
    assert seen_headers[0]["authorization"] == "Bearer super-secret"
    assert "authorization" not in seen_headers[1]
    assert "cookie" not in seen_headers[1]
    assert seen_headers[1]["accept"] == "application/json"


def test_pin_url_to_ip_rewrites_host_and_sets_sni_extension() -> None:
    from security.ssrf import _pin_request_target

    pinned_url, host_header, ext = _pin_request_target("https://docs.example:443/a?x=1", "93.184.216.34")
    assert pinned_url == "https://93.184.216.34:443/a?x=1"
    assert host_header == "docs.example:443"
    assert ext == {"sni_hostname": "docs.example"}

    v6_url, _, v6_ext = _pin_request_target("https://docs.example/b", "2606:4700:4700::1111")
    assert v6_url == "https://[2606:4700:4700::1111]/b"
    assert v6_ext == {"sni_hostname": "docs.example"}


@pytest.mark.parametrize("ip", ["64:ff9b::127.0.0.1", "64:ff9b::169.254.169.254", "64:ff9b:1::10.0.0.1", "2002:7f00:0001::"])
def test_nat64_and_6to4_non_public_ips_blocked(ip: str) -> None:
    assert not is_public_ip(ip)


def test_safe_fetch_strips_api_keys_duplicate_host_sets_identity_encoding_and_guards_redirect_port() -> None:
    seen_headers: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        if request.url.host == "origin.example":
            return httpx.Response(302, headers={"Location": "https://other.example/target"})
        return httpx.Response(200, text="ok")

    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    safe_fetch(
        "https://origin.example/start",
        resolver=resolver,
        transport=httpx.MockTransport(handler),
        headers={
            "x-api-key": "k1",
            "x-goog-api-key": "k2",
            "x-auth-token": "k3",
            "host": "spoofed.internal",
        },
    )
    assert seen_headers[0]["accept-encoding"] == "identity"
    for h in ("x-api-key", "x-goog-api-key", "x-auth-token"):
        assert h not in seen_headers[1]

    def bad_port_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://other.example:99999/bad"})

    with pytest.raises(SSRFError):
        safe_fetch("https://origin.example/start", resolver=resolver, transport=httpx.MockTransport(bad_port_handler))


def test_async_safe_fetch_works_and_blocks_private_redirect() -> None:
    import asyncio

    from security.ssrf import async_safe_fetch

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "public.example":
            return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"async ok")
        return httpx.Response(302, headers={"Location": "http://127.0.0.1/secret"})

    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"] if host in {"public.example", "redir.example"} else ["127.0.0.1"]

    resp = asyncio.run(
        async_safe_fetch("https://public.example/doc", resolver=resolver, transport=httpx.MockTransport(handler))
    )
    assert resp.text == "async ok"
    with pytest.raises(SSRFError):
        asyncio.run(
            async_safe_fetch("https://redir.example/doc", resolver=resolver, transport=httpx.MockTransport(handler))
        )


def test_ssrf_blocks_gzip_encoding_zone_id_and_slow_async_dns() -> None:
    import asyncio
    import time

    from security.ssrf import async_safe_fetch

    assert not is_public_ip("2606:4700:4700::1111%eth0")

    def gzip_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["accept-encoding"] == "identity"
        return httpx.Response(200, headers={"content-encoding": "gzip"}, content=b"\x1f\x8b\x08\x00")

    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    with pytest.raises(SSRFError, match="Content-Encoding"):
        safe_fetch(
            "https://public.example/bomb",
            resolver=resolver,
            transport=httpx.MockTransport(gzip_handler),
            headers={"Accept-Encoding": "gzip"},
        )

    def slow_resolver(host: str, port: int) -> list[str]:
        time.sleep(2.0)
        return ["93.184.216.34"]

    t0 = time.monotonic()
    with pytest.raises(SSRFError, match="deadline"):
        asyncio.run(
            async_safe_fetch(
                "https://slow.example/doc",
                policy=EgressPolicy(timeout_s=0.15),
                resolver=slow_resolver,
                transport=httpx.MockTransport(gzip_handler),
            )
        )
    assert time.monotonic() - t0 < 1.0


