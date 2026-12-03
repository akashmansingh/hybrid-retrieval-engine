import json

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from core.config import Settings
from retrieval.pipeline import build_pipeline
from security.auth import decode_token
from ui.personas import DEMO_DOCS, PERSONAS, persona_token
from ui.server import Console

SECRET = "ui-unit-test-secret-ui-unit-test-xx"
LOCAL = {"host": "localhost:8800", "content-type": "application/json"}


@pytest.fixture()
def static_dir(tmp_path):
    (tmp_path / "fonts").mkdir()
    (tmp_path / "index.html").write_text("<h1>console</h1>")
    (tmp_path / "app.js").write_text("// js")
    (tmp_path / "fonts" / "a.woff2").write_bytes(b"font")
    (tmp_path.parent / "outside.txt").write_text("secret")
    return tmp_path


@pytest.fixture()
def console(static_dir):
    settings = Settings(jwt_secret=SECRET)
    api = TestClient(create_app(settings, build_pipeline(settings)))

    def forward(method, path, headers, body):
        r = api.request(method, path, headers=headers, content=body)
        return r.status_code, r.content

    return Console(SECRET, forward, static_dir)


def call(console, method, path, payload=None, headers=LOCAL):
    body = json.dumps(payload).encode() if payload is not None else b""
    resp = console.handle(method, path, headers, body)
    return resp.status, (json.loads(resp.body) if resp.content_type.startswith("application/json") else resp.body)


def search(console, persona, query="refund window", mode="hybrid"):
    status, body = call(console, "POST", "/dev/search", {"persona": persona, "query": query, "mode": mode, "k": 10})
    assert status == 200, body
    return {r["doc_id"] for r in body["results"]}


def test_every_persona_token_decodes_to_exactly_that_identity_and_has_no_admin_role():
    for p in PERSONAS:
        ident = decode_token(persona_token(SECRET, p), SECRET)
        assert (ident.tenant_id, ident.groups, ident.roles) == (p.tenant_id, frozenset(p.groups), frozenset())
        assert ident.user_id == p.id


def test_demo_documents_stay_inside_their_tenant_and_each_has_a_group():
    assert {d.tenant_id for d in DEMO_DOCS} == {"northstar", "meridian"}
    assert all(d.acl_groups for d in DEMO_DOCS)


def test_status_reports_unseeded_then_seeded(console):
    assert call(console, "GET", "/dev/status")[1] == {"api": True, "seeded": False}
    status, body = call(console, "POST", "/dev/seed", {})
    assert status == 200 and body["ingested"] == len(DEMO_DOCS)
    assert call(console, "GET", "/dev/status")[1] == {"api": True, "seeded": True}


def test_seeding_twice_is_harmless(console):
    call(console, "POST", "/dev/seed", {})
    assert call(console, "POST", "/dev/seed", {})[0] == 200
    assert search(console, "finance") >= {"refund-policy", "refund-exceptions"}


def test_each_persona_gets_back_only_what_their_groups_and_tenant_allow(console):
    call(console, "POST", "/dev/seed", {})
    staff, finance, exec_, contractor, meridian = (search(console, p) for p in ("staff", "finance", "executive", "contractor", "meridian"))
    assert "refund-policy" in staff and not staff & {"refund-exceptions", "board-refund-memo", "meridian-refund-policy"}
    assert "refund-exceptions" in finance and not finance & {"board-refund-memo", "meridian-refund-policy"}
    assert "board-refund-memo" in exec_ and "meridian-refund-policy" not in exec_
    assert contractor == set()
    assert meridian == {"meridian-refund-policy"}


def test_answer_endpoint_cites_only_documents_the_persona_may_read(console):
    call(console, "POST", "/dev/seed", {})
    status, body = call(console, "POST", "/dev/answer", {"persona": "staff", "query": "refund window"})
    assert status == 200
    assert {c["doc_id"] for c in body["citations"]} <= {"refund-policy", "shipping-times", "onboarding"}


def test_the_browser_can_only_name_a_persona_never_an_identity(console):
    for bad in ({"persona": "staff", "query": "q", "mode": "hybrid", "tenant_id": "meridian"}, {"persona": "root", "query": "q", "mode": "hybrid"},
                {"persona": "staff", "query": "", "mode": "hybrid"}, {"persona": "staff", "query": "q", "mode": "magic"}):
        assert call(console, "POST", "/dev/search", bad)[0] == 400


def test_responses_never_contain_tokens_or_the_secret(console):
    call(console, "POST", "/dev/seed", {})
    resp = console.handle("POST", "/dev/search", LOCAL, json.dumps({"persona": "staff", "query": "refund", "mode": "hybrid"}).encode())
    assert SECRET.encode() not in resp.body and b"eyJ" not in resp.body


@pytest.mark.parametrize("host", ["evil.example", "localhost.evil.example", "192.168.1.5:8800", ""])
def test_requests_for_other_host_names_are_refused_to_block_dns_rebinding(console, host):
    assert call(console, "GET", "/dev/personas", headers={"host": host})[0] == 403


def test_cross_origin_posts_are_refused(console):
    headers = {**LOCAL, "origin": "https://evil.example"}
    assert call(console, "POST", "/dev/seed", {}, headers=headers)[0] == 403
    assert call(console, "POST", "/dev/seed", {}, headers={**LOCAL, "origin": "http://localhost:8800"})[0] == 200


def test_static_files_are_served_and_cannot_escape_the_folder(console):
    assert call(console, "GET", "/")[0] == 200
    assert call(console, "GET", "/fonts/a.woff2")[0] == 200
    for path in ("/../outside.txt", "/fonts/../../outside.txt", "/%2e%2e/outside.txt", "//etc/passwd", "/fonts/missing.woff2"):
        assert call(console, "GET", path)[0] in (403, 404), path


def test_an_unreachable_api_is_a_502_with_a_plain_message(static_dir):
    def down(method, path, headers, body):
        raise ConnectionError("refused")

    c = Console(SECRET, down, static_dir)
    assert call(c, "POST", "/dev/search", {"persona": "staff", "query": "q", "mode": "hybrid"})[0] == 502
    assert call(c, "GET", "/dev/status")[1] == {"api": False, "seeded": False}


def test_oversized_dev_requests_are_refused(console):
    resp = console.handle("POST", "/dev/search", LOCAL, b"x" * 20_000)
    assert resp.status == 413


# --- hardening from the security review -----------------------------------------------------------


@pytest.mark.parametrize("mode", [[1], {"a": 1}, None, 5])
def test_a_non_string_mode_is_a_400_not_a_crash(console, mode):
    assert call(console, "POST", "/dev/search", {"persona": "staff", "query": "q", "mode": mode})[0] == 400


@pytest.mark.parametrize("path", ["/a%00.js", "/app.js%00.py", "/fonts/a.woff2%00"])
def test_null_bytes_in_static_paths_are_refused(console, path):
    assert call(console, "GET", path)[0] in (400, 403, 404)


@pytest.mark.parametrize("host", ["localhost:8800@evil.example", "localhost:8800, evil.example", "localhost:abc", "localhost:", "127.0.0.1:8800/x"])
def test_the_host_header_must_be_exactly_a_loopback_name_and_optional_port(console, host):
    assert call(console, "GET", "/dev/personas", headers={"host": host})[0] == 403


@pytest.mark.parametrize("host", ["localhost", "localhost:8800", "127.0.0.1:8800", "[::1]:8800"])
def test_loopback_hosts_are_accepted(console, host):
    assert call(console, "GET", "/dev/personas", headers={"host": host})[0] == 200


@pytest.mark.parametrize("ctype", [None, "text/plain", "application/x-www-form-urlencoded"])
def test_posts_must_be_json_which_forces_a_cors_preflight_from_other_sites(console, ctype):
    headers = {"host": "localhost:8800", **({"content-type": ctype} if ctype else {})}
    assert call(console, "POST", "/dev/seed", {}, headers=headers)[0] == 415


@pytest.fixture()
def live(console):
    import threading

    from ui.server import make_server

    server = make_server(console, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def raw(port, request: bytes) -> bytes:
    import socket

    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(request)
        data = b""
        while chunk := s.recv(4096):
            data += chunk
    return data


@pytest.mark.parametrize("length", [b"abc", b"-5", b"\xc2\xb2", b"1 2"])
def test_a_bad_content_length_gets_a_400_reply_not_a_dropped_connection(live, length):
    req = b"POST /dev/search HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " + length + b"\r\n\r\n{}"
    assert b" 400 " in raw(live, req).split(b"\r\n", 1)[0] + b" "


def test_every_response_carries_anti_framing_and_content_security_headers(live):
    resp = raw(live, b"GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").lower()
    assert b"x-frame-options: deny" in resp
    assert b"frame-ancestors 'none'" in resp and b"default-src 'self'" in resp
    for directive in (b"base-uri 'none'", b"form-action 'none'", b"object-src 'none'"):
        assert directive in resp


def test_a_stalled_client_is_answered_with_408_instead_of_pinning_a_thread(console):
    import socket
    import threading

    from ui.server import make_server

    server = make_server(console, 0, timeout_s=1.0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=5) as s:
            s.sendall(b"POST /dev/seed HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 50\r\n\r\n{")
            reply = b""
            while chunk := s.recv(4096):
                reply += chunk
            assert b" 408 " in reply.split(b"\r\n", 1)[0] + b" "
    finally:
        server.shutdown()
        server.server_close()


# --- workbench UI and conversation sessions ---------------------------------------------------------


def test_each_named_ui_maps_to_its_own_static_folder_and_unknown_names_are_refused():
    from ui.server import static_dir_for

    assert static_dir_for("console").name == "static"
    assert static_dir_for("workbench").name == "workbench"
    with pytest.raises(ValueError):
        static_dir_for("../secrets")


@pytest.fixture()
def wired(static_dir):
    settings = Settings(jwt_secret=SECRET)
    pipeline = build_pipeline(settings)
    api = TestClient(create_app(settings, pipeline))

    def forward(method, path, headers, body):
        r = api.request(method, path, headers=headers, content=body)
        return r.status_code, r.content

    return Console(SECRET, forward, static_dir), pipeline


def test_a_session_id_on_answers_reaches_the_api_so_follow_ups_use_memory(wired):
    console, pipeline = wired
    call(console, "POST", "/dev/seed", {})
    status, _ = call(console, "POST", "/dev/answer", {"persona": "staff", "query": "refund window", "session_id": "chat-1"})
    assert status == 200
    assert pipeline.memory.recent_queries("northstar", "staff", "chat-1") == ["refund window"]
    assert pipeline.memory.recent_queries("northstar", "finance", "chat-1") == [], "memory is per person, not just per session"


@pytest.mark.parametrize("bad", [5, [], "", "x" * 65, "line\nbreak", " padded "])
def test_a_malformed_session_id_is_a_400(console, bad):
    assert call(console, "POST", "/dev/answer", {"persona": "staff", "query": "q", "session_id": bad})[0] == 400


def test_search_still_refuses_a_session_id_so_only_the_chat_can_write_memory(console):
    assert call(console, "POST", "/dev/search", {"persona": "staff", "query": "q", "mode": "hybrid", "session_id": "s"})[0] == 400


@pytest.mark.parametrize("name", ["console", "workbench"])
def test_each_ui_ships_its_page_script_and_styles(name):
    from ui.server import static_dir_for

    folder = static_dir_for(name)
    for required in ("index.html", "app.js", "style.css"):
        assert (folder / required).is_file(), f"{name} is missing {required}"


@pytest.mark.parametrize("name", ["console", "workbench"])
def test_ui_scripts_never_write_html_strings(name):
    from ui.server import static_dir_for

    script = (static_dir_for(name) / "app.js").read_text()
    sinks = ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function", "srcdoc",
             "href:", "src:", "cssText", "sessionStorage", "document.cookie", "location.")
    for sink in sinks:
        assert sink not in script, f"{name}/app.js uses {sink}"


def test_workbench_stylesheet_loads_nothing_the_content_security_policy_would_block():
    from ui.server import static_dir_for

    css = (static_dir_for("workbench") / "style.css").read_text()
    assert "data:" not in css
    assert "http://" not in css and "https://" not in css


def test_only_the_workbench_theme_script_may_use_browser_storage_and_only_for_the_theme():
    from ui.server import static_dir_for

    for name in ("console", "workbench"):
        assert "localStorage" not in (static_dir_for(name) / "app.js").read_text()
    theme = (static_dir_for("workbench") / "theme.js").read_text()
    assert theme.count("localStorage") >= 1
    assert 'KEY = "hre-theme"' in theme
    for sink in ("innerHTML", "eval(", "document.write", "document.cookie", "sessionStorage"):
        assert sink not in theme


def test_workbench_page_loads_the_theme_script_before_the_stylesheet_paints_and_has_a_switch():
    from ui.server import static_dir_for

    page = (static_dir_for("workbench") / "index.html").read_text()
    assert page.index('src="theme.js"') < page.index('href="style.css"')
    assert 'id="theme"' in page
    assert "<script>" not in page  # inline scripts are blocked by the CSP


def test_workbench_stylesheet_defines_a_dark_palette_for_system_and_explicit_choice():
    from ui.server import static_dir_for

    css = (static_dir_for("workbench") / "style.css").read_text()
    assert "prefers-color-scheme: dark" in css
    assert ':root:not([data-theme="light"])' in css
    assert ':root[data-theme="dark"]' in css
    assert "color-scheme" in css


def test_workbench_stylesheet_keeps_colours_in_tokens_outside_the_palette_blocks():
    import re

    from ui.server import static_dir_for

    css = (static_dir_for("workbench") / "style.css").read_text()
    body = re.sub(r":root[^{]*\{[^}]*\}", "", css)  # drop palette blocks
    body = re.sub(r"@media \(prefers-color-scheme: dark\)\{[^@]*?\}\s*\}", "", body)
    leftovers = re.findall(r"#[0-9A-Fa-f]{3,8}\b", body)
    assert leftovers == []


def test_personas_describe_their_role_in_plain_words(console):
    status, body = call(console, "GET", "/dev/personas", headers=LOCAL)
    assert status == 200
    people = body
    assert all(isinstance(p["role"], str) and len(p["role"]) > 10 for p in people)


def test_documents_route_lists_who_may_read_each_demo_document_without_their_text(console):
    status, body = call(console, "GET", "/dev/documents", headers=LOCAL)
    assert status == 200
    docs = body
    by_id = {d["id"]: d for d in docs}
    assert by_id["board-refund-memo"] == {"id": "board-refund-memo", "tenant": "northstar", "groups": ["execs"]}
    assert by_id["meridian-refund-policy"]["tenant"] == "meridian"
    assert all(set(d) == {"id", "tenant", "groups"} for d in docs)
    assert "Do not share" not in json.dumps(body)


def test_documents_route_obeys_the_host_check(console):
    assert call(console, "GET", "/dev/documents", headers={"host": "evil.example"})[0] == 403


@pytest.mark.parametrize("name", ["console"])
def test_console_page_has_the_access_key_section(name):
    from ui.server import static_dir_for

    page = (static_dir_for(name) / "index.html").read_text()
    assert 'id="access"' in page and 'id="access-people"' in page and 'id="access-docs"' in page


def test_console_route_can_be_hidden_but_is_shown_by_default_and_sits_above_the_people():
    from ui.server import static_dir_for

    page = (static_dir_for("console") / "index.html").read_text()
    assert 'id="route-toggle"' in page and 'aria-expanded="true"' in page and 'aria-controls="route-body"' in page
    assert 'id="route-body"' in page and 'id="route-body" hidden' not in page
    assert page.index('id="route-body"') < page.index('id="platforms"') < page.index('id="access"')
    assert 'id="guide"' in page and 'id="benchmarks"' in page


def test_workbench_has_benchmarks_tab_and_panel():
    from ui.server import static_dir_for

    page = (static_dir_for("workbench") / "index.html").read_text()
    assert 'id="tab-benchmarks"' in page and 'id="panel-benchmarks"' in page


def test_benchmarks_route_reads_results_directory_and_obeys_host_check(static_dir, tmp_path):
    results_dir = tmp_path / "results"
    scifact_a0 = results_dir / "scifact" / "a0"
    scifact_a0.mkdir(parents=True)
    (results_dir / "leakage_report.json").write_text(
        json.dumps({"tenants": 3, "queries": 864, "violations": 0, "leakage_rate": 0.0})
    )
    (scifact_a0 / "metrics.json").write_text(
        json.dumps(
            {
                "name": "a0",
                "mode": "vector",
                "recall_at": {"10": 0.86, "50": 0.945},
                "mrr_at_10": 0.715,
                "ndcg_at_10": 0.746,
                "p95_latency_ms": 125.2,
                "throughput_qps": 9.4,
                "config": {
                    "smoke": False,
                    "dataset": {"name": "scifact", "n_docs": 5183, "n_queries": 300},
                },
                "components": {"embedder": "sentence-transformers:BAAI/bge-base-en-v1.5", "reranker": "lexical"},
            }
        )
    )
    settings = Settings(jwt_secret=SECRET)
    api = TestClient(create_app(settings, build_pipeline(settings)))
    c = Console(SECRET, lambda m, p, h, b: (api.request(m, p, headers=h, content=b).status_code, b""), static_dir, results_dir=results_dir)

    assert call(c, "GET", "/dev/benchmarks", headers={"host": "evil.example"})[0] == 403
    status, body = call(c, "GET", "/dev/benchmarks", headers=LOCAL)
    assert status == 200
    assert body["leakage"] == {"tenants": 3, "queries": 864, "violations": 0, "leakage_rate": 0.0}
    assert len(body["runs"]) == 1
    assert body["runs"][0]["dataset"] == "scifact"
    assert body["runs"][0]["step"] == "a0"
    assert body["runs"][0]["recall_at_10"] == 0.86

    # Malformed non-dict metrics.json must never 500
    bad_dir = results_dir / "bad" / "a0"
    bad_dir.mkdir(parents=True)
    (bad_dir / "metrics.json").write_text("[]")
    assert call(c, "GET", "/dev/benchmarks", headers=LOCAL)[0] == 200


def test_cross_origin_scheme_mismatch_and_null_origin_refused(console):
    assert call(console, "POST", "/dev/seed", {}, headers={**LOCAL, "origin": "https://localhost:8800"})[0] == 403
    assert call(console, "POST", "/dev/seed", {}, headers={**LOCAL, "origin": "null"})[0] == 403


def test_js_files_are_served_with_explicit_javascript_mime_type(console):
    resp = console.handle("GET", "/app.js", {"host": "localhost:8800"})
    assert resp.status == 200
    assert resp.content_type == "text/javascript; charset=utf-8"
