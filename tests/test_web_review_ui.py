"""Web-interface review, items 2-3: what the browser receives."""

from __future__ import annotations

import http.client
import re
import socket

import pytest

from harness.dashboard import (
    DashboardConfig, _md_inline, dispatch, host_header_allowed, origin_allowed,
    reset_shared_state, start_server,
)
from harness.dashboard import DashboardConfig as _DC


def _cfg(tmp_path):
    return DashboardConfig.from_config({"dashboard": {
        "log_dir": str(tmp_path / "logs"), "web_db_path": str(tmp_path / "web.db"),
        "metrics_dir": str(tmp_path / "m"), "memory_dir": str(tmp_path / "mem"),
        "enabled": True,
    }})


def test_dashboard_js_loads_before_alpine(tmp_path):
    """Alpine reads ``x-data="teaneCostMeter(...)"`` when it starts. With
    dashboard.js after it, every component was undefined (hundreds of
    console errors; cost meter and activity feed dead)."""
    status, _ctype, body = dispatch(_cfg(tmp_path), "/status")
    assert status == 200
    js = body.index("/static/js/dashboard.js")
    alpine = body.index("/static/vendor/alpine-")
    assert js < alpine
    assert re.search(r"<script defer src=\"/static/js/dashboard\.js", body)
    assert re.search(r"<script defer src=\"/static/vendor/alpine-", body)


@pytest.mark.parametrize("url", [
    "javascript:alert(1)", "JaVaScRiPt:alert(1)", "javascript:alert%281%29",
    "data:text/html,x", "vbscript:x", "//evil.example/x", " javascript:x",
    'https://a.example" onmouseover="x',
])
def test_markdown_link_refuses_dangerous_urls(url):
    out = _md_inline(f"[click]({url})")
    assert "<a " not in out
    assert "href=" not in out


@pytest.mark.parametrize("url,expect", [
    ("https://ok.example/a?b=1&c=2", 'href="https://ok.example/a?b=1&amp;c=2"'),
    ("/docs/a.md", 'href="/docs/a.md"'),
    ("#top", 'href="#top"'),
    ("sub/page.md#part", 'href="sub/page.md#part"'),
])
def test_markdown_link_keeps_safe_urls(url, expect):
    assert expect in _md_inline(f"[t]({url})")


def test_external_links_do_not_leak_the_opener():
    assert 'rel="noopener noreferrer"' in _md_inline("[t](https://x.example)")


# ---------------------------------------------------------------------------
# Item 4: Host / Origin / webhook / body limits
# ---------------------------------------------------------------------------



def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def server(tmp_path):
    reset_shared_state()
    handles = []

    def _start(**over):
        base = {"log_dir": str(tmp_path / "logs"), "web_db_path": str(tmp_path / "web.db"),
                "metrics_dir": str(tmp_path / "m"), "memory_dir": str(tmp_path / "mem"),
                "enabled": True, "writes_enabled": True}
        base.update(over)
        cfg = _DC.from_config({"dashboard": base})
        cfg.host, cfg.port = "127.0.0.1", _free_port()
        h = start_server(cfg, blocking=False)
        handles.append(h)
        return cfg, h

    yield _start
    for h in handles:
        h.shutdown()
    reset_shared_state()


def _req(h, method, path, *, headers=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", h.port, timeout=5.0)
    conn.request(method, path, body=body, headers=headers or {})
    r = conn.getresponse()
    data = r.read()
    out = (r.status, dict(r.getheaders()), data)
    conn.close()
    return out


def test_host_check_rules():
    cfg = _DC.from_config({"dashboard": {"allowed_hosts": ["Teane.LAN"]}})
    ok = lambda h, tok=False: host_header_allowed(cfg, h, has_token=tok)  # noqa: E731
    assert ok("127.0.0.1:8729") and ok("localhost") and ok("[::1]:8729")
    assert ok("teane.lan:80")
    assert not ok("evil.example:8729") and not ok("") and not ok(None)
    assert ok("evil.example", tok=True)          # a token already protects it
    cfg.allow_unauthenticated_bind = True
    assert ok("anything.example")


def test_origin_check_rules():
    assert origin_allowed(None, "127.0.0.1:8729")
    assert origin_allowed("http://127.0.0.1:8729", "127.0.0.1:8729")
    assert not origin_allowed("http://evil.example", "127.0.0.1:8729")
    assert not origin_allowed("null", "127.0.0.1:8729")


def test_rebinding_host_is_refused(server):
    _cfg, h = server()
    status, _hdr, _body = _req(h, "GET", "/status", headers={"Host": "evil.example:80"})
    assert status == 403
    assert _req(h, "GET", "/status")[0] == 200


def test_cross_site_post_is_refused(server):
    _cfg, h = server()
    status, _h, body = _req(h, "POST", "/run/now", body="x=1", headers={
        "Origin": "http://evil.example", "Content-Type": "application/x-www-form-urlencoded"})
    assert status == 403 and b"cross-origin" in body


def test_responses_forbid_framing(server):
    _cfg, h = server()
    _s, hdr, _b = _req(h, "GET", "/status")
    assert hdr["X-Frame-Options"] == "DENY"
    assert "frame-ancestors 'none'" in hdr["Content-Security-Policy"]


def test_head_has_no_body(server):
    _cfg, h = server()
    status, hdr, body = _req(h, "HEAD", "/status")
    assert status == 200 and body == b"" and int(hdr["Content-Length"]) > 0


def test_oversized_body_gets_413_without_being_read(server):
    _cfg, h = server(max_request_bytes=2048)
    csrf = {"X-CSRF-Token": h.csrf_token, "Cookie": f"csrf_token={h.csrf_token}",
            "Content-Type": "application/x-www-form-urlencoded"}
    status, _h, body = _req(h, "POST", "/run/now", headers={**csrf, "Content-Length": "999999"})
    assert status == 413
    assert _req(h, "POST", "/run/now", headers={**csrf, "Content-Length": "-5"})[0] == 400


def test_webhook_needs_the_secret_even_with_none_configured(server):
    cfg, h = server()
    assert cfg.hitl_webhook_secret            # one was made for this boot
    status, _h, _b = _req(h, "POST", "/hitl/webhook?session=s", body="{}")
    assert status == 401


def test_webhook_refuses_browsers_and_non_objects(server):
    cfg, h = server(hitl_webhook_secret="s3")
    assert _req(h, "POST", "/hitl/webhook", body="{}", headers={
        "X-HITL-Secret": "s3", "Origin": "http://evil.example"})[0] == 403
    assert _req(h, "POST", "/hitl/webhook", body="[1,2]",
                headers={"X-HITL-Secret": "s3"})[0] == 400
    assert _req(h, "POST", "/hitl/webhook", body="{}", headers={
        "X-HITL-Secret": "s3", "Content-Length": "99999999"})[0] == 413


def test_non_ascii_credentials_do_not_crash_the_request(server, monkeypatch):
    monkeypatch.setenv("TEANE_TEST_TOK", "tok")
    cfg, h = server(token_env="TEANE_TEST_TOK")
    conn = http.client.HTTPConnection("127.0.0.1", h.port, timeout=5.0)
    conn.request("GET", "/status", headers={"Authorization": "Bearer t\xf6k"})
    assert conn.getresponse().status == 401
    conn.close()
    conn = http.client.HTTPConnection("127.0.0.1", h.port, timeout=5.0)
    conn.request("POST", "/hitl/webhook", body="{}", headers={"X-HITL-Secret": "s\xf6"})
    assert conn.getresponse().status == 401
    conn.close()


def test_mobile_bootstrap_cannot_inject_a_header(server, monkeypatch):
    monkeypatch.setenv("TEANE_TEST_TOK", "tok")
    cfg, h = server(token_env="TEANE_TEST_TOK")
    status, hdr, _b = _req(h, "GET", "/m/a%0d%0aSet-Cookie:%20x=1?t=tok")
    assert status == 302
    assert "x=1" not in hdr.get("Set-Cookie", "")
    assert "\r" not in hdr["Location"] and "\n" not in hdr["Location"]
    assert "tok" not in hdr["Set-Cookie"].split(";")[0].split("=", 1)[1]


def test_an_idle_connection_is_dropped(server):
    cfg, h = server(request_timeout_seconds=1.0)
    s = socket.create_connection(("127.0.0.1", h.port), timeout=5.0)
    s.sendall(b"GET /sta")           # an unfinished request line
    s.settimeout(5.0)
    assert s.recv(1024) == b""       # the server closed it
    s.close()


# ---------------------------------------------------------------------------
# Item 6: query strings reach the page handlers; a preset fills the form
# ---------------------------------------------------------------------------

def test_a_saved_preset_fills_the_run_form(tmp_path):
    from harness.dashboard import DashboardConfig, dispatch, reset_shared_state
    from harness.web_state import save_run_preset
    reset_shared_state()
    cfg = DashboardConfig.from_config({"dashboard": {
        "web_db_path": str(tmp_path / "web.db"), "log_dir": str(tmp_path / "l"),
        "writes_enabled": True,
    }})
    save_run_preset(db_path=cfg.web_db_path, name="nightly", workspace="/ws/app",
                    prompt="make it <fast>", harness_args=["--yes", "--git=false"])
    status, _ct, page = dispatch(cfg, "/run/build?preset=nightly")
    assert status == 200
    assert "value='/ws/app'" in page
    assert "make it &lt;fast&gt;" in page
    assert re.search(r"name='flag\.yes'>\s*<option value='no' >No</option>\s*<option value='yes' selected>", page)
    assert re.search(r"name='flag\.git'>.*?<option value='false' selected>", page, re.S)
    assert "value='nightly'" in page
    # an unknown preset is said so, not silently ignored
    assert "No saved preset named" in dispatch(cfg, "/run/build?preset=nope")[2]
    # a plain ?workspace= fills the workspace only
    assert "value='/some/ws'" in dispatch(cfg, "/run/audit?workspace=/some/ws")[2]


def test_a_path_name_beats_a_query_parameter_of_the_same_name(tmp_path):
    from harness.dashboard import DashboardConfig, dispatch, reset_shared_state
    reset_shared_state()
    cfg = DashboardConfig.from_config({"dashboard": {
        "web_db_path": str(tmp_path / "web.db"), "log_dir": str(tmp_path / "l")}})
    # /run/<subcommand>?subcommand=nope must not turn build into "nope"
    assert dispatch(cfg, "/run/build?subcommand=nope")[0] == 200


def test_form_values_round_trip_through_the_argv_builder():
    from harness.web_forms import build_subcommand_argv_from_form, form_values_from_argv
    form = {"flag.yes": "yes", "flag.git": "false", "flag.spec_discovery": "true"}
    argv, errors = build_subcommand_argv_from_form(form, subcommand="build")
    assert errors == []
    back = form_values_from_argv("build", argv)
    again, _ = build_subcommand_argv_from_form(back, subcommand="build")
    assert sorted(again) == sorted(argv)
