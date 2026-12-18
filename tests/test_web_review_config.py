"""Web-interface review, item 5: config saves from the browser."""

from __future__ import annotations

import json
import os
import shutil
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest

from harness.cli import ConfigError, _strip_comments, validate_config_strict
from harness.dashboard import (
    DashboardConfig, add_schedule_job_to_config, read_config_file,
    reset_shared_state, start_server, write_config_section_atomic,
    write_memory_file,
)

_SHIPPED = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "config.json",
)


@pytest.fixture
def cfg(tmp_path):
    reset_shared_state()
    path = tmp_path / "config.json"
    shutil.copy(_SHIPPED, path)
    c = DashboardConfig.from_config({"dashboard": {
        "log_dir": str(tmp_path / "logs"), "web_db_path": str(tmp_path / "web.db"),
        "memory_dir": str(tmp_path / "mem"), "enabled": True, "writes_enabled": True,
        "config_path": str(path),
    }})
    yield c
    reset_shared_state()


def _valid(path):
    with open(path, encoding="utf-8") as f:
        validate_config_strict(_strip_comments(json.load(f)), source=path)


def test_overlapping_saves_never_corrupt_config(cfg):
    """47 of 60 overlapping saves left an unparseable file when every
    save shared one .tmp file."""
    errors: list = []
    barrier = threading.Barrier(12)

    def save(i):
        barrier.wait()
        for n in range(8):
            ok, msg = write_config_section_atomic(
                cfg, "memory", {**read_config_file(cfg)["memory"], "max_bytes": 100000 + i * 10 + n})
            if not ok:
                errors.append(msg)

    threads = [threading.Thread(target=save, args=(i,)) for i in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == []
    _valid(cfg.config_path)
    assert not [f for f in os.listdir(os.path.dirname(cfg.config_path)) if f.endswith(".tmp")]


def test_two_schedule_adds_at_once_both_land(cfg):
    barrier = threading.Barrier(8)
    results = []

    def add(i):
        barrier.wait()
        results.append(add_schedule_job_to_config(cfg, job={
            "name": f"j{i}", "schedule": "daily 02:00", "workspace": "/w",
            "subcommand": "test"}))

    ts = [threading.Thread(target=add, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert all(ok for ok, _ in results), results
    names = sorted(j["name"] for j in read_config_file(cfg)["schedule"]["jobs"])
    assert names == [f"j{i}" for i in range(8)]       # none lost
    _valid(cfg.config_path)


def test_a_job_with_an_unknown_command_is_refused(cfg):
    ok, msg = add_schedule_job_to_config(cfg, job={
        "name": "x", "schedule": "daily 02:00", "workspace": "/w", "subcommand": "run"})
    assert not ok and "subcommand" in msg


def test_overlapping_memory_writes_stay_whole(cfg):
    barrier = threading.Barrier(10)

    def w(i):
        barrier.wait()
        for _ in range(10):
            write_memory_file(cfg, "n.md", f"writer {i}\n" * 200)

    ts = [threading.Thread(target=w, args=(i,)) for i in range(10)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    body = open(os.path.join(cfg.memory_dir, "n.md")).read()
    assert len(set(body.splitlines())) == 1 and len(body.splitlines()) == 200


@pytest.mark.parametrize("section,value", [
    ("token_budget", "x"), ("mcp", []), ("memory", 5), ("schedule", None),
    ("dashboard", "no"),
])
def test_the_validator_rejects_a_section_that_is_not_an_object(section, value):
    with open(_SHIPPED, encoding="utf-8") as f:
        full = json.load(f)
    full[section] = value
    with pytest.raises(ConfigError, match=f"'{section}' must be an object"):
        validate_config_strict(_strip_comments(full), source="x")


# --- through the HTTP handler ---------------------------------------------

def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def live(cfg):
    cfg.host, cfg.port = "127.0.0.1", _free_port()
    h = start_server(cfg, blocking=False)
    yield cfg, h
    h.shutdown()


def _post(h, path, body):
    data = urllib.parse.urlencode(body, doseq=True).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{h.port}{path}", data=data, method="POST",
        headers={"Content-Type": "application/x-www-form-urlencoded",
                 "X-CSRF-Token": h.csrf_token, "Cookie": f"csrf_token={h.csrf_token}"},
    )

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None

    try:
        return urllib.request.build_opener(_NoRedirect).open(req, timeout=5).status, b""
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _mtime(cfg):
    return str(os.stat(cfg.config_path).st_mtime_ns)


def test_an_empty_post_does_not_wipe_a_section(live):
    cfg, h = live
    before = open(cfg.config_path, "rb").read()
    status, body = _post(h, "/config-tree/token_budget", {"__base_mtime_ns": _mtime(cfg)})
    assert status == 400 and b"no fields" in body
    assert open(cfg.config_path, "rb").read() == before


def test_a_post_without_the_base_version_is_refused(live):
    cfg, h = live
    status, body = _post(h, "/config-tree/token_budget", {
        "__path[]": ["token_budget/hard_cap_usd"], "__type[]": ["float"],
        "__value[]": ["3.0"]})
    assert status == 400 and b"__base_mtime_ns" in body


def test_an_empty_list_section_can_be_saved(live):
    """mcp, speculative and schedule each hold an empty list somewhere;
    the old marker rebuilt it as {} and strict validation refused."""
    cfg, h = live
    full = read_config_file(cfg)
    rows = {"__path[]": [], "__type[]": [], "__value[]": [],
            "__container[]": [], "__base_mtime_ns": _mtime(cfg)}
    # schedule: the shipped section has "jobs": [] and scalar settings
    for k, v in full["schedule"].items():
        if isinstance(v, list):
            rows["__container[]"].append(f"[]:schedule/{k}")
        else:
            tag = "bool" if isinstance(v, bool) else "int" if isinstance(v, int) else "str"
            rows["__path[]"].append(f"schedule/{k}")
            rows["__type[]"].append(tag)
            rows["__value[]"].append(str(v).lower() if tag == "bool" else str(v))
    status, body = _post(h, "/config-tree/schedule", rows)
    assert status == 303, body[:300]
    assert read_config_file(cfg)["schedule"]["jobs"] == []
    _valid(cfg.config_path)


def test_the_audit_log_never_holds_a_key(live):
    cfg, h = live
    from harness.web_state import open_web_db
    full = read_config_file(cfg)
    first_model = next(iter(full["models"]))
    spec = dict(full["models"][first_model])
    rows = {"__path[]": [], "__type[]": [], "__value[]": [],
            "__base_mtime_ns": _mtime(cfg)}
    models = dict(full["models"])
    models[first_model] = {**spec, "api_key": "sk-LIVE-SECRET"}
    for mk, mv in models.items():
        for k, v in mv.items():
            tag = "bool" if isinstance(v, bool) else "int" if isinstance(v, int) else (
                "float" if isinstance(v, float) else "str")
            rows["__path[]"].append(f"models/{mk}/{k}")
            rows["__type[]"].append(tag)
            rows["__value[]"].append(str(v).lower() if tag == "bool" else str(v))
    status, body = _post(h, "/config-tree/models", rows)
    assert status == 303, body[:400]
    conn = open_web_db(cfg.web_db_path)
    try:
        detail = " ".join(r[0] or "" for r in conn.execute("SELECT detail FROM audit_log"))
    finally:
        conn.close()
    assert "sk-LIVE-SECRET" not in detail and "[REDACTED]" in detail
