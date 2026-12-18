"""Web-interface review, item 6: what the dashboard reads from session logs."""

from __future__ import annotations

import json
import os
import threading
import time

import pytest

from harness import dashboard as d
from harness.dashboard import (
    DashboardConfig, cost_burn_series, iter_session_events, list_sessions,
    reset_shared_state, session_event_window, session_log_files,
    tail_session_events, tail_session_stdout,
)


@pytest.fixture
def cfg(tmp_path):
    reset_shared_state()
    c = DashboardConfig.from_config({"dashboard": {
        "log_dir": str(tmp_path / "logs"), "web_db_path": str(tmp_path / "web.db"),
        "memory_dir": str(tmp_path / "mem"), "enabled": True,
    }})
    os.makedirs(c.log_dir)
    yield c
    reset_shared_state()


def _write(path, events, mode="w"):
    with open(path, mode, encoding="utf-8") as f:
        for e in events:
            f.write((e if isinstance(e, str) else json.dumps(e)) + "\n")


def _call(ts, cost):
    return {"event": "llm_call", "ts": ts, "cost_usd": cost, "tokens_in": 10, "tokens_out": 5}


def test_cost_is_not_cut_off_after_5000_events(cfg):
    p = os.path.join(cfg.log_dir, "big.jsonl")
    _write(p, [{"event": "session_start", "ts": "2026-12-18T10:00:00+00:00"}])
    _write(p, [_call(f"2026-12-18T10:{i // 60 % 60:02d}:{i % 60:02d}+00:00", 0.001)
               for i in range(6500)], mode="a")
    total = cost_burn_series(cfg)["datasets"][0]["data"][-1]
    assert total == pytest.approx(6.5, abs=1e-3)       # 5000 events gave 5.0
    assert list_sessions(cfg)[0].total_cost_usd == pytest.approx(6.5, abs=1e-3)


def test_cost_burn_merges_points_but_keeps_the_exact_total(cfg):
    cfg.cost_burn_max_points = 50
    p = os.path.join(cfg.log_dir, "big.jsonl")
    _write(p, [_call(f"2026-12-18T10:{i // 60:02d}:{i % 60:02d}+00:00", 0.01)
               for i in range(1000)])
    out = cost_burn_series(cfg)
    assert len(out["labels"]) <= 50
    assert out["datasets"][0]["data"][-1] == pytest.approx(10.0)
    assert sum(out["datasets"][1]["data"]) == pytest.approx(10.0)


def test_rotated_parts_are_read_oldest_first(cfg):
    base = os.path.join(cfg.log_dir, "rot.jsonl")
    _write(base + ".2", [{"event": "session_start", "ts": "2026-12-18T09:00:00+00:00",
                          "workspace_path": "/w"}, _call("2026-12-18T09:00:01+00:00", 1.0)])
    _write(base + ".1", [_call("2026-12-18T09:30:00+00:00", 2.0)])
    _write(base, [_call("2026-12-18T10:00:00+00:00", 4.0)])
    assert [os.path.basename(x) for x in session_log_files(base)] == [
        "rot.jsonl.2", "rot.jsonl.1", "rot.jsonl"]
    s = list_sessions(cfg)[0]
    assert s.total_cost_usd == 7.0 and s.workspace_path == "/w"
    assert s.started_at == "2026-12-18T09:00:00+00:00"
    assert len(list(iter_session_events(base))) == 4
    # the .jsonl.1 files are not sessions of their own
    assert len(list_sessions(cfg)) == 1


def test_a_long_rotated_run_still_counts_as_running(cfg):
    base = os.path.join(cfg.log_dir, "live.jsonl")
    _write(base + ".1", [{"event": "session_start", "ts": "2026-12-18T09:00:00+00:00"}])
    _write(base, [_call("2026-12-18T10:00:00+00:00", 1.0)])
    assert [r["session_id"] for r in d.list_running_sessions(cfg)] == ["live"]


@pytest.mark.parametrize("bad", ["n/a", "Infinity", "NaN", None, [], {"x": 1}, "1e999"])
def test_a_bad_number_in_a_log_line_does_not_break_the_pages(cfg, bad):
    p = os.path.join(cfg.log_dir, "bad.jsonl")
    _write(p, [
        {"event": "session_start", "ts": "2026-12-18T10:00:00+00:00"},
        {"event": "llm_call", "ts": "2026-12-18T10:00:01+00:00", "cost_usd": bad,
         "tokens_in": bad, "tokens_out": bad, "prompt_tokens": bad},
        _call("2026-12-18T10:00:02+00:00", 0.5),
        {"event": "session_end", "ts": "2026-12-18T10:00:03+00:00", "exit_code": bad},
        "{ this is not json",
    ])
    s = list_sessions(cfg)[0]
    assert s.total_cost_usd == 0.5
    assert cost_burn_series(cfg)["datasets"][0]["data"][-1] == 0.5
    json.dumps(cost_burn_series(cfg))             # strict JSON: no NaN / Infinity
    for route in (d._route_status, d._route_sessions):
        assert route(cfg, {})[0] == 200


def test_absurd_timestamps_are_ignored_not_fatal(cfg):
    assert d._parse_iso_utc("0001-01-01T00:00:00+14:00") is None
    assert d._parse_iso_utc("not a time") is None
    p = os.path.join(cfg.log_dir, "t.jsonl")
    _write(p, [{"event": "llm_call", "ts": "0001-01-01T00:00:00+14:00", "cost_usd": 1},
               _call("2026-12-18T10:00:00+00:00", 2.0)])
    assert cost_burn_series(cfg)["datasets"][0]["data"] == [2.0]


def test_session_detail_shows_start_and_end_with_times(cfg):
    p = os.path.join(cfg.log_dir, "det.jsonl")
    _write(p, [{"event": f"e{i}", "ts": f"2026-12-18T10:00:{i % 60:02d}+00:00"} for i in range(500)])
    first, last, total = session_event_window(p, head=60, tail=140)
    assert (len(first), len(last), total) == (60, 140, 500)
    assert first[0]["event"] == "e0" and last[-1]["event"] == "e499"
    page = d._render_session_detail(cfg, "det")
    assert "e499" in page and "e0<" in page and "300 events not shown" in page
    assert "2026-12-18T10:00:00" in page               # ts column no longer blank


def test_schedule_page_survives_a_null_section_and_a_bad_duration(cfg, tmp_path):
    import sqlite3
    cfg.schedule_db = str(tmp_path / "sched.db")
    conn = sqlite3.connect(cfg.schedule_db)
    conn.execute("CREATE TABLE schedule_runs (job_name, started_at, ended_at, exit_code, "
                 "duration_sec, log_path)")
    conn.execute("INSERT INTO schedule_runs VALUES ('j','a','b',0,'soon','/l')")
    conn.commit()
    conn.close()
    cfgfile = tmp_path / "config.json"
    cfgfile.write_text(json.dumps({"schedule": None}))
    cfg.config_path = str(cfgfile)
    assert "Run history" in d._render_schedule(cfg)


def test_a_cli_run_that_is_writing_is_live_not_killed(cfg):
    p = os.path.join(cfg.log_dir, "cli.jsonl")
    _write(p, [{"event": "session_start", "ts": "2026-12-18T10:00:00+00:00"}])
    assert d._log_is_live(cfg, p)
    old = time.time() - cfg.live_log_window_seconds - 60
    os.utime(p, (old, old))
    assert not d._log_is_live(cfg, p)
    os.utime(p, None)
    _write(p, [{"event": "session_end", "ts": "x", "exit_code": 0}], mode="a")
    assert not d._log_is_live(cfg, p)
    # With a session_end the end card is shown (the run is over).
    assert d._render_session_end_card(cfg, "cli", p) != ""


# --- live tail ------------------------------------------------------------

def test_tail_starts_near_the_end_and_loses_nothing(tmp_path):
    p = str(tmp_path / "s.jsonl")
    _write(p, [{"event": f"e{i}"} for i in range(1000)])
    got = [e["event"] for e in tail_session_events(p, replay_lines=10, follow=True,
                                                   poll_interval=0.01, idle_polls_before_giveup=5)]
    assert got == [f"e{i}" for i in range(990, 1000)]      # not the first 2000 / not all
    everything = list(tail_session_events(p, follow=False))
    assert len(everything) == 1000                          # and no 2000-line stop


def test_tail_never_drops_a_half_written_line(tmp_path):
    p = str(tmp_path / "s.jsonl")
    _write(p, [{"event": "a"}])
    seen: list = []

    def run():
        for e in tail_session_events(p, replay_lines=5, follow=True,
                                     poll_interval=0.01, idle_polls_before_giveup=40):
            seen.append(e["event"])

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.15)
    with open(p, "a") as f:
        f.write('{"event": "b", "pad": "xx')
        f.flush()
        time.sleep(0.15)
        f.write('xx"}\n')
        f.flush()
    t.join(5)
    assert seen == ["a", "b"]


def test_tail_restarts_when_the_file_is_rotated(tmp_path):
    p = str(tmp_path / "s.jsonl")
    _write(p, [{"event": f"old{i}", "pad": "x" * 50} for i in range(20)])
    seen: list = []

    def run():
        for e in tail_session_events(p, replay_lines=0, follow=True,
                                     poll_interval=0.01, idle_polls_before_giveup=40):
            seen.append(e["event"])

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.15)
    _write(p, [{"event": "new"}])                         # smaller file: rotated
    t.join(5)
    assert seen == ["new"]


def test_stdout_tail_gives_up_when_nothing_is_running(tmp_path):
    p = str(tmp_path / "s.jsonl.stdout")
    open(p, "w").write("one\ntwo\n")
    t0 = time.time()
    got = [x["text"] for x in tail_session_stdout(p, replay_lines=10, follow=True,
                                                  poll_interval=0.01, idle_polls_before_giveup=5)]
    assert got == ["one", "two"] and time.time() - t0 < 3


@pytest.mark.parametrize("count,expect", [(0, 12), (1, 8), (2, 4), (3, 0), (99, 0)])
def test_start_offset_of_last_lines(tmp_path, count, expect):
    p = tmp_path / "f"
    p.write_bytes(b"aaa\nbbb\nccc\npartial")            # complete lines end at 12
    assert d._start_offset_of_last_lines(str(p), count) == expect
