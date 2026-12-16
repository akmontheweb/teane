"""The application's packages, fetched for the type checker."""

from __future__ import annotations

import os

import pytest

from harness import type_packages as tp


@pytest.fixture
def uv(tmp_path, monkeypatch):
    """Stands in for ``uv``: notes each call and leaves one package."""
    calls: list[list[str]] = []
    result = {"rc": 0, "timed_out": False}

    async def run(argv, *, timeout, **kwargs):
        calls.append(argv)
        target = argv[argv.index("--target") + 1]
        os.makedirs(os.path.join(target, "fastapi"))
        return result["rc"], b"", b"no wheel", result["timed_out"]

    monkeypatch.setattr(tp, "run_subprocess_kill_on_timeout", run)
    monkeypatch.setattr(tp, "_uv", lambda: "uv")
    monkeypatch.setattr(tp, "CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setattr(tp, "_failed", set())
    return calls, result


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "ws"
    (ws / "server").mkdir(parents=True)
    (ws / "server" / "requirements.lock").write_text("fastapi==1\n")
    return ws


async def _fetch(ws, cfg=None, **kw):
    return await tp.fetch(
        str(ws), cfg or {}, **{"python_version": "3.12",
                               "allow_network": True, **kw})


def _left(tmp_path):
    return [d for home in (tmp_path / "cache").iterdir()
            for d in os.listdir(home)]


@pytest.mark.asyncio
async def test_fetched_once_and_again_when_the_lock_changes(
    uv, workspace, tmp_path,
):
    calls, _ = uv
    first = await _fetch(workspace)
    assert os.path.isdir(os.path.join(first, "fastapi"))
    assert await _fetch(workspace) == first and len(calls) == 1
    assert await _fetch(workspace, allow_network=False) == first
    (workspace / "server" / "requirements.lock").write_text("fastapi==2\n")
    second = await _fetch(workspace)
    assert second != first and len(calls) == 2
    assert _left(tmp_path) == [os.path.basename(second)]


@pytest.mark.asyncio
async def test_nothing_of_a_package_is_executed(uv, workspace):
    calls, _ = uv
    await _fetch(workspace)
    argv = calls[0]
    assert argv[argv.index("--only-binary") + 1] == ":all:"
    assert "--require-hashes" in argv and "--no-deps" in argv
    assert not str(argv[argv.index("--target") + 1]).startswith(str(workspace))


@pytest.mark.parametrize("failure", [{"rc": 1}, {"timed_out": True}])
@pytest.mark.asyncio
async def test_a_lock_that_cannot_be_fetched_is_tried_once(
    uv, workspace, tmp_path, failure,
):
    calls, result = uv
    result.update(failure)
    assert await _fetch(workspace) is None
    assert await _fetch(workspace) is None
    assert len(calls) == 1 and _left(tmp_path) == []


@pytest.mark.asyncio
async def test_without_a_lock_network_uv_or_leave(
    uv, workspace, tmp_path, monkeypatch,
):
    calls, _ = uv
    assert await _fetch(workspace, allow_network=False) is None
    assert await _fetch(workspace, {"fetch_packages": False}) is None
    assert await _fetch(tmp_path) is None
    monkeypatch.setattr(tp, "_uv", lambda: None)
    assert await _fetch(workspace) is None
    assert calls == []


@pytest.mark.asyncio
async def test_a_cache_that_cannot_be_written_stops_nothing(
    uv, workspace, tmp_path, monkeypatch,
):
    blocked = tmp_path / "file"
    blocked.write_text("")
    monkeypatch.setattr(tp, "CACHE_ROOT", str(blocked))
    assert await _fetch(workspace) is None
