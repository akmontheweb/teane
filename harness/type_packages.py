"""The application's Python packages, where a type checker can read them.

Builds install them inside a container, so on the host every ``import
fastapi`` is unresolved and the checker sees nothing of the code that uses it.
This fetches the versions the workspace's lock names, for the Python the
application runs on, into a cache outside the workspace.

Nothing is executed: prebuilt wheels only, each checked against its hash in
the lock. One directory per workspace, replaced when the lock changes.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import sys
import tempfile
from typing import Any, Optional

from harness.sandbox import run_subprocess_kill_on_timeout

logger = logging.getLogger(__name__)

CACHE_ROOT = "~/.harness/type_packages"
_LOCKS = ("server/requirements.lock", "requirements.lock")

#: Locks that could not be fetched, so a package without a wheel costs one
#: attempt per process and not one per batch.
_failed: set[str] = set()


def venv_in(workspace: str) -> str:
    """The name of a virtualenv at the workspace root, or ``""``."""
    for name in (".venv", "venv"):
        if os.path.isfile(os.path.join(workspace, name, "pyvenv.cfg")):
            return name
    return ""


def _uv() -> Optional[str]:
    beside = os.path.join(os.path.dirname(sys.executable), "uv")
    return shutil.which("uv") or (beside if os.access(beside, os.X_OK) else None)


async def fetch(
    workspace: str, cfg: dict[str, Any], *,
    python_version: str, allow_network: bool,
) -> Optional[str]:
    """Directory holding the locked packages, or ``None`` when there is no
    lock, no network or no way to fetch them. Never raises."""
    if not cfg.get("fetch_packages", True):
        return None
    tmp = ""
    try:
        lock = next(
            (p for p in (os.path.join(workspace, rel) for rel in _LOCKS)
             if os.path.isfile(p)), "")
        if not lock:
            return None
        with open(lock, "rb") as fh:
            digest = hashlib.sha256(
                python_version.encode() + b"\n" + fh.read()).hexdigest()[:24]
        owner = hashlib.sha256(
            os.path.realpath(workspace).encode("utf-8", "replace")
        ).hexdigest()[:16]
        home = os.path.join(os.path.expanduser(CACHE_ROOT), owner)
        target = os.path.join(home, digest)
        if os.path.isdir(target):
            return target
        uv = _uv()
        if not uv or not allow_network or digest in _failed:
            return None
        os.makedirs(home, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix=".fetch-", dir=home)
        rc, _out, err, timed_out = await run_subprocess_kill_on_timeout(
            [uv, "pip", "install", "--quiet", "--python", sys.executable,
             "--target", tmp, "--python-version", python_version,
             "--python-platform", "linux", "--only-binary", ":all:",
             "--no-deps", "--require-hashes", "-r", lock],
            timeout=float(cfg.get("fetch_timeout_seconds", 120)),
        )
        if rc != 0 or timed_out:
            _failed.add(digest)
            logger.warning(
                "[type_packages] Could not fetch the packages in %s (%s); type "
                "checking goes on without them.", os.path.basename(lock),
                "timed out" if timed_out
                else err.decode("utf-8", "replace").strip()[-300:])
            return None
        try:
            os.rename(tmp, target)
        except OSError:
            # Another session fetched the same lock first.
            if not os.path.isdir(target):
                raise
        for old in os.listdir(home):
            if old != digest and not old.startswith(".fetch-"):
                shutil.rmtree(os.path.join(home, old), ignore_errors=True)
        return target
    except Exception as exc:  # noqa: BLE001 — the gate only ever adds signal
        logger.warning("[type_packages] %s; type checking goes on without "
                       "the application's packages.", exc)
        return None
    finally:
        if tmp and os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)
