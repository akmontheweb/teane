"""Infrastructure failures are not code defects (ADR-0011).

lumina run 2026-11-30: the Mac's DNS died mid-build. ``uv pip install`` failed
with ``dns error``, the smoke check reported ``PROD_IMPORT_SMOKE`` and the
failure went to the repair model — unreachable too — then to HITL, thirteen
times over, for 75 minutes. Nothing in the generated code was wrong.

A failure whose cause is the machine, the network or the account — not the
program under construction — must never be presented to a repair model, count
against a repair budget, or open a HITL menu. It is handled here:

1. **Detect** it with evidence (an unambiguous signature, or a weak one
   confirmed by an active probe), at the three places failures surface: the
   LLM gateway, the sandbox, and file/state writes.
2. **Wait in place**, probing with backoff, for a configured window. Most
   outages are short and waiting costs nothing.
3. **Suspend**: raise :class:`InfrastructureUnavailable`. The CLI commits the
   checkpoint, leaves the workspace exactly as it is (no rollback), writes a
   marker, prints one message that names the cause and the resume command, and
   exits ``infra.suspend_exit_code`` (75, ``EX_TEMPFAIL``).
4. **Resume** later with ``teane resume``, which probes the recorded cause
   first and refuses — or, with ``--wait-for-infra``, waits — until it clears.

The exception derives from ``BaseException`` (like ``HarnessConfigError``) so the
catch-all ``except Exception`` blocks in graph nodes cannot swallow it and turn
an outage back into a code problem.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as _dt
import errno
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from typing import Any, Awaitable, Callable, Optional

from harness import stall_watchdog

logger = logging.getLogger(__name__)

KIND_NETWORK = "network"
KIND_DISK = "disk"
KIND_DOCKER = "docker"
KIND_ACCOUNT = "provider_account"
KIND_PROVIDER = "provider_overloaded"

_KIND_LABEL = {
    KIND_NETWORK: "network / DNS unavailable",
    KIND_DISK: "disk full or not writable",
    KIND_DOCKER: "Docker daemon unavailable",
    KIND_ACCOUNT: "LLM provider rejected the account (credentials or balance)",
    KIND_PROVIDER: "LLM provider overloaded, rate-limited or down",
}

_KIND_FIX = {
    KIND_NETWORK: "Restore connectivity (check Wi-Fi / cable / router / VPN, and that DNS resolves).",
    KIND_DISK: "Free disk space (or restore write access) on the paths listed above.",
    KIND_DOCKER: "Start Docker Desktop / the Docker daemon and wait until `docker info` succeeds.",
    KIND_ACCOUNT: "Fix the provider API key or top up the account balance. No amount of waiting will clear this.",
    KIND_PROVIDER: "Wait for the provider to recover (its status page), or route the role to another provider in model_routing.",
}

DEFAULT_EXIT_CODE = 75  # EX_TEMPFAIL: "try again later" — distinct from a build failure.


# ---------------------------------------------------------------------------
# Config (``infra.*`` — every cap is configuration, none is hardcoded below)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class InfraConfig:
    enabled: bool = True
    probe_hosts: tuple[str, ...] = (
        "api.deepseek.com", "pypi.org", "files.pythonhosted.org",
        "registry.npmjs.org",
    )
    probe_timeout_seconds: float = 5.0
    in_place_wait_seconds: float = 600.0
    probe_interval_seconds: float = 15.0
    probe_interval_max_seconds: float = 60.0
    max_in_place_recoveries: int = 3
    min_free_disk_mb: int = 512
    clock_jump_seconds: float = 60.0
    hold_awake: bool = True
    suspend_exit_code: int = DEFAULT_EXIT_CODE
    marker_dir: str = "~/.harness/suspended"

    @classmethod
    def from_dict(cls, raw: Optional[dict[str, Any]]) -> "InfraConfig":
        raw = raw or {}
        d = cls()

        def _f(key: str, lo: float, hi: float) -> float:
            try:
                v = float(raw.get(key, getattr(d, key)))
            except (TypeError, ValueError):
                v = float(getattr(d, key))
            return min(max(v, lo), hi)

        def _i(key: str, lo: int, hi: int) -> int:
            try:
                v = int(raw.get(key, getattr(d, key)))
            except (TypeError, ValueError):
                v = int(getattr(d, key))
            return min(max(v, lo), hi)

        hosts = raw.get("probe_hosts", d.probe_hosts)
        if not isinstance(hosts, (list, tuple)):
            hosts = d.probe_hosts
        hosts = tuple(str(h).strip() for h in hosts if str(h).strip())
        return cls(
            enabled=bool(raw.get("enabled", d.enabled)),
            probe_hosts=hosts or d.probe_hosts,
            probe_timeout_seconds=_f("probe_timeout_seconds", 0.5, 60.0),
            in_place_wait_seconds=_f("in_place_wait_seconds", 0.0, 86400.0),
            probe_interval_seconds=_f("probe_interval_seconds", 0.05, 3600.0),
            probe_interval_max_seconds=_f("probe_interval_max_seconds", 0.05, 3600.0),
            max_in_place_recoveries=_i("max_in_place_recoveries", 0, 50),
            min_free_disk_mb=_i("min_free_disk_mb", 0, 10_000_000),
            clock_jump_seconds=_f("clock_jump_seconds", 5.0, 86400.0),
            hold_awake=bool(raw.get("hold_awake", d.hold_awake)),
            suspend_exit_code=_i("suspend_exit_code", 1, 255),
            marker_dir=str(raw.get("marker_dir", d.marker_dir)) or d.marker_dir,
        )


_config = InfraConfig()
_wait_forever = False


def configure(raw: Optional[dict[str, Any]]) -> InfraConfig:
    """Install ``config["infra"]`` for this process; returns the effective config."""
    global _config
    _config = InfraConfig.from_dict(raw)
    return _config


def get_config() -> InfraConfig:
    return _config


def set_wait_forever(value: bool) -> None:
    """``--wait-for-infra``: wait in place until healthy instead of for a window."""
    global _wait_forever
    _wait_forever = bool(value)


def wait_forever() -> bool:
    return _wait_forever


# ---------------------------------------------------------------------------
# The exception
# ---------------------------------------------------------------------------

class InfrastructureUnavailable(BaseException):
    """The machine, network or account — not the code — is why the run cannot go on.

    ``BaseException`` on purpose: node-level ``except Exception`` blocks must not
    swallow it (see module docstring).
    """

    def __init__(
        self,
        kind: str,
        detail: str,
        *,
        node: str = "",
        probes: Optional[list[dict[str, Any]]] = None,
        since: Optional[str] = None,
    ) -> None:
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail
        self.node = node
        self.probes = list(probes or [])
        self.since = since or _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")

    def __reduce__(self):  # keep picklable across process boundaries
        return (_rebuild, (self.kind, self.detail, self.node, self.probes, self.since))


def raise_if_not_a_failure(caught: BaseException) -> None:
    """Raise again what ``gather(return_exceptions=True)`` handed back and is no
    failed call: the run has to suspend, or is being cancelled."""
    if not isinstance(caught, Exception):
        raise caught


def _rebuild(kind, detail, node, probes, since):
    return InfrastructureUnavailable(kind, detail, node=node, probes=probes, since=since)


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class ProbeResult:
    target: str
    ok: bool
    detail: str = ""
    elapsed: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _split_target(target: str) -> tuple[str, int]:
    host, _, port = target.partition(":")
    try:
        return host, int(port) if port else 443
    except ValueError:
        return host, 443


def probe_host(target: str, timeout: float) -> ProbeResult:
    """Resolve ``target`` and open a TCP connection. Blocking; call via a thread."""
    host, port = _split_target(target)
    t0 = time.monotonic()
    try:
        # create_connection resolves (getaddrinfo) and connects, honouring the
        # timeout for the connect; resolution has its own OS-level limit, so the
        # caller bounds the whole probe with asyncio.wait_for.
        with socket.create_connection((host, port), timeout=timeout):
            pass
    except socket.gaierror as exc:
        return ProbeResult(target, False, f"DNS: {exc.strerror or exc}", time.monotonic() - t0)
    except OSError as exc:
        return ProbeResult(target, False, f"connect: {exc}", time.monotonic() - t0)
    return ProbeResult(target, True, "ok", time.monotonic() - t0)


async def _aprobe_host(target: str, timeout: float) -> ProbeResult:
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(probe_host, target, timeout), timeout=timeout + 2.0,
        )
    except (asyncio.TimeoutError, TimeoutError):
        return ProbeResult(target, False, f"timed out after {timeout:.0f}s", timeout)


async def probe_network(
    required: Optional[list[str]] = None, cfg: Optional[InfraConfig] = None,
) -> tuple[bool, list[ProbeResult]]:
    """Healthy when every ``required`` host connects (or, with none given, any
    configured probe host does). Returns the evidence either way."""
    cfg = cfg or _config
    targets = list(dict.fromkeys([*(required or []), *cfg.probe_hosts]))
    results = await asyncio.gather(
        *(_aprobe_host(t, cfg.probe_timeout_seconds) for t in targets)
    )
    by_target = {r.target: r for r in results}
    if required:
        healthy = all(by_target[t].ok for t in required)
    else:
        healthy = any(r.ok for r in results)
    return healthy, list(results)


# Default API hosts, used only to name the host a failing provider call should be
# probed against when the model registry gives no explicit ``api_base_url``.
_PROVIDER_HOSTS = {
    "deepseek": "api.deepseek.com",
    "anthropic": "api.anthropic.com",
    "openai": "api.openai.com",
    "google": "generativelanguage.googleapis.com",
    "moonshot": "api.moonshot.ai",
}


def provider_host(provider: str, api_base_url: str = "") -> str:
    """``host[:port]`` a provider call goes to, or ``""`` (local / unknown)."""
    if api_base_url:
        from urllib.parse import urlparse
        u = urlparse(api_base_url if "//" in api_base_url else f"//{api_base_url}")
        if u.hostname:
            if u.hostname in ("localhost", "127.0.0.1", "::1"):
                return ""
            default = 80 if u.scheme == "http" else 443
            return f"{u.hostname}:{u.port or default}"
    return _PROVIDER_HOSTS.get((provider or "").lower(), "")


def free_mb(path: str) -> float:
    probe = path
    while probe and not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    return shutil.disk_usage(probe or "/").free / (1024 * 1024)


def disk_paths(workspace_path: str = "") -> list[str]:
    paths = [os.path.expanduser("~/.harness")]
    if workspace_path:
        paths.insert(0, workspace_path)
    return paths


def check_disk(paths: list[str], floor_mb: Optional[int] = None) -> tuple[bool, list[ProbeResult]]:
    floor = _config.min_free_disk_mb if floor_mb is None else floor_mb
    out: list[ProbeResult] = []
    for p in paths:
        try:
            free = free_mb(p)
        except OSError as exc:
            out.append(ProbeResult(p, False, f"cannot stat: {exc}"))
            continue
        if os.path.exists(p) and not os.access(p, os.W_OK):
            out.append(ProbeResult(p, False, "not writable"))
            continue
        out.append(ProbeResult(p, free >= floor, f"{free:,.0f} MB free (floor {floor} MB)"))
    return all(r.ok for r in out), out


def docker_ok(timeout: float = 10.0) -> tuple[bool, list[ProbeResult]]:
    docker = shutil.which("docker")
    if not docker:
        return True, [ProbeResult("docker", True, "docker not installed — not applicable")]
    t0 = time.monotonic()
    try:
        r = subprocess.run(
            [docker, "info"], capture_output=True, timeout=timeout, text=True,
            encoding="utf-8", errors="replace",
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return False, [ProbeResult("docker info", False, str(exc), time.monotonic() - t0)]
    ok = r.returncode == 0
    detail = "ok" if ok else (r.stderr or r.stdout or "").strip()[:200]
    return ok, [ProbeResult("docker info", ok, detail, time.monotonic() - t0)]


async def probe_kind(
    kind: str, *, workspace_path: str = "", required_hosts: Optional[list[str]] = None,
) -> tuple[bool, list[ProbeResult]]:
    """Is the infrastructure behind ``kind`` healthy right now?"""
    if kind == KIND_NETWORK:
        return await probe_network(required_hosts)
    if kind == KIND_DISK:
        return check_disk(disk_paths(workspace_path))
    if kind == KIND_DOCKER:
        return await asyncio.to_thread(docker_ok)
    # KIND_ACCOUNT, KIND_PROVIDER: neither a refused account nor an overloaded
    # provider can be probed for without spending a request. The resumed run's
    # first call finds out, and a provider still overloaded is waited for again.
    return True, [ProbeResult(kind, True, "cannot be probed without a request — resume to find out")]


# ---------------------------------------------------------------------------
# Output classification (sandbox)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Classification:
    kind: str
    strong: bool
    evidence: str


# Unambiguous: these strings are produced only by the machine failing.
_STRONG: list[tuple[str, re.Pattern[str]]] = [
    (KIND_NETWORK, re.compile(
        r"dns error|failed to lookup address information|getaddrinfo eai_again"
        r"|npm (?:err!|error) code (?:eai_again|enotfound)"
        # Docker Hub refusing an anonymous pull for now: the registry's, not the code's.
        r"|toomanyrequests", re.I)),
    (KIND_DISK, re.compile(
        r"no space left on device|disk quota exceeded|\bENOSPC\b|database or disk is full"
        r"|disk i/o error", re.I)),
    (KIND_DOCKER, re.compile(
        r"cannot connect to the docker daemon|is the docker daemon running"
        r"|error during connect: .*docker|docker daemon is not running", re.I)),
]

# A name that does not resolve: the machine's fault when it is a host the tools
# download from, the program's when it is one the program chose ("db" in its
# database URL, "Name or service not known").
_NAME_FAILURE = re.compile(
    r"temporary failure in name resolution|could not resolve host"
    r"|name or service not known|nodename nor servname provided|getaddrinfo failed"
    r"|failed to establish a new connection: \[errno -?[23]\]", re.I)

# pip names the package it was after and not the host it could not find.
_PIP_FETCH = re.compile(r"pip\._vendor|'\)?\"?: /simple/", re.I)

# Plausibly infrastructure, plausibly the code under test: only counts when the
# active probe agrees (the network really is down, the disk really refuses).
_WEAK_DISK = re.compile(r"read-only file system", re.I)
_WEAK_NETWORK = re.compile(
    _NAME_FAILURE.pattern + r"|network is unreachable|no route to host"
    # A Docker pull or BuildKit step that could not reach its registry.
    r"|dial tcp[^\n]*(?:no such host|i/o timeout|connection refused)"
    r"|failed to resolve source metadata|error pulling image configuration|"
    r"failed to fetch|connection refused|connection timed out|connection reset by peer"
    r"|error sending request|max retries exceeded|readtimeouterror|ssl(?:error|: )"
    r"|tls handshake|temporary error in name|connecttimeout|connecterror"
    r"|request failed after \d+ retries"
    r"|npm (?:err!|error) (?:code (?:etimedout|econnreset|econnrefused)|network)", re.I)

# Output of a real test session is the program speaking, not the toolchain.
_TEST_SESSION = re.compile(r"(?m)^=+ test session starts =+|^collected \d+ items?\b")


def classify_output(text: str) -> Optional[Classification]:
    """Name the infrastructure cause of a failed sandbox run, or ``None``."""
    if not text or _TEST_SESSION.search(text):
        return None
    for kind, pat in _STRONG:
        m = pat.search(text)
        if m:
            return Classification(kind, True, _line_around(text, m.start()))
    for m in _NAME_FAILURE.finditer(text):
        # The line and the one before it ("Failed to fetch: <host>", then why).
        # Further up, a download that worked says nothing about the app's host.
        line = text.rfind("\n", 0, m.start())
        end = text.find("\n", m.end())
        near = text[text.rfind("\n", 0, max(line, 0)) + 1: end if end != -1 else None].lower()
        if _PIP_FETCH.search(near) or any(
            _split_target(h)[0].lower() in near for h in _config.probe_hosts
        ):
            return Classification(KIND_NETWORK, True, _line_around(text, m.start()))
    for kind, pat in ((KIND_NETWORK, _WEAK_NETWORK), (KIND_DISK, _WEAK_DISK)):
        m = pat.search(text)
        if m:
            return Classification(kind, False, _line_around(text, m.start()))
    return None


def _line_around(text: str, pos: int) -> str:
    start = text.rfind("\n", 0, pos) + 1
    end = text.find("\n", pos)
    return text[start: end if end != -1 else len(text)].strip()[:300]


def disk_error_kind(exc: BaseException) -> Optional[str]:
    """``KIND_DISK`` when ``exc`` is the disk refusing a write, else ``None``."""
    if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT, errno.EROFS):
        return KIND_DISK
    msg = str(exc).lower()
    if type(exc).__module__.split(".")[0] in ("sqlite3", "aiosqlite") and (
        "disk is full" in msg or "disk i/o error" in msg or "readonly database" in msg
    ):
        return KIND_DISK
    return None


def as_infrastructure(exc: BaseException, *, workspace_path: str = "") -> Optional["InfrastructureUnavailable"]:
    """If ``exc`` — or anything in its cause chain — is the disk refusing a
    write (checkpoint SQLite "disk is full", ENOSPC from a library), return the
    :class:`InfrastructureUnavailable` that describes it; else ``None``.
    Used at the run boundary so a crash caused by a full disk suspends instead
    of rolling the workspace back."""
    if not _config.enabled:
        return None
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, InfrastructureUnavailable):
            return cur
        if disk_error_kind(cur) is not None:
            _, probes = check_disk(disk_paths(workspace_path))
            return InfrastructureUnavailable(
                KIND_DISK, f"{type(cur).__name__}: {cur}",
                probes=[p.as_dict() for p in probes],
            )
        cur = cur.__cause__ or cur.__context__
    return None


def raise_if_disk_error(exc: BaseException, *, node: str = "", workspace_path: str = "") -> None:
    """Translate a disk-refused write into :class:`InfrastructureUnavailable`."""
    if disk_error_kind(exc) is None or not _config.enabled:
        return
    _, probes = check_disk(disk_paths(workspace_path))
    raise InfrastructureUnavailable(
        KIND_DISK, f"{type(exc).__name__}: {exc}", node=node,
        probes=[p.as_dict() for p in probes],
    ) from exc


def raise_if_disk_low(workspace_path: str, *, node: str = "") -> None:
    """Preflight: suspend BEFORE a write fails halfway, when free space is under the floor."""
    if not _config.enabled or _config.min_free_disk_mb <= 0:
        return
    ok, probes = check_disk(disk_paths(workspace_path))
    if not ok:
        bad = "; ".join(f"{p.target}: {p.detail}" for p in probes if not p.ok)
        raise InfrastructureUnavailable(
            KIND_DISK, f"free disk space is below the floor — {bad}", node=node,
            probes=[p.as_dict() for p in probes],
        )


# ---------------------------------------------------------------------------
# Waiting in place, then suspending
# ---------------------------------------------------------------------------

async def wait_until_healthy(
    kind: str, detail: str, *, node: str = "", workspace_path: str = "",
    required_hosts: Optional[list[str]] = None,
    probe: Optional[Callable[[], Awaitable[tuple[bool, list[ProbeResult]]]]] = None,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
) -> tuple[bool, list[ProbeResult]]:
    """Probe with backoff until healthy or the in-place window closes.

    Returns ``(healthy, last_probe_results)``. The window is
    ``infra.in_place_wait_seconds`` (or unbounded under ``--wait-for-infra``).
    ``monotonic`` is used for the deadline, so time the host spent asleep does
    not count against the window.
    """
    cfg = _config

    async def _probe() -> tuple[bool, list[ProbeResult]]:
        if probe is not None:
            return await probe()
        return await probe_kind(kind, workspace_path=workspace_path, required_hosts=required_hosts)

    healthy, results = await _probe()
    if healthy:
        return True, results
    window = float("inf") if _wait_forever else cfg.in_place_wait_seconds
    if window <= 0:
        return False, results
    t0 = time.monotonic()
    interval = cfg.probe_interval_seconds
    logger.warning(
        "[infra] %s — %s. Waiting in place (%s) for it to clear; no repair round or HITL is consumed.",
        _KIND_LABEL.get(kind, kind), detail[:200],
        "until it clears" if window == float("inf") else f"up to {window:.0f}s",
    )
    while True:
        remaining = window - (time.monotonic() - t0)
        if remaining <= 0:
            return False, results
        pause = min(interval, remaining)
        stall_watchdog.allow(pause)
        await sleep(pause)
        healthy, results = await _probe()
        if healthy:
            logger.warning(
                "[infra] %s cleared after %.0fs — continuing.",
                _KIND_LABEL.get(kind, kind), time.monotonic() - t0,
            )
            return True, results
        interval = min(interval * 1.5, cfg.probe_interval_max_seconds)


async def recover_or_suspend(
    hit: Classification, *, node: str = "", workspace_path: str = "",
    attempt: int = 0,
) -> bool:
    """Decide what a classified sandbox failure means.

    Returns ``False`` when it is NOT infrastructure (a weak signature the probe
    does not corroborate — treat as an ordinary failure). Returns ``True`` after
    the infrastructure recovered and the caller should retry. Raises
    :class:`InfrastructureUnavailable` when the wait window closes or
    ``infra.max_in_place_recoveries`` retries did not help.
    """
    cfg = _config
    if not cfg.enabled:
        return False
    if not hit.strong:
        healthy, probes = await probe_kind(hit.kind, workspace_path=workspace_path)
        if healthy:
            return False
    healthy, probes = await wait_until_healthy(
        hit.kind, hit.evidence, node=node, workspace_path=workspace_path,
    )
    if not healthy or attempt >= cfg.max_in_place_recoveries:
        raise InfrastructureUnavailable(
            hit.kind, hit.evidence, node=node, probes=[p.as_dict() for p in probes],
        )
    # Healthy by the host's reckoning but the sandbox still saw the failure on
    # the previous try: give it a beat before the retry.
    await asyncio.sleep(min(cfg.probe_interval_seconds, 5.0))
    return True


# ---------------------------------------------------------------------------
# Host sleep / wake
# ---------------------------------------------------------------------------

class ClockWatch:
    """Notice that the host slept: wall time advanced, monotonic time did not.

    ``time.monotonic`` excludes suspend on macOS and Linux, so across a sleep
    ``Δwall - Δmonotonic`` is the time spent asleep. A request that was open
    across it has a dead socket and will otherwise sit until its (long) timeout.
    """

    def __init__(self) -> None:
        self._wall = time.time()
        self._mono = time.monotonic()
        self.wakes: list[tuple[float, float]] = []  # (wall time of detection, seconds asleep)

    def poll(self, threshold: Optional[float] = None) -> float:
        """Seconds the host was asleep since the last poll (0.0 if none)."""
        thr = _config.clock_jump_seconds if threshold is None else threshold
        wall, mono = time.time(), time.monotonic()
        gap = (wall - self._wall) - (mono - self._mono)
        self._wall, self._mono = wall, mono
        if gap >= thr:
            self.wakes.append((wall, gap))
            del self.wakes[:-32]
            logger.warning(
                "[infra] host sleep detected — the machine was suspended for ~%.0fs. "
                "Connections that were open across it are dead; in-flight calls are "
                "retried, not counted as failures.", gap,
            )
            return gap
        return 0.0

    def woke_since(self, wall_time: float) -> bool:
        return any(w >= wall_time for w, _ in self.wakes)


_clock = ClockWatch()


def poll_clock() -> float:
    return _clock.poll()


def woke_since(wall_time: float) -> bool:
    return _clock.woke_since(wall_time)


class HostWoke(Exception):
    """An in-flight call was abandoned because the host slept under it."""


async def run_until_wake(awaitable: Awaitable[Any], *, poll_seconds: float = 2.0) -> Any:
    """Await ``awaitable``; if the host sleeps while it is pending, cancel it and
    raise :class:`HostWoke` so the caller can retry on a fresh connection."""
    if not _config.enabled:
        return await awaitable
    # The clock is shared: whichever call polls first after a wake records it,
    # and every other call that was open then has to read it from the record.
    _clock.poll()
    started = time.time()
    task = asyncio.ensure_future(awaitable)

    async def _watch() -> None:
        while True:
            await asyncio.sleep(poll_seconds)
            _clock.poll()
            if _clock.woke_since(started):
                return

    watcher = asyncio.ensure_future(_watch())
    try:
        done, _ = await asyncio.wait({task, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if task in done:
            return task.result()
        task.cancel()
        try:
            await task
        except BaseException:  # noqa: BLE001 — the cancelled call's own error is moot
            pass
        raise HostWoke("host woke from sleep; the open connection is assumed dead")
    finally:
        watcher.cancel()
        if not task.done():
            task.cancel()


def hold_awake() -> Optional["subprocess.Popen[bytes]"]:
    """macOS: take our own ``caffeinate -i`` assertion for the life of this process.

    Prevents idle sleep. It cannot prevent a closed lid on battery — that case is
    detected (:class:`ClockWatch`) and recovered, not avoided.
    """
    if sys.platform != "darwin" or not _config.hold_awake or not _config.enabled:
        return None
    exe = shutil.which("caffeinate")
    if not exe:
        return None
    try:
        return subprocess.Popen(
            [exe, "-i", "-w", str(os.getpid())],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Suspension marker, message, resume preflight
# ---------------------------------------------------------------------------

def _marker_path(session_id: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", session_id) or "session"
    return os.path.join(os.path.expanduser(_config.marker_dir), f"{safe}.json")


def resume_command(session_id: str, workspace_path: str = "") -> str:
    cmd = f"teane resume --session-id {session_id}"
    return f"{cmd} -w {workspace_path}" if workspace_path else cmd


def write_marker(session_id: str, exc: InfrastructureUnavailable, workspace_path: str = "") -> str:
    path = _marker_path(session_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "session_id": session_id, "kind": exc.kind, "detail": exc.detail,
        "node": exc.node, "since": exc.since, "workspace": workspace_path,
        "probes": exc.probes, "resume": resume_command(session_id, workspace_path),
        "exit_code": _config.suspend_exit_code,
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)
    return path


def read_marker(session_id: str) -> Optional[dict[str, Any]]:
    try:
        with open(_marker_path(session_id), encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def clear_marker(session_id: str) -> None:
    try:
        os.unlink(_marker_path(session_id))
    except OSError:
        pass


def list_markers() -> list[dict[str, Any]]:
    d = os.path.expanduser(_config.marker_dir)
    out: list[dict[str, Any]] = []
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return out
    for name in names:
        if name.endswith(".json"):
            try:
                with open(os.path.join(d, name), encoding="utf-8") as fh:
                    out.append(json.load(fh))
            except (OSError, ValueError):
                continue
    return out


def format_suspension(exc: InfrastructureUnavailable, session_id: str, workspace_path: str = "") -> str:
    lines = [
        "=" * 60,
        "INFRASTRUCTURE FAILURE — "
        + ("session suspended, not failed" if session_id else "nothing is wrong with the code"),
        f"  Cause:      {_KIND_LABEL.get(exc.kind, exc.kind)}",
        f"  Detail:     {exc.detail[:300]}",
        f"  Since:      {exc.since}",
    ]
    if exc.node:
        lines.append(f"  Interrupted: {exc.node}")
    for p in exc.probes[:6]:
        lines.append(f"  probe {'ok  ' if p.get('ok') else 'FAIL'} {p.get('target')}: {p.get('detail')}")
    fix = f"  Fix:        {_KIND_FIX.get(exc.kind, 'Resolve the failure above.')}"
    lines += [
        "  The workspace and checkpoint are intact; no repair round was spent and",
        "  no code was changed in response to this failure.",
        fix,
        f"  Resume:     {resume_command(session_id, workspace_path)}",
        "              (add --wait-for-infra to wait until it clears)",
    ] if session_id else [
        "  It stopped outside a build's steps. Nothing was changed because of it.",
        fix,
        "  Then:       run the same command again",
    ]
    lines += [
        f"  Exit code:  {_config.suspend_exit_code}",
        "=" * 60,
    ]
    return "\n".join(lines)


async def preflight_resume(session_id: str, workspace_path: str = "") -> tuple[bool, str]:
    """Before ``teane resume`` runs the graph: has the recorded cause cleared?

    Returns ``(ok, message)``. With no marker the session was not suspended for
    infrastructure and resume proceeds. With ``--wait-for-infra`` this waits.
    """
    marker = read_marker(session_id)
    if not marker:
        return True, ""
    kind = str(marker.get("kind", ""))
    ws = workspace_path or str(marker.get("workspace", ""))
    healthy, probes = await wait_until_healthy(
        kind, str(marker.get("detail", "")), workspace_path=ws,
    )
    if healthy:
        clear_marker(session_id)
        return True, f"[infra] {_KIND_LABEL.get(kind, kind)} has cleared — resuming session {session_id}."
    bad = "; ".join(f"{p.target}: {p.detail}" for p in probes if not p.ok) or "probe failed"
    return False, (
        f"[infra] Session {session_id} was suspended for: {_KIND_LABEL.get(kind, kind)} "
        f"(since {marker.get('since')}), and it has NOT cleared yet — {bad}.\n"
        f"        {_KIND_FIX.get(kind, '')}\n"
        f"        Re-run `teane resume --session-id {session_id}` once it has, "
        f"or add --wait-for-infra to wait."
    )


def reset_for_tests() -> None:
    global _config, _wait_forever, _clock
    _config = InfraConfig()
    _wait_forever = False
    _clock = ClockWatch()
