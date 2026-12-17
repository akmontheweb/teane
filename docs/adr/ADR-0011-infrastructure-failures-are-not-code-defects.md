# ADR-0011: Infrastructure Failures Are Not Code Defects — Detect, Wait, Suspend, Resume

**Status:** Accepted. Shipped 2026-11-30. Not yet validated on a live run.
**Date:** 2026-11-30
**Deciders:** Teane harness maintainers
**Related:** [[ADR-0010]] (the in-build test loop — its repair and HITL machinery is what an outage was wrongly feeding), FR-091, SPEC_ARCHITECTURE §5.106, RUNBOOK §22.

## Context

lumina run `lumina-20261130`, 17:25 IST. At about 17:36 the Mac lost working DNS. Nothing about the generated code changed, and the harness spent the next 75 minutes treating the outage as a code problem:

| What failed | How the harness read it | Result |
|---|---|---|
| `uv pip install` inside the sandbox: `dns error` | a `PROD_IMPORT_SMOKE` diagnostic (13 times) | sent to the repair model |
| the repair model's own provider call: `ConnectTimeout` | "LLM returned empty content" | routed to HITL (6 times, auto-resumed) |
| one patching call on a dead socket | a read timeout, 900 s later | 15 minutes lost, three stall dumps |
| every retry | a repair round | the repair budget drained on a loop that could not succeed |

The harness already knew how to pause and resume — LangGraph checkpoints every node and `teane resume` restarts from the last boundary. What it lacked was the *classification*: a failure whose cause is the machine, the network or the account was never distinguished from one whose cause is the program under construction. Disk-full, a stopped Docker daemon and a sleeping laptop were not handled at all (a laptop that slept was indistinguishable from a hung model call; a closed lid had already ended an earlier run).

## Decision

An **infrastructure failure** — network/DNS, disk, Docker daemon, provider account (credentials or balance), host sleep — is detected, waited out in place for a bounded window, and otherwise **suspends** the session. It is never shown to a repair model, never consumes a repair round, and never opens a HITL menu.

1. **A new exception, `InfrastructureUnavailable`** (`harness/infra.py`), deriving from `BaseException` as `HarnessConfigError` does, so the `except Exception` blocks in graph nodes cannot swallow it and turn an outage back into a code problem.
2. **Detection at three chokepoints**, each before anything routes to repair:
   - *Gateway* — a connection failure that survives the cool-off and has no reachable fallback; a hung read **when the network probe also fails** (a hung read on a healthy network is still the model's problem); HTTP 502/503/504 after retries; HTTP 401/402 or an "insufficient balance" body (account).
   - *Sandbox* (`SandboxExecutor.run`, so the compiler, smoke check, acceptance and test runners all benefit) — output matching an **unambiguous** machine signature (`dns error`, `Temporary failure in name resolution`, `No space left on device`, `Cannot connect to the Docker daemon`, …) or a **weak** one (`Failed to fetch`, `Connection refused`, …) that an active probe confirms. Output that contains a pytest session is never classified: that is the program speaking.
   - *Writes* — `ENOSPC`/`EDQUOT`/`EROFS` and SQLite "disk is full" in the patcher's atomic write; the same found through the cause chain at the run boundary (a checkpoint write that fails); and a free-space preflight before the build.
3. **Evidence, not guesses.** A weak signature that the probe does not corroborate stays an ordinary failure, so a bad version pin (a 404, "no solution found") still goes to repair.
4. **Wait in place, then suspend.** Probes run with backoff for `infra.in_place_wait_seconds` (default 600). If the cause clears, the same call or command is re-issued — at most `infra.max_in_place_recoveries` times in a row, so an outage that keeps returning cannot become an endless loop. Otherwise the CLI commits the checkpoint, **leaves the workspace exactly as it is** (no rollback, no stash pop), writes a marker, prints one message naming the cause, the probe evidence and the exact resume command, and exits `infra.suspend_exit_code` (75, `EX_TEMPFAIL`) — distinct from every build-failure code so a wrapper can retry.
5. **Resume probes first.** `teane resume` reads the marker, probes the recorded cause, and refuses (exit 75) while it persists; `--wait-for-infra` waits until it clears. `--wait-for-infra` on `build`/`patch`/`deploy` removes the window altogether.
6. **Sleep.** The host sleeping is detected as wall time advancing while monotonic time does not (monotonic excludes suspend on macOS and Linux). A provider call open across a sleep is cancelled at once and re-sent as a connection failure — the socket is dead and would otherwise wait out its timeout. The harness holds its own `caffeinate -i` on macOS; a closed lid on battery cannot be prevented, only detected and recovered.
7. **Every number is configuration** (`infra.*`, documented in `config_help.md`).

### What was deleted

- The gateway's "primary unreachable after network cool-off → empty response → HITL" path for network failures (the fallback model is still tried first when one is configured).
- The assumption in the sandbox facade that a non-zero exit is always the program's. A machine failure now never becomes a `PROD_IMPORT_SMOKE` diagnostic; that diagnostic remains for failures the probe says are the code's.

## Consequences

- An outage costs wall-clock time and no money: nothing is billed for a call that never connected, no repair round is spent, and the work done so far survives.
- A suspended run is parked **at the node the outage interrupted**; `resume` re-runs that node and none before it (proved against the real LangGraph checkpointer in `tests/test_infra_failures.py::TestResumeSemantics`). Patch application is idempotent enough for this: an LLM call fails before any file is written.
- Because the repair-gate counters are reset on resume already, an outage can never exhaust them.
- A call lost to a host sleep is not charged beyond what the provider actually billed (a `ConnectError` is never a billed attempt).
- Account failures (401/402) suspend rather than abort, which keeps the work; the marker cannot probe for them, so resume simply tries again.

### Limits

- A weak-signature failure on a network that is up from the host's point of view but down inside the container (Docker Desktop DNS) is retried `max_in_place_recoveries` times and then suspends, rather than being diagnosed precisely.
- A closed lid on battery still stops the run; it is detected on wake and the in-flight call is retried.
- The detection is by output signature; a tool that words a DNS failure differently will be treated as an ordinary failure until its phrasing is added to `infra._STRONG`.
- Not yet exercised against a real outage.

## Amendment, 2026-12-17

Found reviewing the code base; see SPEC_ARCHITECTURE §5.24 and §5.106.

- A provider that keeps answering 429 or any 5xx is infrastructure too. Such calls used to go to a local model whose context is half a build prompt.
- A name that does not resolve counts as the machine's fault outright only beside a host in `infra.probe_hosts`; otherwise the probe has to agree. "Read-only file system" always needs the probe. Both suspended a run over a mistake in the application.
- Of several calls open when the machine slept, only the first to poll the shared clock noticed. Each now reads the record of wakes.

Three gaps found in review the same day: calls made side by side
(`gather(return_exceptions=True)`) took an outage for one failed call among
others, so the run went on without it (`infra.raise_if_not_a_failure`); what an
interrupted node had spent was never charged (`graph._charge_interrupted_work`,
on resume); and the stall watchdog reported a deliberate wait as a stall
(`stall_watchdog.allow`).
