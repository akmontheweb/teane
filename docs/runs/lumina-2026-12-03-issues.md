# lumina build — run of 2026-12-03

| | |
|---|---|
| Session | `01a23d2a-6b97-7130-ae9e-b8350e6253db` |
| Harness commit | `0d81e79` |
| Started | Thu 2026-12-03 23:58 IST (off-peak) |
| Command | `teane build -w ~/Projects/lumina --reuse-specs true --agile true -y` |
| Log | `~/.harness/runs/lumina-20261203.log` |
| Budget | $12.00 session cap; DeepSeek balance $19.66 at start |
| Ended | Fri 2026-12-04 00:45:54 IST (48 minutes) |
| Status | **failed, exit 1**: headless auto-resume cap 18/18. First batch (112) not sealed; $4.39 of $12 spent; 518 model responses |

First live build with the infrastructure-failure handling (ADR-0011), the tool-pairing fix, the app-contract conventions and probes (ADR-0013), the frontend build gate (ADR-0014) and deterministic build and deploy (ADR-0015).

## How the run ended

The build was **green at 00:40:10**. It then failed on a file the harness had just written itself:

1. 00:43:29 — test generation wrote `server/tests/test_clock.py`, testing the app's clock module.
2. 00:43:31 — the harness's own hygiene rule rejected the calls in that file (issue 7).
3. From then on, static preflight skipped the sandbox, so no tests ran again (issue 9).
4. The test reviewer refused repair's edits to the file (11 refusals), correctly: they replaced a frozen date with the real date (issue 10).
5. The refusals were counted as search-text misses, and the one-shot rewrite recovery was armed 6 times and delivered 0 times (issue 8).
6. 00:45:54 — auto-resumes reached 18/18. Parking could not help: it needs a failing pytest function. Much of that allowance had already gone on the timezone tests (issue 1).

Every link in this chain is harness behaviour. The app code was not what stopped the run.

Not reached: a sealed batch, any later batch, the end-of-run image verification (ADR-0015), and deploy.

## Issues

Numbered in the order found. The ones that ended the run are 7 to 10, with issue 1 the largest cost. "Confirmed" means I checked the cause in code or in the generated files; "likely" means inferred from logs.

### 1. `freeze_today` destroys timezone behaviour, so timezone tests cannot pass — harness bug, confirmed

- **What happened:** from about 00:29, `test_timezone_boundary_uses_local_date_not_utc` and similar tests fail round after round. The reflection judge keeps returning DISTRACTION or REGRESSION; HITL trips and a blocker is parked.
- **Root cause:** clock discovery (`acceptance_gen._module_date_provider_of`) accepts a module-level date function with up to two parameters. It chose the app's `local_today(tz)`, which converts "now" into the caller's timezone. The rendered conftest replaces it with `lambda *_a, **_k: <pinned date>`, which returns the same date for every timezone. A test that freezes 15 July and asks for `Pacific/Kiritimati` expects 16 July and can never get it.
- **Evidence:** `tests/acceptance/conftest.py` has `_CLOCK_SYMBOL = 'local_today'`; `server/app/services/birthday_service.py:88` is `def local_today(tz: ZoneInfo) -> date`. Repair added a helper `local_today_from_utc` (three copies at one point, referenced nowhere) trying to satisfy it.
- **Potential solutions:**
  1. Pin an **instant**, not a date: for a helper that takes a timezone, patch it with `lambda tz=None: pinned_noon_utc.astimezone(tz).date()`. Timezone behaviour then stays real. (Preferred.)
  2. Only accept zero-argument providers as the seam, and tell the contract skill (`contract_time.md`) that the single seam is `now() -> datetime` in UTC, with dates derived from it.
  3. Give scenarios `freeze_now(instant)` beside `freeze_today(date)` for timezone criteria.
- **Also worth doing:** before parking, check whether a failing test freezes the clock and sends a timezone header while the seam takes a timezone, and report it as a harness contradiction.
- **Cost:** from about 00:29 to 00:39, nine to ten HITL auto-resumes and about $1.2 of calls on tests that could not pass. At 00:39 all three were parked as expected failures (1 at 00:29, 2 at 00:39), so their criteria end **unverified because of the harness**, not the app. Repair also changed `birthday_service.py` repeatedly while chasing them, so the app's timezone code should be reviewed after the run.

### 2. No story writes the frontend entry files — confirmed

- **What happened:** the first frontend build (00:05) failed with `Could not resolve entry module "index.html"`. `client/index.html`, `src/main.tsx`, `src/App.tsx` and `src/index.css` did not exist; they were created at 00:08:41 by the second repair.
- **Root cause:** patching is scoped to each story's `scope_files`, which name pages and components, never the application shell. ADR-0015 renders the toolchain configs but not the entry files. Before the client build gate (ADR-0014) nothing built the client, so the gap was invisible.
- **Potential solutions:**
  1. Have `appbuild.sync_client_files` seed `index.html`, `src/main.tsx`, `src/index.css` and a minimal `src/App.tsx` **if absent** (seeded, not protected, so the model can extend them). (Preferred: deterministic and free.)
  2. Or add an application-shell story to every web decomposition.

### 3. That diagnostic pointed at the wrong file and cost a whole repair round — confirmed

- **What happened:** the error was anchored on `client/package.json`. Repair #1 made **27 model calls** (about 2.45M cumulative prompt tokens, about $0.16 by budget delta), read the harness-owned configs, asked for a `glob` tool call that was dropped, and produced no patch.
- **Root causes:**
  - `client_build.diagnostics_from_output` / the image diagnostics only recognise `src/…` paths, so `Could not resolve entry module "X"` falls back to the manifest.
  - Repair has no cheap way to list files; a `glob` call "had no DSL form and was dropped".
  - The repair loop re-dispatched about 115k tokens per file read with no per-iteration cap on read round trips that was reached usefully.
- **Potential solutions:** map `Could not resolve entry module "X"` to `client/X` with the message "this file does not exist; create it"; resolve or stop offering `glob` in repair; cap read-only round trips per repair iteration and force a patch.

### 4. The same helper added repeatedly — likely patcher/repair behaviour

- **What happened:** `birthday_service.py` held three identical `local_today_from_utc` definitions at about 00:30.
- **Likely cause:** repeated insert-at-block edits across rounds are not idempotent when the model re-sends them, and the lint step did not stop the build on the redefinition.
- **Potential solutions:** reject an insert whose content defines a top-level name that already exists in the file; treat F811 as blocking in the repair loop.

### 5. `Repair #N complete … cost=` under-reports — likely

- Repair #1 logs `cost=$0.061` while `budget_left` fell by about $0.16 over the same iteration (11.6547 → 11.4955). The budget itself appears right; the per-repair figure does not.
- The `[budget] Per-stage spend` line at the end sums to about $0.65 against $4.39 actually spent.
- **Potential solution:** sum per-call costs for both log lines, and keep stage totals across auto-resumes.

### 6. Chasing impossible tests broke working code for a time — consequence of issue 1, confirmed in the log

- **What happened:** after the timezone tests were parked (00:39:31), the reflection judge reported that the earlier patches to `birthday_service.py` had fixed the original assertions but introduced three new failures (age badge and upcoming-feed tests). At 00:39:59 the harness logged `REVERT detected … returned to a state already seen this session (streak=5)` and `CONTRADICTION proved on server/app/services/birthday_service.py`.
- **Root cause:** repair edits production code to satisfy a test the harness itself made unsatisfiable, and nothing rolls those edits back when the test is parked.
- **Outcome:** the build was green again at 00:40:10, so the breakage did not outlast the run. The cost was the rounds spent undoing it.
- **Potential solutions:** when a blocker is parked, restore the files repair changed only for that blocker to their state before the first attempt; or snapshot before each repair series and keep the snapshot that passed the most tests.

### 7. A hygiene rule rejects the app's own clock helper — harness bug, confirmed

- **What happened:** at 00:43:29 test generation created `server/tests/test_clock.py`. Two seconds later `static-preflight` reported `NAIVE_LOCAL_DATE_IN_TEST` on it, and kept reporting it until the run ended.
- **Root cause:** `test_hygiene.naive_date_diagnostics` flags every zero-argument call named `today`, `now` or `utcnow`, whatever it is called on. The flagged calls are `clock.today()` / `clock.now()`, the application's own UTC clock. The rule's message tells the test to use exactly that. The ADR-0013 contract (`contract_time.md`) makes these calls the expected style, so two harness rules contradict each other.
- **It also reports one call per file** (`break` after the first match). The file calls the clock several times, so fixing the reported line only surfaces another: the finding was at line 15, then at line 26 (`result = clock.today()`). It still reproduces on the final file.
- **Evidence:** `harness/test_hygiene.py:182` (`if name not in ("today", "now", "utcnow")`, no check of what it is called on) and the `break` at the end of the loop.
- **Potential solutions:** flag only standard-library calls (`date.today()`, `datetime.now()`, `datetime.utcnow()`), resolved through the file's imports, and never a call on a first-party module. (Preferred.) Report every match, not the first. Run the same hygiene checks on generated tests at birth, so a rejected file is regenerated by its author instead of reaching repair.
- **Note:** this one is partly mine: ADR-0013 introduced the convention without checking it against the existing hygiene rules.

### 8. The stuck-file rewrite recovery never reaches repair — harness bug, confirmed

- **What happened:** `Stuck-target REWRITE recovery armed … will route back to repair_node` was logged 6 times. The router's matching line ("Routing back to repair_node for one REWRITE_FILE-only round") was logged **0** times; each time it went to HITL about a second later.
- **Root cause:** the signal is stored in `node_state.stuck_rewrite_signal_paths`. `node_state` is replaced, not merged, and the static-preflight early return in `compiler_node` (`harness/graph.py`, about line 17600) builds a fresh dict. The signal is gone before `route_after_compiler` reads it. The other early returns in the same function copy the previous state.
- **Why tests missed it:** `tests/test_stall_tripwire_reset.py` hands the router a state containing the signal; nothing runs it through `compiler_node`.
- **Also:** the HITL text then states that the recovery round "already spent its one shot". It never ran.
- **Potential solutions:** give the signal its own state channel, as ADR-0015 did for `deployment_status` after the same class of bug (preferred), or copy `node_state` in that return. Either way, test through the compiled graph and audit the other keys read from `node_state` after another node has run.

### 9. A hygiene finding stops every test from running — harness design, confirmed

- **What happened:** from 00:43:31 every compile logged "Static preflight found 1 defect(s) that cannot survive execution … skipping the sandbox build". No test ran again.
- **Root cause:** `static_preflight` appends `run_test_hygiene_checks` to its findings, and any finding skips the sandbox. A local-date call can perfectly well execute; it is a risk of flakiness, not a crash.
- **Consequences:** repair got no feedback except the finding itself; the state of the nine new test files is unknown; and parking refused with "no failing pytest function identified".
- **Potential solutions:** keep only cannot-execute defects as short-circuits; run the build and report hygiene findings beside real results. A hygiene finding that survives two repair rounds should quarantine or delete the generated test, never end the run.

### 10. Repair, the test reviewer and the hygiene rule deadlock — confirmed in the log

- **What happened:** the rule demanded that the call go; repair replaced the frozen date with a real one; the reviewer refused 11 times as a weakened test. Of the other failures on the file, 2 were REPLACE_BLOCK no-ops and 4 REWRITE_FILE no-ops.
- **Root causes:**
  - No acceptable edit was on offer: the flagged line was already correct.
  - A review refusal is returned as a failed `replace_block`, so it counts as a search-text miss. The run then reported "REPLACE_BLOCK has missed the on-disk content three times", which is the wrong diagnosis.
- **Potential solutions:** count review refusals separately from patch misses; give the reviewer the diagnostic repair is answering; treat "reviewer refuses every fix for a diagnostic" as evidence the diagnostic or the test is wrong, and park it.

### 11. Python tests were generated as "typescript" and never run by test generation — confirmed in the log and code

- **What happened:** all nine new test files are Python, but the node logged `stack=typescript but no JS package … owns any generated test … Tests written but unverified`.
- **Root cause:** the workspace now holds both stacks, and `_pick_primary_stack` ranks TypeScript above Python. The override applies only when every source file under test is one stack. With a mixed batch it picks TypeScript, finds no TypeScript tests and runs nothing, although runnable Python tests exist.
- **Consequences:** the new tests are first run by the next compile (which here never ran them, issue 9), and no TypeScript tests were written for the client files.
- **Potential solutions:** choose runners from the generated test files themselves and run each stack that has them; generate the unit tier per stack instead of once with a single "primary" stack.

### 12. Minor log and message problems

- "[router] HITL: Developer chose to abandon" is logged for a headless run with no developer.
- The full interactive HITL menu is printed to stdout in headless mode.

## Suggested order of fixes

| Order | Fix | Issue | Why first |
|---|---|---|---|
| 1 | Hygiene rule: standard-library calls only | 7 | ended this run; small change |
| 2 | Hygiene findings no longer skip the sandbox or end the run | 9 | stops any future wrong rule from being fatal |
| 3 | Freeze an instant, not a date | 1 | largest spend, and made criteria unverifiable |
| 4 | Rewrite-recovery signal survives `compiler_node` | 8 | a recovery that has been silently dead on this path |
| 5 | Seed frontend entry files; fix the anchor | 2, 3 | cost every run pays on the first batch |
| 6 | Review refusals are not search misses | 10 | wrong diagnosis in the failure report |
| 7 | Run tests per stack | 11 | tests currently go unrun |

## Fix status (2026-12-04)

All twelve are fixed in the working tree (not committed). Unit tests and lint pass. **None of it is proven by a live build.**

| Issue | What was done | Tests |
|---|---|---|
| 1 | The clock freeze pins an instant on the functions that read the clock, never on a helper derived from one; `freeze_today(date, tz)` and `freeze_now(instant)` | acceptance and clock-seam tests |
| 2 | `index.html`, `src/main.tsx`, `src/index.css` are seeded when absent. `src/App.tsx` is not seeded; client stories are told they own it | `test_client_entry_files.py` |
| 3 | The diagnostic is anchored on the file that has to change. A turn that only repeats answered searches loses the search tools and ends in edits | `test_client_entry_files.py`, `test_client_build.py`, `test_repeated_search.py` |
| 4 | A re-sent edit and a second definition are refused at the patcher | `test_patcher_repeated_edits.py` |
| 5 | Repair cost and per-stage spend are read from the gateway's session tracker, and survive resume | `test_cost_reporting.py` |
| 6 | Parking first restores the code to the last full-suite run that failed only tests still failing; the targeted re-run covers every failing test and runs the full suite on progress | `test_park_restores_verified_state.py` |
| 7 | Only standard-library clock calls are flagged, one finding per line | `test_test_hygiene.py` |
| 8 | The rewrite signal has its own state channel | `test_stuck_rewrite_delivery.py` |
| 9 | Findings are tiered; none stops the tests from running for good, and hygiene findings never fail a build | `test_static_finding_tiers.py` |
| 10 | A review refusal is counted separately from a patch miss, and the reviewer is shown what the edit answers | `test_review_refusal_handling.py` |
| 11 | Each stack with generated tests is run, with its dependencies installed (generation is still one stack per call, see below) | `test_test_generation.py`, `test_js_runner_selection.py` |
| 12 | A headless gate prints no menu and credits nothing to a developer | `test_hitl_headless_gate.py` |

### Where the analysis above was wrong or incomplete

- **3:** the 27 calls were mostly one identical `glob`, repeated about twenty times, until the navigation allowance ran out and the last call was discarded.
- **4:** the edit that stacked copies was a re-sent replace that keeps its own search text, so it still matched after it was applied.
- **5:** the gap was larger than stated: repair spent $3.46 against $0.63 reported, and planning and judgment calls were missing. The budget itself was exact.
- **6:** the enabling cause was that the compile re-ran only the failing tests while they kept failing, so the full suite did not run for nine minutes. That targeted list also came from deduplicated diagnostics and could omit failing tests.
- **8:** the signal was lost because `compiler_node` replaced `node_state`.
- **11:** the test runs also installed no dependencies, and Vitest exceeded the sandbox's process limit.

### Found while fixing

- A headless run that exhausted its budget looped forever (the abandon confirmation was answered "no" each time). It now stops as a suspend, keeping the work.

### Independent review of the changes

A second pass over the whole change set found eight further defects in these fixes, all fixed with tests. The serious one: after a static check skipped the sandbox, parking could mark a test as an expected failure from the previous round's output.

### Left as they are

- In a Python + React app the compile does not run the frontend's unit tests, so a failing one would be reported but neither repaired nor gating. This run had no frontend unit tests.
- Issue 11 is only half fixed: test generation still writes the unit tier once, framed as one "primary" stack. A mixed Python + TypeScript batch is framed as TypeScript, and in this run only Python tests came back.
- A resumed budget-exhausted session keeps its zero budget; spending more needs a new run (decided: leave it).

Changed afterwards (decided 2026-12-04): stopping at the auto-resume cap, and the headless stop on an invalid decomposition, are now suspends, so nothing is rolled back.

## Things that worked

- **App-contract conventions (ADR-0013) were followed:** the app reads `BIRTHDAY_API_TOKEN` from the environment (first run ever where the client fixture authenticates through a discovered credential), the database is relocatable (`BIRTHDAY_DB_PATH`), and no `CONTRACT_*` finding was raised.
- **Locks and owned files (ADR-0015):** both lock files were generated; no model edit to a protected file was attempted.
- **The client build gate caught a frontend that did not build** and cleared once fixed.
- The `age` / `turning_age` omission tests were **correct** against the spec (`SPEC_ARCHITECTURE.md`: "omitted when `birth_year` is null"), and repair eventually fixed the app.
- No infrastructure failure and no sleep during the run, so ADR-0011 was not exercised.

## Timeline

- 23:58 — start; workspace reset; build command seeded with pinned test tools.
- 00:01 — batch 112 planned (STORY-001, 002, 003, 014).
- 00:05 — patching done (52 patches, 3 failed); locks generated; client build fails (issue 2, 3).
- 00:08 — entry files created; client builds.
- 00:12–00:16 — acceptance: 26 criteria; 8 broken-at-birth tests regenerated, 7 recovered; 18 verified.
- 00:17–00:29 — repair loop on `age` omission and others; several `reflection_distraction_loop` HITL auto-resumes (cap 6).
- 00:29 — first blocker parked (1 of 12).
- 00:29–00:39 — timezone tests (issue 1); 2 more tests parked at 00:39:31.
- 00:40:10 — build green with 3 tests parked.
- 00:40–00:43 — acceptance second pass: 18 criteria already verified, 4 more passed, 1 attributable (STORY-003.AC-6, quarantined, not investigated), 1 blocked by a dependency, 3 need a browser.
- 00:43:29 — unit tests generated, including `test_clock.py`.
- 00:43:31–00:45:54 — loop on the hygiene finding (issues 7 to 10), about $0.34.
- 00:45:54 — auto-resume cap 18/18; exit 1.

## Note on monitoring

My first log monitor buffered its output and delivered nothing for 30 minutes; fixed at 00:29. This was a fault in the monitoring script, not in teane.
