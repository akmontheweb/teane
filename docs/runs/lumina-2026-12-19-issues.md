# Lumina run 01a28cfb (2026-12-19): the 12 unverified criteria and two harness gaps

Status: **write-up only. Nothing here is implemented.** Written 2026-12-19 after the run finished (exit 0, 21 of 21 stories, deploy check passed, 42 of 54 criteria verified).

## What the 12 criteria were

| Criteria | Why not verified | Real cause |
|---|---|---|
| STORY-001 AC-1, AC-2; STORY-002 AC-1, AC-2, AC-3; STORY-003 AC-1, AC-2 (7) | Foundation stories: no acceptance test by design (ADR-0019 item 7), recorded as `deferred:not-runtime` with "foundation: covered by unit tests" | Counted as unverified by the report (gap 2). Two of them also point at real app faults, see "Open decision" |
| STORY-015 AC-1, AC-2; STORY-017 AC-1; STORY-019 AC-3 (4) | Screen test failed, recorded `attributable` (the application's fault) | Three are test faults that depend on the real calendar date (gap 1). The fourth (019 AC-3) is not established |
| STORY-014 AC-2 (1) | "cannot be checked on a screen": the fixtures cannot set the browser timezone | Same cause as gap 1 (no pinned clock or timezone) |

Evidence for the screen tests (read from the workspace, the tests were not re-run):

- STORY-015 AC-1/AC-2 build `date(today.year, 2, 28)` and expect the label "In N days". The run was on December 19, so February 28 of that year is already past and the label can never appear.
- STORY-017 AC-1 ends by expecting a December 9 birthday on the dashboard. On December 19 that date is about 355 days away, outside the dashboard window.
- STORY-019 AC-3 builds a CSV from an indented triple-quoted string, so each row starts with spaces, and expects the exact text "Imported 2 records, skipped 0." The component does render "Imported N record(s), …", so the exact failing line is unknown without running it.
- The saved failure for all four is only "AssertionError: Locator expected to be visible", with no locator named.

## Gap 1: the harness blames the application for a test it never showed was right

### What happens today

1. `screen_tests.run` (`harness/screen_tests.py`) runs each screen test. `birth_review` asks a reviewer "is it the test's fault?" **only for tests written in this same pass** (`born_failing`). The reviewer found 014 AC-1/AC-2 and 017 AC-1's first draft at fault and rewrote them. It judged the 015 and 019 tests to be fine.
2. Every other failure goes straight to `failed` and `record_failed` writes `STATUS_ATTRIBUTABLE`. Repair is then pointed at the application code for up to `screen_repair_rounds_per_batch` rounds (2 here), after which the test is quarantined as `xfail`.
3. The test is never reviewed again. A wrong test therefore sends repair after application code that is not wrong (STORY-015 had two repair rounds), and the final report says "attributable".
4. `record_failed` keeps only `first_line(...)` of the message (300 characters). Playwright puts the locator and the expected/actual text on the lines after the first, so the report cannot say what failed.
5. The cause of three of the five failures is that the screen run uses the real date. The `today` fixture in the harness-owned `tests/screen/conftest.py` is `datetime.now(timezone.utc).date()`, and neither the browser clock nor the served app's clock is pinned, although the app has a clock seam (the API acceptance tests use `freeze_today`). Criteria that state a date ("Sunday 2024-12-01", "America/Los_Angeles") cannot be tested honestly. The writer has no timezone fixture either, which is the STORY-014 AC-2 "cannot be checked" case.

### Proposed fix

A. **Make the screen run deterministic** (removes the cause).
   - Rewrite the harness-owned `tests/screen/conftest.py` so `page` is created with a pinned time (Playwright `clock`) and, when a test asks, a timezone and locale. Add a factory fixture, for example `page_at(now=..., timezone=...)`.
   - Give the served app the same instant through its clock seam (`.teane/serve.py` gets an environment value read at start), and make `today` return that date.
   - Tell the test writer (`screen_test_writer`) the pinned date and the fixture, and to use the date a criterion states. Default pinned date comes from config (see below), never a literal in the code.
   - The same fixture closes the STORY-014 AC-2 "cannot set the device timezone" case.

B. **Do not call a test's failure the application's fault until the test has passed once.**
   - `birth_review` runs for every test that has **never passed**, not only freshly written ones, and again before each repair round. A reviewer verdict of "test" rewrites it (same rule as today: never so that it expects something else).
   - A test that has never passed and that the reviewer still did not fault is recorded with a new status, `unproven-test` ("test failing, cause not established"), not `attributable`. Only a test that passed earlier and then fails is `attributable`.
   - Repair rounds are spent only on `attributable` failures, so a wrong test no longer sends repair into correct application code.

C. **Keep the evidence.** `record_failed` stores the locator line and the assertion line (not just line 1), capped by a config value, and the final report prints it.

### Files and checks

- Code: `harness/screen_tests.py` (`birth_review` selection, `record_failed`, the failed/unproven split, repair gating), `harness/screen_test_files.py` (the conftest template), `harness/screen_test_writer.py` (prompt), `harness/acceptance_run.py` (new status in the deferred set), `harness/screen_criteria.py` (report wording), the serve template that writes `.teane/serve.py`.
- New config keys (follow the GatewayConfig promotion pattern; update `config/config.json`, the key lists and type table in `harness/cli.py`, and `config/config_help.md`): a pinned screen date, and a cap on stored failure detail characters. The existing 300 in `first_line` is a hardcoded cap and goes with it.
- Docs: ADR-0016 amendment (decision on blame), SPEC_ARCHITECTURE section for screen tests, the failure-status table, RUNBOOK if the report text changes.
- Tests: a never-passed test failing is `unproven-test`; a previously passed test failing is `attributable`; the reviewer runs on a persistent failure; the stored detail contains the locator; the conftest pins date, timezone and the server's date; the writer prompt carries the pinned date.
- Proof needs a build. The deterministic fixtures can also be checked on real Docker without a full build.

### Risks

- Pinning the app's clock means the served app must read the clock seam. If an app has no seam, the pinned date applies to the browser only. The conftest has to say so, and the writer must be told which case holds.
- More review calls cost money (a few cents per failing test). Capped by the existing `birth_max_criteria`.

## Gap 2: foundation criteria are reported as unverified, and `teane test` treats them as a failure

### What happens today

- ADR-0019 decided that a foundation story is verified by its unit tests and its criteria are recorded as `deferred:not-runtime` ("foundation: covered by unit tests"). The ADR also says they are to be shown "as covered by unit tests ... not as verified by runtime tests".
- That never reached the reports. `traceability.audit_workspace` counts every criterion with no passing acceptance or screen test as untested, so the foundation ones are in `untested_acs`. Consequences:
  - The build prints "12 of 54 acceptance criteria are not verified (78% covered) ... NOT acceptance-verified" and the audit text says "either the test was never written, it failed, or it is waiting" (`harness/graph.py`, `harness/traceability.py`).
  - `teane test` (`harness/test_target.py::_unverified`) reads the same list. With `traceability.enforce_acs` on (default), any layered app exits **partial** forever, because its foundation criteria can never gain an acceptance test.

### Proposed fix

- `audit_workspace` separates foundation-covered criteria from untested ones. Decide it from the story's layer (`layering.layer_of_story`) rather than matching the rationale text.
- `TraceabilityReport` gets `foundation_covered` (list). `untested_acs` excludes them. `ac_coverage_pct` is computed over the criteria that can have an independent test. The report prints a separate line: "Foundation criteria covered by unit tests only: N (not independently verified)".
- The build banner and `format_report` use the new wording, and the audit text no longer says "never written" for them.
- `teane test` ignores them for the exit code and lists them under their own heading.
- The unit-test stage's log wording from ADR-0019's last consequence ("the code acceptance left behind") is fixed in the same change.

### Files and checks

- Code: `harness/traceability.py` (`audit_workspace`, `TraceabilityReport`, `format_report`), `harness/graph.py` (banner), `harness/test_target.py`, `harness/dashboard_v5views.py` (the "Untested acceptance criteria" panel), `harness/layering.py` (a helper that lists a workspace's foundation criteria).
- No new config key.
- Docs: ADR-0019 consequence amended, SPEC_ARCHITECTURE traceability section, FR for the criteria report, `config_help.md` text for `enforce_acs`.
- Tests: a layered workspace with foundation criteria reports 0 untested and N foundation-covered; an interface criterion without a test is still untested; `teane test` exits clean with only foundation criteria open; non-layered workspaces behave as before.
- Not a code-quality change: it only changes what is reported. It cannot make a build pass or fail differently, apart from the `teane test` exit code.

## Open decision (not part of the two fixes): "covered by unit tests" is an assumption

The harness records foundation criteria as covered without checking. In lumina two of them are not met, and nothing in the build noticed:

- **STORY-003 AC-2.** `request_logging_middleware` logs the request ID when a request crashes, then re-raises without setting `X-Request-ID`, so the 500 response lacks the header the criterion requires. No unit test reads the header at all. Found by reading the code, not by running it.
- **STORY-001 AC-2.** The criterion asks for a constraint violation with no row written. The birthday model has no database CHECK constraints (the schema layer rejects bad input first), and no test checks the database level.

ADR-0019 expected such faults to be found "one layer up", but no interface story exercises a crashing request, so this one cannot be. Options:

1. Leave as the ADR says, and report them honestly (gap 2). Lowest cost, leaves these two faults.
2. After the interface layer is built, write acceptance scenarios for foundation criteria that have an effect visible through the running app (the header on a crash, a rejected record). This reverses a decision in ADR-0019 ("foundation acceptance tests rejected") for those criteria only.
3. Link unit tests to criteria and report foundation criteria with no linked test as untested. Needs a way to map a unit test to a criterion, which does not exist today (unit tests link to code, not criteria).

I'd start with gap 2 and then the first part of gap 1 (A and B) and decide on this after seeing the next run's report.

## Related, separate: DeepSeek connection cuts

See the lumina-run-01a28cfb memory note and `deepseek_probe.py` in the session scratchpad. First probe results: a non-streamed thinking call was cut after 61.3 s, a streamed one finished in 117 s. More trials were still running when this was written. Lowering the patching/repair read timeout was rejected, because a large non-streamed patch can take 5-10 minutes.
