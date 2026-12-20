# ADR-0016: A Screen Criterion Is Verified on a Screen, Inside the Build

**Status:** Accepted 2026-12-04, with the three questions below decided as recommended. Phase 1 implemented 2026-12-04, not yet proven by a live build; phase 2 implemented the same day and checked against real Docker, also not yet proven by a live build; phase 3 implemented 2026-12-04, checked against real Docker with a scripted model, not yet proven by a live build; phase 4 implemented 2026-12-17, not yet run against real Docker or a live build.
**Date:** 2026-12-04
**Related:** [[ADR-0006]] (in-build acceptance; this reverses its decision 1 for screen criteria), [[ADR-0010]] (contain and park), [[ADR-0011]] (infrastructure failures), [[ADR-0013]] (app-contract conventions), [[ADR-0014]] (client build gate), [[ADR-0015]] (one built image).

## Context

[[ADR-0006]] verifies acceptance criteria in the build through in-process HTTP calls, and left browser testing to `teane test` after deployment. The browser half was never built, so no screen is checked anywhere.

| Today | Where |
|---|---|
| A criterion is `backend-verifiable`, `ui-only` or `not-runtime`. A `backend-verifiable` one passes on an API test alone, even when it describes something on screen | `acceptance_gen`, scenario prompt |
| A `ui-only` criterion gets a Playwright body that is never written to disk (`render_e2e_spec` has no caller) | `acceptance_gen` |
| It is recorded `deferred:needs-browser`. Only dependency and collection deferrals are re-run | `acceptance_node` |
| `teane test` is given no scenario writer, so it uses placeholders that assert the page has a title | `test_runtime`, `playwright_gen.fallback_scenarios` |
| A story is marked `done` without looking at which of its criteria were verified | `story_state.seal_batch_atomically` |
| Planned files are flagged only when *none* of a story's files exist | `graph._story_scope_files_uncovered` |
| Image verification checks the running stack over HTTP, not the page | `appdeploy.verify_stack` |

lumina run `01a23d2a` shows the result:

- "Quick actions are hidden when contact channels are absent" and "Notification badge shows today and next 7 days count" were recorded **passed**. Neither quick actions nor a badge exists; `App.tsx` is a list of names.
- STORY-001 planned `Dashboard.tsx`, `BirthdayCard.tsx` and `QuickActions.tsx`. None was created, and nothing said so.
- The page reads its API token from `window.__BIRTHDAY_TOKEN__` and, in the files that run left, nothing sets it, so every call from the page would be rejected. The run did not finish, so a later step might have added it; no existing check would notice if none did.

## Decision

### 1. Each criterion states which checks it needs

A criterion needs an **API** check, a **screen** check, or both (`not-runtime` stays as it is). It is **verified** only when every check it needs has passed. This replaces `backend-verifiable` / `ui-only`.

- The scenario writer decides, once, and the answer is stored with the criterion so a later run cannot change it silently.
- A deterministic floor applies: a criterion whose text names something seen or done on a page requires a screen check whatever the model said. A wrong "screen" costs one extra test; a wrong "API only" is a false pass.
- Each pass is recorded with the check that produced it.

### 2. Park the criterion, not a test

No screen test is written before its screen exists: it would have to guess the buttons and labels.

- A screen criterion that cannot be tested yet is parked as `deferred:awaiting-screen`. This replaces `deferred:needs-browser`.
- It becomes testable when the client builds and the story's planned client files exist.
- The test is then written from the **criterion** (what must be true) with the component source and the rendered page's roles and labels (how to find things). The source never decides the expected result.
- The React skill asks for accessible names and roles, so tests can find elements without CSS selectors.

In a vertical story (backend and screen together, as in lumina) this all happens in the same batch.

A planned client file that is missing gets one directive naming it. It does not block: the screen test is what decides.

### 3. Screen tests are Python

Use `pytest` with Playwright, not TypeScript `.spec.ts`. Outcome parsing, test-bug triage, the birth check, quarantine markers, parking and test-edit review already work on pytest; parking works on nothing else. A second language would need all of them again.

The builder image already holds Node Playwright and Chromium. It needs a pinned Python `playwright` and `pytest-playwright` with a matching browser, then a rebuild and a new digest.

### 4. Where it runs

| When | Against | Why |
|---|---|---|
| Each batch, after the client builds and API acceptance has run | inside one sandbox container: the app served on loopback by the harness's `serve.py`, with Chromium beside it | fast enough for a repair loop; no deploy |
| Once, before the build claims completion | the built image, in the disposable stack `verify_stack` already starts | what ships is what was checked |

Test environment:

- Data is arranged through the app's public API.
- Each story's tests get a fresh database through the setting [[ADR-0013]] already requires.
- Dates are **relative to today**. The server's clock cannot be pinned from another process, so date-edge rules stay API checks.
- **The test does not hand the page a credential.** The page must get it as a real user's would. Doing it for the page would hide the fault described above.

### 5. Page probes, with no model

Before any generated test, each screen is loaded and checked: it renders, it logs no uncaught error, and none of its API calls fails. These cost nothing and would have caught the token fault. A probe failure is an application fault and goes to repair.

This needs a convention in [[ADR-0013]] for how a page obtains its credential (decided question 1).

### 6. Failures never trap the build

The same three outcomes as API acceptance:

- **Application fault** → repair, up to a configured number of rounds per batch, then recorded, quarantined and passed over.
- **Broken test** → the birth check regenerates it.
- **Browser or sandbox failure** → handled as [[ADR-0011]] says; never blamed on the code.

A failing test is retried a configured number of times. A pass on retry counts, and is recorded as flaky.

### 7. What "complete" means

- Story status is unchanged, because later stories depend on `done`. Verification is reported beside it: "done, 2 screen criteria unverified".
- Every parked criterion is attempted again in the final run.
- If any criterion that needs a screen check is still unverified, the build exits **partial** and lists each one with its reason. This is carried as a flag like `traceability_blocked`, not as a failing graph exit code, which would roll the work back under `--git true`.

### 8. `teane test` runs the same tests

It runs the suite the build wrote against the deployed stack. `playwright_gen`, `render_e2e_spec`, the TypeScript altitude and the `needs-browser` status are deleted, and `test_defects` reads pytest results.

## Alternatives considered

| Option | Why not |
|---|---|
| Keep browser testing post-deploy and finish `teane test` | Screens are found broken after the build has claimed success, when repair is dearest |
| Component tests (Vitest, jsdom) as screen acceptance | They mock the server, so the token fault and any front/back mismatch pass. They remain unit tests |
| Write browser tests during backend work and park the scripts | The scripts guess at a page that does not exist |
| Run every batch against the built image | An image build per batch; kept for the final run only |
| Screenshot judged by a model | Not repeatable, and a repair loop needs a stable verdict |

## Phasing

| Phase | Content | Done when |
|---|---|---|
| 1. No false passes | Decisions 1 and 7; park as `awaiting-screen`; the missing-file directive; `teane test` stops running placeholders and says it has no screen tests | a replay of lumina's batch 112 reports its screen criteria unverified, not passed |
| 2. A browser in the sandbox | Image change; serve and probe a screen (decision 5) | a reference app is probed with no model call, its memory and process needs are measured, and a deliberately broken page is caught |
| 3. Screen tests in the build | Decisions 2, 4 (per batch) and 6 | a lumina batch writes, runs and repairs screen tests |
| 4. Final run and clean-up | Decisions 4 (final) and 8; amend [[ADR-0006]], specs and `config_help.md` | one build ends with every screen criterion verified or listed |

Phase 1 alone will make builds report **more** unverified work than before. That is the true state.

New settings, all under `acceptance`: screen repair rounds per batch, test retries, timeout, sandbox memory and process limits. `acceptance.altitudes` is removed.

## As implemented: phase 1 (2026-12-04)

- `harness/screen_criteria.py`, state schema v7 (`acceptance_criteria.checks`), FR-096, SPEC_ARCHITECTURE §5.115.
- Earlier than planned: the TypeScript scenario altitude, `render_e2e_spec`, `acceptance.altitudes`, the `needs-browser` status and `teane test`'s placeholder generator are already deleted. `playwright_gen`'s remaining plumbing goes in phase 4.
- The deterministic floor also overrides a `not-runtime` answer.
- A build with `acceptance.enabled=false` still lists its screen criteria as unverified.
- Criteria exist only for story (agile) builds; a monolithic build has none to hold.
- Replayed on a copy of the lumina story database: 49 of 103 criteria need a screen, and 18 of the 22 previously recorded passes are now unverified. Three of the 18 are one API rule about timezone headers that mentions the dashboard.

## As implemented: phase 2 (2026-12-04)

- Builder image rebuilt and re-pinned (`sandbox.BUILDER_IMAGE`): Python `playwright` 1.62.0 and `pytest-playwright` 0.10.0 with their Chromium. The Node Playwright and its Chromium are removed, so the image has one browser (3.41 GB, was 3.17 GB).
- `harness/screen_probe.py` + `screen_probe_runner.py`, called by `acceptance_node` after the API checks; FR-097, SPEC_ARCHITECTURE §5.116. Settings: `acceptance.screen_*`.
- Decision 5 is wired into the build in this phase, including repair. The per-batch screen *tests* of decision 4 are phase 3.
- Screens opened: `/`, the router's fixed absolute routes, and same-origin links. Parameterized routes and views reached only by buttons are not opened.
- A 401/403 for a request with no credential is not a fault on a page with a password field.
- The page-credential convention is in `skills/contract_auth.md` ([[ADR-0013]]).
- A run that leaves a screen broken exits partial. A probe that could not run is reported and does not by itself make the run partial.
- The probe needs a harness-built app; apps needing PostgreSQL or Redis are not probed.

### Measured on a lumina copy (arm64, Docker 29.6.1)

| Case | Result |
|---|---|
| As built (client expects a token the server never sends) | failed: 401 on `/api/v1/birthdays/upcoming` |
| With the page route from the convention | passed |
| Page that throws while rendering | failed: blank, uncaught error |
| Link to a second screen calling a missing endpoint | failed: 404 on `/settings` |
| App raising at startup | app did not start, with the traceback |
| Client that does not build | unverified, not blamed on the app |

- Time: 36 s with cold download caches, about 8 s warm.
- Memory: peak 470-620 MB including reclaimable file cache. It still passed limited to 384 MB; at 192 MB it was reported unverified (out of memory).
- Processes: peak about 80 for a one-screen app, close to the sandbox default of 100. At 40-72 the browser failed or hung; a stall watchdog ends a hung browser step as unverified.
- Defaults chosen: 2 GB and 512 processes, leaving room for larger apps.

### For phase 3

- The sandbox venv sees the system site-packages, so `pytest-playwright` now loads in every sandbox pytest run. lumina's own tests gave identical results on the old and new image.
- The image's test stage ([[ADR-0015]]) runs all of `pytest` and has no Playwright: screen tests must be excluded there.
- Client routes other than `/` are served by the static fallback, without any page credential, unless the app declares them.

## As implemented: phase 3 (2026-12-04)

- `harness/screen_tests.py` (selection, running, judging), `screen_test_writer.py` (the model calls), `screen_test_files.py` (the module, its conftest and the checks on a generated test); the runner gained a test mode. FR-098, SPEC_ARCHITECTURE §5.117. Settings: `acceptance.screen_test*`, `screen_wait_timeout_seconds`, `screen_source_max_chars`.
- Tests are kept in `tests/screen/`, one module per story. Their conftest leaves them out of every other pytest run, and skips them when one is named.
- Each **test** gets its own server on an empty database, which is stricter than decision 4's per-story database, and runs in its own pytest process, so a hang costs one test.
- A generated test is refused if it injects script, headers, cookies or storage, intercepts requests, skips itself, sleeps, uses the credential for anything but typing it, or asserts nothing about the page.
- The birth check asks the writer whether a first failure is the test's or the application's. A rewrite stands only if it expects exactly what the first one did. A failure only test code can raise (`NameError`, an invalid selector, an unknown fixture) removes the test and blames nothing.
- When a criterion becomes testable (decision 2): its story's planned client files exist, or patching has already been asked about the missing ones, so the test decides. A story that plans no client file waits for every story that does.
- A criterion is run until it passes, in its story's own batch; later batches retry the ones still waiting and those parked only for their API check. One whose screen test failed is left for the final run (phase 4).
- A pass is not re-run by later batches.

### Checked against Docker (lumina copy, scripted model)

| Case | Result |
|---|---|
| Criterion the page meets | passed, recorded with `screen` provenance |
| Missing button | two repair rounds, then quarantined and recorded; two model calls in all |
| Test with an undefined name | recognised as a broken test |
| App raising at startup | `TEANE_APP_DID_NOT_START` with the traceback |
| Client that does not build | unverified |
| Compile gate with screen tests present | same result as without; the dropped-test guard stays quiet |

- Time: about 8 s for client build and server, a few seconds per passing test; a failing one costs its wait (10 s) twice.
- Memory and processes: about 530 MB and 82 processes, as the probe.

Not yet shown: the phasing table's "done when" (a lumina batch writes, runs and repairs screen tests) needs a live build, in particular what a real model writes and how repair responds.

## As implemented: phase 4 (2026-12-17)

- `harness/screen_suite.py` (every screen test against one image), `test_target.py` (`teane test`), `test_defects.py` (change requests). FR-073, FR-081, SPEC_ARCHITECTURE §5.125. Setting: `acceptance.screen_suite_timeout_seconds`.
- **The final run** comes right after `verify_stack` has checked the image of a build or patch. It repairs nothing. A failure takes back the criterion's earlier proof, so the build exits partial and names it. The set-aside test of a criterion the build had given up on is run for real (`--runxfail`); if it passes, the criterion is verified.
- **`teane test`** does the same with the deployed image, no longer enters the build graph, and calls no model. It refuses when the application source has changed since the deploy; comparing dates would miss a patch that stopped half way. Exit codes: 0 verified, 1 failed or unverified, 2 nothing to test yet, 4 the machine could not run it.
- **Changed from decision 4 and 8:** the tests do not run against the disposable stack or the running deployment. The application is copied out of the image (`docker cp`) and served in the sandbox container, where the browser is, with the dependencies the image locked. Each test then has its own empty database, and nothing touches the operator's data. What this does not exercise is the image's own operating system layer, its PostgreSQL or Redis, and the data in the deployment; `verify_stack` starts the first two.
- **Failures become change requests**: one Markdown file per cause, directly in the change request folder. The earlier format was a folder per failure, which `teane patch` did not read.
- **Found on the way:** the server's error is the last part of a failure's evidence, and both repair and the birth check were given only the first part of it. The page is now cut, never the error.
- **Deleted:** `playwright_gen`, `test_runtime`, `test_data_gen`, the `test` flow and its `test_node`, the flags `--scope`, `--retries` and `--no-cleanup`, the `npx playwright` check of `teane doctor`.

Checked with the real command, runner, web server and database, with `docker` and the browser stood in for (Docker was not running). Not yet shown: a run against a real image and Chromium, and the phasing table's "done when".

## Risks

- **Memory and processes.** Measured in phase 2 (above): the probe has its own limits.
- **A page that carries its credential** can be read by anyone who can load it. The deployed compose file publishes the port on all interfaces, which suits a sign-in screen but not a single-user token page.
- **Flaky tests.** Bounded by retries, accessible selectors, fresh data and parking.
- **Cost and time.** Extra model calls to write and repair tests. Limited to criteria that need a screen; probes are free.
- **Tests that agree with the code.** The writer sees the source. The criterion stays the only source of expected results, and the test-edit review applies.
- **Not checked.** Visual layout and style. These tests check behaviour and content.

## Decided questions (2026-12-04)

1. **How a page gets its credential.** lumina's architecture says the server writes the token into the page, but [[ADR-0015]]'s `serve.py` serves static files. *Decided:* a convention. An app that needs a token in the page serves `/` itself, which already takes precedence over the static mount.
2. **A screen criterion that depends on a particular date** (for example 29 February). *Decided:* the date rule is verified through the API and the screen with relative data; if neither can express it, the criterion is listed as partly verified.
3. **Whether an unverified screen criterion ever stops the build.** *Decided:* no. It is parked, the build finishes and reports partial.

## Amendment 2026-12-20 (lumina run 01a28cfb): blame needs evidence, and the clock is pinned

Four screen criteria ended `attributable` (the application's fault) and a fifth was "cannot be checked on a screen". Reading the tests showed three that built dates from the real day (it was December, so "February 28 of this year" was already past) and one the reviewer never contradicted. The record kept only the failure's first line, so the report could not even say which locator failed, and repair spent two rounds on application code that was not wrong. Decisions: (1) a screen failure is blamed on the application only when the reviewer, asked every time the test fails, found the test right; everything else is recorded `deferred:unproven-test`, quarantined, with no repair and no change request, and the record keeps the locator and the reviewer's reason; (2) the screen run pins one clock, shared by the browser and, when the application has a clock seam, the served application, at `acceptance.screen_pinned_date`, and a test pins another moment or zone with `at(moment, tz)`. Implementation: SPEC_ARCHITECTURE section 5.129. Not proven by a build.
