# ADR-0016: A Screen Criterion Is Verified on a Screen, Inside the Build

**Status:** Accepted 2026-12-04, with the three questions below decided as recommended. Phase 1 implemented 2026-12-04, not yet proven by a live build; phases 2-4 not started.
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

## Risks

- **Memory and processes.** The sandbox allows 512 MB and 100 processes; Chromium plus a server will probably need more. Phase 2 measures it.
- **Flaky tests.** Bounded by retries, accessible selectors, fresh data and parking.
- **Cost and time.** Extra model calls to write and repair tests. Limited to criteria that need a screen; probes are free.
- **Tests that agree with the code.** The writer sees the source. The criterion stays the only source of expected results, and the test-edit review applies.
- **Not checked.** Visual layout and style. These tests check behaviour and content.

## Decided questions (2026-12-04)

1. **How a page gets its credential.** lumina's architecture says the server writes the token into the page, but [[ADR-0015]]'s `serve.py` serves static files. *Decided:* a convention. An app that needs a token in the page serves `/` itself, which already takes precedence over the static mount.
2. **A screen criterion that depends on a particular date** (for example 29 February). *Decided:* the date rule is verified through the API and the screen with relative data; if neither can express it, the criterion is listed as partly verified.
3. **Whether an unverified screen criterion ever stops the build.** *Decided:* no. It is parked, the build finishes and reports partial.
