# ADR-0013: App Contract — Conventions the Model Is Told, Probes the Harness Runs

**Status:** Accepted. Shipped 2026-12-03. Not yet validated on a live build.
**Date:** 2026-12-03
**Deciders:** Teane harness maintainers
**Related:** [[ADR-0006]] (in-build acceptance), [[ADR-0010]] (contain-then-verify), [[ADR-0011]] (infrastructure failures), [[ADR-0012]] (stack profiles — the heavier alternative this defers), FR-090, FR-093, SPEC_ARCHITECTURE §5.108.

## Context

The acceptance suite can verify a criterion only if the harness's conftest and the generated app agree about the infrastructure a test needs: how a request authenticates, where the database lives, how "today" is read. For six months both were written by a model on every build and then reconciled by ~1,080 lines of discovery code (`acceptance_gen.discover_*`). The disagreement surfaced as acceptance failures that look like product defects: 23 `UNAUTHORIZED` tests (01a226da), a birth-check defect list of `auth-misuse` / `seed-schema` / `fixture-capability`, and — in lumina's generated `security.py` and `api/deps.py` — an **authentication bypass**: the check was relaxed whenever the database path looked like an acceptance temp file, because repair had bent production code to make a failing test pass. A test run cannot find that; it runs in exactly the mode the bypass is keyed on.

ADR-0012 proposed solving this with stack profiles: pre-built, pre-proven scaffolds. That removes the variance but is a large change to how teane works. This ADR is the lighter route and the experiment that decides whether the heavier one is needed.

## Decision

Two parts, no change to the pipeline's structure.

### 1. Conventions — skills the model is told

Four skills (`harness/skills/contract_auth.md`, `contract_database.md`, `contract_time.md`, `contract_app_shape.md`; `applies_to: [fastapi]`) state the rules, each written to match what the existing discovery recognises, so a model that follows them produces an app discovery can find:

- **Auth:** one credential in a `BaseSettings` field named `…token` / `…api_key`, read from the environment (the environment value takes precedence over any generated or stored token); `HTTPBearer` or `APIKeyHeader`; one dependency, `hmac.compare_digest`, applied at the router to every non-public route; **never** branch on "am I under test".
- **Database:** location in a `db_path` / `database_url` settings field; one lazily built engine factory; tables on one `Base`, created by `init_db()` at startup, so an empty database is enough.
- **Time:** one clock helper (`today()` / `now()`, or a `get_clock` dependency); the business-logic layer never reads the wall clock directly.
- **App shape:** `create_app()`, no import-time side effects, `include_router`, one error envelope, dependencies that install on the sandbox platform.

- **Page credential** (added 2026-12-04 by [[ADR-0016]], apps with a frontend): a page is given no credential by the harness. It either shows a sign-in form with a password field, or — for a single-user local app only — `create_app()` serves the page route itself, putting the credential into the built `index.html`; that route takes precedence over the static mount of [[ADR-0015]]. Checked by the screen probe (§5.116), not by the probes below.

### 2. Probes — checks the harness runs before generating scenarios

`harness/contract_probe.py`, called from `acceptance_node` once per pass **before any scenario is generated** (`acceptance.contract_probes`, default on):

| Probe | Kind | Code |
|---|---|---|
| production code asks whether it is under test (`PYTEST_CURRENT_TEST`, `_is_test_environment()`, …) | static | `CONTRACT_TEST_MODE_BRANCH` |
| the app authenticates but no environment-settable credential exists | static | `CONTRACT_AUTH_NOT_CONFIGURABLE` |
| tables exist but the environment cannot relocate the database | static | `CONTRACT_DB_NOT_CONFIGURABLE` |
| the business-logic layer reads the wall clock directly | static | `CONTRACT_TIME_DIRECT_READ` |
| a request with **no** credential is accepted on every probed route | behavioural | `CONTRACT_AUTH_NOT_ENFORCED` |
| a request with a **wrong** credential is accepted where none is | behavioural | `CONTRACT_AUTH_ACCEPTS_ANY_CREDENTIAL` |
| the credential the environment configures is rejected where none is | behavioural | `CONTRACT_AUTH_REJECTS_CONFIGURED_CREDENTIAL` |

The behavioural probe writes an ephemeral pytest module and the real acceptance conftest to `tests/_contract_probe/`, runs it in the sandbox with the acceptance run's own provisioning, and deletes the directory. It uses the real `client` and `client.anonymous()` against up to `contract_probe_max_routes` parameterless GET routes, so it tests the credential the harness will actually use.

A violation returns to the **existing repair loop** as a diagnostic that names the file and line and states the remedy — and the pass returns before scenario generation, so no model call is spent writing scenarios against a broken app. Contract repair has its own per-batch cap (`contract_probe_repair_rounds`, default 2), separate from `max_repair_rounds_per_batch`; once spent the batch continues with a warning. A probe bug, sandbox crash or provisioning failure yields no finding and never fails a batch; an outage during the probe is infrastructure (ADR-0011) and suspends the session as anywhere else.

### Refactors in the same change

`acceptance_node._write_conftest` (the conftest write, extracted from `_write_integration_suite`) and `acceptance_node._provision` (the install step and app-import preflight, extracted from the sandbox runner) are now shared by the runner and the probe. Behaviour of the runner is unchanged.

## Evidence this checks something real

Run against the lumina workspace left by earlier builds, before any new build:

- `CONTRACT_TEST_MODE_BRANCH` at `server/app/security.py:40` and `server/app/api/deps.py:26` — the bypass above.
- `CONTRACT_AUTH_NOT_CONFIGURABLE` at `server/app/api/deps.py:25` — the app authenticates, and no environment credential exists (the reason `no credential mechanism discovered` appears in every run's log).
- `CONTRACT_TIME_DIRECT_READ` at `server/app/services/birthday_service.py:141`, while a clock helper (`server.app.models.audit._utcnow`) exists.

None of these is visible to a test run.

## Consequences

- Infrastructure disagreements are found **before** scenarios exist, named precisely, and cost one sandbox run instead of a batch of failing tests and a birth-check round.
- The conventions and the checks are the contract ADR-0012 would have shipped as code. If they bring the infrastructure-class defects to near zero, the scaffold is unnecessary; if not, ADR-0012 starts with the contract already specified and tested.
- The model still writes auth and the database each build, so some variance remains; the probes catch it, repair fixes it.

### How we will know

Compare, per run, against the baselines (`01a226da` 3/16 stories; `01a21db1` 0/18): acceptance failures coded `UNAUTHORIZED`; birth-check defects of kinds `auth-misuse`, `seed-schema`, `fixture-capability`; occurrences and rounds of the `CONTRACT_*` diagnostics (`acceptance_contract_probe` events); stories sealed. **Decision rule:** if infrastructure-class defects are not near zero after two clean runs, take ADR-0012 forward.

### Limits

- The behavioural probe runs only when an auth contract is discoverable; a missing one is reported statically, so an app with no credential is never silently skipped.
- It checks that *some* probed route rejects an anonymous request, not that *every* route does — whether a given route is meant to be public is a spec decision the harness cannot know.
- The time check is scoped to the business-logic layer (`services/`, `api/`, routers) to avoid flagging legitimate audit timestamps elsewhere; logic placed in other directories is not covered.
- The conventions are FastAPI/Python. Other stacks are unaffected until they get their own.
- Not yet exercised on a live build.

## Amendment (2026-12-08): every way a FastAPI app reads a credential

Discovery and the static check only recognised the scheme objects (`HTTPBearer`, `APIKeyHeader`) and a `startswith("Bearer")`. lumina 01a25661's architecture puts `X-Api-Key` on every route and keeps the key in a settings field and a key file. Read through a `Header(alias="X-Api-Key")` parameter or `request.headers.get(...)`, it would have been invisible to both: no contract, no `CONTRACT_AUTH_NOT_CONFIGURABLE`, and every scenario rejected with 401.

Both now use one reading, `acceptance_gen.find_auth_schemes`. It finds:
- bearer scheme calls (`HTTPBearer(...)`, `OAuth2PasswordBearer(...)`);
- `APIKeyHeader(name=...)`;
- `Header` parameters, aliased, named after the header, or inside `Annotated`;
- `request.headers` reads of a credential-named header.

A docstring that mentions "bearer" no longer counts. When the app reads several credentials, the env var named like the header is chosen. The behavioural probe gains a third check: the credential the environment configures must be accepted where an anonymous request is rejected (`CONTRACT_AUTH_REJECTS_CONFIGURED_CREDENTIAL`). Otherwise an app whose own generated or stored key wins over the environment passes both earlier checks and then fails every scenario.
