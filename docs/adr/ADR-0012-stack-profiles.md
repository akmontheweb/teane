# ADR-0012: Stack Profiles — Infrastructure Contracts as Code; the Model Writes Only the Domain

**Status:** Proposed — **deferred**. [[ADR-0013]] (conventions + probes) is being tried first; this is the fallback if infrastructure-class defects do not fall to near zero after two clean runs. Nothing here is implemented, so SPEC_ARCHITECTURE and SPEC_REQUIREMENTS do not describe it.
**Date:** 2026-12-03
**Deciders:** Teane harness maintainers
**Related:** [[ADR-0006]] (in-build acceptance), [[ADR-0010]] (contain-then-verify), [[ADR-0011]] (infrastructure failures), FR-090 (optional native dependencies).

## Context

Teane's goal is not "an app that runs and looks right". It is a spec turned into an application whose acceptance criteria are **verified**, autonomously. Platforms such as Lovable, Replit Agent and Bolt cannot offer that: their verifier is the user's eyes on a live preview. Teane's verifier is automated, and for six months it has been the least reliable part of the system.

### Evidence

Every lumina run since September has ended inside the generate-tests → run → attribute → repair loop, each time on a different mechanism (ADR-0010's table; best 12/16 stories, recent runs 0–4). Many of those mechanisms share one root: **the test harness and the generated application disagree about infrastructure**, because both are guessed by a model on every build.

| Observed failure | Infrastructure contract that was unknown |
|---|---|
| 01a226da: 23 acceptance tests `UNAUTHORIZED` | how the app authenticates |
| Birth-check defect kinds `auth-misuse`, `seed-schema`, `fixture-capability` | credential, table shapes, which fixture methods exist |
| Every run: `no credential mechanism discovered`, `per-test DB isolation via <ENV>`, `clock freeze available via <symbol>` | auth, DB location, clock — rediscovered each build |
| 01a22794/868: `sqlcipher3-binary` has no aarch64 wheel; nothing imported | which dependencies exist for the sandbox platform |
| Layout divergence / allowlist refusals | where files may live |

### What the code shows

- `harness/acceptance_gen.py` is 3,604 lines. **27 functions (≈1,080 lines)** exist only to *rediscover from the generated code* what the app's infrastructure is: `discover_app_factory`, `discover_db_override`, `discover_db_env_var`, `discover_auth_contract`, `discover_clock_override`, `discover_routes`, `discover_db_tables`, `discover_response_models`, `discover_route_response_literals`, and the clock/credential renderers. With `acceptance_node.py`, `acceptance_birth.py` and `acceptance_run.py` the acceptance subsystem is ~5,600 lines, much of it compensating for infrastructure it does not control.
- lumina's generated `tests/acceptance/conftest.py` (209 lines) is produced per build from those guesses.
- The app's own infrastructure (`config.py`, `database.py`, `security.py`, `errors.py`, `main.py`, `api/deps.py`) is written from scratch by the model on every build; `teane build` wipes the workspace root at startup, so nothing survives.
- The "locked stack" exists only as prompt text (`graph._render_core_languages_directive`, `skills/python_fastapi.md`, `skills/react.md`). **No code defines it.**

Limits of this evidence: the table covers the failures I know of. A systematic audit of every acceptance failure in the run logs has not been done; it is the first validation step below.

## Decision

Introduce **stack profiles**: versioned directories shipped with the harness that turn the infrastructure contracts into code that is written once, tested once and used by every build. The model writes only **domain** code in declared extension points. The acceptance harness is the profile's, not generated.

A profile is *not* a product template. It fixes how the app authenticates, stores data, tells time, reports errors and declares dependencies — the things a verifier must know — and leaves every product decision (entities, rules, screens, workflows) to the spec and the model. The differentiator stays what it is: spec → verified acceptance criteria. The profile is what makes that verification trustworthy.

### 1. Anatomy

```
harness/profiles/fastapi_react/
  profile.json         name, version, stack, capability manifest, extension points,
                       protected paths, commands (install / test / run), supported platforms
  scaffold/            files materialized into the workspace at build start
    server/app/        main, config, database, security, errors, clock, deps, registry
    server/requirements.lock
    client/            package.json, vite/ts/tailwind config, src/{main.tsx, api/, routes}
    Makefile  Dockerfile  .gitignore
  primitives/          optional modules copied in only when the spec selects the capability
    auth_token/  audit_log/  csv_vcard_io/  ...
  contract/            the verifier's view of the app
    acceptance_conftest.py   client, client.anonymous(), client.seed(), freeze_today(), DB isolation
    contract.json            app factory, auth scheme/header/env var, DB env var, clock symbol
  lock/                pinned dependency set + proof it installs on aarch64 AND x86_64
  reference_app/       a small domain app on the scaffold, with its own acceptance suite
  tests/               the profile's own tests (primitives, contract, conformance)
```

### 2. Extension points and protected paths

The model may create or edit only the extension points; everything the scaffold materialized is **protected**, enforced by a hash manifest (`.teane/scaffold.lock`) that the patcher consults as the first tier of the existing allowlist (`graph.py` already builds a tier-1 allowlist from the spec's `workspace_layout`).

- **Server:** `models/`, `schemas/`, `repositories/`, `services/`, `api/`. Routers are registered **by convention** — `main.py` includes every module in `api/` that exposes `router` — so adding a feature never requires editing infrastructure.
- **Client:** `src/pages/`, `src/components/`, `src/lib/`. Pages register by convention through a glob (`import.meta.glob`) that reads each page's exported route descriptor; `App.tsx` is never edited.
- **Domain configuration:** one `domain_settings.py` merged into `Settings`, so the domain can add settings without touching `config.py`.
- **Escape hatch:** an edit to a protected path is refused with an actionable message. A model that believes it needs one files an *infrastructure change request*, which becomes a single plan-time question to the operator, not a silent rewrite.

### 3. The contracts that become code

| Contract | Today | In the profile |
|---|---|---|
| **Auth** | model invents it; harness discovers it per build | `auth_token` primitive: bearer token from `APP_TOKEN`, `require_auth` dependency. The conftest's `client` carries it; `client.anonymous()` does not. Other schemes are additional primitives declared in the manifest. |
| **Database** | model writes `database.py`; harness finds the env var | `database.py` with the engine factory implementing the `auto|required|off` policy from FR-090, `DB_PATH` from the environment, `create_all` from `Base.metadata`. The conftest points `DB_PATH` at a temp file per test. |
| **Seeding** | `discover_db_tables` parses the AST | `client.seed(table, rows)` reflects `Base.metadata` at run time. No parsing. |
| **Clock** | model picks a time helper; harness searches for it | `clock.py` is the only time source; a lint rule (ruff banned-api) forbids `datetime.now()` / `date.today()` elsewhere. `freeze_today` patches one known symbol. |
| **Routes and response shapes** | `discover_routes`, `discover_response_models` parse the AST | `app.openapi()` at run time. |
| **Errors / pagination** | model decides the envelope | `errors.py` renders the spec's envelope from profile settings. |
| **Dependencies** | model chooses; a missing wheel is found at install time | `requirements.lock` is pre-resolved and proven for both platforms. Additions go in `requirements.extra.txt` and are checked before the build by a platform-targeted resolve; a package with no wheel for the sandbox is rejected with the FR-090 remedy, before any story is built. |

### 4. Plan-time feasibility

`profile.json` carries a **capability manifest** (auth: `token`; storage: `sqlite`, `sqlite+sqlcipher` as an optional mode; import/export: `csv`, `vcard`; …). A new planning step maps each requirement to a capability, to "domain" (the model writes it), or to "unsupported", as structured output validated deterministically against the manifest. An unsupported requirement is recorded as a `capability_gap` with the profile's declared fallback (for example, encryption at rest → optional SQLCipher mode with a warning) or becomes one question to the operator **before any build spend**. The result, `profile_plan.json`, feeds architecture and decomposition. Hours into a build is the wrong time to learn a spec needs something the stack cannot do.

### 5. Pipeline integration

```
requirements_ingest → decomposition → decomposition_quality_review
        → profile_plan_node  (NEW: feasibility, once)
        → scaffold_node      (NEW: materialize, lock, install, run profile smoke; idempotent on resume)
        → batch_planner → story_loop → patching → … → acceptance → …
```

- **System prompt:** a profile-backed run replaces `_render_core_languages_directive` with a directive generated from `profile.json` (extension points, conventions, the clock rule, "do not edit protected paths").
- **Acceptance:** the conftest is the profile's file, copied verbatim and hash-protected. The generator receives `contract.json` and the live OpenAPI instead of discovered guesses. Birth-check kinds `auth-misuse`, `seed-schema` and `fixture-capability` can no longer arise; `test-bug` remains.
- **Unchanged:** compiler, diagnostics, repair, parking, ADR-0011 infrastructure handling.

### 6. What is deleted

Per the delete-superseded-code rule, when profiles are the only supported path (Phase 3) the following go: the 27 discovery/derivation functions in `acceptance_gen.py`, `render_acceptance_conftest`, the `AuthContract` discovery, the birth-check kinds above, and the optional-native-dependency skill (its content becomes the `database.py` primitive). **Open question:** keep a free-form (no-profile) mode? I recommend not: a spec outside every profile should be reported as unsupported at plan time, and one code path is worth more than a fallback that reproduces the current failures.

### 7. How the profile itself is proven

The profile is the new trusted component, so it carries its own conformance suite, run in CI and by `teane doctor`:

1. The scaffold installs and boots in an aarch64 **and** an x86_64 container.
2. The primitives' unit tests pass.
3. The reference app passes its full acceptance suite through the real conftest.
4. **Negative tests:** deliberately broken auth, a time call that bypasses `clock.py`, and a seed with an unknown column must each be *caught* by the harness.
5. The lockfile matches `requirements.lock`'s proof manifest.

## Phasing

| Phase | Work | Gate to continue |
|---|---|---|
| P0 | Harvest lumina's best-known infrastructure, harden it into `scaffold/` + `contract/` + `reference_app/`; conformance suite green | conformance passes on both platforms |
| P1 | `scaffold_node`, protected-path enforcement, dependency probe, generated directive; run lumina | stories sealed ≥ baseline; no infrastructure-class failures |
| P2 | `profile_plan_node` feasibility; OpenAPI-generated typed client (contract-first, removes client/server shape mismatches) | gaps surface at plan time, not mid-build |
| P3 | Conftest = profile contract; delete the discovery code | birth-check infra kinds at zero |
| P4 | Run a second, dissimilar spec (not lumina) on the same profile | no profile change needed to complete it |

Effort is **my estimate, not measured**: P0 is the largest piece (days, not hours) because the reference app and conformance suite are what make the rest trustworthy.

## Success metrics

Baselines on lumina: `01a226da` 3/16 stories, `01a21db1` 0/18. Targets after P1–P3: stories sealed per run; zero birth-check defects of the infrastructure kinds; zero dependency/layout failures; cost and time to the first green batch.

## Risks and open questions

- **The model fights the scaffold** (tries to rewrite infrastructure, or contorts domain code to avoid it). Mitigation: protected paths with actionable refusals; convention-based registration so editing infrastructure is never needed.
- **Over-fitting to lumina.** Mitigation: P4 is a hard gate; a second dissimilar spec must complete without profile changes before this is declared done.
- **Specs that need infrastructure the profile lacks.** Handled by plan-time feasibility and the change-request path, at the cost of narrower initial coverage; more profiles (Spring Boot, Flask) are later work.
- **Profile versioning.** A workspace built on v1 must keep working when the profile moves to v2: the lock records the version; resume never silently upgrades.
- **Maintenance burden.** The conformance suite is what keeps it tractable; a primitive without a test does not ship.

## Alternatives considered

1. **Keep improving discovery.** Rejected: ~1,080 lines already, and each run still finds a new shape the discovery did not anticipate.
2. **External managed services (Supabase-style).** Rejected for now: it conflicts with local-first and offline requirements such as lumina's, and moves verification onto a service we do not control. A profile may later include an adapter.
3. **Have the model declare the contract, then verify it by conformance check.** A cheaper intermediate step, but the infrastructure is still model-authored and still different each build. It remains the fallback if the profile route proves too narrow.
