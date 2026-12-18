# ADR-0015: Deterministic Build and Deploy — the Harness Owns the Build; One Image Is Promoted

**Status:** Accepted and implemented 2026-12-03 (P0–P5), checked end to end against real Docker on a reference app. Not yet exercised by a live `teane build`; no registry or remote Docker target has been used. See **As implemented** at the end for where it differs from the design below.
**Date:** 2026-12-03
**Related:** [[ADR-0011]] (infrastructure failures), [[ADR-0012]] (stack profiles — a wider idea; this covers build and deploy only), [[ADR-0013]] (app-contract conventions), [[ADR-0014]] (client build gate), FR-090.

## Context

The stack is frozen: Python backend, React + TypeScript + Tailwind built with Vite. Nothing about how such an application is built or shipped needs a model's judgement. Today much of it is left to one.

| Today | Where |
|---|---|
| The model writes `Makefile`, `requirements*.txt`, `package.json`, TS/Vite/Tailwind configs | patching |
| Deploy synthesizes an architecture blueprint with a model, and **prefers the model's Dockerfile** over the harness templates | `deploy.deployment_node`, `deploy.py` generate step |
| Compose is rendered by code, but from the model's blueprint — services, ports, base images, and volumes (the prompt's own example bind-mounts source over the image: `./api:/app`) | `_generate_compose_file` |
| The Node template runs `npm run build 2>/dev/null \|\| true`: a frontend that does not build still produces an image | `_DOCKERFILE_TEMPLATES["node"]` |
| Base images are floating tags (`python:3.12-slim`, `node:20-alpine`, `nginx:alpine`); the builder image falls back to `harness-builder:latest` | `deploy.py`, `sandbox.py` |
| No lockfile; the harness's test tools are installed unversioned | `_uv_venv_prefix` |
| Tests run in the builder image; deploy builds a **different** image | — |
| `docker compose up --build -d` on this machine, with a 180 s timeout written in code. No registry push or remote target was found | `deployment_node` |
| A deploy failure returns to the repair loop | `deployment_node` |

Observed: lumina's frontend did not build (ADR-0014); its `Makefile` hardcodes `/usr/local/bin/python3` and `--break-system-packages` and is never run by a new build; earlier deploys failed on a missing `package-lock.json`, a wrong ASGI entrypoint and a quoting error in a model-supplied healthcheck (comments in `deploy.py`).

## What "deterministic" means here

| Level | Meaning | Goal? |
|---|---|---|
| Same files and commands | build and deploy files are a pure function of a small manifest | **yes** |
| Same inputs | dependencies, base images and tools are pinned and hash-checked | **yes** |
| Same artifact everywhere | what was tested is what runs, byte for byte, because it is **the same image** | **yes** |
| Same bits from a rebuild | two builds yield identical image digests | **no** — costly, and unnecessary once one image is promoted |

The application code remains model-written and will differ between runs. That is out of scope.

## Decision

### 1. A fixed application shape

```
server/   FastAPI; entrypoint server.app.main:create_app
client/   Vite + React + TypeScript; output client/dist
```

One image, one process: FastAPI serves the API and the built single-page app. Data defaults to SQLite on a named volume. (See open questions 2 and 3.)

### 2. What the model can influence — and nothing else

| Input | Form |
|---|---|
| Libraries | `server/requirements.in`; the `dependencies` / `devDependencies` of `client/package.json` |
| Settings | fields on the app's `BaseSettings` class (ADR-0013), from which the harness derives `.env.example` |
| Backing services | a closed catalogue (`none`, `postgres`, `redis`), recorded in a harness-validated manifest |

### 3. Harness-owned, protected files

Rendered from versioned templates, hash-protected, refused by the patcher: `Dockerfile`, `compose.yaml`, `.dockerignore`, `Makefile`, `client/{vite.config.ts,tsconfig.json,tailwind.config.js,postcss.config.js}` and the fixed `scripts` block of `package.json`. A template-owned toolchain also removes the class of failure where a config loads a plugin the manifest never declared.

```
Dockerfile stages
  server-deps   FROM python@sha256   install requirements.lock (--require-hashes)
  client-build  FROM node@sha256     npm ci → type-check → vite build
  test          FROM server-deps     source + dist + pinned test tools; pytest
  runtime       FROM python@sha256   server-deps + source + client/dist; non-root
```

No `|| true`, no source bind mounts, no network at runtime start.

### 4. Locking

- Python: `uv pip compile --universal --generate-hashes requirements.in -o requirements.lock`; install with hashes required.
- Node: `npm install --package-lock-only`; install with `npm ci`.
- Re-lock **only** when a manifest changes; the lock files stay in the workspace.
- Locking is where a new library is checked: it must resolve **and** have artifacts for every target platform, or it is refused with the FR-090 remedy before anything is built.
- Base images and test tools are pinned in one harness file, updated only by an explicit command.

### 5. Build once, test, promote

1. The sandbox used for repair iterations is derived from the same pinned base and the same lock, with the workspace mounted — fast, and no longer a different environment.
2. The run's final gate builds the image, runs the `test` stage, then starts the `runtime` stage and smoke-checks it over HTTP.
3. The image is tagged with a hash of its sources and recorded by digest.
4. Deploying runs **that digest**: `compose.yaml` names an image and has no `build:` section.
5. Another environment differs only in configuration:

```
deploy.environments.<name>:
  platform: linux/amd64        # what must be built and tested
  registry: <repository>       # omitted for local
  env_file: <path>             # secrets stay outside the repository
```

Promotion is push by digest, then pull and `up` on the target. This is **new capability** and outward-facing: it needs explicit confirmation per deploy, and the harness never handles registry or host credentials — the operator's own `docker login` / SSH configuration is used.

### 5a. Where verification runs: a disposable stack, not a standing dev instance

Keep the sandbox for the repair loop; add one stage that runs the built image as a **fresh, throwaway stack**. Do not test against a long-lived dev instance.

| Stage | Runs | Proves | Why there |
|---|---|---|---|
| Repair loop (sandbox) | unit and in-process acceptance tests | behaviour of the code | seconds per round; per-test database; clock can be pinned without any test hook in production code |
| Verification stack (new) | `compose up` of the built image under a unique project name, empty volumes, then HTTP and browser tests, then `down -v` | wiring: startup, configuration, migrations, static serving, auth, frontend-to-API | it is the artifact that will be promoted |
| Dev instance | the operator's own use; `teane test` as today | — | state persists, so results there are not reproducible |

A standing instance fails the determinism goal: data and volumes carry over between runs, concurrent runs collide, a deploy per repair round is slow, per-test isolation and clock pinning are lost, and model-written code runs somewhere persistent.

**Evidence from the stack.** `teane test` already drives Playwright against a compose stack, and deploy captures `logs --tail=100` only when health checks fail. The verification stage collects more:

- the app (template-owned) writes structured JSON logs with a request id, and the tests send that id, so a failing check carries **its own** log lines and traceback;
- any unhandled exception or `ERROR` record during the run fails the stage, even when every assertion passed;
- container exit codes, restarts and health transitions are recorded;
- the bundle is saved per run and its digest recorded with the image digest.

**Assertions judge; logs explain.** A quiet log is not proof a criterion holds. Log excerpts passed to repair are bounded, redacted with the existing redactor, and treated as untrusted data, never as instructions.

### 6. No model in deploy

The blueprint synthesis, the deployment discovery interview and the model-authored Dockerfile are removed; what they asked for comes from the manifest and `build.*`. A failure during build or smoke is either an **application** defect (returned to repair, which may edit only application code) or a **template** defect (reported as a harness bug; never patched by a model).

## What is deleted

LLM blueprint synthesis and discovery for deployment; the `dockerfile` blueprint field and per-language templates; `makefile_*.md` guidance for new builds; the build-command sniffing for new builds; the separate client build gate of ADR-0014, once the image build performs it. Brownfield `teane patch` on a foreign repository keeps respecting that repository's own build files: this ADR governs **new** builds only.

## Verification

- Golden-file test: the same manifest renders byte-identical build files.
- Two clean `--no-cache` builds produce the same installed package list (`pip freeze`, `npm ls`).
- A broken frontend fails the image build.
- The digest that passed the test stage is the digest that is running after deploy.
- A dependency with no artifact for a target platform is refused at lock time.
- Model edits to protected files are refused.

## Phasing

| Phase | Work | Value on its own |
|---|---|---|
| P0 | remove `\|\| true`; stop preferring the model's Dockerfile; move the 180 s timeout to config | deploy stops hiding failures |
| P1 | lock files, pinned images and tools, same base for the sandbox | reproducible builds |
| P2 | harness-owned templates, fixed shape, one image; protected files | build is deterministic |
| P3 | final image gate; deploy by digest | tested artifact = running artifact |
| P4 | named environments with registry promotion | any other environment |
| P5 | delete the superseded paths | one path to maintain |

Effort is **my estimate, not measured**: about a week for P0–P3; P4 depends on the target.

## Risks

- **A spec needs something outside the shape** (another service, a worker process, a second frontend). It must be reported at planning time, not discovered at deploy; the catalogue grows deliberately.
- **Pins go stale** and carry vulnerabilities. An explicit update command plus dependency vulnerability scanning; updates are reviewed changes, never silent.
- **Cross-architecture builds** (aarch64 Mac → amd64 server) run under emulation and are slow. Building on the target architecture is the alternative.
- **Templates become a single point of failure.** They carry their own conformance suite against a small reference app.

## Open questions (they change the design)

1. **Narrow the frozen stack for new builds to FastAPI + React?** Today it also allows Flask and Java/Spring. Recommended: yes — each extra variant is another template set to prove.
2. **One image serving the SPA, or separate web and API services?** Recommended: one image; simpler, and enough for a local-first app such as lumina.
3. **Database:** SQLite by default with Postgres as a catalogue option? Recommended: yes.
4. **Which "other environments"** — a Linux server reached over SSH, a registry plus an orchestrator, a specific cloud — and what CPU architecture? Needed before P4; P0–P3 do not depend on it.

## As implemented

Open questions were settled with the recommendations: FastAPI only for managed builds (Java is left unmanaged), one image, SQLite by default with PostgreSQL when `psycopg`/`asyncpg` is listed. Environments are generic (platform, registry, Docker context, env file).

Differences from the design:

- **Manifest name.** The model's input stays `server/requirements.txt` (not `requirements.in`); the lock is `server/requirements.lock`. Renaming would have rippled through every install path.
- **No separate wheel pre-check.** A dependency with no artifact for the target platform fails the image build for that platform; a per-platform resolve before it risked refusing installable packages.
- **Pins live in `config.json` `build.*`**, changed by a reviewed edit; there is no update command.
- **Sandbox parity** is the same lock and the same pinned test tools (plus `tzdata`, which the builder image lacks and the runtime image has). The sandbox image itself is still the harness builder image.
- **The client build gate (ADR-0014) is kept.** The image is built only at the end of a run; without the per-compile gate a broken frontend would surface after every batch had been written.
- **Entry files are seeded, not owned.** No story's scope named the client shell, so `index.html`, `src/main.tsx` and `src/index.css` are written when absent (added 2026-12-04 after lumina 01a23d2a's first frontend build failed on them). `src/App.tsx` is left to the model on purpose: a placeholder would let a UI with no mounted pages pass.
- **The Makefile skills are kept** for existing repositories and Java, with a note that harness-built workspaces own their Makefile.
- **`--cd-discovery` is accepted and ignored** with a warning, because saved presets and schedules store it.
- **Lost:** a generated reverse proxy / TLS, the `deployment_defaults` section (its published port is now `build.host_port`, with `build.bind_address`), and **deploy-file generation for any other stack** — Java, or a FastAPI app in another layout, now needs its own Dockerfile and compose file.
- **Adoption is explicit.** A workspace teane did not build is rewritten only with `teane deploy --adopt`.
- **Verification reads the running app's `/openapi.json`** for the routes that need a credential, and says so when it cannot check.
- **A refusal ends the run.** It does not go to HITL.
- **The stack directive no longer offers Flask.**

## Review findings fixed before commit

An independent review found, and the change fixes: the owned Makefile becoming the build command for `patch`; `teane deploy` rewriting a foreign repository; the retry state being erased by `security_scan_node` (so a failed verification was never re-run in a real graph); auth verification failing correct apps; a PostgreSQL URL naming an uninstalled driver; two same-named workspaces sharing a compose project; `.env` handling; Jest projects against the owned `tsconfig`; prompts telling the model to write protected files; owned files missing from commits; unredacted promotion logs; and a remote confirmation surviving into a resume.

