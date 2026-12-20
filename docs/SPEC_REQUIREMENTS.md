# Teane — Requirements Specification

*Refreshed from current codebase state. Companion to `SPEC_ARCHITECTURE.md`.*

> **Terminology note (FR-072):** the legacy `teane run` verb has been split
> into four targets — `build` / `patch` / `deploy` / `test`. Older FR texts
> below that say `teane run` describe the shared engine now invoked through
> those targets: read `teane run --new-build true` as `teane build`,
> `--new-build false` as `teane patch`, and `--deploy-dev true` as
> `teane deploy`. The bare-invocation setup wizard (FR-047) now triggers on
> bare `teane build` / `teane patch`. Historical acceptance criteria are
> preserved as written for traceability.

---

## 1. Executive Summary

Teane is a production-grade, model-agnostic autonomous coding agent built on LangGraph. It accepts natural language engineering tasks (greenfield, `teane build`) OR a folder of change-request files (brownfield, `teane patch`), generates precise code patches via LLMs, verifies them through sandboxed builds — with a static diagnostics gate (FR-075) catching type errors before every compile — and OPTIONALLY brings the app up locally as a docker-compose dev environment (`teane deploy`) and runs the build's browser tests against the deployed image (`teane test`, FR-073), whose failures feed back into `teane patch` as change requests. Fixes that turned a failing build green are kept and shown to repair when the same error returns (FR-076); brownfield runs get language-server-backed semantic navigation (FR-077). It runs under budget guardrails, security scanning, and git lifecycle management. The system supports exhaustive multi-phase discovery (requirements → architecture → deployment) with per-question Enter-to-accept defaults, one-shot reverse-engineering of `SPEC_ARCHITECTURE.md` on first contact with brownfield repos, human-in-the-loop intervention points, checkpoint-based crash recovery, and cross-model speculative repair escalation. The supported stack is locked: backend is Python (FastAPI / Flask / Django) OR Java (Spring Boot); web is React + TypeScript + TailwindCSS, Vite-built. Any other stack is rejected at config-load time.

---

## 2. Functional Requirements (FR)

### FR-001: CLI Subcommand Routing
- **Description:** The system MUST provide a `harness` CLI with subcommands `run`, `resume`, `status`, `doctor`, `purge`, and `metrics`, each with their own argument parsers and help text. The root parser MUST also accept a `--version` / `-V` flag that prints the installed package version (resolved via `importlib.metadata.version("teane")`) and exits.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given `teane -h`, the system displays help with all six subcommands listed.
  - Given `teane run -h`, the system displays run-specific help with all flags documented.
  - Given `teane --version`, the system prints `teane <X.Y.Z>` and exits 0; the version falls back to `(unknown)` for uninstalled in-tree runs.

### FR-002: Workspace-Bound Execution
- **Description:** The system MUST accept a `--workspace` / `-r` flag pointing to an existing directory. All generated code, specs, and deployment artifacts MUST land inside this workspace.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a valid `--workspace` path, `SPEC_REQUIREMENTS.md` is written to `{workspace}/docs/`.
  - Given an invalid or missing workspace path, the system exits with error code 1.

### FR-003: Model-Agnostic LLM Gateway
- **Description:** The system MUST support multiple LLM providers (DeepSeek, Anthropic Claude, OpenAI, Ollama) through a unified `Gateway` interface. Provider selection is per-`NodeRole` (planning, patching, repair).
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a DeepSeek API key in config, calls to `/chat/completions` succeed.
  - Given an Anthropic API key, calls to `/messages` succeed with system prompt extraction.
  - Given no API keys, Ollama is auto-detected as a zero-cost local fallback.
  - Given any provider, a reply is received as a stream (`llm_dispatch.stream_responses`, default on) and returned as the same reply a non-streamed call gives; given a stream that ends before the reply is complete, the call is retried as a dropped connection and the partial text is never returned as an answer.
  - Given a streamed reply that stays silent longer than `llm_dispatch.stream_idle_timeout_seconds`, the call fails as a read timeout, whatever the per-role read timeout is.

### FR-004: Single Canonical Configuration, Strictly Validated
- **Description:** *(Rewritten 2026-11-29 to match the code; this requirement used to describe a three-layer merge that no longer exists.)* Exactly one configuration file MUST be read: `config/config.json` in the Teane repo (`cli.discover_config`). There is no per-workspace override, no home-directory layer and no deep merge; a workspace `.harness_config.json` MUST be ignored with a single INFO line. The loader MUST strip `_*` comment keys, expand `${TEANE_*}` / `${HARNESS_*}` placeholders (`${VAR:-default}`), then run `validate_config_strict`, which MUST report every unknown key (with did-you-mean suggestions), wrong type, missing required field and missing provider API-key variable in one `ConfigError`. On any error the CLI MUST exit with code 2 before taking the workspace lock or making any LLM call.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a `config/config.json` with a misspelled nested key, the CLI exits 2 with a message naming the key and the closest valid key.
  - Given a workspace containing `.harness_config.json`, its values have no effect and one INFO line says it is ignored.
  - Given a string value `${TEANE_VOLUME_ROOT:-~/.harness/deploy/volumes}` and the variable unset, the default is used (with `~` expanded).
  - Given a routed provider whose `{PROVIDER}_API_KEY` is unset and no inline `api_key`, validation fails with exit code 2.

**Locked stack via `core_languages`.** The merged config MUST contain a `core_languages` block enforcing the supported stack:

```yaml
core_languages:
  backend_language: "Python"   # or "Java"; blank → "Python"
  web_language: ["React", "TypeScript", "TailwindCSS"]   # exact set; blank → defaults
```

Unsupported values (e.g. `backend_language: "Go"`, `web_language: ["Vue", ...]`) cause the harness to exit with code 2 at config-load time, before any logging, lock acquisition, or LLM-gateway initialisation. Blank values resolve to the documented defaults (`Python` for backend; the React+TypeScript+TailwindCSS triple for web). The `build_command` config key and `--build-cmd` CLI flag have been REMOVED — the harness auto-wires the build command from workspace markers (`pyproject.toml` → `pytest`, `pom.xml` → `mvn -B test`, `package.json` → `npm install && npm run build && npm test`).

### FR-005: Code Patch Generation and Application
- **Description:** The system MUST generate code patches in a strict SEARCH/REPLACE block syntax and apply them to workspace files via a hybrid patcher (AST-aware + text fallback).
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given an LLM response containing `<<<REPLACE_BLOCK>>>` blocks, the patcher locates and replaces the target text.
  - Given an LLM response containing `<<<CREATE_FILE>>>` blocks, the patcher creates the specified file.
  - Given a REPLACE_BLOCK where the SEARCH text doesn't match, the patcher logs a failure.

### FR-006: Sandboxed Build Verification
- **Description:** The system MUST execute the project's build command inside an isolated sandbox. Auto-detect priority is Docker → unshare (Linux namespaces) → bare (opt-in via `HARNESS_ALLOW_UNSAFE_SANDBOX=true`). The build command is auto-wired from workspace markers (`pyproject.toml` → `pytest`, `pom.xml` → `mvn -B test`, `package.json` → `npm install && npm run build && npm test`); there is no `build_command` config key or `--build-cmd` CLI flag. Build output MUST be parsed for structured diagnostics.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a workspace with `pyproject.toml`, the harness auto-wires `pytest` and runs it inside a sandbox, returning exit code + diagnostics.
  - Given a compilation error in Python / Java / TypeScript / generic format, structured `DiagnosticObject` dicts are extracted.
  - Given a timeout of 300 seconds, builds exceeding the limit are killed with PGID-based process group termination.
  - Given no available backend and no opt-in, the harness raises `RuntimeError` and emits a `sandbox_start_failed` event.

### FR-007: Repair Loop with Budget Guardrail
- **Description:** On build failure, the system MUST route to a repair node that analyzes compiler diagnostics and generates fix patches. When `node_throttle.max_patch_repair_iterations` rebuilds in a row (default 5) made no progress, the system MUST stop repairing and escalate (ADR-0023). Progress is a failure gone for the first time, or fewer left than ever before. If the budget ($2.00 default) is exhausted, execution MUST stop.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a build failure and fewer than that many rebuilds without progress, repair_node is invoked.
  - Given five rebuilds in a row that left the same failure, human_intervention_node is triggered, whether or not edits landed.
  - Given two failures that replace each other, their return is not progress, and the loop stops.
  - Given rounds the type checker asked for between two rebuilds, they are not counted as rebuilds.
  - Given a build whose one import error hides the failing tests, and a later build that shows fewer of those tests, the later build is progress.
  - Given a dependency lock that fails on every build, repair stops after the same number of rebuilds as for any other failure.
  - Given one assertion that fails with another value each round, its failure has not changed; given the next assertion of that test, it has.
  - Given edits to one file that missed twice in a row, the next round asks for that file whole, once.
  - Given the stop, its label is the reason the router stopped for.
  - Given `budget_remaining_usd <= 0`, all LLM calls are refused.

### FR-008: Cross-Model Repair Escalation
- **Description:** Repair MUST use the cheap primary model for the first attempts and MUST escalate to `repair_fallback`, in its configured mode, after `node_throttle.repair_thinking_after_rounds` rebuilds without progress or rounds that changed nothing (ADR-0022, ADR-0023).
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a configured `repair_fallback` model and two rounds that left the same failure (line numbers aside), the 3rd attempt uses the fallback model in `repair_fallback_mode`, including when it is the same model in another mode.
  - Given an escalated call that fails or returns nothing, the round is answered by the primary model instead of stopping the run.
  - Given an error on a line of a file, the model asked for a second opinion is shown that file (or the part around the line, within `node_throttle.judge_source_chars`), and repair gets its answer as advice, to be set aside where the code contradicts it; it never stops the loop.
  - Given an import error caused by a method named after a builtin that a later annotation in the same class uses, it is fixed with no model call.
  - Given no fallback model configured, the primary model is reused for all attempts.

### FR-009: Human-in-the-Loop Intervention
- **Description:** When the repair limit is hit or budget is exhausted, the system MUST present an interactive HITL menu with options: view diffs, resume, inject hint, pause for manual edits, increase budget, save and quit (resumable), or abandon with git rollback. The transport is pluggable via `harness/hitl.py` (`StdinChannel`, `FileChannel`, `HttpChannel`). Ctrl-C or Ctrl-D at an approval, confirmation or manual-edit pause MUST stop the run (exit 130) and approve nothing. With `security.diff_approval_required` every proposed patch MUST be approved before it is written.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given HITL triggered, a menu with [v/r/e/m/b/s/q] options is displayed.
  - Given user selects [b] (increase budget), `budget_remaining_usd` increases by $2.00 and the menu re-displays.
  - Given user selects [s] (save & quit), the session is checkpointed and the developer is shown the exact `teane resume --session-id` command.
  - Given user selects [q] and confirms, `git checkout -- .` is executed, the session ends, and a `hitl_gate_blocked` event is emitted.
  - Given nobody can be asked (headless), no menu is printed, the gate's facts are logged, and no log line attributes the outcome to a developer.
  - Given a headless run whose budget is exhausted, the session stops once, nothing is rolled back, and the exit code is 3.
  - Given a headless run stopped by the harness for any other reason, the session is suspended and resumable, and nothing is rolled back.

### FR-010: Secret Redaction Before API Calls
- **Description:** All outbound LLM messages MUST pass through a `SecretScanner` that detects and redacts API keys, tokens, JWT secrets, and high-entropy strings before transmission.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a message containing `sk-...` (OpenAI key format), it is replaced with `[REDACTED:sha256:xxxx]`.
  - Given a message containing `ghp_...` (GitHub token), it is replaced.
  - Given a message with no secrets, it passes through unchanged.
  - Given `password = Field(...)`, `token: str` or `api_key = os.environ["KEY"]`, the line passes through unchanged; given `api_key = "<20 or more random characters>"`, only the value is replaced.

### FR-011: Git Lifecycle Management
- **Description:** Every harness session MUST create an isolated `agent/patch-{session_id[:8]}` branch. On build success, changes are committed. On failure, the branch is deleted and the working tree is rolled back.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a clean workspace, `git stash` is skipped and the patch branch is created from HEAD.
  - Given a dirty workspace, changes are stashed before branch creation and popped after.
  - Given build success, changes are committed to the patch branch and the original branch is restored.

### FR-012: Exhaustive Discovery Pipeline
- **Description:** Before code generation, the system MUST run a multi-phase discovery pipeline (requirements → architecture) where the LLM cross-examines the developer across structured sectors, with interactive question/answer loops and critical-unknown tracking.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given the run has no pre-flight specification (change-request mode), requirements discovery runs with an 8-sector cross-examination prompt. A person answers it with `--spec-discovery true`; otherwise the harness answers each question (the interview's recommendation, else a drafted one) and one round settles the phase. Either way each answer, with its question, is part of the written specification. A build from `product_spec/` does not interview; its open questions are handled by FR-103.
  - Given all discovery questions are answered, `discovery_complete` is set to true and the spec is written.
  - Given critical questions remain unanswered and the user types `/done`, the loop refuses to exit.

### FR-013: Spec File Generation from Discovery
- **Description:** The discovery pipeline MUST serialize interview Q&A into `SPEC_REQUIREMENTS.md` and `SPEC_ARCHITECTURE.md` in `{workspace}/docs/`.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given requirements discovery completes, `SPEC_REQUIREMENTS.md` is written with all Q&A compiled.
  - Given architecture discovery completes, `SPEC_ARCHITECTURE.md` is written.

### FR-014: Pre-Flight Manifest Refinement
- **Description:** The system MUST support a `--manifest` flag pointing to a raw notes file. The LLM synthesizes these notes into a structured `SPEC_REQUIREMENTS.md`, presents an interactive review loop (approve/refine/manual), and injects the approved spec as the system prompt. When a pre-flight spec is approved, the graph's discovery pipeline MUST be skipped to prevent overwriting the approved spec.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given `--manifest notes.txt`, the LLM synthesizes a structured spec.
  - Given the user approves the spec, `skip_discovery` is auto-set to True in the graph.
  - Given the user refines the spec, additional LLM calls update the document.

### FR-015: Workspace Requirements Manifest Auto-Discovery
- **Description:** If `--manifest` is not provided, the system MUST auto-detect `product_spec.txt` (configurable via `manifest_file` key) in the workspace root.
- **Priority:** Could Have
- **Acceptance Criteria:**
  - Given `product_spec.txt` exists in the workspace root, it is used as the manifest without explicit `--manifest` flag.

### FR-016: Checkpoint Persistence and Crash Recovery
- **Description:** The system MUST persist graph state to a SQLite database (WAL mode) at every node transition. `teane resume --session-id` MUST restore and continue from the last checkpoint. Each checkpoint's metadata MUST carry a `_harness_schema_version` stamp (current `CHECKPOINT_SCHEMA_VERSION = 1`); `cmd_resume` MUST pre-flight the most recent blob with strict deserialization and refuse to load on `CheckpointCorruptedError` or `CheckpointSchemaMismatchError`. The `messages` channel MUST be redacted through `harness.redactor` before serialization (opt-out via `persistence.redact_messages: false`, default `true`).
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a running graph, checkpoints are written to `~/.harness/checkpoints.db` with the schema version stamped in metadata.
  - Given `teane resume --session-id <id>`, the graph resumes from the checkpointed state after the pre-flight check passes.
  - Given a corrupted checkpoint blob, `cmd_resume` exits with an operator-readable message offering fresh-start / restore-backup / purge-session options.
  - Given a checkpoint stamped with a future schema version, `cmd_resume` refuses with an upgrade-or-purge message.
  - Given a non-existent session ID, resume exits with error code 1.
  - `teane resume` takes `--force-lock` and the `--hitl-*` flags of the command that began the run, applies the `hitl`, `security` and other sections of config.json as they are now, and at its end does what a first run does (`cli._finish_run`): reports, change requests put away, completion marker.
  - Given a prompt containing an API-key-shaped secret, the byte sequence is absent from the on-disk SQLite checkpoint blob.

### FR-017: Read-Only Status Inspection
- **Description:** `teane status --all` MUST list all checkpointed sessions with session ID, created time, updated time, and workspace path. `teane status --session-id <id>` MUST display a full state snapshot.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given `teane status --all`, a table with SESSION ID, UPDATED, CREATED, and WORKSPACE columns is printed.
  - Given `teane status --session-id <id>`, a detailed state dump with all fields is printed.
  - Given a non-existent session ID, a "not found" message is printed.

### FR-018: Session Data Purging
- **Description:** `teane purge --all` MUST delete all checkpoint data after confirmation. `teane purge --session-id <id>` MUST delete that session's checkpoints AND its per-session JSONL log file (`<id>.jsonl`) plus any rotated backups (`<id>.jsonl.*`). Log-file removal is best-effort: a single OS error MUST log a WARNING and continue rather than abort the purge.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given `teane purge --all` and user confirms "yes", all rows in the checkpoints DB are deleted.
  - Given `teane purge --session-id <id>`, only that thread's checkpoints are deleted and the count of removed log files is printed.
  - Given a session whose log file cannot be removed (permissions, race), the checkpoint deletion still completes and the failure is logged at WARNING.

### FR-019: Lint Gate (Deterministic Format Verification)
- **Description:** Before each build, modified files MUST be auto-formatted and linted using language-specific tools. Lintgate ships specs for `.py` / `.pyi` (ruff), `.ts` / `.tsx` / `.js` / `.jsx` / `.css` / `.html` / `.json` / `.yaml` / `.yml` / `.md` (prettier), and `.java` (google-java-format). These tools MUST NOT load code or a config that can name code from the workspace, and MUST NOT be given API keys. Lint errors are surfaced in the build output; one about a file that has changed since is not shown to repair. By default, formatting only runs on files actually patched this session (`lintgate.format_modified_files=false`); linters run on all modified files.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given modified `.py` files, ruff format + ruff check are executed.
  - Given modified `.tsx` files, prettier runs.
  - Given no matching formatter for a file extension, it is skipped.

### FR-020: Multi-Variant Speculative Execution
- **Description:** After patching, the system MAY generate N parallel code variants, compile each in isolated git worktrees, and select the winner by first_success, fewest_changes, or all_pass strategy.
- **Priority:** Could Have
- **Acceptance Criteria:**
  - Given `speculative.enabled: true` in config, N variants are generated in parallel.
  - Given one variant compiles successfully and others fail, the successful variant is selected.
  - Given all variants fail, the system falls back to the original patching flow.

### FR-021: Container Deployment
- **Description:** After a successful build and clean security scan AND when the operator has opted in via `--deploy-dev` (see FR-044), or on `teane deploy`, the system MUST build one image from harness-owned templates, verify it, start it and run health checks, with no model involved (see FR-095).
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a workspace with `server/app/main.py` and `server/requirements.txt`, the harness renders the Dockerfile and compose file; no model call is made.
  - Given a verified image, `docker compose up -d` starts that image (Compose V2 syntax) and the compose file contains no `build:` section.
  - Given containers are starting, health polling confirms readiness within `build.verify_timeout_seconds`.

### FR-022: Security Scanning Gate
- **Description:** After successful build, the system MUST run gitleaks (secret detection) and bandit/semgrep (SAST) on the workspace. Findings route to patching for fix, with at most `security.max_security_fix_attempts` (2) repair rounds for each finding.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a workspace with hardcoded secrets, gitleaks detects them; a scan that leaves no report is not a clean one. A secret goes to repair, never to a deterministic fix.
  - Given gitleaks' `generic-api-key` in a test file, it is a warning; a provider's key format blocks there too.
  - Given a repair that keeps undoing a deterministic security fix, the run stops at the hard ceiling.
  - Given a semgrep or bandit finding that outlived its rounds and a secret found beside it, the finding is silenced at its line and the secret still keeps the gate shut. A finding that was silenced passes the gate only after another scan.
  - Given a finding that first appears after others used up their rounds, it gets its own.
  - Given config.json's `security` section, its thresholds, scanners, allowlist and attempt limit are the ones the scan of a new or resumed build uses.
  - Given a dependency or build folder at any depth (`client/node_modules`), no scanner reports on it.
  - Given security findings and < 2 prior security fix attempts, the system routes to patching_node.
  - Given 2 failed security fix attempts, HITL is triggered.

### FR-023: Memory Cleanse on Success
- **Description:** When a build succeeds after repair loops, the system MUST compress verbose intermediate repair messages into a single structured summary to keep the conversation history compact for prefix caching.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a successful build after 2 repair attempts, messages are cleansed to 4 entries (system prompt + planning message + final patch + compression summary).

### FR-024: Impact Analysis
- **Description:** Before applying patches, the system MAY analyze the dependency graph of the workspace to warn about files that may be impacted by the proposed changes.
- **Priority:** Could Have
- **Acceptance Criteria:**
  - Given a Python workspace with cross-file imports, the dependency graph is built.
  - Given a patch to a file with 3 downstream dependents, those dependents are listed in the impact result.

### FR-025: First-Run Healthcheck (`teane doctor`)
- **Description:** The CLI MUST expose `teane doctor`, which runs the checks collected by `cli.collect_doctor_results` (config first; the rest are skipped when the config fails) and reports each as PASS / WARN / FAIL with a colored marker (suppressed when stdout is not a TTY or `NO_COLOR` is set). The set is about twenty checks: config parse and strict validation (`discover_config` + `validate_config_strict`), git repo, Python dependencies, product spec, API keys per configured `model_routing` provider (with the live ping below), tree-sitter, sandbox backend reachability, checkpoint DB writability and corruption scan over the 5 most recent rows, patcher mode, sandbox image, Ollama daemon, external tools, LSP, MCP commands, config paths and `${...}` placeholders. The api-keys check MUST consider a provider satisfied when EITHER the `{PROVIDER}_API_KEY` env var OR the `models["<provider>:<model>"].api_key` config field is set (matching the resolution order documented on `gateway.BaseLLM.__init__`; note that `gateway.create_provider` currently passes `api_key or spec.api_key` as the explicit argument, so a non-empty inline config key wins over the env var at runtime. The env var is the supported mechanism and config `api_key` should stay empty); the PASS message MUST report the source (`(env)` vs `(config)`) per model so operators see which key the runtime would actually use. The api-keys check MUST also issue a one-token chat call against each provider in parallel to confirm the resolved key actually authenticates against the configured model; HTTP-status-specific FAIL messages distinguish key-rejected (401), no-model-access (403), model-not-found (404), rate-limited (429), provider error (5xx), and network failures. Set `HARNESS_DOCTOR_SKIP_LIVE=true` to skip the live ping (CI / headless / outbound-network-blocked environments) — the doctor then reports presence and source only.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a healthy install, `teane doctor` exits 0.
  - Given an API key only in the `models["<key>"].api_key` config field (no env var), the `api keys` check reports PASS with `(config)` next to the model id (after a successful live ping).
  - Given an env var AND a config field both set, the PASS message reports `(env)` (env wins precedence, matching the runtime).
  - Given neither env var nor config field set for a routed non-Ollama provider, the `api keys` check reports FAIL with a message naming BOTH the env var to set AND the `models."<key>".api_key` path; the command exits non-zero.
  - Given a configured key that returns HTTP 401, the live ping reports FAIL with `HTTP 401 — API key rejected` and the command exits non-zero.
  - Given `HARNESS_DOCTOR_SKIP_LIVE=true`, no outbound HTTP request fires and the PASS detail notes `(live ping skipped via HARNESS_DOCTOR_SKIP_LIVE)`.
  - Given a corrupted checkpoint blob among the 5 most recent rows, the `checkpoint db` check reports FAIL with the row identifier.
  - Given a typoed nested config key, the `config parse` check reports WARN with the fuzzy-match suggestion.

### FR-026: Multi-Stack Tree-Sitter Coverage
- **Description:** The patcher, impact analyzer, and diagnostic parsers MUST cover the locked stack: Python, Java, and JavaScript/TypeScript (React + Tailwind, Vite-built). Grammars MUST come from a single bundled wheel (`tree-sitter-language-pack`) to avoid per-language dependency churn.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a Java compilation error, `JavaParser` parses it; given TypeScript, `TypeScriptParser`.
  - Given a Python traceback, `PythonParser` extracts file / line / message.
  - Given an unknown extension, parsing falls back to `GenericParser` (regex on `file:line:col: severity: message`).

### FR-027: Stack-Aware Skill Filtering
- **Description:** Skill files in `harness/skills/` MAY declare an `applies_to: [tag1, tag2]` YAML frontmatter. At graph assembly, the workspace is fingerprinted into a tag set drawn from the locked stack (`python`, `java`, `spring`, `fastapi`, `flask`, `django`, `react`, `typescript`, `tailwind`); skill files with a non-overlapping `applies_to` set MUST be excluded from the LLM prompt. Skill files with no frontmatter MUST always load (universal skills).
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a Spring Boot workspace (tags include `java`, `spring`), `spring_boot.md` loads and `python_fastapi.md` does not.
  - Given a workspace tag set that doesn't intersect any `applies_to` declaration, only frontmatter-free skills load.

### FR-028: Stack-Lock Enforcement at Config Load
- **Description:** The harness MUST refuse any workspace whose detected stack falls outside the locked set: backend in {Python, Java}, web exactly {React, TypeScript, TailwindCSS}. The `core_languages` config block enforces this; unsupported values exit with code 2 at config-load time. There is no Flutter / mobile path: greenfield deployment requires the supported web stack, otherwise the run ends at the security-scan boundary like any non-deployed run.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given `core_languages.backend_language: "Go"`, the harness exits with code 2 at config-load time naming the offending field.
  - Given `core_languages.web_language: ["Vue", "TypeScript", "TailwindCSS"]`, the harness exits with code 2.
  - Given a blank `core_languages.backend_language`, the harness defaults to `Python` and proceeds.
  - Given the architecture step, its system message carries the same locked-stack rule as the planning and coding prompts, and its document is checked (`harness/stack_policy.py`): a `workspace_layout` root `stack` naming a forbidden technology or the backend not chosen, plain JavaScript source files (tool configs and `public/` assets excepted), or source in a forbidden language is a departure.
  - Given an architecture that departs from the stack, it is sent back for a rewrite up to `node_throttle.architecture_stack_fix_attempts` times (default 1); still departing, nothing is written and the build continues without an architecture.
  - Given an architecture review, the reviewer and the rewrite are told the stack, each departure found by parsing is added to the critique's contradictions, and a rewrite that departs is not written.
  - Given `--reuse-specs` with a kept architecture that departs from the stack, it is written again from the reused requirements and its cost comes off the run's budget; if that fails it is renamed `SPEC_ARCHITECTURE.off_stack.md` and the build continues without one, and the next `--reuse-specs` run tries the rewrite again from that file. A rewrite whose review fails after the new, on-stack document was written keeps that document. With `architecture.enabled` false nothing is written: an on-stack document is reused and an off-stack one is moved aside.
  - Given a `workspace_layout` root that declares frontend tooling (`react`, `vite`, `playwright`, …), `node` or `bun` in its stack is the toolchain, not a Node.js backend; `C# / .NET` and `ASP.NET` are departures. `.py` files in a Java build are not (the acceptance tests are pytest for every backend).
  - Given the brownfield snapshot of an existing codebase, it is not told to follow the locked stack; only the greenfield architecture is.

### FR-029: Structured Failure-Event Catalogue
- **Description:** Failure sites MUST emit structured events via `harness.observability.log_failure(name, **fields)` (ERROR-level mirror of the existing `emit_event` helper). Each event MUST carry a snake_case `event` field so failures are grep-able from the per-session JSONL log by name instead of by string fragment. Initial catalogue: `sandbox_start_failed`, `token_budget_exhausted`, `hitl_gate_blocked`.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given the gateway refuses dispatch because `budget_remaining_usd <= 0`, a `token_budget_exhausted` event is emitted with `hard_cap_usd` and `role`.
  - Given a JSONL session log, `jq 'select(.event == "sandbox_start_failed")'` returns all sandbox-bootstrap failures.

### FR-030: Recursive Config Typo Detection
- **Description:** `_validate_config_keys` MUST warn on unknown top-level config keys (e.g., `model_routin`) AND on unknown nested keys (e.g., `token_budget.hrad_cap_usd`) with fuzzy-match suggestions. The check covers `sandbox`, `token_budget`, `node_throttle`, `persistence`, `model_routing`, `deployment`, `lintgate`, and `logging`. Keys starting with `_` (comment keys) MUST be skipped.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given `{"token_budget": {"hrad_cap_usd": 1.0}}`, the validator emits a WARNING containing `Unknown config key 'token_budget.hrad_cap_usd'` and `did you mean 'hard_cap_usd'?`.
  - Given a clean config, no `Unknown config key` warnings are emitted.

### FR-031: Continuous Integration Gate
- **Description:** *(Amended 2026-11-29: the workflow is currently DISABLED — kept as `.github/workflows/ci.yml.disabled` so the runner does not pick it up; restore it with `git mv`. The requirement below describes the workflow when enabled.)* Every push to `main` and every pull request MUST trigger a GitHub Actions workflow that runs the full pytest pack on Python 3.14 on `ubuntu-latest` (blocking) plus `macos-latest` and `windows-latest` on Python 3.14 (advisory via `continue-on-error: true`). A separate `quality` job MUST run `ruff check` (blocking gate) plus `ruff format --check` and `mypy harness/` (advisory until typing/format backlog clears). The workflow MUST set `CI=true` and `HARNESS_AUTO_APPROVE=true` so HITL gates auto-approve in headless mode. A failing blocking job MUST block merge; advisory failures MUST NOT.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a PR that breaks any test, the `pytest (py3.14, ubuntu-latest)` job fails and blocks merge.
  - Given a ruff-check violation in `harness/` or `tests/`, the `quality` job fails and blocks merge.
  - Given a Linux-only regression that breaks the macOS or Windows run, the `pytest` job for that OS reports failure but merge is NOT blocked (advisory).
  - Given a green pytest + ruff-check run on all blocking targets, the workflow reports `success`.

### FR-032: Cost-Metrics Aggregation (`teane metrics`)
- **Description:** The CLI MUST expose `teane metrics`, which reads `<id>.jsonl` plus rotated backups (`<id>.jsonl.*`) under `logging.log_dir`, aggregates `llm_call` cost / tokens, counts tracked failure events (`token_budget_exhausted`, `llm_empty_response`, `sandbox_start_failed`, `hitl_gate_blocked`), computes a trailing-window burn-rate in USD/min, and projects exhaustion against `token_budget.hard_cap_usd`. Flags: `--session-id`, `--all`, `--json`, `--prometheus`, `--output` (path or `-` for stdout), `--window-minutes`. Human-readable output goes to stdout; machine-readable outputs (`--json` / `--prometheus`) write atomically (`<dest>.tmp` → `os.replace`) into `metrics.metrics_dir` (default `~/.harness/metrics/`).
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a session log with three `llm_call` records (cost $0.10, $0.20, $0.05), `teane metrics --session-id <id>` prints `Total cost: $0.3500` and a non-zero burn rate.
  - Given `--prometheus` and no `--output`, the file `~/.harness/metrics/<id>.prom` is written atomically with `# HELP` / `# TYPE` headers for every documented metric.
  - Given `--output -`, the payload is streamed to stdout and no file is written.
  - Given an empty log directory, `--all` exits with code 1.

### FR-033: Checkpoint Message Redaction
- **Description:** `HarnessAsyncSqliteSaver.aput` and `aput_writes` MUST scrub the `messages` channel through `harness.redactor.redact_messages` before delegating to LangGraph's serializer. Opt-out via `persistence.redact_messages: false` (default `true`). Redactor crashes MUST fail open (log a WARNING and persist the original value) so the checkpoint write itself can never be blocked by a redactor bug.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a prompt containing an `sk-…`-shaped API key and `redact_messages: true`, the raw key bytes are absent from the SQLite blob.
  - Given `redact_messages: false`, the raw bytes ARE present (opt-out is honoured).
  - Given a forced redactor exception, the WARNING is logged and the checkpoint write succeeds.

### FR-034: Process-Wide Command Validator
- **Description:** `cmd_run` and `cmd_resume` MUST instantiate a `CommandValidator` via `create_command_validator_from_config(config)` and register it process-wide using `set_command_validator()`. `SandboxExecutor.__init__` MUST fall back to the global default when `command_validator=None` is passed. Explicit constructor arguments override the global.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a session whose sandbox executor is created without an explicit validator, the global instance is used.
  - Given an explicit validator argument, it overrides the global.
  - Given no global and no explicit value, the executor's `command_validator` is `None`.

### FR-035: Pre-Flight Budget Refusal
- **Description:** Before issuing any LLM call, the gateway MUST estimate cost as `(input_chars / 4) × input_rate + (4000 × output_rate)`. If the estimate exceeds `budget_remaining_usd`, the gateway MUST raise `BudgetTooLowError` without contacting the provider. A WARNING MUST be emitted when a call lands within 20% of the cap.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a 100k-character prompt against a $0.01 remaining budget, `BudgetTooLowError` is raised and no HTTP request is made.
  - Given a call estimated at 85% of remaining budget, a WARNING is logged before dispatch.

### FR-036: Empty-LLM-Response Handling
- **Description:** When a provider returns an empty content body, the gateway MUST retry up to two additional times after the existing transport-retry loop. If still empty, the gateway MUST raise `EmptyLLMResponseError` and `emit_event("llm_empty_response", ...)`. `repair_node` MUST set `node_state["llm_silent"] = True` on this exception; `route_after_compiler` MUST short-circuit to HITL immediately on `llm_silent=True` rather than waiting for the 3-cycle repair cap.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given three consecutive empty responses, `EmptyLLMResponseError` is raised and the `llm_empty_response` event is recorded.
  - Given an empty-then-successful sequence, the call returns the second content without raising.
  - Every empty reply is charged to the session and to the budget, also when the call ends in an error or at the fallback model.

### FR-037: An Overloaded Provider Is Waited For
- **Description:** When a provider answers HTTP 429 or 5xx after the fast retries, the gateway MUST ask again with the `infra.*` backoff for `infra.in_place_wait_seconds`, and MUST then suspend the session (FR-091, kind `provider_overloaded`). It MUST NOT divert the call to a local model, nor change the model because the budget is low.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a provider that answers 503 for part of the window and then recovers, the call returns the provider's answer.
  - Given a provider that answers 429 for the whole window, `Gateway.dispatch` raises `InfrastructureUnavailable(kind="provider_overloaded")`.

### FR-038: Workspace Single-Writer Lock
- **Description:** `cmd_run` MUST acquire an `fcntl.flock(LOCK_EX | LOCK_NB)` on `<workspace>/.harness_session.lock` at startup. On `BlockingIOError` (another session holds the lock), the CLI MUST exit 1 unless `--force-lock` is passed; with `--force-lock`, a WARNING MUST be logged and the lock acquired. The handle MUST be pinned in a module-level slot so the OS holds the lock for the process lifetime. Platforms without `fcntl` (native Windows) MUST log a DEBUG message and skip locking.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given `--new-build true`, the workspace reset keeps the lock file, so a second run started while this one builds is still refused.
  - Given two `teane run` invocations against the same workspace, the second exits with a clear "lock held by PID X" message.
  - Given `--force-lock`, the second invocation proceeds after logging a WARNING.
  - Given a Windows native run, lock acquisition is skipped without error.

### FR-039: Discovery JSON Trust Guards
- **Description:** `trust.validate_discovery_json` MUST reject responses larger than 1 MB (UTF-8 byte length) before invoking `json.loads`, and MUST reject parsed trees deeper than 10 levels (cycle-safe depth walk). The existing per-question text cap (10,000 chars) and module-count cap (50) MUST remain in effect.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a 2 MB payload, the validator returns an error containing `"exceeds 1000000 bytes"` without attempting to parse.
  - Given a depth-15 nested object, the validator returns an error containing `"nesting depth"`.
  - Given a normal depth-4 discovery response, no depth or size error is reported.

### FR-040: Log Rotation
- **Description:** `configure_logging` MUST install a `RotatingFileHandler` for the per-session JSONL by default (max 10 MB, 5 backups), configurable via `logging.max_bytes` and `logging.backup_count`. Setting `max_bytes: 0` MUST opt out and fall back to a plain `FileHandler` for operators pinning a single non-rotating file (e.g. for an external log shipper).
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given default config, the live JSONL is a `RotatingFileHandler` with `maxBytes=10_000_000`, `backupCount=5`.
  - Given enough writes to exceed `maxBytes`, the live file plus `.1` backup co-exist.
  - Given `max_bytes: 0`, the handler is a plain `FileHandler` (no rotation).

### FR-041: Patcher Symlink Guard and Conservative Allowlist
- **Description:** The async writer in `harness/patcher.py` MUST refuse to write through any path where `os.path.islink(target)` is true and MUST use `O_NOFOLLOW` on Linux/macOS to catch races. When the source-root heuristic in `harness/graph.py::_build_patcher_allowlist` cannot decide on a project layout, the function MUST fall back to a conservative allowlist (`src/`, `lib/`, `app/`, `pkg/`, `cmd/`, `tests/`, `test/`, `__tests__/`, `_ROOT_ALLOWLIST_FILES`, and any `requirements*.txt`) and log a WARNING so the operator can fix detection. Windows native has no portable `O_NOFOLLOW`; the `islink` check still applies.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a write target that is a symlink, the patcher logs a WARNING and refuses, leaving the symlink target intact.
  - Given a flat workspace with no recognised source root, only paths under the conservative allowlist are writable; writes to the workspace root are refused.

### FR-042: Sandbox Network Auto-Enable Opt-In
- **Description:** The harness MUST NOT automatically enable `allow_network=True` on detected pip/npm install commands unless `sandbox.auto_enable_network_for_install: true` is set. When detection fires with the opt-in off, the function MUST log a WARNING pointing the operator at the config key. The opt-in MUST be whitelisted in the `sandbox` section of `_KNOWN_NESTED_KEYS`.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given an auto-wired build command containing `pip install -e .` and `auto_enable_network_for_install: false` (default), the sandbox does NOT auto-enable network.
  - Given the same build command and the opt-in `true`, network IS auto-enabled.

### FR-043: Hard Cap on Discovery Loop
- **Description:** `node_throttle.max_discovery_iterations` (default 10, clamped to `[1, 30]` at config load) MUST hard-cap the number of discovery loop iterations. `route_after_discovery` MUST short-circuit to `write_spec_node` with a WARNING when `discovery_question_count >= max_discovery_iterations`. The key MUST appear in every config layer (cli.json, config.json, .harness_config.json, templates) and in the `node_throttle` whitelist.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given `max_discovery_iterations: 3` and a fourth discovery question, the graph routes to `write_spec_node` instead of issuing the LLM call.
  - Given a value outside `[1, 30]`, it is clamped at load and logged.

### FR-044: Opt-In Deployment Phase (`--deploy-dev`)
- **Description:** Starting or promoting an application MUST be off by default. `build` and `patch` MUST accept `--deploy-dev true|false` (default `false`). Without it a build still builds and verifies the image (`build.verify_image`) but leaves nothing running. `deployment.enabled: false` MUST turn `deployment_node` off.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a build with no `--deploy-dev` of a packageable app, the image is built and verified and no application container is left running.
  - Given `--deploy-dev true` and a clean security scan, the router enters `deployment_node`.
  - Given `deployment.enabled: false`, `deployment_node` returns `{"skipped": True, "reason": "disabled"}`.
  - Given a stored `--cd-discovery` flag (a saved preset or schedule), it is ignored with a warning rather than failing the run.

### FR-045: Change-Request Folder Mode
- **Description:** The harness MUST support a `change_requests/` folder at the workspace root containing one or more spec files (`.txt`, `.md`, `.pdf`), each a self-contained ask. `cmd_run` MUST detect the folder (or be told via the wizard) and route through `ingest_change_requests_node` instead of the bare-prompt path. The ingest node MUST (1) walk only the top-level spec files, skipping `applied/`; (2) assign monotonic `CR-N` IDs starting at `max(applied/**/CR-*) + 1`; (3) respect operator-supplied IDs in filenames matching `CR-<N>-<rest>.{txt,md,pdf}`, aborting on collisions with archived IDs; (4) extract file contents — `.txt`/`.md` as UTF-8, `.pdf` via `pypdf` — concatenate them under `# === CR-N: <relative-path> ===` separators and inject the result as the first user message. At session end, consumed files MUST be moved into `change_requests/applied/<session-id>/` (extension preserved) with a `manifest.json` recording the status (`success` / `cancelled` / `failed-build`). When both `-p "..."` and a populated folder are supplied, the folder wins and the prompt is dropped with a WARNING.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given an empty `change_requests/` folder under `--new-build false`, the CLI exits with a clear error directing the operator to add at least one spec file (`.txt`, `.md`, or `.pdf`).
  - Given files `feature-x.txt` + `CR-12-bugfix.md` and prior archive `applied/abcd/CR-3-old.txt`, the new IDs are CR-4 (feature-x) and CR-12 (bugfix); a collision with CR-3 aborts.
  - Given a successful run, the consumed spec files land under `change_requests/applied/<session-id>/` (extension preserved) with `manifest.json` recording `status: "success"` (`"partial"` when the run exits partial). Given a run that fails, the files stay in `change_requests/` and the next run reads them again.
  - Given a request that is empty, binary, not UTF-8 text or longer than `change_requests.max_file_chars`, it is named on stderr and left pending, unnumbered; when none can be used the run stops before any model call.
  - Given a patch with `generate_specs` active and change requests present, the requests are read first and the specifications are then reverse-engineered (a patch never skips its requests).
  - Given `CR-7` is assigned, the LLM's first user message references it inside a `# === CR-7: feature-x.txt ===` block; downstream specs, source comments, tests, and the commit trailer carry the `CR-7` marker so `grep -rn "CR-7" .` returns all linked artifacts.

### FR-046: Reverse-Engineer Architecture on First Contact
- **Description:** When a change-request session opens against a repo with NO `docs/SPEC_ARCHITECTURE.md`, `reverse_engineer_architecture_node` MUST run once to synthesize a baseline architecture spec from a representative file sample (≤30 files / ≤100 KB cumulative), biased toward entry-point basenames (`main.py`, `app.py`, `pyproject.toml`, `package.json`, `pom.xml`, `index.ts`) and skipping noise dirs (`.git`, `node_modules`, `__pycache__`, `dist`, `build`, `.venv`). The node MUST be gated by `change_requests.reverse_engineer_budget_usd` (default `$0.50`) and skip with an INFO log when the remaining session budget is below the cap (downstream delta-mode discovery still runs). On subsequent change-request sessions the file already exists and the node is a no-op.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given no prior `docs/SPEC_ARCHITECTURE.md` and `budget_remaining_usd > 0.50`, the node fires one planning-role LLM call and writes the file.
  - Given the file already exists, the node skips with a log line and no LLM call is made.
  - Given `budget_remaining_usd < change_requests.reverse_engineer_budget_usd`, the node skips with a budget-gate log line; the delta-mode discovery that follows still runs.

### FR-047: Setup Wizard for Bare `teane run`
- **Description:** When `teane run` is invoked with no `-w` / `-p` flags, the CLI MUST drop the operator into an interactive setup wizard (`harness/wizard.py:run_setup_wizard`). The wizard MUST first ask "new session or resume?". For a new session it MUST collect workspace path, prompt, `--git true|false` (default `false`), `--new-build true|false` (default `false`), and `--spec-discovery true|false` (default `false`). Resume MUST jump straight to `teane resume` with the chosen session. The wizard's behaviour MUST be skippable via direct flag passing; passing either `-w` or `-p` MUST bypass the wizard entirely.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given `teane run` with no flags, the wizard prompts: new vs resume → workspace → prompt → `--git` → `--new-build` → `--spec-discovery`.
  - Given resume is chosen, the wizard lists checkpointed sessions newest-first and hands off to `teane resume --session-id <chosen>`.
  - Given `teane run -w /tmp/x -p "fix bug"`, the wizard is skipped.

### FR-048: Per-Question Discovery Defaults
- **Description:** Each discovery question MUST accept a bare Enter (empty input) as "use the default value baked into the prompt." (The `deployment_defaults` section of `config/config.json` was removed with the interview it fed; the published port is `build.host_port`.)
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a discovery question with a documented default and the operator hits Enter, the default is recorded as the answer and a CONFIRM line is logged.

### FR-049: Workspace Git-Awareness Toggle (`--git true|false`)
- **Description:** `teane run` MUST accept `--git true|false` (default `false`). When `true`, `GitGuardian` performs stash → patch-branch → commit/rollback as today and requires the workspace to be a git repo. When `false`, every git-aware step MUST be skipped (`_make_git_guardian` returns a no-op stub with the same interface) so operators whose target repo isn't under git can still run the harness. File-scanning security tools (gitleaks, bandit, semgrep) MUST still run in either mode — they scan files, not history.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given `--git true` and a non-git workspace, the CLI exits 1 with a "not a git repo" message; for `teane patch` (no branch to put the patch on: not a repository or a detached HEAD) it exits 2 before anything runs.
  - Given a stash the user made earlier, a run never pops it; only the stash the run itself made is given back.
  - Given a rollback, a file that was untracked or ignored before the run (an edited `.env`) is not deleted.
  - Given a patch that fails, what it completed is committed on its `agent/patch-*` branch and the workspace returns to the user's branch.
  - Given `--git false` and a non-git workspace, the run proceeds and security scanners still execute against the file tree.
  - Given `--git false` and a HITL abandon, no rollback is attempted and the workspace is left as the LLM left it.

### FR-050: Kitchen-Sink Builder Sandbox Image
- **Description:** The harness MUST ship a single multi-stack Docker image (`harness/vendor/Dockerfile.builder`) that contains Python, Java, and Node.js (for the React + TypeScript + TailwindCSS web build) toolchains plus a slim base. The graph MUST stop dispatching a per-command Docker image (the old "per-build-command" lookup is retired); compiler/lintgate/test-generation nodes all run inside the same builder image. The build command itself is auto-wired from workspace markers (`pyproject.toml` → `pytest`, `pom.xml` → `mvn -B test`, `package.json` → `npm install && npm run build && npm test`) — there is no `build_command` config key or `--build-cmd` CLI flag. Slim toolchain images (`python:3.12-slim`, `node:20-slim`, `eclipse-temurin:21-jdk`) MUST still be honoured as swappable bases when the operator pins one in `sandbox.docker_image`.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given the default config and a polyglot workspace (Python backend + React/TS frontend), both stacks build inside the same container without per-command image dispatch.
  - Given a workspace with `pyproject.toml`, the auto-wired build command runs `pytest` inside the sandbox.
  - Given a `sh: 1: <cmd>: not found` error in build output, the parser surfaces the missing tool without the `/bin/` prefix mismatch.

### FR-051: MCP (Model Context Protocol) Client
- **Description:** The harness MUST support connecting to one or more MCP servers declared in `config.mcp.servers` and exposing each server's advertised tools as `mcp__<server>__<tool>` skills in the `SkillRegistry`. The MCP client MUST implement JSON-RPC 2.0 over stdio (newline-delimited frames) without depending on the upstream `mcp` SDK so the core install stays dependency-clean. Server commands MUST be validated through `harness.trust.validate_mcp_server_command` (allowlist of `npx`/`node`/`python*`/`uvx`/`docker`; hard-deny on shells / `sudo` / `rm`; shell-metacharacter scan; `/etc /root /proc /sys` path rejection). Filesystem MCP servers MUST be gated behind `mcp.allow_local_filesystem_servers=true`.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given `mcp.enabled=true` and a valid stdio server, `teane doctor` lists the server with the count of advertised tools.
  - Given the shipped config, the filesystem server can reach the project being worked on and nothing else; builds, patches and resumes start no MCP server.
  - Given the model in `teane chat` emits a `<<<MCP_CALL server="x" tool="y" args='{...}'>>>` block, the graph's `_run_tool_loop` intercepts it, dispatches via the MCP client, and feeds the result back as a user message.
  - Given a server command that fails the allowlist, the pool refuses to start and logs the rejection reason; one bad server never blocks the rest of the pool.

### FR-052: Provider Prompt Caching
- **Description:** The gateway MUST emit Anthropic `cache_control: {"type": "ephemeral"}` markers on the system block (and on the first user message when ≥ 4 KB) for cache-capable models when `llm_dispatch.prompt_cache_enabled=true` (default). For OpenAI / DeepSeek the gateway already deducts `cache_read_input_tokens` at the discounted rate; the gateway MUST also run a **prefix-stability drift detector** that hashes the first two messages per `(session, role)` and emits a `cache_prefix_drift` observability event when the hash changes between consecutive calls — surfacing silent cache misses on auto-cache providers.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given an Anthropic dispatch with `supports_cache=true`, the request payload's `system` field is a list-of-blocks with `cache_control: {"type": "ephemeral"}`.
  - Given two consecutive dispatches for the same session+role with a mutated immutable preamble, a `cache_prefix_drift` event is emitted.
  - Given `llm_dispatch.prompt_cache_enabled=false`, Anthropic requests fall back to the legacy string-form `system` payload.

### FR-053: Web Research Tools (`WebFetchSkill`, `WebSearchSkill`)
- **Description:** The harness MUST expose `web_fetch` and `web_search` to the planner via text-DSL blocks (`<<<WEB_FETCH url="...">>>`, `<<<WEB_SEARCH query="...">>>`) when `web_tools.enabled=true`. Default backend: `duckduckgo_lite` (no API key). Outbound URLs MUST be validated through `harness.trust.validate_outbound_url` which rejects `file://`/`javascript:` schemes, loopback / link-local / RFC-1918 hosts (SSRF guard) unless `web_tools.allow_private_ips=true`. Response size MUST be capped at `web_tools.max_bytes` and content-type MUST be on the allowlist (`text/html`, `text/plain`, `text/markdown`, `application/json`, `application/xml`).
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given the planner emits a `<<<WEB_FETCH url="https://docs.python.org/">>>` block, the graph intercepts, fetches the URL, and feeds the readable text back as a user message.
  - Given an LLM-supplied URL targeting `169.254.169.254`, `validate_outbound_url` rejects it before the HTTP call.
  - Given `web_tools.enabled=false`, the skills are not registered and any tool block is left in the response with a "tool not registered" notice.

### FR-054: GitHub Integration (`teane gh`)
- **Description:** The harness MUST ship a `teane gh` subcommand family wrapping the `gh` CLI (no new Python dep). `teane gh issue --repo X --number Y` MUST pull an issue body and write it to the workspace's `change_requests/CR-<N>-<slug>.txt` so the existing change-request flow processes it. `teane gh pr-create` MUST open a PR from the workspace's current branch; `teane gh pr-comment` MUST post a comment on an existing PR. Authentication MUST defer to whatever `gh auth status` reports.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given `gh` is on PATH and authenticated, `teane gh issue --repo owner/repo --number 42` creates `change_requests/CR-N-<slug>.txt` with the issue body.
  - Given `gh` is NOT on PATH, the subcommand exits non-zero with a clear "install gh CLI from cli.github.com" message.
  - Given a PR-create call from a branch with no commits ahead of base, the `gh pr create` exit code surfaces verbatim.

### FR-055: Runtime-Extensible Skills Directory
- **Description:** `register_builtin_skills(config)` MUST walk `~/.harness/user_skills/` (or the path named by `skills.user_skills_dir`) at startup and import every non-`_`-prefixed `*.py` file. Each loaded module MAY call `harness.skills.register(MySkill(...))` to add a `ToolSkill`/`PipelineSkill`/`SubAgentSkill`, or `harness.web_tools.register_backend(name, factory)` to plug in an alternative web-search backend, without modifying core code. Failures (syntax error, missing dep, import-time exception) MUST log and continue so one bad file never blocks startup. The loader MUST fall back to the legacy default `~/.harness/skills/` when only the legacy directory exists, and MUST emit a one-time deprecation INFO naming both paths so operators know to migrate.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a valid `~/.harness/user_skills/demo.py` that calls `register(...)` at module load, the skill appears in `SkillRegistry.list_all()` after `teane run` starts.
  - Given a `~/.harness/user_skills/broken.py` that raises `RuntimeError` at import time, the harness logs the failure and continues without crashing.
  - Given neither `~/.harness/user_skills/` nor `~/.harness/skills/` exists, the loader silently no-ops.
  - Given only the legacy `~/.harness/skills/` exists (operator has not yet migrated), the loader uses it AND logs one INFO line per process pointing at the new default.

### FR-056: Repository Semantic Retrieval (`teane index`)
- **Description:** The harness MUST ship a per-workspace semantic-retrieval index buildable via `teane index build`. Two backends MUST be supported: zero-dep `tfidf` (default, deterministic, pure Python with identifier-aware tokenisation) and opt-in `openai_embeddings` (using `OPENAI_API_KEY`, falling back to TF-IDF when the key is missing). Index storage MUST be SQLite at `~/.harness/repo_index/repo_index.db`. When `repo_index.enabled=true`, the patching and repair dispatches MUST query top-K chunks for what they are about to change and inject them as a system context block capped at `repo_index.inject_max_bytes`. `teane index {build, status, clear}` MUST be exposed as a CLI subcommand family.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given `teane index build -w /repo`, the SQLite store at `~/.harness/repo_index/repo_index.db` contains one row per chunk with `(workspace_id, file_path, chunk_index, vector_json)`.
  - Given `repo_index.enabled=true`, the planner's system message includes a `### Repository context (semantic retrieval)` block when the index has been built.
  - Given `OPENAI_API_KEY` is unset with `repo_index.backend=openai_embeddings`, the backend falls back to TF-IDF with a one-time warning.

### FR-057: Per-Repository Session Memory
- **Description:** The harness MUST persist a markdown session log per repository at `~/.harness/memory/<repo_id>.md`, where `repo_id` is the SHA-256 (first 16 hex chars) of `git remote get-url origin` if available, else the absolute workspace path. `teane chat` MUST read it into its session; `cmd_run` and `cmd_resume` MUST append a session note (prompt summary, modified files, exit code) at end-of-run. File size MUST be FIFO-trimmed to `memory.max_bytes`. Default: `enabled=true`.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a cloned repo with `git remote get-url origin` returning a stable URL, the same memory file is read across hosts.
  - Given `memory.enabled=false`, no read or write happens and the planner context excludes the memory block.
  - Given a memory file exceeds `memory.max_bytes`, the FIFO trim drops the oldest `## Session` sections; the most recent entry is always preserved.

### FR-058: Interactive Refinement REPL (`teane chat`)
- **Description:** The harness MUST ship a `teane chat` subcommand that opens an interactive REPL reusing the Gateway, redactor, web/MCP tool loop, repo-memory injection, and (when enabled) repo-index injection. The REPL MUST NEVER auto-apply patches — the LLM may emit SEARCH/REPLACE blocks but they only land when the operator types `/apply` and confirms. Slash commands: `/help`, `/exit`, `/clear`, `/files`, `/apply`, `/build`, `/save <path>`, `/budget`, `/memory`. The conversation MUST be in-memory only in v1 (no cross-session persistence).
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a `teane chat -w /repo --budget 1.00` invocation, the REPL accepts a prompt, dispatches through the gateway, and surfaces the response in the terminal.
  - Given the assistant emits patch blocks, `/apply` invokes `process_llm_patch_output` against the workspace with a per-session HITL confirmation.
  - Given `/build`, the auto-wired build command runs in the sandbox and the first 80 lines of output surface in the REPL.

### FR-059: Coverage Reporting
- **Description:** The harness MUST ship a `make coverage` target driven by `pytest-cov`. The target MUST emit a terminal summary, an HTML report under `htmlcov/`, and an XML report at `coverage.xml`. No CI gate on the coverage number is required in v1 — the metric is for visibility.
- **Priority:** Could Have
- **Acceptance Criteria:**
  - Given `make coverage` succeeds, `htmlcov/index.html` exists and contains the per-file coverage view.
  - Given `pytest-cov` is installed via the `dev` extras, the target completes without operator manual install.

### FR-060: Multi-Agent Fan-Out Primitive
- **Description:** The harness MUST expose a parallel-agent runner (`harness.fanout.run_parallel_agents`) with bounded asyncio semaphore concurrency (default 8) and shared-budget reservation/refund accounting. An adversarial-skeptic helper `run_with_verification` MUST run a finder + N independent verifiers and decide by majority vote. The runner MUST be exposed to the planner as a `SubAgentFanoutSkill` registered in the `SkillRegistry` so the planner can emit `<<<FANOUT_QUERY prompts='[...]'>>>` blocks for N parallel queries.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a list of `AgentSpec`s, `run_parallel_agents` returns results in input order, with `AgentResult.success=False` for any that failed (no exception escapes the runner).
  - Given the shared budget would be exceeded mid-fan-out, the runner rejects subsequent reservations and the corresponding `AgentResult.error` mentions "budget exhausted".
  - Given a `voted` verification with majority-refuted votes, `Verdict.is_real=False`.

### FR-061: Configuration-Driven Speculative Execution (Rebuild)
- **Description:** `harness.speculative.speculate_node` MUST expose six independent strategy axes via `speculative.*` config: `trigger` ∈ {`always`, `first_attempt_only`, `after_n_repair_failures` [default; threshold 2], `manual`}; `diversity_mode` ∈ {`temperature`, `prompt`, `model` [default], `mixed`}; `cost_strategy` ∈ {`equal_cost`, `cheap_first_sequential` [default], `cheap_parallel_then_expensive`, `all_cheap`}; `selection_strategy` ∈ {`first_pass` [default; `first_success` alias], `fewest_changes`, `voted`, `all_pass`}; `salvage_strategy` ∈ {`none` [default], `fewest_errors`, `voted_partial`, `merge`}; `voting` `{n_judges, judge_role}`. Legacy configs without the new keys MUST auto-upgrade with a one-time deprecation warning to byte-identical legacy behaviour.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given `trigger=after_n_repair_failures` and `loop_counter.repair < threshold`, `speculate_node` is a no-op (falls through to the standard flow).
  - Given `cost_strategy=cheap_first_sequential`, variants dispatch one at a time using `cheap_model`; the last variant uses `expensive_model`.
  - Given a legacy config of `{enabled, num_variants, temperature, selection_strategy}`, `_upgrade_legacy_config` populates `diversity_mode=temperature`, `cost_strategy=equal_cost`, `salvage_strategy=merge`, `trigger=first_attempt_only` with a WARNING log.

### FR-062: Cron-Driven Scheduled-Job Daemon (`harness/schedule.py`; CLI removed)
- **Description:** *(Amended 2026-12-18: there is no `teane schedule` command. `teane web start` runs the daemon on a background thread, serving the one-shot jobs queued from the dashboard always and `schedule.jobs` while `schedule.enabled` is true; each job names the `teane` command it starts in `subcommand`, default `build`, and the history is read by the dashboard's Schedule page.)* The harness MUST ship the scheduler backed by `harness/schedule.py` (`ScheduleDaemon`, job validation, run history). The daemon MUST parse a hand-rolled cron syntax subset: `every Nm/h/d`, `hourly :MM`, `daily HH:MM`, `weekly DAY HH:MM` (DAY ∈ mon..sun); all times UTC. Each job MUST run as a `teane` subprocess with a per-job log at `~/.harness/schedule_logs/<job>/<iso8601>.log`. History MUST persist to SQLite at `~/.harness/schedule.db`. `on_success` / `on_failure` MUST be generic shell hooks invoked via `/bin/sh -c` with `HARNESS_JOB_NAME` / `HARNESS_JOB_EXIT_CODE` / `HARNESS_JOB_DURATION_SEC` / `HARNESS_JOB_LOG_PATH` exported. In-flight tracking MUST prevent double-firing.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given `schedule.enabled=true` and one due job, one daemon tick spawns a subprocess and records the result in `schedule.db`.
  - Given an in-flight job from a prior tick, the next tick does NOT fire a second instance.
  - Given a malformed schedule string, job validation rejects it, listing the offending job + the supported forms.

### FR-063: Read-Only Web Dashboard (`teane web`)
- **Description:** The harness MUST ship a `teane web` subcommand that runs a localhost-only HTTP server (default bind `127.0.0.1`, port 8729) over the harness's on-disk state. Views MUST include: sessions list, per-session detail, cost burn-down (Chart.js via CDN), scheduled-job history, repo-index status, per-repo memory list. The server MUST support optional bearer-token auth via `dashboard.token_env`; when set but the env var is empty the server MUST refuse to start (fail-closed). Zero new Python dependencies (stdlib `http.server.ThreadingHTTPServer`).
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given `teane web --host 127.0.0.1 --port 8729`, an unauthenticated request without `Authorization` returns 401 when `token_env` is configured.
  - Given the workspace has session logs and a built repo index, all five views render without error.
  - Given `dashboard.token_env` names an empty env var, `start_server` raises `RuntimeError` and the subcommand exits 2.

### FR-064: Interactive Web App (Dashboard Tier B + C)
- **Description:** When `dashboard.writes_enabled` is true (the default), the dashboard MUST add form-based editing of config sections (form schema derived from the live `_KNOWN_NESTED_KEYS` + `_TYPE_SCHEMA` tables), memory-file editing, schedule-job CRUD, and a "New run" form with both "Run now" (spawns `teane build|patch|deploy|test|audit` as a subprocess) and "Schedule it" (enqueues `web.db:web_oneshot_jobs` row picked up by the schedule daemon). Live event streams MUST flow via Server-Sent Events at `/api/sessions/<id>/events`. HITL prompts MUST surface in the UI via the existing `harness/hitl.py:HttpChannel`: the dashboard registers as the webhook URL, blocks the harness's POST while the UI displays the prompt, and signals back when the operator answers. Chat notes MUST queue per session and MUST NOT become part of an answer: they travel beside it in `extra_notes` (not with a free-text reply, where they wait), and the approval gate and repair menu add them to the conversation. Write paths MUST require a CSRF double-submit cookie + `X-CSRF-Token` header. Config writes MUST be atomic (tempfile + `os.replace`) and re-validated through `validate_config_strict` before landing. Config writes MUST NOT interleave: overlapping saves are serialised and each uses its own temp file. The server MUST refuse (403) a request whose `Host` is not a loopback name, the bind host or `dashboard.allowed_hosts` while no token is configured, and a POST carrying another site's `Origin`; MUST cap the request body at `dashboard.max_request_bytes` (413); and MUST require the shared secret on `/hitl/webhook` in every configuration. Session logs MUST be read with their rotated parts, and a malformed log line MUST NOT take a page down (see §5.128 of the architecture).
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given the default `dashboard.writes_enabled: true` and a valid CSRF token, `POST /config/<section>` with a valid form body updates `config.json` atomically and re-renders the section with "Saved." flash.
  - Given a write request without `X-CSRF-Token`, the server returns 403.
  - Given `POST /run/now` with a workspace + prompt, the dashboard spawns the subprocess, sets `HARNESS_HITL_WEBHOOK_URL=http://<host>:<port>/hitl/webhook?session=<id>`, and registers the PID in the process registry.
  - Given the harness POSTs a HITL prompt to `/hitl/webhook`, the request blocks until the UI POSTs `/sessions/<id>/hitl/answer` with the operator's decision.

### FR-065: Per-Batch Verification Topology
- **Description:** The harness MUST run the compile / code-review / test pipeline ONCE PER BATCH against the batch's combined patches, not once per story. Stories within a batch are patched sequentially via the `story_loop_node → patching_node → story_loop_node` cursor; when the batch is exhausted (every story has patched), control flows to `speculative_node → test_generation_node → lintgate_node → compiler_node → code_review_node`. Consumer nodes (code-review, test-generation, lintgate) MUST read their input from the new `batch_modified_files` state field via `_scope_files_for_consumer(state)` so each gate only sees the current batch's files, not the cumulative session set. The no-batch behavior (deploy and test runs, or before a batch is planned) MUST be preserved bit-for-bit.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a 3-story batch, `compiler_node` runs exactly ONCE for the batch, not three times.
  - Given `current_batch_id > 0`, `code_review_node` reads `batch_modified_files`; given `current_batch_id == 0`, it falls back to `modified_files`.
  - Given `current_batch_id == 0` (no batch planned), the patching → speculative edge fires as before.

### FR-066: Per-Batch Sealing with Atomic Status + Optional Commit
- **Description:** When `current_batch_id > 0` and `code_review_node` passes cleanly, control MUST route to `batch_commit_node` (NOT `story_complete_node`). The commit node MUST mark every constituent story as `done` in a single transaction, resolve any open defects per story, and (when `agile_defaults.commit_on_story=true` in `~/.harness/config.json`) run `_commit_for_batch(workspace, batch_id, story_keys_with_titles)` which writes a single `BATCH-N: STORY-1: ...; STORY-2: ...` git commit and persists the SHA into `batches.committed_sha`. The node MUST reset `current_batch_id`, `current_story_id`, `batch_modified_files`, and the per-batch `loop_counter` keys (`patching`, `repair`, `compiler`, `total_repairs`, `review_code`, `consecutive_zero_patch_rounds`, `missing_dep_consecutive_same`) before returning so the next batch starts clean.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a 3-story batch that passes review, `batch_commit_node` marks STORY-1, STORY-2, and STORY-3 as `done` in one transaction and the `batches.status` row updates to `complete`.
  - Given `agile_defaults.commit_on_story=true` and a workspace with `.git/`, the SHA recorded in `batches.committed_sha` matches `HEAD` after sealing and the commit subject begins with `BATCH-N:`.
  - Given a story was `blocked` mid-batch, `batches.status` is `complete_with_blocks` and the blocked story's status stays `blocked`.

### FR-067: End-of-Session Regression Gate
- **Description:** After every batch in a session has sealed and `security_scan_node` exits clean for the first time, the router MUST insert one final regression run through `end_of_session_regression_node` before any deployment path. The node delegates to `compiler_node` for the build/test execution but stamps `node_state.end_of_session_phase = True` and uses its own counter (`loop_counter.end_of_session_regression_repair`) with the operator-configurable cap `gateway.config.max_end_of_session_regression_cycles` (default 3). On clean exit it routes to the deployment destination (`deployment_discovery_node` / `deployment_node` / `installation_doc_node`) per the same precedence as `route_after_security_scan`'s clean path. On failure it routes through `repair_node → compiler_node` until the cap is reached, then HITL. The router MUST treat `end_of_session_regression_repair > 0` as a marker that the gate already ran — a re-entry to `security_scan_node` via the repair loop MUST NOT re-enter the EoS regression (prevents an infinite security ↔ EoS loop).
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given `security_scan_node` returns clean and `end_of_session_regression_repair == 0`, `route_after_security_scan` returns `"end_of_session_regression_node"`.
  - Given `end_of_session_regression_repair >= 1` and `security_scan_node` returns clean again (after a repair round), the router skips EoS and goes directly to the deployment destination.
  - Given `node_throttle.max_end_of_session_regression_cycles = 3` and the build fails 3 times in EoS, the router routes to `human_intervention_node`.

### FR-068: End-of-Session Repair Authority
- **Description:** When the repair loop fires while `node_state.end_of_session_phase` is True, `repair_node` MUST surface a wider file-context window to the LLM and skip the cheap-model cycle. Specifically: (1) the diagnostic-file cap raises from 12 to `node_throttle.end_of_session_repair_diagnostic_cap` (default 30); (2) the workspace-inventory snapshot cap raises from 50 to `node_throttle.end_of_session_repair_inventory_cap` (default 150); (3) when `node_throttle.end_of_session_force_reasoning_model` is True (default), `use_escalation` is forced True on the first attempt so the senior reasoning model handles the diagnosis directly. The repair prompt MUST prepend an EoS-aware framing block telling the LLM that the failing tests likely involve shared utilities the security-scan repair touched, with explicit instruction to look at imports / recent modifications / utility files.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given `node_state.end_of_session_phase = True`, `_repair_file_caps(state)` returns `(30, 150)` (or operator-configured values).
  - Given `node_state.end_of_session_phase = True` and `end_of_session_force_reasoning_model = True`, `use_escalation` is True on the first repair attempt (counter 0).
  - Given `end_of_session_phase` is unset or False, the cap helper returns the default `(12, 50)` and escalation follows the existing repair-count-driven rule (last attempt only).

### FR-069: Change-Request Impact-Aware Repair Context
- **Description:** When `state["change_request_mode"]` is True and the repair loop fires, the repair LLM MUST receive up to +6 additional file slices beyond the diagnostic-named files, drawn from: (a) the workspace's most-depended-on files (`DependencyGraph.high_fanout_files`) intersected with the session's `modified_files` (so only utilities THIS CR amended appear), and (b) immediate one-hop callers of every diagnostic file (`DependencyGraph.immediate_callers_of`). The augmentation MUST de-duplicate against the existing diagnostic list and the inventory list. The repair prompt MUST prepend a CR-aware framing block telling the LLM that the failing tests may involve features outside the CR's stated scope and that the augmented file list is the primary suspect set. Outside CR mode the augmentation MUST be a no-op.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given `change_request_mode = True` and a workspace where `utils.py` is imported by 4+ files, `_cr_impact_augment(state, [failing_test_file])` returns `utils.py` in its result list when `utils.py` is also in `modified_files`.
  - Given `change_request_mode = False`, `_cr_impact_augment(state, diag_files)` returns an empty list.
  - Given 8 consumers of a touched utility, the augmenter caps additions at 6 files (`_CR_EXTRA_FILE_CAP`).

### FR-070: Mid-Batch Resume via Per-Gate Progress Markers
- **Description:** The harness MUST track per-batch verification-gate progress in `AgentState.batch_gate_progress: dict[str, dict[str, bool]]`. `compiler_node` MUST set the active batch's `compile_passed = True` on clean exit when `current_batch_id > 0`; `code_review_node` MUST set `review_passed = True` when it passes without re-patching. On resume after a crash, `route_after_story_loop` (when `batch_complete == True`) MUST consult the active batch's markers and skip ahead to the next un-passed gate — `compile_passed` False → `speculative_node`; True with `review_passed` False → `code_review_node`; both True → `batch_commit_node`. `batch_commit_node` MUST pop the sealed batch's entry from `batch_gate_progress` before returning.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a crash mid-test-loop after compile passed but review didn't run, `route_after_story_loop` returns `"code_review_node"` instead of `"speculative_node"`.
  - Given `batch_gate_progress["3"] = {"compile_passed": True}` and `current_batch_id = 2`, the router does NOT short-circuit (progress is per-batch and key-matched).
  - Given `batch_commit_node` runs on batch 5, `batch_gate_progress` no longer contains a `"5"` entry after the seal.

### FR-071: Intra-Batch Story Dependency Ordering
- **Description:** When two stories with a dependency relationship (`STORY-B.depends_on = ["STORY-A"]`) are placed in the same batch, the patcher MUST process STORY-A before STORY-B. (1) `batch_sizing.deterministic_batches` MUST topologically order each emitted batch's `story_keys` via `_topo_sort_within_batch`. (2) The LLM batch-sizing prompt (`build_batch_sizing_prompt`) MUST require dependents to appear after their deps in `story_keys`. (3) `batch_sizing.validate_batches` MUST allow same-batch deps (relaxing the prior "deps must be in earlier batch" rule) but MUST reject any batch where a dep appears AFTER its dependent in `story_keys`. (4) `story_loop._next_story_in_batch` MUST defensively skip stories whose intra-batch deps aren't yet `done` even when the recorded sequence is correct, protecting against corrupted DB rows or resumed sessions that landed mid-rewind.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given STORY-B depends on STORY-A and both are in batch 1 with `story_keys = ["STORY-A", "STORY-B"]`, validation passes and STORY-A is picked first.
  - Given `story_keys = ["STORY-B", "STORY-A"]` with the same dep, `validate_batches` returns an error containing "must come BEFORE its dependent".
  - Given STORY-A is `planned` and STORY-B (deps `["STORY-A"]`) is also `planned`, `_next_story_in_batch` returns STORY-A; once STORY-A is `done`, the next call returns STORY-B.

### FR-072: Four-Target CLI Surface (`build` / `patch` / `deploy` / `test`)
- **Description:** The CLI MUST expose four primary targets replacing the legacy `run` verb, the first three pinning `args.flow` before delegating to the shared engine: `teane build` (greenfield; `flow="build"`, `new_build=True`, workspace reset), `teane patch` (brownfield reconcile; `flow="patch"`, `new_build=False`, consumes `change_requests/*` files; story decomposition on the same flow), `teane deploy` (`flow="deploy"`; artifact synthesis + dev container + health-check sign-off), and `teane test` (a command of its own, outside the engine; see FR-073). `_resolve_cli_exit_code` MUST return deterministic exit codes for automation: `0` clean, `1` partial success, `2` config error, `3` budget exhausted, `4` infrastructure failure — so `teane build && teane deploy` chains behave correctly in CI.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given `teane patch`, `args.flow == "patch"` is pinned before the story settings are resolved, and story decomposition runs on the patch flow.
  - Given `teane patch` on a workspace with no source code, it exits `2` with an error naming `teane build`, before any LLM call.
  - Given `teane patch` with no pending file under `change_requests/`, it exits `1` with an error saying a change request is required, before any LLM call.
  - Given a session terminated by budget exhaustion, the process exit code is `3` (not a generic `1`).
  - Given a config with an unknown top-level key, the process exits `2` before any LLM call.

### FR-073: The Deployed Image Is Tested (`teane test`, ADR-0016 phase 4)
- **Description:** `teane test` (`harness/test_target.py`, `screen_suite.py`) MUST run the screen tests the build wrote (FR-098) against the application held by the image of the last deploy, and nothing else: no model call, no specification or story work, no git operation and no change to the running deployment or its data. The application is copied out of the image and served in the sandbox as the image serves it, with the image's own locked dependencies, a fresh empty database per test and no credential given to the page. It needs a clean deploy that names an image built from the application source the workspace holds now. Every screen criterion MUST be accounted for as passed, failed, not checked or without a test, including those whose tests a build set aside. A failure removes the criterion's earlier proof, puts it up for the next patch, and is written as a change request in `change_requests/`, one per cause; a request whose criteria have all been checked again is replaced or removed. A test that timed out, could not run or is itself broken is reported unverified, never passed and never a defect.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given no clean deploy, or application source that has changed since (a patch that stopped half way included), `teane test` exits `2`, says what to run first, and starts nothing.
  - Given every acceptance criterion verified and every screen test passing, it exits `0`.
  - Given a failed screen test, or a criterion nothing has verified (FR-081), it exits `1` and lists each one.
  - Given a machine on which no test could run (Docker, image gone, browser), it exits `4` and blames nothing on the application.
  - Given two criteria that fail through one server error, one `CR-DEFECT-*.md` names both.
  - Given `teane patch` after a failed `teane test`, the file is ingested as a change request and the failed criteria are tested again in the next batch, where a failure goes to repair.
  - Given a screen test that failed and has never passed, no change request is written for it and it is listed `UNPROVEN` ("the test may be the wrong one"); given one that passed before and fails now, a change request is written as above.
  - Given a screen test that fails in a build, it goes to repair only when the reviewer, shown the test and the page, found the test right; given no answer, a refused rewrite, a rewritten test that still fails, or repair rounds used up, it is recorded `deferred:unproven-test` with the locator and the reviewer's reason, and no repair is spent on it.
  - Given an application whose clock the harness can set, a screen test runs with the browser and the application at `acceptance.screen_pinned_date`, and `at(moment, tz)` pins another moment or zone; given one it cannot set, nothing is pinned and the writer is told so.

### FR-074: Spec Reconciler (Authoritative Requirement IDs)
- **Description:** In story mode, `spec_reconciler_node` (`harness/spec_reconciler.py`) MUST treat `SPEC_REQUIREMENTS.md` as the sole authority for feature/story IDs: decomposition output is reconciled against the spec, LLM output is consumed ONLY as `scope_files` enrichment, dropped enabler stories are recovered, and structural parent traceability (`story_satisfies_req`) is repopulated. `traceability_block` escalation cycles MUST be capped.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given an LLM decomposition that renames or invents requirement IDs, the reconciled stories carry ONLY IDs present in `SPEC_REQUIREMENTS.md`.
  - Given an enabler story omitted by the LLM pass, reconciliation restores it with parent linkage.
  - Given repeated traceability blocks, the cycle cap routes to HITL instead of looping.
  - Given a decomposition that lists its stories out of spec order (STORY-013 before STORY-004), each story is stored under its own planner key and every spec story receives its own story's `scope_files`, folded criteria and requirement links (`story_state.create_stories` keeps a spec-style planner key not yet used in the workspace).
  - Given a stored story under a spec story's key that shares no acceptance criterion with it and less than half the meaningful words of the shorter of the two (title and what the user wants; three tenths within the same feature), the key does not match them; a stored story with neither description nor criteria keeps its key.
  - Given a stored story under a spec story's key whose title is closer to another spec story, it is matched by title instead only on evidence of a swap: that other spec story is close enough to match it by title and has no stored story under its own key agreeing with it as well. A reworded title under its own key keeps its key match ("Edit a birthday record" stored as STORY-006, spec STORY-006 "Update an existing record and refresh dashboard data").
  - Given decomposition's `depends_on` and requirement links (`story_satisfies_req`), they survive the reconciler's rewrite: each dependency is renamed to the spec key of the story it names, and one naming a story no spec story matched is dropped with a warning; each stored story's requirement links are written again on its spec story.
  - Given a legacy story stored under a raw key (`STORY-1`), a new story asking for `STORY-001` does not get that key.
  - Given a placeholder key (`STORY-NEW-1`) or a key already used in the workspace, the story gets the next free `STORY-NNN` above the highest in use, and `depends_on` entries naming another story of the same call follow it to its stored key.

### FR-075: Static Diagnostics Gate (Type-Checkers in the Repair Loop)
- **Description:** A read-only `diagnostics_node` (`harness/diagnostics_gate.py`) MUST run between `lintgate_node` and `compiler_node` (and on the `repair_node` re-entry edge), executing fast CLI type-checkers over the batch's files plus their reverse-dependency closure: pyright (`--outputjson`, mypy fallback) for Python and `tsc --noEmit` for TS/TSX. Java is exempt (the build IS its type check). Pre-existing brownfield diagnostics MUST be suppressed via a detached HEAD-worktree fingerprint baseline keyed to the HEAD SHA (batch commits invalidate it); only NEW error-severity diagnostics route to `repair_node`, emitted through the existing `compiler_errors` channel with the mandatory `_rotate_diag_fingerprints_delta` rotation. `route_after_diagnostics` MUST never escalate to HITL (escalation stays single-sourced in `route_after_compiler`) and MUST be doubly bounded (shared `total_repairs` cap + per-compile-cycle `diagnostics.max_rounds`, default 2). Every infrastructure failure (missing tool, timeout, packages that cannot be fetched) MUST fail open to `compiler_node`. Python MUST be checked for the version the application runs on and against the packages its lock names, fetched without executing anything. Only findings that raise when the code runs MUST go to repair, and each at most `max_rounds` times in a session.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a patch introducing a type error in a session-created file, the gate emits it as a NEW diagnostic and routes to `repair_node` before any compile.
  - Given a build in a workspace without git history, a fault in any file it wrote is NEW.
  - Given a method named `list` above an annotation `list[X]`, the gate names the annotation's line before any compile.
  - Given an import of a package that is not installed, the gate reports nothing; given one of a workspace module that does not exist, it reports it.
  - Given TypeScript whose `node_modules` is not on the host, `tsc` is not run and the client build checks the types.
  - Given a pre-existing type error at HEAD that merely shifted lines under a patch, the baseline suppresses it (line-insensitive fingerprints).
  - Given `diagnostics_rounds_since_compile > max_rounds`, the router falls through to `compiler_node` unconditionally.

### FR-076: Fixes Proved by Earlier Builds
- **Description:** When a failing build goes green, the harness MUST store, for each error that was failing and can be recognised again, the edits after which it was gone and the repair rounds and cost it took (`harness/learned_fixes.py`, `learned_fixes.db`). When the same error fails again in any workspace, `repair_node` MUST be shown the stored change as a hint, at most `learned_fixes.max_hints` per round, and a hint that missed `learned_fixes.drop_after_misses` times more often than it helped MUST NOT be shown again. Every recognised error MUST be counted per run; those seen in `learned_fixes.report_after_runs` or more runs MUST be listed at the end of a run that had them, and by `teane learned`. Nothing here may call a model, or stop or fail a build. See ADR-0024.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given an error fixed by the second of two edits, the stored fix is the second edit, and the next build with the same error is shown it in its first repair round.
  - Given an error that came back, the edit after which it had first disappeared is not stored.
  - Given an acceptance gap whose repair rounds ran out, nothing is stored for it when the batch is sealed.
  - Given a security finding, the green build after its repair stores nothing; the next clean scan does, unless the change only silenced the scanner.
  - Given an edit that broke an import and so hid the failing test, that edit is not stored as the test's fix.
  - Given failing tests that were parked, or a session that was resumed, nothing is stored for what was failing.
  - Given an error whose text would match unrelated failures (`assert 3 == 2`, a 500), nothing is stored or looked up.
  - Given an unusable store file, the build runs as if nothing had been learned and one warning is logged per attempt.

### FR-077: LSP Semantic Navigation (Brownfield, Phase 1)
- **Description:** For brownfield flows only (`flow != "build"`, `lsp.enabled_flows` default `["patch"]`), the harness MUST start an LSP client pool (`harness/lsp_client.py`; pyright-langserver for Python, typescript-language-server for TS/TSX; jdtls deferred to Phase 2) gated by an environment-health probe: Python requires a `.venv`/`venv` at the workspace root (override `lsp.python_require_venv=false`); TypeScript requires `tsconfig.json` AND `node_modules`. The pool MUST power (a) planner tools `lsp__find_references` / `lsp__go_to_definition` via `<<<LSP_CALL ...>>>` blocks, and (b) three harness prefetch sites — diagnostics-gate impact expansion, repair-prompt caller maps, change-request impact augment — each with three-tier fallback (LSP → `DependencyGraph` → nothing). Greenfield behaviour MUST stay byte-identical (no pool, no prompt section). No auto-restart: a dead server degrades silently to heuristics; nothing about the pool lives in `AgentState` (checkpoint/resume-safe).
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given `teane build` on any workspace, no LSP process is spawned and the system prompt contains no LSP section.
  - Given `teane patch` on a Python workspace without a venv, the pool skips the server with a probe reason in the `lsp_pool_started` event and all three sites use `DependencyGraph`.
  - Given a healthy pool whose server dies mid-session, subsequent prefetches return empty/None without raising and the skills answer with a polite error string.

### FR-078: Unattended-Run Hardening (Auto-Resume Cap + Anti-Drift Screens)
- **Description:** To keep headless runs from burning budget in loops: (1) consecutive headless HITL auto-resumes MUST be capped, stopping at the cap as a resumable suspend instead of ping-ponging through the `[q]` confirm (*amended 2026-11-29: when the blocker is a bounded set of failing pytest tests, FR-083 parks them and the run continues; stopping remains the outcome for every other blocker; *amended 2026-12-04: that stop keeps the work*); (2) a pre-patch anti-drift screen MUST reject patch blocks before application when they trip `[screen:over-cap]` (>3 surgical edits to one file per turn), `[screen:stuck-reread]` (edits against a stale file view after consecutive REPLACE_BLOCK misses), or `[screen:repeat-search]` (a search hash already rejected); (3) the patcher MUST reject `REPLACE_BLOCK`/`DELETE_BLOCK` operations against essentially-empty files (Guard 4).
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a headless session hitting the auto-resume cap, the run stops with `hitl_gate_blocked` logged, without an interactive confirm round-trip and without rolling anything back.
  - Given an application with HTTP endpoints and a screen that needs a server function no endpoint exposes, the requirements stage asks for the endpoint (with its assumption) before the stories are planned, even where the product notes' endpoint table lacks it (ADR-0019 addendum).
  - Given two stories whose criteria assert the same outcome for the same state and trigger, the requirements stage removes or cuts down one of them, never removes a story or a story's last criterion, and records what it did in `docs/SPEC_OVERLAP.md` (ADR-0021).
  - Given a headless auto-resume that ended at the same failures, no further auto-resume is taken, whether or not edits landed, and the run stops with a banner naming that reason.
  - Given a headless stop because repair had no step left, the run is not auto-resumed: its failing tests are parked, or it is suspended with the work kept.
  - Given patching stopped because its edits were outside the layout, before repair had a turn, the run is auto-resumed.
  - Given a fourth surgical edit to the same file in one turn, the screen rejects it with `[screen:over-cap]` before the patcher runs.
  - Given a `REPLACE_BLOCK` against an empty file, the patch is rejected with a Guard-4 error instead of a silent no-op loop.

### FR-079: Per-File Patcher Rejection Feedback to LLM
- **Description:** `patching_node` and `repair_node` MUST route every post-patcher LLM status message through `harness.patch_feedback.compose_patch_feedback`, which appends per-file `(file, operation, classification-tag): directive` blocks derived from `harness.patcher._classify_patch_failure`. Directive text MUST cover the primary failure classes — `file missing` → "use CREATE_FILE"; `search miss` → "READ_FILE and copy exact bytes"; `ambiguous match` → "add more context"; `rejected: file already exists` → "use REPLACE_BLOCK"; `path denied` / `allowlist denied` → move under allowed prefix; `no blocks parsed` → parser-miss diagnostic. Both nodes MUST share the same helper so future feedback improvements ship in one place; the helper preserves the parse-miss path (`fail_count == 0`) previously introduced by cc9ab6a.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a patcher round that rejects an INSERT_AT_BLOCK on a non-existent file, the next LLM system message contains the file path AND the "use CREATE_FILE" directive.
  - Given a mixed rejection round (search miss + file missing), the LLM sees a per-file classification tag on each entry, capped at 5 entries.
  - Given a batch in which one edit of a file fails, the edits of that file that do not depend on it are applied, and the report says which were rolled back.
  - Given a deletion whose target text is not found, it is reported as missed and not as already done.
  - Given `patching_node` and `repair_node` in the same session, both nodes emit status messages via `compose_patch_feedback` — the helper is not duplicated.

### FR-080: Line-Coverage Gate for Generated Apps (Operator-Configurable)
- **Description:** Every stack-specific Makefile skill (`harness/skills/makefile_python.md`, `makefile_node.md`) MUST require the LLM to emit a `test:` target that (a) enables line coverage and (b) applies a threshold gate when the operator has opted into enforcement. Two config knobs under `coverage` in `config.json` govern the behaviour:
  - `coverage.min_pct` — integer 0-100, default 70. The line-coverage percentage the LLM writes into pytest's `--cov-fail-under` flag and Jest's `coverageThreshold.global.{lines,statements}`.
  - `coverage.enforce` — bool, default true. When true, under-threshold builds exit non-zero (pytest / Jest's own exit code IS the gate) and `compiler_node` routes to `repair_node` to write more tests. When false, coverage is still measured (report generated) but the fail-under flag / `coverageThreshold` block is omitted, so the build passes regardless of coverage%.

  Values are injected into the skill markdown at prompt-build time via `{{coverage.*}}` substitution markers (`{{coverage.min_pct}}`, `{{coverage.pytest_fail_flag}}`, `{{coverage.jest_threshold_snippet}}`). The LLM sees the resolved text — no conditional reasoning required. `harness/skills/unit_tests_python.md` and `unit_tests_react.md` MUST tell the LLM what a unit test IS (mocked I/O, sub-millisecond, one behaviour) and IS NOT (e2e journeys — those belong to `teane test`).

- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given `coverage.enforce=true` and `coverage.min_pct=70` (defaults), the LLM's generated Makefile `test:` target contains `--cov=<pkg> --cov-fail-under=70` (Python) or the `coverageThreshold.global.lines=70` block (React/TS).
  - Given `coverage.enforce=false`, the Makefile still runs coverage but omits the fail-under flag / `coverageThreshold` block; a build with 60% coverage exits zero.
  - Given `coverage.min_pct=85` and enforce=true, generated Makefiles use `--cov-fail-under=85` and `coverageThreshold.global.lines=85`.
  - Given a build where UTs pass but coverage is under threshold with enforce=true, `make test` exits non-zero and the compile→repair loop re-enters to add more tests.
  - Given a malformed `coverage.min_pct` (string, non-integer), the harness falls back to the default 70 without crashing.

### FR-081: Traceability Gate (Build/Patch enforce Requirements; `teane test` enforces Criteria)
- **Description:** The end-of-session traceability audit (`installation_doc_node` in `harness/graph.py`; `TraceabilityReport.has_req_gap()` / `.has_ac_gap()` in `harness/traceability.py`) MUST block a build or patch on a requirement lacking a satisfying story (a planner failure) and only report acceptance criteria lacking a linked `test_verifies_ac` row. `teane test` (FR-073) MUST NOT exit `0` while such a criterion remains. Rationale: a build cannot always close every criterion (an unmet dependency; a screen that cannot be tested). Blocking `build`/`patch` on them produced an unfixable headless auto-resume loop (finsearch session 156032347 — 25/124 ACs untested at end-of-build, `traceability_block` cycled to no effect). The per-batch soft warning in `story_loop.py::traceability_node` MUST reflect the same split and count the criteria awaiting a screen check. `traceability.enforce=false` switches both off; `enforce_reqs` and `enforce_acs` each one.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a build and a report with `untested_acs` populated but `untraced` empty, the audit exits clean (no `traceability_block`).
  - Given a build or patch with `untraced` populated, the audit blocks regardless of AC coverage.
  - Given `teane test`, every screen test passing and one criterion nothing has verified, it exits `1` and names the criterion.
  - Given `traceability.enforce=false`, both degrade to a printed note.

### FR-082: System-Prompt Diet — RSD Prose Stripping + Repair Message Pruning
- **Description:** Two prompt-diet transforms MUST run to bound the tokens shipped to the LLM without breaking prefix-cache economics: (1) `harness.cli._slim_spec_for_prompt` runs once at spec-load time to strip planner-only fields (`Business driver`, `Success metrics`, `Priority`, `Estimated size`, `Wave`, `Iteration`) from the RSD before it prepends the system prompt, while preserving every code-grounding field (assumptions, story titles, scope, out-of-scope, dependencies, ACs). The transform is applied at both spec-load sites (reuse-docs path AND interactive-review path); the resulting system prompt stays byte-identical across the session so prefix cache survives. (2) `harness.repair_context.prune_repair_messages` runs on every `repair_node` invocation and, when `loop_counter["total_repairs"] > 3`, keeps only `messages[0..2]` (immutable system prompt + initial user task) and the last 6 messages. Everything between is dropped so the LLM stops arguing with its own past assistant turns. Both transforms are surgical and require no config knobs, no state DB additions, and no cache invalidation.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given an agile RSD containing `**Business driver:**` and `**Success metrics:**` blocks, the slimmer removes them and preserves adjacent `**Vision statement:**` and `**Dependencies:**` blocks.
  - Given a `repair_node` invocation with `total_repairs=1`, the message array is passed through verbatim (full-history mode).
  - Given a `repair_node` invocation with `total_repairs=5` and a 15-message input, the pruned array is 8 messages long (2 head + 6 tail) and `messages[0:2]` is byte-identical to the pre-prune head (cache anchor preserved).

### FR-083: Park a Failing-Test Blocker Instead of Ending the Run (ADR-0010 Step 1)
- **Description:** When a headless run would stop (repair has no step left, an auto-resume ended at the same failure, or `hitl.auto_resume_cap` is spent) and the blocker is a bounded set of failing pytest functions, the harness (`harness/blocker_parking.py`, called from `hitl_menu_loop`) MUST quarantine them with the existing tagged non-strict `teane-quarantine` xfail marker, record an `attributable` acceptance deferral for any criterion they verify and a `defects` row (severity `parked_at_hitl_cap`) per test, and resume instead of terminating. The bound is the number of independent failure CAUSES (`hitl.max_parked_causes_per_blocker`, default 8): tests whose failure messages normalise to the same text (uuids, hex strings and long numeric runs collapsed; status codes and small numbers kept) are one cause, and a failure with no message or a bare exception name is a cause of its own. `hitl.max_parked_tests_per_blocker` (default 60) is a sanity ceiling; `hitl.max_parked_blockers` (default 12) bounds parks per session; `hitl.park_blocker_on_cap=false` restores termination. Parking MUST be refused, and the run terminate as before, when the trigger is not a failing-test blocker (budget, decomposition, sandbox/env, security, traceability), no failing pytest function can be identified, a test module fails to collect, a failure is not a Python test, a bound is exceeded, or every failing test is already parked (the previous park did not work). A park that includes an acceptance test MUST also spend the batch's `acceptance.max_repair_rounds_per_batch` so re-entry seals rather than starting a second repair loop. Verification is empirical: nothing predicts that a park will turn the build green; the resumed compile says so. Before writing markers the harness MUST restore the code to the last full-suite run of the batch whose failures are all still failing, when one exists, by restoring the files repair has patched since (and none of them when something else has since changed one), and MUST park only the tests failing in that run.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given 23 failing tests that all fail with the same normalised message, the park proceeds (one cause); given 23 tests with 23 distinct messages, it is refused with "23 distinct failure causes".
  - Given repair with no step left and one failing acceptance test, the test carries a `teane-quarantine` marker, the criterion has an `attributable` deferral, a `defects` row exists, and the graph resumes.
  - Given a trigger of `budget_exhausted`, no marker is written and the run terminates.
  - Given the same tests still failing after a park, the second attempt is refused with "every failing test is already parked".
  - Given `hitl.park_blocker_on_cap=false`, the run terminates exactly as before.
  - Given repair edits that broke other tests while chasing one failing test, the park restores the files to the full run that showed only that test failing and parks only it.
  - Given a fix proved by a passing test after that full run, the park does not undo it.

### FR-084: `run_tests` Tool in the Repair Loop (ADR-0010 Step 2)
- **Description:** In native-tool mode, `repair_node` MUST offer the model a `run_tests` tool (`harness/test_experiment.py`) that runs the build command itself with the model's pytest selectors appended, in the same sandbox, so the environment matches the judging compile. Alone it is an *observation* against the workspace; alongside edit calls it is a *trial*: the edits are applied in place, the selectors run, and every touched file is restored to its exact prior bytes. The prior bytes MUST be journalled outside the workspace first, and `compiler_node` MUST restore from the journal on entry so a killed process cannot leave trial edits to be judged. A passing trial (every edit applied, every selected test passed, no test file edited, or any test edit approved by FR-086) ends the tool loop with those edits as the turn's answer, applied through repair's normal path. A failing trial is not a repair round. The tool MUST be withheld, not offered and refused, when the build is not a pytest build whose last shell step is pytest with no positional paths. Bounds are config-driven (`repair.run_tests_*`: tool on/off, runs per iteration, selectors per call, timeout, output size, trial edits, accept-passing-trial).
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a trial whose edits fail the selected tests, every touched file is byte-identical to its pre-trial state afterwards and the failure output is returned to the model inside the same dispatch chain.
  - Given a process killed mid-trial, the next `compiler_node` entry restores the journalled bytes.
  - Given a build command that is not pytest, the tool is absent from the model's tool list.
  - Given `repair.run_tests_max_per_round` runs already used and a turn carrying edits, the edits are taken as the answer.

### FR-085: Characterization Unit Tier with a Birth Rule (ADR-0010 Step 3)
- **Description:** In batch-mode builds with `acceptance.enabled`, `test_generation_node` MUST defer the unit tier until the batch's acceptance tests have run, then generate unit tests against the code acceptance left behind (`harness/unit_birth.py`). A freshly generated unit test that fails is the suspect: its file is returned to the author once for regeneration, and what still fails is quarantined with a `defects` row (severity `failed_at_birth`) without reaching repair. A programming error raised from a PRODUCTION frame (`NameError`, `UnboundLocalError`, `AttributeError`, `TypeError`, `ImportError`, `ModuleNotFoundError`, `SyntaxError`, `IndentationError`, `RecursionError`, `NotImplementedError`) or a 5xx in the assertion is the code's fault and goes to repair. `spec_consistency_review` is skipped in this mode, and `test_generation.property_based_tests` defaults to false. More than `test_generation.birth_max_suspect_tests` suspects at one birth is treated as a broken generation and the gate stands down. `test_generation.characterization_unit_tier=false` restores the previous order and blame rule.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a batch with acceptance enabled, no unit test is generated before the batch's acceptance has run.
  - Given a fresh unit test asserting a value the code does not return, the test is regenerated once and, if still failing, quarantined and not sent to repair.
  - Given a fresh unit test failing with `NameError` raised from a production module, it is routed to repair.
  - Given a unit test from an earlier batch that fails now, it is treated as a regression and left alone.

### FR-086: Repair May Correct a Test, Under an Independent Edit Review (ADR-0010 Step 4)
- **Description:** `repair_node` MAY edit test files. Every such edit MUST pass `harness/test_edit_review.py` before it is applied: (1) mechanical gates with no model — no deleted or moved test file, no removed test, no reduction of any one test's assertions or of the file's total (Python by AST, JS/TS by file-level counts), no dropped `@verifies:` marker or fewer `@tests:` markers, no added skip / xfail / quarantine / `.only`, no new pytest hook, no `collect_ignore` or deselecting option or changed `pytest.ini` discovery key, no always-true assertion; then (2) one dispatch on the code-reviewer role that sees only the diff and, for a `@verifies:` test, the criterion text, and answers whether the test is still a real check. The review MUST fail closed (a rejection, an unparseable reply, a dispatch failure are all refusals, returned to the model as a failed patch that says why) and MUST write nothing. When a test's own failing output proves the application is at fault (the framework's default 404 body, a 2xx where a 4xx was asserted, a 500), no edit to that test is entertained. A test file that does not parse or collect, and the harness's own generated acceptance `conftest.py`, are exempt. The tamper guard, the `UNSATISFIABLE_TEST` escape ladder, `declare_unsatisfiable_test`, the router diversions to a separate test author and the HITL triggers `unsatisfiable_test` / `unauthorable_test_blocker` no longer exist and MUST NOT be reintroduced without a new decision record. Config: `repair.test_edit_max_files_per_round`, `repair.test_edit_max_diff_chars`; there is no off switch.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a test edit that removes an assertion, it is refused mechanically before any model is called.
  - Given a test edit that adds an assertion and changes an expected value, the reviewer is consulted and its rejection comes back to the model as a failed patch with the reason.
  - Given a failing output that is the framework's default 404 body, an edit to that test is refused and the round's target is the implementation.
  - Given a reviewer dispatch that errors, the edit is refused.

### FR-087: Generated Acceptance Suite Owns the Credential
- **Description:** When the app authenticates requests, the generated acceptance conftest MUST provision the credential so no scenario has to know it (`acceptance_gen.discover_auth_contract` / `render_acceptance_conftest(auth=...)`). A contract needs both halves discovered from the app's source: an environment variable the app reads its credential from (a `BaseSettings` field named like a token or API key, or a literal `os.environ` read) and a place the app reads the credential from a request (`acceptance_gen.find_auth_schemes`: a bearer scheme such as `HTTPBearer(...)` or `OAuth2PasswordBearer(...)`, `APIKeyHeader(name=...)`, a `Header` parameter with or without an alias, `Annotated[..., Header(...)]`, or a `request.headers` read of a credential-named header such as `X-Api-Key` or `Authorization`); when the app reads several credentials, the one named like the header is chosen (`X-Api-Key` takes `…_API_KEY`); secrets the app keeps for itself (JWT/CSRF/refresh/signing secrets) are not credentials. The conftest MUST set the variable before the app is imported, the `client` MUST carry the header on every request, and `client.anonymous()` MUST be the same app and database with no credential. The scenario prompt MUST state the contract (and the prompt cache family MUST include it), `validate_scenarios` MUST drop an integration scenario that writes its own literal credential header and never expects a 401/403, and the regeneration path MUST read the contract back from the conftest on disk. With no discoverable contract the conftest MUST render as before and the prompt MUST tell the generator not to invent credentials.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a `BaseSettings` class with `token` (prefix `X_`) and an `HTTPBearer` scheme, the contract is `X_TOKEN` / `Authorization` / `Bearer `; given only `jwt_secret` and `token_ttl`, there is no contract.
  - Given a rendered conftest, `client` sends `Authorization: Bearer <credential>` on a request that passes no headers, `client.anonymous()` sends none, and a request passing an explicit wrong header sends that header instead.
  - Given a scenario with `headers={'Authorization': 'Bearer test-token'}` asserting 200, it is dropped; the same scenario reading its token from `os.environ`, or asserting 401, is kept.
  - Given an app with no discoverable credential, the rendered conftest contains no authentication constants.

### FR-088: Acceptance Birth Check
- **Description:** After the first run of freshly generated acceptance scenarios, `acceptance_node` MUST regenerate once (per round) each scenario whose failure itself proves the TEST is at fault, record the failure as scenario feedback the generator sees, and re-run the suite (`harness/acceptance_birth.py`). Evidence is limited to: the classifier's `test-bug`; a `client.seed` rejection naming the real schema; a call to a method the harness's own client lacks (`'_Client' object has no attribute`); and a 401/403 expected from the authenticated client without `client.anonymous()` or an own credential header, where the response was a 2xx. Every other failure, including every ordinary assertion mismatch, MUST be left to repair: an acceptance test is anchored on the spec and the code may simply be behind. A criterion is regenerated at most once per pass; a failing generator, sandbox or suite write MUST leave the original result in force. `acceptance.birth_check_rounds` (default 1, 0 disables) and `acceptance.birth_check_max_criteria` (default 12) bound it; an `acceptance_birth_check` event and an `[acceptance] birth check:` log line report defects by kind, regenerations and recoveries.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a scenario failing with `NameError: name 'uuid' is not defined`, it is regenerated and the re-run replaces the batch result.
  - Given a scenario failing with `assert 200 == 201`, no regeneration happens.
  - Given a scenario that is still defective after regeneration and `birth_check_rounds=3`, it is not regenerated a second time.
  - Given `birth_check_rounds=0`, no generation or sandbox run is added.

### FR-089: HITL Trigger `all_allowlist_rejected` Requires an Allowlist Rejection
- **Description:** The round-level tripwire `consecutive_all_allowlist_rejected_rounds` (counted in `patching_node` and `repair_node` through `graph._round_all_rejected_by_allowlist`) MUST advance only when no patch landed, at least one patch was refused by the allowlist, and every non-success was an allowlist refusal. A round whose every patch was a resume-safe no-op has no rejection and MUST be counted by `consecutive_zero_patch_rounds` (trigger `zero_patch_loop`) instead.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a round of only `no_op` successes, the all-rejected check is false and the router's trigger label, with two such rounds, is `zero_patch_loop`.
  - Given two patches refused by the allowlist, the check is true; given one refusal plus one ordinary patcher failure, it is false.

### FR-090: A Dependency With No Wheel for the Sandbox Platform Is Optional
- **Description:** Generated Python code MUST NOT depend unconditionally on a package that has no wheel for the build sandbox's platform (the sandbox architecture is the host's: aarch64 on Apple Silicon). `harness/skills/python_native_dependencies.md` MUST be loaded for Python workspaces and MUST direct the model to prefer pure-Python or multi-platform packages and, otherwise, to make the native package optional: out of the unconditional requirements (optional requirements file, extra, or a PEP 508 marker), imported inside `try/except ImportError`, with one logged warning and a fallback when absent, controlled by a setting with `auto` (default), `required` and `off`. When the prod-import smoke check's install fails with uv's "has no wheels with a matching platform tag", it MUST surface a single `DEPENDENCY_NO_PLATFORM_WHEEL` diagnostic naming the package, the sandbox platform and the platforms the release supports, anchored on the manifest line that declares the package, stating the remedy above, instead of the coarse `PROD_IMPORT_SMOKE` catch-all. The smoke check MUST NOT import a script that only runs inside a host tool (a file importing `alembic.context`, i.e. an Alembic `env.py`): importing it outside the tool always fails and no repair can change that.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given uv output reporting `sqlcipher3-binary==0.5.4 has no wheels with a matching platform tag (e.g., manylinux_2_35_aarch64)`, the smoke check returns one `DEPENDENCY_NO_PLATFORM_WHEEL` diagnostic with `file=server/requirements.txt` and the declaring line number.
  - Given uv's empty-version-set failure, the diagnostic is `UV_VERSION_CONSTRAINT_EMPTY`, not the wheel diagnostic.
  - Given a Python workspace, the skill text is part of the loaded skills; given a workspace with no Python tag it is not.

### FR-091: Infrastructure Failures Suspend the Session Instead of Being Repaired
- **Description:** A failure caused by the machine, the network or the LLM account — DNS/connectivity, a full or read-only disk, a stopped Docker daemon, a provider 401/402, a provider that keeps answering 429/5xx, the host sleeping — MUST NOT be presented to the repair model, MUST NOT consume a repair round, and MUST NOT open a HITL menu. It MUST be waited out in place for `infra.in_place_wait_seconds` (probing with backoff) and, if it does not clear, MUST suspend the session: commit the checkpoint, leave the workspace unchanged, write a marker under `infra.marker_dir`, log one message naming the cause, the probe evidence and the exact `teane resume` command, and exit `infra.suspend_exit_code` (default 75). `teane resume` MUST probe the recorded cause first and refuse while it persists, or wait under `--wait-for-infra`. A signature that is only plausibly infrastructure MUST be confirmed by an active probe; a failure the probe does not corroborate (a bad version pin, failing tests) stays an ordinary failure.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given sandbox output containing `dns error` and a network probe that never succeeds, `SandboxExecutor.run` raises `InfrastructureUnavailable(kind="network")` and no `PROD_IMPORT_SMOKE` diagnostic is produced.
  - Given the same output and a probe that succeeds on its second attempt, the command is re-run and its result returned.
  - Given an application that cannot resolve the host in its own database URL, or that writes to a read-only path, while the machine's network and disk are fine, the failure is returned to repair unchanged.
  - Given uv output for a nonexistent version pin, or a failing pytest session that mentions `Connection refused`, the failure is returned to repair unchanged.
  - Given a persistent `ConnectError` from the provider and no reachable fallback, `Gateway.dispatch` raises `InfrastructureUnavailable`; given HTTP 401/402 it raises `InfrastructureUnavailable(kind="provider_account")`; given HTTP 404 it still raises `HarnessConfigError`.
  - Given a hung read while the network probe fails, the dispatch is infrastructure; given the same read on a healthy network it is not.
  - Given `ENOSPC` from the patcher's atomic write, or free space below `infra.min_free_disk_mb`, the session suspends with `kind="disk"`.
  - Given a suspended session, `teane resume` exits with `infra.suspend_exit_code` while the probe fails, clears the marker and proceeds once it passes, and with `--wait-for-infra` waits instead of refusing.
  - Given a provider call that is open when the wall clock advances by more than `infra.clock_jump_seconds` with no monotonic advance, the call is cancelled and re-sent as a connection failure.
  - Given a LangGraph run that raises `InfrastructureUnavailable` in a node, resuming from the checkpoint re-runs that node and no earlier node, and the budget is charged for what the interrupted node had spent.
  - Given several calls in flight at once, one that ends in `InfrastructureUnavailable` suspends the run; it is not counted as one failed call among the others.

### FR-092: Tool Calls and Tool Results Always Pair Up in a Dispatched History
- **Description:** A conversation history sent to any provider MUST have every assistant `tool_use` answered by a `tool_result` in the next message, and no `tool_result` without its call. A compaction that keeps an assistant turn but drops the results that followed it MUST render that turn's tool calls as text (`graph._detach_tool_blocks`). `Gateway.dispatch` MUST heal any history that still violates the invariant (`gateway._heal_tool_pairing`): an unanswered call gets an explicit placeholder result, an unmatched result is dropped, and a well-formed history is returned unchanged.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given `system, user, assistant(tool_use×2), system, user`, the wire messages sent to the provider have a `tool` message for each call immediately after the assistant turn.
  - Given a 103-message history ending in an assistant turn with tool calls and its results, `apply_memory_cleanse` and `apply_repair_iteration_cleanse` return no message carrying a `tool_use` block, and the final turn's calls remain on record as text.
  - Given a history already well-formed, `_heal_tool_pairing` returns the same list object; applied twice it changes nothing further.

### FR-093: The Generated App Keeps the Infrastructure Contract the Acceptance Harness Relies On
- **Description:** Before any acceptance scenario is generated for a batch, the harness MUST check that the app (a) does not branch on whether it is running under test, (b) can be given its credential through the environment when it authenticates, (c) has a database location the environment can set, and (d) does not read the wall clock directly in its business-logic layer; and, when an auth contract is discoverable, MUST verify with real requests that a request carrying no credential and one carrying a wrong credential are rejected, and that one carrying the credential the environment configures is accepted. The static check and discovery MUST read the app's credential handling the same way (`find_auth_schemes`). A violation MUST return to the repair loop as a diagnostic naming the file, line and remedy, and the pass MUST NOT generate scenarios against the violating app. Contract repair MUST be capped per batch (`acceptance.contract_probe_repair_rounds`) separately from acceptance repair; once spent the batch continues with a warning. A probe failure that is not a finding (sandbox crash, provisioning failure, probe bug) MUST NOT fail the batch. The conventions are taught by `skills/contract_auth.md`, `contract_database.md`, `contract_time.md` and `contract_app_shape.md`.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given production code containing `_is_test_environment()` or `PYTEST_CURRENT_TEST`, the check reports `CONTRACT_TEST_MODE_BRANCH` with the file and line; given a docstring that merely mentions testing, it does not.
  - Given code that reads a client credential (`HTTPBearer`, `APIKeyHeader`, a `Header` parameter for `Authorization` or `X-Api-Key`, a `request.headers` read) and no discoverable credential setting, it reports `CONTRACT_AUTH_NOT_CONFIGURABLE` at the line that reads it.
  - Given an `X-Api-Key` read through `Header(alias=...)` and a `BaseSettings` field `api_key`, the conftest authenticates with `X-Api-Key` and that field's variable.
  - Given tables and no `db_path` / `database_url` settings field, it reports `CONTRACT_DB_NOT_CONFIGURABLE`.
  - Given `date.today()` / `datetime.now()` in `services/` or `api/`, it reports `CONTRACT_TIME_DIRECT_READ` listing at most `contract_probe_max_sites` sites; the clock helper's own module is exempt.
  - Given an app that accepts a request with no credential, the behavioural probe reports `CONTRACT_AUTH_NOT_ENFORCED`; given one that accepts any present credential, `CONTRACT_AUTH_ACCEPTS_ANY_CREDENTIAL`; given one that rejects the credential its environment variable sets (its own generated or stored key wins), `CONTRACT_AUTH_REJECTS_CONFIGURED_CREDENTIAL`; given a correct app it reports nothing.
  - Given a finding with repair rounds remaining, `acceptance_node` returns `compiler_errors` carrying it and routes to repair without invoking scenario generation; given the cap spent, it continues to generation.
  - Given `acceptance.contract_probes=false`, none of the checks run.
  - The probe directory `tests/_contract_probe/` does not exist after the probe, including when the sandbox raises.

### FR-094: Every Frontend Package Builds Before a Compile Is Green
- **Description:** After the backend build succeeds, every Node package (workspace root or first-level directory) that the build command did not already build MUST be installed and built in the sandbox, on a copy that leaves no `node_modules` in the workspace. A failure MUST fail the compile with diagnostics for repair. A registry outage MUST be treated as infrastructure (FR-091). A timeout or sandbox error MUST be recorded as unverified and MUST NOT be reported as a pass. An unchanged package that already built MAY be skipped. `teane resume` MUST run with the checkpoint's build command.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given `server/` and `client/` and a backend-only build command, the client package is built; given a command that already runs `cd client && npm run build`, it is not built twice.
  - Given `tsc` errors, one diagnostic per error is returned with workspace-relative paths; given a failed `npm install`, a `CLIENT_INSTALL_FAILED` on `client/package.json`.
  - Given lumina's missing-`tailwindcss` output, a `CLIENT_BUILD_FAILED` naming the module.
  - Given npm `EAI_AGAIN`, the failure is classified as network infrastructure; given npm `E404`, it is a code defect.
  - Given a checkpoint with a saved build command, resume uses it; with none saved and `flow=build`, an LLM-written Makefile is not selected.

### FR-095: Deterministic Build and Deploy — One Verified Image, Promoted
- **Description:** For a Python build the system MUST own the build and deploy files (`Dockerfile`, compose, `.dockerignore`, `Makefile`, server entrypoint, client toolchain configs, lock files) and refuse model edits to them. Dependencies MUST be locked and base images and test tools pinned. Deployment MUST involve no model: build one image with the tests run inside it, verify it as a disposable stack, and promote that same image. An application failure MUST return to repair and be re-verified; an environment, configuration or credential failure MUST NOT be sent to a model. A remote environment MUST require a confirmation for that deploy. A repository with its own deploy files that the harness did not build MUST be run as written.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given model edits to `Dockerfile` or `client/vite.config.ts` in a harness-built workspace, they are refused; edits to `package.json`, `requirements.txt` and `tailwind.theme.js` apply.
  - Given a manifest unchanged since it was locked, no re-lock runs; given an unresolvable dependency, a `DEPENDENCY_LOCK_FAILED` diagnostic names the manifest.
  - Given a TypeScript error, the image build fails with a diagnostic at that source line.
  - Given an app that accepts a request with no credential, verification fails, the verification stack and its volumes are removed, and the image is not promoted.
  - Given a passing verification, the image started or pushed is the one verified.
  - Given a workspace teane did not build and no `--adopt`, nothing in it is changed and the run ends with the reason, without HITL or repair.
  - Given an app whose routes are mounted under a prefix and whose only public GET is a health check, verification passes.
  - Given an environment with a registry, the compose file names the pushed digest; given CI auto-approve alone, a remote promotion is refused without `--confirm-promote` or a typed yes.
  - Given a failed verification that is then repaired, the image is built and verified again, at most `deployment.max_deployment_attempts` times before HITL.
  - Given Docker or its registry unreachable while the image is built, verified or promoted (`dial tcp … no such host`, `i/o timeout`, `toomanyrequests`), the run waits and then stops as an infrastructure failure; nothing is sent to repair.
  - Given a new version that does not start or does not become healthy, the version that was running is started again (a first deploy is stopped) and the failure says which.
  - Given a repository's own compose file, its services are health-checked by container id and a healthy stack passes.
  - Given a deploy, the commands printed for logs, stop and restart address the stack that was started; the approval prompt shows the compose file about to be written.
  - Given a generated `.env`, `.gitignore` lists it; given a local deploy, the application's port is published on `build.bind_address` (default `127.0.0.1`), `build.host_port` (default 8000).

### FR-096: A Screen Criterion Is Verified on a Screen (ADR-0016 phase 1)
- **Description:** Each acceptance criterion MUST record whether it needs an API check, a screen check or both, and MUST count as verified only when every check it needs has passed. A criterion whose own words name something seen or done on a page needs a screen check whatever the scenario writer answered; a recorded check is never removed unless the criterion's text changes. `build` and `patch` MUST NOT report such a criterion as verified on an API pass, MUST list every unverified one at the end of the run, and MUST exit `1` (partial) without rolling the work back. A planned client file that was never written MUST be asked for once per story and MUST NOT block. FR-097 opens each screen without a test; FR-098 writes and runs the tests that verify these criteria.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a screen criterion whose API scenario passes, the batch summary and `STORIES.md` show it unverified and the run exits `1`.
  - Given a criterion that names no screen and is answered `api`, a passing scenario verifies it.
  - Given an application with no UI, no criterion requires a screen check.
  - Given a story whose planned client files were not created, one directive names them and the story advances after one further turn.

### FR-097: Every Screen Is Opened in a Browser, With No Model (ADR-0016 phase 2)
- **Description:** After a batch's API acceptance, for a harness-built app with a frontend, the harness MUST build the client, serve the app on loopback inside one sandbox container laid out as the deployed image is, and open `/`, every fixed route the client router declares and every same-origin link those pages show. It MUST give the page no credential. A screen that cannot be opened, shows nothing, throws an uncaught error, cannot load one of its files or makes a failing API call is an application fault and MUST go to repair, at most `acceptance.screen_repair_rounds_per_batch` times per batch. A probe the harness could not run MUST be reported unverified and MUST NOT be blamed on the code. A run that leaves a screen broken MUST exit `1` (partial).
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a page whose API call is refused for lack of a credential, the probe reports it and repair receives a `SCREEN_API_CALL_FAILED` diagnostic.
  - Given a page that throws while rendering, the probe reports it with no model call.
  - Given a client build or browser failure, the result is unverified and no diagnostic is produced.
  - Given a sign-in page with a password field, a 401 for a request carrying no credential is not a fault.

### FR-098: Screen Criteria Are Tested in a Browser Inside the Build (ADR-0016 phase 3)
- **Description:** After the page probe, the harness MUST write a browser test for each screen criterion that has no screen pass and whose screen can exist, and run it against the served app in the sandbox, each test on an empty database. The criterion MUST be the only source of expected results. No test MUST be written before its screen exists; such a criterion MUST wait with the reason recorded. A test MUST NOT give the page a credential, cookie, header, storage value or script, or intercept its requests. A failing test is an application fault and MUST go to repair, at most `acceptance.screen_repair_rounds_per_batch` times per batch, then be quarantined and recorded. A test that fails the first time it runs MAY be rewritten once, only if it expects the same things. A test proved broken, and anything the harness could not run, MUST NOT be blamed on the code. Screen tests MUST NOT be run by any other pytest run of the project.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a page that meets the criterion, a passing screen test records a `screen` verification.
  - Given a page without the control the criterion names, repair receives a `SCREEN_ACCEPTANCE_GAP` diagnostic, and after the rounds the criterion is listed as failed.
  - Given a story whose planned client files do not exist and have not been asked for, no test is written.
  - Given a client build or browser failure, the criterion stays unverified and no diagnostic is produced.
  - Given screen tests in `tests/screen/`, the project's ordinary pytest run gives the same result as without them.

### FR-099: A Criterion Is the Same in the Specification and the Story Database
- **Description:** The story database MUST hold each acceptance criterion's title and its Given/When/Then steps as `SPEC_REQUIREMENTS.md` states them. Anything judging a criterion MUST read both. A change to a criterion MUST be made in the specification and reach the database from there. An automatic rewrite MUST keep the title of a criterion that has steps, MUST NOT drop a stated value, expected result or negation, and MUST be refused if the specification would not read back with the same stories and criteria. A quality-review rewrite MUST be made for a named finding and only on the criteria that finding names; a criterion that checks several outcomes of one action is atomic, and a criterion covering several scenarios MUST be reported as `split_ac`, which is advisory and never rewritten; the one exception to keeping expected results is a finding that the criterion disagrees with another story's, which may correct the expected result or an input value as the specification check does (FR-100). Differences between the two MUST be reported. (`harness/spec_criteria.py`)
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a reconciled specification, each criterion row holds the steps under its title.
  - Given a rewrite by the quality review, the specification and the row change together and the next reconcile keeps it.
  - Given a rewrite that drops `"invalid_sort"` or a Then-clause, both stay unchanged and the refusal is logged.
  - Given a quality finding, the rewrite is asked for with only the criteria the finding names, and a rewrite of another criterion is ignored.
  - Given a finding that a criterion disagrees with another story's, that story's criteria are shown read-only and the rewrite may correct the expected result or an input value; without such a citation it may not.
  - Given a finding the rewrite did not fix, it is logged as not addressed and is not marked remediated.
  - Given a finding that names only criteria remediation may not rewrite (`[NFR:]` copies) or criteria the story does not have, nothing is sent for it and it says why; the story's other criteria are not rewritten for it.
  - Given two findings that rewrite the same criterion, one rewrite is used (the cross-story one when only one is cross-story) and the other finding names the finding whose rewrite was used.
  - Given a `rewrite_ac` finding the pass did not take up (low severity, not fixable by a rewrite, remediation off), the review doc says why.
  - Given a database written before steps were stored, they are filled from the specification.
  - Given a constraint NFR embedded into functional stories (ADR-0004), each copy carries a scenario of the NFR's own block, title and steps, not the planner's wording.
- Given a policy criterion copied into several stories, each copy owes an API check and only one copy owes a screen check.
- Given a story and a policy with the same scenario title and different steps, each keeps its own.
- Given criteria the database holds and the specification does not state, or the reverse, they are reported.

### FR-100: The Specification Is Checked Before Anything Is Built From It (ADR-0017)
- **Description:** After the requirements are written or reused, and before architecture, every acceptance criterion MUST be worked through against the shared rules, and the statements of the specification checked against each other. Nothing may be changed on a finding that does not quote the specification or that a second, independent reading does not confirm. A wrong expected result MUST be corrected without changing the example or expecting less. When the fault is in the example's input instead (a value that breaks a rule, so the example cannot test what its title says), only that value MUST change, the expected result MUST be kept, and the same value MUST change the same way wherever an expected result repeats it; a correction MUST be accepted only when an independent reading finds it follows the rules and tests its title. Steps MUST be compared, and quotations found, without their list markers, and a correction MUST be written in the specification's own list style. Every call MUST start with the same system message holding the shared rules and the product specification, and a short primer call with that message MUST finish before the readings start, or `spec_check.cache_warmup_seconds` pass; a failed primer MUST NOT make the check incomplete. The reading of rule against rule MUST state for each row what each statement requires for one input and its own verdict; rows it found consistent, or whose two requirements are the same, MUST be dropped without a confirming call. It MUST state a row limit (`spec_check.max_findings`) and keep the complete rows of a reply cut off at the output limit while recording the check as incomplete. The limit MUST count only the rows left after those drops. Findings over that limit MUST be reported as not confirmed, apart from findings that were found and left unchanged, and MUST make the check incomplete so the next run reads the specification again. A reading that finds candidates MUST NOT make the check incomplete when its retry succeeds, and a primer still running when the readings are done MUST be waited for and its cost counted. A call that fails MUST be reported as not finished, never as not confirmed, and MUST leave the check incomplete; an unchanged specification whose check has not finished `spec_check.max_incomplete_runs` times in a row MUST NOT be read again until it changes. A correction MUST NOT change a field name, a word in a request path that names the route, a setting or an HTTP status, or describe more than one scenario; a one-line criterion MUST be corrected as one line stating no fewer values; a criterion whose title another criterion of the same story shares MUST NOT be rewritten. The check MUST also run after the requirements gate when the text changed there, and in the discovery flow before the human gate; `teane test` MUST NOT run it. A build from a specification not fully checked MUST say so at the end of the run. An input value an example changes MUST be changed whole (a decimal, a time, an id), not the request method, never merged with another value, and changed the same way everywhere it is repeated, except a number of one or two digits, which may recur by coincidence. An open contradiction already in the `Checked by hand` table MUST stay until a check settles it (a correction, a decision, or a second reading that finds it does not hold), its criterion is gone from its story or has changed since it was checked, or a statement it quotes is no longer in the specification. A contradiction between statements MUST be settled by a recorded assumption that removes no requirement, except with a reused architecture, where it is only reported. A criterion no build can verify, or a contradiction that cannot be settled, MUST be listed in the specification for checking by hand; the build MUST still implement it, MUST NOT write tests or spend repair on it, and MUST list it at the end of the run. An unsettled contradiction MUST make the run partial. The product specification MUST NOT be edited. A failure of the check MUST NOT stop the build. (`harness/spec_check.py`)
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given an example whose expected result a rule contradicts, the Then-clauses are corrected and the Given and When are unchanged.
  - Given an example that does not mention a value its expected result depends on, it is not treated as wrong.
  - Given a finding the second reading does not confirm, the specification is unchanged and the finding is recorded as not confirmed.
  - Given a usability criterion that needs people, it is listed as checked by hand and gets no acceptance scenario.
  - Given a criterion that needs a particular date, it is not listed for hand checking.
  - Given `--reuse-specs` and two contradicting rules, both are reported and neither is changed.
  - Given an unchanged specification already checked, no model call is made.
  - Given a "missing record returns not found" example whose id breaks the id format, the id is corrected and the expected 404 is kept.
  - Given a correction of the expected result that no longer tests what the title says, the input is corrected instead.
  - Given a contradictions reply cut off mid-row, its complete rows are acted on and the report is stamped incomplete.
  - Given any spec-check call, its first message is the same system message as every other call's.
  - Given steps written as `- Given …` bullets and a correction without the bullets, the correction is accepted and written with the bullets.
  - Given an input correction of `id=bc2` whose expected result names `DELETE …/bc2`, the correction must change both; one that leaves the Then line unchanged is refused.
  - Given a rules row whose own verdict is that both statements can hold, no confirming call is made for it.
  - Given readings to send, a primer with the same system message finishes before they start; a primer still running when the readings are done is stopped.
  - Given 26 rows the reading found consistent above one genuine contradiction and a limit of 1, the genuine one is confirmed.
  - Given findings over `spec_check.max_findings`, the report is stamped incomplete and names them under "Not checked".
  - Given an open contradiction in the table that a run's first reading does not raise again, it stays.
  - Given an input correction of `10.50` to `10.75`, a Then line still saying `10.50` is refused; one changing `DELETE` to `GET`, or two ids to one, is refused.
  - Given a second reading that gives no `fault` but finds the result follows the rules and the input does not test the title, the input is corrected.
  - Given a quotation of just the faulty input value from the criterion itself (`bc2`), the finding is kept.
  - Given a confirming call that fails, the finding is reported under "Not finished" and the report is stamped incomplete.
  - Given an unchanged specification whose check did not finish twice in a row, no model call is made and a warning names `spec_check.max_incomplete_runs`.
  - Given a correction that renames a field, a route segment or a flag, or that describes two scenarios, it is refused.
  - Given an open contradiction whose criterion has since been reworded, the row is dropped and the criterion is checked afresh.
  - Given a build whose requirements check did not finish, the end of the run warns "SPEC CHECK".

### FR-102: The Architecture Uses the Requirements' Names
- **Description:** Every error code and setting (UPPER_CASE) and every field and value (snake_case) that the requirements put between backticks MUST appear in the architecture under the same name. The architecture review MUST find the ones that do not by comparison (`harness/contract_check.py`), give them to the rewrite as contradictions, and ask for up to `node_throttle.spec_contract_rewrite_passes` further rewrites while any are missing. The architecture prompt MUST forbid inventing a rule the requirements do not state, require enumerated columns to store the value the API shows, static routes to be registered before parameterised ones, and every value taken from the caller or the device to name the field or setting that carries it. The documents MUST be reused only when `docs/.spec_source.json` says they were made from this product specification and these settings and that the stage finished.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a requirements document naming `DUPLICATE_ID` and `50_69` and an architecture that names neither, both are in the critique's contradictions and in the extra rewrite's prompt.
  - Given an extra rewrite that closes none of the differences (names or API contract, FR-104), it is not written.
  - Given `node_throttle.spec_contract_rewrite_passes` 0, no extra rewrite is made and the missing names are logged.
  - Given an architecture rewrite that replaces the file inventory or the `workspace_layout` block by prose, the unrevised architecture is kept.
  - Given a rewrite wrapped in a ```markdown fence, the fence is removed; given one with an id such as `STORY-001a`, it is not written.
  - Given a product specification edited since the documents were written, or a run that stopped before the architecture, a default `teane build` writes them again; with `--reuse-specs true` it warns and reuses them.
  - Given a specification with no story headings and stored stories, the reconcile leaves the stored stories and says why.
  - Given a missing-dependency finding naming a story that exists and closes no cycle, the dependency is declared.

### FR-103: Open Questions Are Answered Before the Specification Is Final
- **Description:** The questions a specification leaves open (the reviewer's questions for the author, the contradictions the specification check did not settle, lines marked TBD or open) MUST be answered, and the answers worked into the document, before anything is built from it.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given `--spec-discovery true`, a person is shown each question with a recommended answer and its basis; Enter accepts it, text replaces it, `/done` accepts the rest, `/suspend` (or closed or interrupted input) stops the run before code generation; the words without the slash are answers. This includes every contradiction between two rules the specification check confirms, and what a reused or rewritten architecture leaves open.
  - Given discovery is skipped (default), the harness answers each question from the product specification, the workspace and stack, or experience, preferring the simplest answer, and states each in the document's assumptions.
  - Given `--spec-discovery true` and nobody can be asked (no terminal, CI, auto-approve), the run exits before anything is reset or spent. Answers recorded in `HARNESS_HITL_FILE` count as asked; only entries of `"kind": "question"` answer a specification question, and a question none covers stops the run.
  - Given a run stopped at a question, the next run that reuses the specification applies what was answered and answers what was not.
  - Given a person answered a question before, their answer stands unless the product specification has changed since and decides it otherwise.
  - Given a contradiction that was answered and worked into the document, its `Checked by hand` row is removed.
  - Given a prompt answered in the dashboard, the harness receives what was chosen or typed there; an empty reply to a question takes its recommendation.
  - Every question, answer and who gave it is recorded in `docs/SPEC_QUESTIONS.md`. A later run adds to the record; a rebuild keeps what a person answered and offers it again.

### FR-101: The Requirements Reviewer Reads the Whole Product Specification Folder
- **Description:** When the doc reviewer critiques a generated requirements specification, it and the revise pass MUST be given the operator's product specification: every `.txt`, `.md` and `.pdf` file in `product_spec_dir`, read as the build reads it (`harness/spec_files.py`). The same reader MUST serve the drafting of specifications from existing code. The text given to the reviewer is cut at `node_throttle.spec_review_product_spec_chars` (default 16000), and a cut MUST be logged. The architecture review MUST NOT ask for requirements the architecture does not restate: it MUST ask only for behaviour of the requirements specification that no component, endpoint, data field, job or screen would own (`structural_gaps`); the controls, state, handlers and calls inside a component the architecture names are not gaps. Its rewrite MUST refer to that behaviour by story id rather than copy it, close each gap with the smallest addition and leave sections the critique does not name as they are; the size change MUST be logged. Where the architecture and a rule of the requirements disagree, the architecture MUST change; a disagreement inside the requirements (an example that breaks a stated rule) MUST be marked `REQUIREMENTS-INTERNAL` and the architecture MUST keep following the stated rule. The architecture review and its rewrite MUST read the requirements up to `node_throttle.spec_review_requirements_chars`, always with their assumptions and `Checked by hand` table. The requirements rewrite MUST correct an example, never a rule, and MUST NOT invent a decision; no rewrite may answer the reviewer's questions for the human author. A rewrite that loses an id, a section heading, a criterion title or a hand-check row, or shrinks below `node_throttle.spec_revise_min_size_ratio` of the original, MUST NOT be written. In the discovery flow each document MUST have its own review cycles, and the interview's answers MUST be added to the reviewed document, not replace it, and worked into it even when no review cycle is left. Restyling (emphasis, quotes, `&`, `STORY-1` for `STORY-001`) MUST NOT count as a loss. What the review lists as dropped MUST be checked against the document after its rewrite, judged by the product specification's words and not by what the review's item adds to them. What is still missing MUST be asked for again, up to `node_throttle.spec_dropped_restore_passes` times (default 1; 0 does not check), in a rewrite written only when fewer items are missing after it and nothing is lost; what is missing after that MUST be logged and recorded in `SPEC_REQUIREMENTS_REVIEW.md`, and MUST NOT stop the run. The check is a model's judgment and can miss. A planned Python file that no `import` statement can name (a keyword, a hyphen or a leading digit in a package or module name) MUST be renamed in both specifications, with no model call, unless it is already on disk; the requirements MUST be settled so before the architecture is written from them. Before stories are planned, and while the workspace holds no source, every file a story's `Module placement` names MUST be one the architecture's file inventory has: the only planned file of the same name replaces it, else it is removed. Both changes MUST be logged, and the prompt the build is given MUST carry them.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given a product specification that is a `.md` file, the requirements review prompt contains it.
  - Given `product_spec_dir` names another folder, that folder is read.
  - Given a specification longer than the limit, the prompt says it was cut and a warning names the config key.
  - Given a revised specification cut off at the model's output limit and `llm_dispatch.continue_on_length.planning` true, it is continued from its last complete line and the joined document is written.
  - Given a revised specification still incomplete (continuation off, exhausted or adding nothing), the unrevised specification is kept and a warning says the findings were not applied.
  - Given the architecture review, its prompt asks for `structural_gaps`, not `dropped_requirements`, and says screen wording the architecture does not restate is not a gap.
  - Given an architecture rewrite, it is told to name the story it serves by id and not to copy requirement text.
  - Given the architecture review, its prompt says a component's controls, state fields and handlers are never gaps, and that a requirements-internal disagreement is not the architecture's to settle.
  - Given an architecture rewrite, it is told never to change a rule to fit an example, and the log gives its size before and after.
  - Given a requirements rewrite that drops an assumption, a section, a criterion or a hand-check row, the unrevised specification is kept.
  - Given a critique with follow-up questions, neither rewrite prompt contains them.
  - Given two requirements listed as dropped and one still missing after the review's rewrite, only that one is asked for again, and the document is checked a second time.
  - Given a restoring rewrite that restores nothing, loses content or cannot be checked, it is not written and the review file lists what is missing.
  - Given specifications that plan `server/app/api/import.py`, both name `server/app/api/import_routes.py` and the URL `/api/v1/birthdays/import` is unchanged.
  - Given a story placed in `server/app/core/logging.py` and an inventory without that file, the placement no longer names it.
  - Given requirements longer than `spec_review_requirements_chars`, the architecture review still reads their assumptions and hand-check table.

---

## 3. System Scope

### In-Scope
- CLI interface with four primary targets (`build`, `patch`, `deploy`, `test` — FR-072) plus supporting subcommand families (`resume`, `chat`, `status`, `doctor`, `pre-flight`, `audit`, `purge`, `metrics`, `gh {issue, pr-create, pr-comment}`, `index {build, status, clear}`, `dashboard`/`web`, `cache clear`) and `--version`
- LangGraph-based agent graph: one `StateGraph` built by `build_graph()` with 39 nodes (41 vertices counting START and END), 16 fixed edges and 24 conditional-edge sources
- In-build acceptance verification (ADR-0006): per-story scenario generation, an authenticated in-process client fixture, sandbox run, triage and a birth check (FR-087, FR-088)
- A contain-then-verify repair loop (ADR-0010): blocker parking, a `run_tests` tool, a characterization unit tier, and reviewed test edits (FR-083 to FR-086)
- Multi-provider LLM gateway (DeepSeek, Anthropic, OpenAI, Ollama)
- A single canonical JSON configuration (`config/config.json`) with strict one-pass validation (unknown keys with suggestions, types, required fields, API-key presence)
- SEARCH/REPLACE patch application with AST-aware fallback
- Sandboxed build execution (Docker → unshare → bare, in auto-detect priority)
- Structured diagnostic parsing for Python, Java, TypeScript (React + Tailwind, Vite-built), and a generic fallback
- Cross-model speculative repair escalation (cheap → expensive)
- Human-in-the-loop interactive menu with 7 actions, pluggable transport (stdin / file / HTTP webhook)
- Zero-knowledge secret redaction before all API calls
- Git branch lifecycle management (stash, patch branch, commit, rollback)
- Exhaustive requirements + architecture discovery pipeline with structured Q&A loops (opt-in via `--spec-discovery true`)
- Pre-flight manifest → spec synthesis with interactive review
- SQLite checkpoint persistence with WAL mode, 30-day TTL GC, schema-version stamping, strict-deserialize pre-flight on resume, and message redaction on every aput / aput_writes
- Read-only session status inspector with timestamp and workspace display
- First-run healthcheck (`teane doctor`) covering the environment preconditions (about twenty checks), with the api-keys check matching the runtime resolution policy (env var OR `models["<key>"].api_key`)
- Cost-metrics aggregation (`teane metrics`) with human / JSON / Prometheus output, sliding-window burn rate, and projected exhaustion against `token_budget.hard_cap_usd`
- Per-session JSONL log file with `RotatingFileHandler` (10 MB × 5 backups by default), configurable via `logging.max_bytes` / `logging.backup_count`
- fcntl-based workspace lock (`.harness_session.lock`) preventing concurrent sessions on the same workspace; `--force-lock` for stale-lock recovery
- Pre-flight LLM-budget refusal (`BudgetTooLowError`), empty-response retry with `EmptyLLMResponseError` route-to-HITL short-circuit, and waiting for an overloaded provider
- Structured failure-event catalogue (`log_failure(name, **fields)`)
- Lint gate with auto-detected formatters per language (Python, Java, JS/TS, markdown, YAML, JSON, HTML, CSS)
- Multi-variant speculative compilation in parallel git worktrees
- Container deployment pipeline (harness-owned templates → locked dependencies → one image → disposable verification stack → promotion; no model involved, FR-095); starting the app is **opt-in via `--deploy-dev`**
- Change-request folder mode (`change_requests/*.{txt,md,pdf}` → monotonic CR-N IDs → marker propagation through specs / source / tests / commits → `applied/<session-id>/` archive with `manifest.json`) for incremental work against existing repos
- One-shot reverse-engineer of `SPEC_ARCHITECTURE.md` on first contact with a brownfield repo, gated by `change_requests.reverse_engineer_budget_usd` ($0.50 default)
- Interactive setup wizard on bare `teane run` (new-vs-resume → workspace → prompt → `--git` → `--new-build` → `--spec-discovery`)
- Per-question Enter-to-accept defaults during discovery
- Workspace git-awareness toggle (`--git true|false`, default `false`); when `false`, every git-aware step is a no-op so non-git workspaces still work
- Single kitchen-sink builder image (`harness/vendor/Dockerfile.builder`, Python + Java + Node — for the React/TS/Tailwind web build) shared by compiler / lintgate / test-generation nodes; per-command image dispatch retired; build command auto-wired from workspace markers (no `build_command` config key, no `--build-cmd` CLI flag)
- Per-stack Makefile skills (`harness/skills/makefile_python.md`, `makefile_java.md`, `makefile_node.md`) so the LLM emits a real `Makefile` for each supported stack
- Post-build security scanning (gitleaks + bandit/semgrep)
- Conversation memory cleanse for prefix-cache optimization
- Dependency graph impact analysis backed by tree-sitter grammars for the locked stack (Python, Java, JavaScript/TypeScript)
- Two-tier skills system (harness-level + project-level markdown conventions) with stack-aware filtering via `applies_to:` frontmatter
- Patcher symlink guard (`O_NOFOLLOW` + `os.path.islink`) and a conservative fallback allowlist when the source root cannot be auto-detected
- Discovery JSON trust guards: 1 MB byte-size cap + depth-10 recursion guard in `trust.validate_discovery_json`
- Sandbox network auto-enable gated by `sandbox.auto_enable_network_for_install` opt-in (default false)
- Hard cap on the discovery interview loop via `node_throttle.max_discovery_iterations` (default 10)
- GitHub Actions CI (currently disabled as `ci.yml.disabled`): pytest pack on Linux (Python 3.14, blocking) plus macOS + Windows (Python 3.14, advisory `continue-on-error`); separate `quality` job with `ruff check` blocking
- MIT `LICENSE` at repo root

### Out-of-Scope
- Interactive IDE plugin or VS Code extension
- Web-based dashboard or GUI (intentionally deferred per `docs/production-readiness-audit.md` T4.1 — out of scope for v1.x without user demand)
- Multi-user concurrent session management
- Cloud-hosted SaaS offering
- Non-Git version control systems (Mercurial, SVN)
- Guaranteed native Windows support (Windows + WSL2 is best-effort; the `unshare` backend and `fcntl` workspace lock are Linux-only). Windows is covered in CI as advisory (`continue-on-error`) to surface regressions but is not a blocking platform.
- Real-time streaming collaboration
- Built-in code review or PR management
- Training or fine-tuning of LLMs
- Example workspaces shipped in-tree (deferred per audit T3.1 — speculative without user feedback)

---

## 4. Technical Constraints

### Language and Runtime
- **Language:** Python 3.14+ (CI matrix: 3.14; floor raised for stdlib UUIDv7 — see pyproject.toml)
- **Async Model:** asyncio with `async/await` throughout
- **Type System:** TypedDict for LangGraph compatibility; no Pydantic dependency (removed — see `SPEC_ARCHITECTURE.md` §5.8).
- **Package Manager:** pip + pyproject.toml

### Key Dependencies (runtime)
| Package | Minimum Version | Purpose |
|---------|----------------|---------|
| langgraph | 0.4.0 | Stateful graph execution with checkpointing |
| langgraph-checkpoint-sqlite | 2.0.0 | SQLite persistence backend |
| aiofiles | 24.0.0 | Async file I/O |
| tree-sitter | 0.23.0 | AST-aware code manipulation |
| tree-sitter-language-pack | 1.8.0 | Bundled grammars for the locked stack (Python / Java / JS / TS / TSX). |
| httpx | 0.28.0 | Async HTTP client for LLM API calls |
| pyyaml | 6.0 | Loads the operator-editable security autofix rule table |
| pypdf | 4.0.0 | Reads `.pdf` files in `product_spec/` and `change_requests/` |
| typing-extensions | 4.12.0 | TypedDict and type hint backports |

### Key Dependencies (dev / test)
| Package | Minimum Version | Purpose |
|---------|----------------|---------|
| pytest | 8.0.0 | Test runner |
| pytest-asyncio | 0.24.0 | `@pytest.mark.asyncio` support |
| pytest-cov | 5.0.0 | Coverage reporting (visibility only; no CI gate on the number) |
| ruff | 0.8.0 | Lint + format |
| mypy | 1.13.0 | Strict type checking |
| pre-commit | 3.7.0 | Local commit gate |
| msgpack | 1.0.0 | Required by the storage GC regression test (not a runtime dep — runtime code falls back to JSON if absent). |

### Platform Requirements
- **OS:** Linux is the blocking CI target (Python 3.14). macOS and Windows (both Python 3.14) are covered as advisory `continue-on-error` jobs in the matrix — regressions surface but do not block merge. The `unshare` backend and fcntl-based workspace lock are Linux-only.
- **Sandbox backend:** Docker daemon, or Linux user-namespace support (`unshare --user`), or `HARNESS_ALLOW_UNSAFE_SANDBOX=true` opt-in for the bare backend.
- **Disk:** ~10MB for checkpoint database per 30-day window; up to ~50MB per session for rotated JSONL logs (10 MB live × 5 backups, default).
- **Network:** Outbound HTTPS required for LLM API calls (unless `force_local_only` + Ollama).

### Performance Targets
- CLI startup (config discovery): < 100ms
- Checkpoint read (single session): < 50ms
- Build sandbox startup (unshare): < 500ms
- Build sandbox startup (Docker): < 2s
- LLM dispatch with retry: < 30s per call (exponential backoff with jitter)

### Security Requirements
- No secrets in outbound API calls (pre-transmission redaction)
- No secrets in checkpoints database — the `messages` channel is scrubbed through `harness.redactor` on every `aput` / `aput_writes` (opt-out via `persistence.redact_messages: false`)
- Sandbox network isolation by default (no outbound network unless `--allow-network`); auto-enable on detected pip/npm install is gated behind `sandbox.auto_enable_network_for_install` opt-in (default false)
- Process-wide `CommandValidator` enforced by every `SandboxExecutor` (set in `cmd_run` / `cmd_resume`)
- Patcher refuses writes to symlinks (`O_NOFOLLOW` + `os.path.islink`); falls back to a conservative allowlist when the source root cannot be auto-detected
- Discovery JSON parser refuses payloads > 1 MB or depth > 10 to bound trust-boundary input
- PGID-based process group termination on timeout (no orphaned child processes)
- Single-writer workspace lock prevents concurrent sessions from clobbering each other
- Git rollback on session abandonment (no unrecoverable workspace corruption)
- `teane purge --session-id` removes both checkpoint rows AND the per-session JSONL transcripts for GDPR-style deletion requests

---

## 5. Explicit Edge Cases

### Error States
- **LLM API unreachable:** Exponential backoff with jitter (3 retries). Gateway logs failure and returns error to calling node. Graph routes to HITL if all retries fail.
- **Manifest file empty:** `synthesize_requirements()` raises `RuntimeError("Manifest file is empty.")`.
- **Workspace path does not exist:** CLI exits with code 1 before any graph execution.
- **No checkpointer configured:** Graph runs ephemerally with `MemorySaver`; no crash recovery.
- **Config JSON malformed:** Error logged with exact file path; harness refuses to proceed.
- **Config key typo (top-level or nested):** WARNING logged with fuzzy-match suggestion (FR-030); the entry is ignored and the harness continues.
- **Build command not found:** Sandbox returns exit code 127; parsed as a generic diagnostic.
- **Sandbox auto-detect fails entirely:** Raises `RuntimeError` and emits `sandbox_start_failed` event; falls back to bare only when `HARNESS_ALLOW_UNSAFE_SANDBOX=true` is set.
- **Token budget exhausted:** Gateway raises `RuntimeError` and emits `token_budget_exhausted` event.
- **Pre-flight budget too low for next call:** Gateway raises `BudgetTooLowError` without contacting the provider; emits a WARNING.
- **LLM returns empty content:** Gateway retries up to 2x; on exhaustion raises `EmptyLLMResponseError` and emits `llm_empty_response`. `repair_node` sets `llm_silent=True`; the graph short-circuits to HITL.
- **Provider overloaded (HTTP 429/5xx after retries):** the gateway waits for it, then suspends the session (FR-037).
- **Workspace lock held by another session:** `cmd_run` exits 1 with a "lock held by PID X" message unless `--force-lock` is passed.
- **Checkpoint corrupted:** `cmd_resume` raises `CheckpointCorruptedError`; the operator is offered fresh-start / restore-backup / purge-session options.
- **Checkpoint schema mismatch:** `cmd_resume` raises `CheckpointSchemaMismatchError` and refuses to load if the stamped `_harness_schema_version` is higher than `CHECKPOINT_SCHEMA_VERSION`. Legacy (unstamped, pre-P2.4) checkpoints warn-and-allow.
- **Patcher write target is a symlink:** Refused with a WARNING; symlink target is left intact.
- **Discovery JSON > 1 MB or depth > 10:** `validate_discovery_json` returns an error without parsing or after a depth walk; the response is rejected.
- **Discovery loop hits `max_discovery_iterations`:** Route short-circuits to `write_spec_node` with a WARNING; no further questions are issued.
- **Auto-network detection fires but opt-in is off:** Sandbox does NOT enable network; logs a WARNING pointing at `sandbox.auto_enable_network_for_install`.
- **Log file grows past `logging.max_bytes`:** `RotatingFileHandler` rolls the live file to `.1`, shifting older backups; oldest is dropped at `logging.backup_count`.
- **HITL abandon chosen:** `_attempt_git_rollback()` runs and `hitl_gate_blocked` event is emitted.
- **gitleaks not installed:** Security scan falls back to Python regex-based secret scanner.
- **msgpack module missing:** `_deserialize_checkpoint_blob()` falls back to JSON text decoding for legacy rows.
- **`teane doctor` failure:** Non-zero exit with a one-line summary listing failed checks; warnings (e.g. only-Ollama routing) do not block exit 0.
- **`teane metrics` with no logs:** `--all` exits 1; `--session-id <id>` against a missing session exits 1 so cron detects regression.
- **`change_requests/` folder empty under `--new-build false`:** CLI exits 1 with a clear error telling the operator to add at least one spec file (`.txt`, `.md`, or `.pdf`); there is no implicit "use the prior product_spec" fallback.
- **Change-request ID collision with archive:** A filename `CR-<N>-<rest>.{txt,md,pdf}` whose `N` clashes with an existing `change_requests/applied/**/CR-<N>-*` aborts the session so the operator can rename and retry.
- **Both `-p "..."` and a populated `change_requests/` folder supplied:** The folder wins and the seed prompt is dropped with a WARNING log line; the folder is the single source of truth.
- **Bare `teane run` with no flags:** Drops the operator into the setup wizard; supplying any of `-r`, `-p`, or `--manifest` bypasses the wizard.
- **`--deploy-dev` not set + clean security scan:** Graph ends at the security-scan boundary; no Dockerfile / compose / `docker compose up` is produced. A `[cli] Code generated at <path>. Deployment phase skipped.` line is logged.
- **`--git false` + HITL abandon:** No git rollback is attempted; the workspace is left as the LLM left it (matches the operator's stated intent of running outside git).
- **MCP server command rejected by allowlist:** Pool start logs the rejection and skips the server; the rest of the pool continues. The `teane doctor` check for that server reports `fail` with the rejection reason.
- **MCP server start times out:** Server is skipped from the pool; its tools are absent from `SkillRegistry`. The LLM emitting `<<<MCP_CALL server=<name> ...>>>` sees a "server not registered" tool result.
- **Filesystem MCP server attempted with `allow_local_filesystem_servers=false`:** Pool start raises `ValueError`; the dashboard/doctor surface the gating reason.
- **Prompt cache prefix drift detected:** Warning logged + `cache_prefix_drift` event emitted; dispatch continues normally with the cache miss.
- **Anthropic API rejects the cache_control payload shape:** Operator can flip `llm_dispatch.prompt_cache_enabled=false` to revert to the legacy string-form system payload as a single-flag rollback.
- **Web tool URL fails SSRF guard:** Tool returns `{"error": "url rejected: ..."}` instead of fetching; the LLM sees the error message in its tool-result message.
- **Web tool content-type not in allowlist:** Tool returns `{"error": "content-type ... not in allowlist"}` without the body.
- **`gh` CLI not on PATH for `teane gh` subcommands:** Subcommand exits 1 with the install hint pointing at `https://cli.github.com/`.
- **User skill file raises at import time:** Loader logs the file path + exception and continues with the next file; the registry shows the skills from successful imports only.
- **Repo index built with one backend, queried with another:** Query loads the backend named in `repo_meta.backend` regardless of the live config; mismatched configs silently use the persisted backend.
- **Repo index never built but `repo_index.enabled=true`:** Planner injection no-ops cleanly; no warning beyond a debug log.
- **Per-repo memory file unreadable (permissions):** Read returns empty string; write silently fails with a warning log. Session continues without the memory block.
- **`teane chat` budget exhausted mid-session:** REPL prints "budget exhausted (use /budget to confirm)" and refuses further dispatches. Operator types `/exit` to leave.
- **`teane chat` `/apply` against an assistant message with no patch blocks:** Reports "no patch blocks detected in the last reply"; no files touched.
- **Speculative trigger not met:** `speculate_node` logs the reason (`patching_count=X > 1` or `repair_count=X < threshold`) and falls through to the standard flow.
- **Speculative cost_strategy=cheap_first_sequential with one cheap variant succeeding:** Subsequent variants are NOT dispatched (true cost savings); the registry reports `variant_results` for only the dispatched ones.
- **Speculative legacy config (no new strategy keys):** `_upgrade_legacy_config` injects the legacy-compatible defaults with a one-time `WARNING: legacy config detected` log line.
- **Fan-out shared budget exhausted mid-batch:** Subsequent agents return `AgentResult.success=False` with `error="shared budget exhausted ..."`; in-flight agents complete normally.
- **Schedule daemon: due job in-flight from previous tick:** Job is skipped this tick (no double-fire); next tick after exit re-evaluates.
- **Schedule daemon: one-shot web job consumed:** Row's `consumed_at` is set; the row remains in `web_oneshot_jobs` for audit but is never picked up again.
- **Dashboard write request without `X-CSRF-Token`:** Server returns 403 with `csrf token mismatch`. The form action retries after a fresh GET re-issues the cookie.
- **Dashboard `token_env` names an empty env var:** `resolve_expected_token` raises `RuntimeError`; subcommand exits 2.
- **Dashboard HITL webhook held longer than 600s:** Server returns 504 to the harness; the harness's HttpChannel raises and the gate falls through to the local StdinChannel fallback (or the next configured channel).
- **Dashboard config save fails strict validation:** Disk file untouched; form re-renders with per-field error messages from `validate_config_strict`.

### Boundary Conditions
- **Max repair iterations:** 3 (hardcoded in `route_after_compiler`)
- **Max security fix attempts:** 2 (hardcoded in `route_after_security_scan`)
- **Max discovery iterations:** 10 (default; `node_throttle.max_discovery_iterations`, clamped to `[1, 30]`)
- **Default budget cap:** $2.00 USD
- **Sandbox timeout:** 300 seconds (configurable via `sandbox.timeout_seconds`)
- **Checkpoint TTL:** 30 days (configurable via `persistence.ttl_days`)
- **Checkpoint schema version:** `CHECKPOINT_SCHEMA_VERSION = 1` (current); minimum resumable: 1
- **Log file rotation:** 10 MB live size, 5 backups (default; `logging.max_bytes` / `logging.backup_count`; `0` disables rotation)
- **Discovery JSON byte cap:** 1 MB (`_MAX_DISCOVERY_BYTES`)
- **Discovery JSON depth cap:** 10 (`_MAX_DISCOVERY_DEPTH`)
- **Empty-LLM-response retry budget:** 2 extra retries after the transport-retry loop
- **Pre-flight budget approach WARNING threshold:** within 20% of remaining cap
- **Burn-rate window for `teane metrics`:** 10 minutes (default; `metrics.burn_rate_window_minutes`, clamped to `[1, 1440]`)
- **Default metrics output dir:** `~/.harness/metrics/` (`metrics.metrics_dir`)
- **Max files per directory in tree snapshot:** 50
- **Max directory depth in tree snapshot:** 4
- **Max skills file chars:** 8000 (harness) / 3000 (project) — harness cap raised from 4 KB so cross-cutting skills (`makefile_python.md` with the coverage gate, `unit_tests_*.md`) fit without truncation; matches the style-guide cap
- **Max style_guides file chars:** 8192 (focused) / 24576 (composite) — focused cap raised from 4 KB to give cross-cutting rules (datetime, path handling, package init, concurrency) room to sit alongside the base language guide
- **Coverage gate (generated apps):** operator-configurable via `coverage.min_pct` (int 0-100, default 70) and `coverage.enforce` (bool, default true) in `config.json`; injected into shipped skill markdown at prompt-build time via `{{coverage.*}}` substitution markers
- **Repair-history prune threshold:** 4 rounds (`DEFAULT_PRUNE_AFTER_ROUND=3` in `harness/repair_context.py`) — from round 4 onward, `repair_node` keeps only `messages[0:2]` + last 6 turns
- **Repair-history tail size:** 6 messages (`DEFAULT_KEEP_TAIL=6` in `harness/repair_context.py`)
- **HITL raw build output display:** Last 2000 characters
- **Repair prompt raw output fallback:** Last 2000 characters
- **Token budget context window threshold:** 85% (truncation trigger)
- **Disk log buffer max size:** 500MB
- **Default `--deploy-dev`:** false (deployment phase opt-in)
- **Default `--spec-discovery`:** false (requirements + architecture interviews opt-in)
- **Default `--git`:** false (GitGuardian opt-in)
- **Default `--new-build`:** false (steady-state)
- **Default `--hitl-requirement` / `--hitl-architecture` / `--hitl-repair` / `--hitl-deployment` / `--hitl-layout-divergence`:** resolved as CLI flag (when explicitly passed) > `config.json`'s `hitl.*` block > `true` (gates prompt unless the operator opts out at either tier). Auto-approve fallbacks (CI=true, HARNESS_AUTO_APPROVE=true, non-TTY stdin) still override on top — those force auto-approve regardless of the resolved value.
- **Default `--allow-network`:** true (sandbox has network unless `--allow-network false`)
- **Reverse-engineer architecture budget cap:** $0.50 USD (`change_requests.reverse_engineer_budget_usd`)
- **Change-request file scan:** `change_requests/` top-level spec files (`.txt`, `.md`, `.pdf`); `applied/` archive subdirectory is skipped
- **MCP tool-call timeout:** 30s (default; `mcp.tool_call_timeout_seconds`)
- **MCP result payload cap:** 200 KB (default; `mcp.result_max_bytes`)
- **Web tools per-fetch byte cap:** 200 KB (default; `web_tools.max_bytes`)
- **Web tools per-dispatch tool-loop cap:** 3 rounds (default; `web_tools.tool_call_cap_per_dispatch`)
- **Repo memory file cap:** 100 KB total (default; `memory.max_bytes`); 8 KB injected to planner (default; `memory.inject_max_bytes`)
- **Repo index chunk window:** 200 lines with 20-line overlap (default; `repo_index.chunk_lines`, `repo_index.chunk_overlap`)
- **Repo index top-K:** 5 chunks (default; `repo_index.top_k`); 4 KB injection cap (default; `repo_index.inject_max_bytes`)
- **Fan-out concurrency cap:** 8 agents (default; `max_concurrency` arg to `run_parallel_agents`)
- **Schedule daemon tick interval:** 60s (default; `schedule.tick_seconds`)
- **Schedule daemon command allowlist:** Built-in `harness` binary path; operators can override via `schedule.harness_binary`
- **Dashboard default bind:** `127.0.0.1:8729` (default; `dashboard.host`, `dashboard.port`)
- **Dashboard sessions enumeration cap:** 200 sessions (default; `dashboard.sessions_max`)
- **Dashboard HITL webhook hold timeout:** 600 s (operator UI must answer within 10 minutes or the harness's HttpChannel sees a 504)
- **Speculative trigger threshold:** 2 repair failures (default; `speculative.n_repair_failures_threshold`)
- **Speculative voting judges:** 3 (default; `speculative.voting.n_judges`); judge role: `code_reviewer` (default)

### Recovery Scenarios
- **Process killed mid-graph:** Next `teane run` loads from latest checkpoint; LangGraph replays from the boundary.
- **Network timeout during LLM call:** Gateway retries with exponential backoff + jitter (up to 3 attempts), then treats it as an infrastructure failure (FR-091).
- **Build timeout in sandbox:** PGID-based `kill(-pgid, SIGKILL)` → `SIGTERM` escalation after 5s.
- **Single corrupted session:** `teane purge --session-id <id>` removes only that thread's checkpoints AND its JSONL log + rotated backups; other sessions are unaffected.
- **Corrupted checkpoint DB across the board:** `teane purge --all` wipes and recreates; sessions are lost but the workspace is untouched.
- **Stale workspace lock from a crashed prior session:** `teane run -w <ws> -p '...' --force-lock` releases the stale lock and acquires a fresh one (operator confirms the prior PID is gone). See `docs/RUNBOOK.md` § 4.
- **Git stash conflict:** `git stash pop` may fail if stash conflicts; harness logs warning and continues (working tree is in the patch branch state).
- **Self-serve recovery playbooks:** `docs/RUNBOOK.md` covers the top-five operator failure modes (checkpoint corrupted, budget exhausted mid-session, sandbox can't start, workspace lock refused, persistent LLM silence) with symptom / diagnostic / fix recipes.

---

## 6. Non-Functional Requirements

### Reliability
- Checkpoint after every node transition (crash-safe within one graph step)
- WAL mode SQLite tolerates unexpected process termination
- All LLM calls wrapped in try/except with graceful degradation
- GitGuardian ensures workspace is never left in a corrupted state

### Scalability
- Single-user CLI tool (no multi-tenancy requirements)
- Checkpoint DB scales to thousands of sessions without performance degradation (SQLite with indexes)
- Disk-buffered log streaming keeps RAM constant regardless of build output size

### Observability
- Structured Python logging with timestamps, levels, and module names
- All LLM calls logged with token counts and cost
- All file writes logged with path and byte count
- Session introspection via `teane status` without graph execution
- Build output captured in full (stdout + stderr) via disk log streamer

### Maintainability
- TypedDict schemas for compile-time type safety across nodes (Pydantic was evaluated and removed — see `SPEC_ARCHITECTURE.md` §5.8)
- All nodes are isolated async functions with explicit state → state contracts
- Gateway providers implement a common interface for easy addition of new providers
- Diagnostic parsers are registered via a plugin registry (parser_registry.py)
- Skills are registered via a singleton SkillRegistry for extensibility
- Configuration is externalized to JSON files (no hardcoded model names or API keys in source)

### FR-104: The Code and the Tests Are Written to One API Contract (ADR-0018)
- **Description:** The architecture of an application with an HTTP API MUST carry one machine-read contract block giving each endpoint's types, statuses, error codes and an example. The requirements' criteria MUST be checked against it before any code, differences given to the architecture rewrite, and what is left reported in `docs/API_CONTRACT_CHECK.md`. The acceptance-test writer MUST receive the whole block.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given a criterion expecting a status the endpoint does not list, it is reported.
  - Given a criterion using `missing-id` where the id is a uuid and not expecting it to be rejected, it is reported and the architecture is not asked to change.
  - Given a rewrite that opens a declared type to any text, it is not written.
  - Given a rewrite that replaces the block by prose, the unrevised architecture is kept.
  - Given stories that give one endpoint different response keys, or a success body of several lists with no `notes`, it is reported and the architecture rewrite is asked to settle it.
  - Given a `teane patch` run has written code, the acceptance-test writer is no longer given the block.
  - Given a workspace with code and an architecture without a block, none is asked for.

### FR-105: Nothing Is Required That the Product Notes Do Not Call For (ADR-0018)
- **Description:** Requirements synthesis and review MUST NOT add a feature, protection or non-functional requirement the product notes do not call for; what was deliberately left out is stated.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given notes that ask for no sign-in, the instructions forbid adding authentication.

### FR-106: A New Build Starts From an App That Builds and Starts (ADR-0018)
- **Description:** Before a new build of the supported shape writes its first code, the harness MUST write an empty application, install, start and build it, and report a failure as not the stories' fault without stopping. Its empty entry files MUST count as unwritten until changed.
- **Priority:** Should Have
- **Acceptance Criteria:**
  - Given components exist while `App.tsx` is unchanged, the frontend build gate fails.
  - Given an unchanged shell file, `CREATE_FILE` replaces it.
  - Given a batch that wrote nothing, the shell's files do not make it look delivered.
  - Given a story that plans only files the harness owns, it is not judged unwritten.
  - Given a `.gitignore` that covers `.teane/`, the run's changes are still committed.
  - Given a build that ends with `main.py` or `App.tsx` unchanged, the run is partial.
  - Given a workspace that already has server code, no server shell is written.

### FR-107: The Application Is Specified and Built in Layers (ADR-0019)
- **Description:** The requirements MUST be laid out foundation first, then interface, then experience, and the build MUST follow that order: the foundation as an epic of its own, each other feature declaring one layer, each story built after the layers beneath it, each layer tested for what it adds. A product has the layers its notes call for.
- **Priority:** Must Have
- **Acceptance Criteria:**
  - Given requirements with a feature that has no layer, or a generated document with none, the run stops before stories are planned and names them.
  - Given an experience story that writes an endpoint contract or asserts an HTTP status, an endpoint with two owners, or a missing `Uses` line, it is reported in `docs/LAYERING_CHECK.md` and the build goes on.
  - Given a rewrite that closes none of the findings, loses a story, feature or criterion, or leaves more findings, it is not written.
  - Given features in any order, they are stored foundation first, and a story waits for every story of the layers beneath it; a planner dependency from a lower layer to a higher one is dropped.
  - Given a foundation batch, it holds at most `agile_defaults.foundation_batch_size` stories.
  - Given a blocked foundation story, the run stops at the batch's seal, names the story and how many stories were waiting, and exits incomplete.
  - Given a story, its prompts say its layer and list the files already built, and tell it to edit a file rather than write a second copy.
  - Given a foundation criterion, no acceptance scenario is written and it is recorded as covered by unit tests; given a criterion of an interface or foundation story, no screen check is required, and every criterion of an experience story has one when the app has screens.
  - Given a foundation story whose criteria no acceptance test covers, the traceability report, the build banner, `teane audit`, the dashboard and `teane test` list them under "covered by unit tests only", leave them out of the untested list and of the coverage figure, and `teane test` does not exit partial because of them; given an interface or experience criterion with no test, it is still untested.
  - Given requirements written before layers, a default reuse regenerates them.
  - Given an application with no screen, no experience story is required.
