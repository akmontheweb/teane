# Teane — Architecture Specification

*Synced with the code on 2026-11-29 (commit `9bcf2d8`): module tree (all 104 `harness/` modules and the shipped asset directories), graph topology (39 nodes), data model, configuration and environment. Companion to `SPEC_REQUIREMENTS.md`.*

> **Terminology note (FR-072):** the legacy `teane run` verb is split into
> `build` / `patch` / `deploy` / `test` (see §5.60). Older decision texts
> that mention `teane run` describe the shared engine those targets invoke.

---

## 1. System Context (C4 Level 1)

Teane sits between the developer and their codebase, acting as an autonomous engineering agent. It accepts natural language prompts, generates code patches, verifies them via sandboxed builds, and applies them to the workspace — all under budget and security guardrails.

```
┌──────────────┐     ┌─────────────────────────────────────┐     ┌──────────────┐
│              │     │                                     │     │              │
│  Developer   │────▶│                Teane                │────▶│   Git Repo   │
│  (CLI/IDE)   │     │  (LangGraph Agent + Sandbox)        │     │  (Workspace) │
│              │◀────│                                     │◀────│              │
└──────────────┘     └──────────────┬──────────────────────┘     └──────────────┘
                                    │
                    ┌───────────────┼───────────────┐
                    │               │               │
                    ▼               ▼               ▼
             ┌──────────┐   ┌──────────┐   ┌──────────────┐
             │ DeepSeek │   │ Anthropic│   │ Ollama (Local)│
             │   API    │   │ (Claude) │   │              │
             └──────────┘   └──────────┘   └──────────────┘
                    │               │               │
                    ▼               ▼               ▼
             ┌─────────────────────────────────────────┐
             │          LLM Gateway (harness/gateway)   │
             │  - Model routing by NodeRole             │
             │  - Budget enforcement                    │
             │  - Secret redaction before transit        │
             │  - Context window guardrail              │
             │  - Exponential backoff + jitter          │
             └─────────────────────────────────────────┘
```

**External Systems:**
- **DeepSeek API** — Primary cheap model for patching (OpenAI-compatible `/v1/chat/completions`)
- **Anthropic API** — Reasoning/fallback model for repair escalation (`/v1/messages`)
- **OpenAI API** — Optional provider (`/v1/chat/completions`)
- **Ollama** — Local inference server, used only when `force_local_only` is set

---

## 2. Container Diagram (C4 Level 2)

The harness is a single-process Python application with these deployable/service boundaries:

```
┌────────────────────────────────────────────────────────────────────┐
│                       HARNESS CLI PROCESS                          │
│                                                                    │
│  ┌───────────────────┐  ┌──────────────────┐  ┌────────────────┐  │
│  │   CLI Layer        │  │  Persistence      │  │  Git Lifecycle │  │
│  │  (harness/cli.py)  │  │  (harness/storage)│  │  (harness/     │  │
│  │                    │  │                   │  │   security.py) │  │
│  │  - Argparse        │  │  - AsyncSqliteSaver│  │                │  │
│  │  - Config discovery│  │  - Checkpoint CRUD │  │  - Patch branch│  │
│  │  - HITL menus      │  │  - 30-day TTL GC  │  │  - Stash/dirty │  │
│  │  - Subcommand routing│ │  - Status inspector│  │  - Commit/     │  │
│  └─────────┬─────────┘  └────────┬─────────┘  │    rollback    │  │
│            │                     │             └────────────────┘  │
│            ▼                     ▼                                 │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                    LangGraph Runtime                         │   │
│  │                   (harness/graph.py)                         │   │
│  │                                                              │   │
│  │  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐ │   │
│  │  │ Planning │──▶│ Patching │──▶│  Lint    │──▶│ Compiler │ │   │
│  │  │   Node   │   │   Node   │   │  Gate    │   │   Node   │ │   │
│  │  └──────────┘   └──────────┘   └──────────┘   └────┬─────┘ │   │
│  │                                                     │       │   │
│  │                              ┌──────────────────────┼───┐   │   │
│  │                              │    exit 0?           │   │   │   │
│  │                              │  yes         no      │   │   │   │
│  │                              ▼              ▼       │   │   │   │
│  │                       ┌──────────┐   ┌──────────┐  │   │   │
│  │                       │ Security │   │  Repair  │  │   │   │
│  │                       │   Scan   │   │   Node   │  │   │   │
│  │                       └────┬─────┘   └────┬─────┘  │   │   │
│  │                            │              │         │   │   │
│  │                            ▼              ▼         │   │   │
│  │                       ┌──────────┐   ┌──────────┐  │   │   │
│  │                       │ Deploy   │   │   HITL   │  │   │   │
│  │                       │   Node   │   │   Node   │  │   │   │
│  │                       └────┬─────┘   └──────────┘  │   │   │
│  │                            │                        │   │   │
│  │                            ▼                        │   │   │
│  │                         [END]                       │   │   │
│  └─────────────────────────────────────────────────────┘   │   │
│                                                              │   │
│  ┌──────────────────────────────────────────────────────────┐│   │
│  │              Discovery Pipeline (Three-Phase)             ││   │
│  │  requirements → interview → write_spec → gatekeeper →     ││   │
│  │  architecture → interview → write_spec → gatekeeper →     ││   │
│  │  deployment → interview → write_spec → gatekeeper → END   ││   │
│  └──────────────────────────────────────────────────────────┘│   │
└────────────────────────────────────────────────────────────────────┘
```

---

## 3. Component Diagram (C4 Level 3)

### 3.1 Module Decomposition

```
harness/
├── __init__.py           # Package init, version, __all__
├── cli.py                # CLI entry, argparse tree and routing (build / patch / deploy / test / resume / status / doctor /
│                         # pre-flight / audit / purge / metrics / web / chat / index / gh / cache), HITL menus, config loading + strict validation, discovery interview loop, spec synthesis, doctor healthchecks
│   ├── _get_harness_version()   # importlib.metadata lookup feeding --version / -v
│   ├── _acquire_workspace_lock()# fcntl single-writer lock (FR-038); --force-lock override
│   ├── discover_config()        # Load + strictly validate the single canonical config/config.json (a workspace .harness_config.json is ignored with a one-shot INFO)
│   ├── cmd_run (shared body) / cmd_resume / cmd_status / cmd_purge / cmd_metrics
│   ├── cmd_doctor()             # Doctor healthchecks via collect_doctor_results (config first; the rest are skipped when config fails) (FR-025)
│   ├── _doctor_check_git / global_config / api_keys / sandbox / checkpoint_db / config
│   ├── _ping_provider_live()    # 1-token chat call per provider (PASS only after auth confirmed)
│   ├── human_gatekeeper_node()  # Three-phase HITL gatekeeper
│   ├── hitl_menu_loop()         # 7-action HITL menu: [v/r/e/m/b/s/q]; headless prints no menu (§5.114)
│   ├── _headless_gate_report()  # The same facts as one log record
│   ├── _emit_output()           # Routes machine-readable metrics to file / stdout
│   ├── _archive_consumed_change_requests()  # Move consumed CR-*.txt into applied/<sid>/ + manifest.json (FR-045)
│   ├── _make_git_guardian()     # Returns no-op stub when --git false (FR-049)
│   ├── ConfigError / load_raw_config()   # Canonical config/config.json loader (no validation; used by the wizard before strict validation)
│   ├── validate_config_strict()  # One-pass consolidated ConfigError: unknown keys (difflib hints), types, required fields, routing keys, API-key env vars
│   ├── find_missing_api_keys()   # {env_var: [model_keys]} for models referenced by model_routing
│   ├── resolve_build_command() / resolve_core_languages()  # Auto-wire build command from workspace; core_languages block
│   ├── build_parser() / main()   # argparse tree and console-script entry (dispatch → cmd_*)
│   ├── cmd_build / cmd_patch / cmd_deploy / cmd_test  # Entry points; the first three pin args.flow/new_build and delegate to cmd_run (greenfield wipe / brownfield reconcile / deploy), cmd_test does not (§5.125)
│   ├── cmd_pre_flight()          # `teane pre-flight` — static checklist (human or JSON), exit 1 on FAIL rows
│   ├── cmd_audit()               # `teane audit` — standalone v5 traceability audit
│   ├── cmd_cache_clear()         # `teane cache clear`
│   ├── cmd_chat()                # `teane chat` REPL launcher (see chat.py)
│   ├── cmd_web_start / cmd_web_stop  # `teane web start|stop` (single-instance marker ~/.harness/web.lock)
│   ├── cmd_learned / _report_repeats  # `teane learned`; repeated errors at the end of a run (learned_fixes)
│   ├── cmd_index_build / cmd_index_status / cmd_index_clear  # `teane index ...` (repo_index)
│   ├── cmd_gh_issue / cmd_gh_pr_create / cmd_gh_pr_comment   # `teane gh ...` (github_integration)
│   ├── DoctorResult / collect_doctor_results()  # Shared doctor check list (config, git, dependencies, product spec, api keys live, tree-sitter, sandbox, checkpoint db, patcher mode, sandbox image, ollama, external tools, LSP, MCP, config paths, env placeholders)
│   ├── render_doctor_human() / render_doctor_json()  # Doctor renderers (terminal / machine-readable)
│   ├── discovery_interview_loop()  # Sequential Q&A node for requirements / architecture / deployment discovery
│   ├── synthesize_requirements() / synthesize_architecture() / synthesize_installation()  # Manifest → SPEC_REQUIREMENTS / SPEC_ARCHITECTURE / INSTALLATION.md
│   └── _perform_new_build_reset()  # `--new-build true` hard workspace reset
│   └── interactive_review_loop()# Pre-flight manifest review
├── wizard.py             # Interactive setup wizard for a bare `teane build|patch|deploy` with no --workspace/--prompt (FR-047)
│   ├── run_setup_wizard()       # Top-level: new vs resume → API-key check → workspace → prompt → --git → --spec-discovery → summary/confirm (--new-build is derived: build resets, patch/deploy do not)
│   ├── _ask_session_mode()      # First fork: new session vs resume (`q` quits)
│   ├── _ask_session_id() / _list_recent_sessions_sync()  # Numbered recent-session picker (or typed id) for resume; sync SELECT mirror of storage.list_all_sessions
│   ├── _check_and_prompt_api_keys()  # getpass prompts for missing {PROVIDER}_API_KEY (never echoed)
│   ├── _ask_workspace / _ask_prompt / _ask_git / _ask_discover  # HitlChannel prompts
│   └── _print_summary()         # Summary + y/n/q confirm loop
├── gateway.py            # Model-agnostic LLM Gateway
│   ├── GatewayConfig     # Runtime config dataclass (incl. max_discovery_iterations)
│   ├── Gateway           # Orchestrator: dispatch + budget + retry
│   │   ├── dispatch() / _dispatch_guarded()  # Entry point; the guarded path holds the inline budget pre-flight (BudgetTooLowError, FR-035) and the empty-content retry (up to 2, then EmptyLLMResponseError, FR-036)
│   │   ├── select_model() / should_use_thinking() / _role_fallback() / _fallback_dispatch()  # Role routing and one-round fallback model
│   │   ├── _outlast_provider() / settle()  # Wait for a provider that answers 429/5xx, then suspend (FR-037); take everything a node spent off the budget it returns (`graph._charge_interrupted_work` does so on resume for a node that never returned: `charged_usd` against the session log)
│   │   └── aggregate_tokens() / session_cost_summary() / track_embedding_call()  # Cost accounting. session_tracker records every call and is what cost reports read; resume restores totals and per-stage from the session log
│   ├── BudgetTooLowError / EmptyLLMResponseError  # Pre-flight + empty-content exceptions
│   ├── DeepSeekProvider  # OpenAI-compatible /v1/chat/completions
│   ├── AnthropicProvider # Claude /v1/messages with system prompt extraction
│   ├── OpenAIProvider    # Standard /v1/chat/completions (GoogleProvider and MoonshotProvider subclass it)
│   ├── OllamaProvider    # Local inference, free
│   ├── BaseLLM           # ABC for provider clients; __init__ resolves api_key: explicit arg → env var → spec.api_key
│   ├── retry_with_backoff()  # Exponential backoff + jitter
│   ├── NodeRole          # Enum of dispatch roles (planning / patching / repair / ...) driving model selection
│   ├── ModelSpec / TokenUsage / LLMResponse  # Model metadata + peak/off-peak rates, usage accounting, normalized response
│   ├── BaseLLM           # ABC for provider clients (replaces the listed "BaseProviderClient"): api_key resolution explicit arg → env var → spec.api_key
│   ├── GoogleProvider / MoonshotProvider  # OpenAI-compatible subclasses
│   ├── create_provider() / create_gateway_from_config()  # Factories (config → Gateway, clamps and routing validation)
│   ├── load_model_prices() / register_model / register_models_from_config()  # Price table + model registry
│   ├── resolve_hard_cap_usd()    # Session budget cap from token_budget config
│   ├── ensure_prefix_cache_anchor() / hash_stable_prefix()  # Prefix-cache anchoring at messages[0]
│   ├── estimate_token_count() / count_text_tokens()  # Token estimation
│   ├── HarnessConfigError / ProviderEmbeddedError   # Fatal config error; HTTP-200-with-error-payload
│   └── check_context_window() # 85% threshold truncation
├── graph.py              # LangGraph StateGraph topology, AgentState schema, and the core planning / patching / compiler / repair / HITL / discovery / spec-review / code-review / deployment-spec / install-doc nodes; story-loop, acceptance, test-generation, diagnostics, lintgate, security-scan, decomposition and deployment nodes live in their own modules and are wired in build_graph()
│   ├── AgentState        # TypedDict state schema
│   ├── patching_node()   # LLM: generate SEARCH/REPLACE patches (CR-N markers in change-request mode)
│   ├── compiler_node()   # Deterministic: run build in sandbox
│   ├── repair_node()     # LLM: analyze errors and fix code or tests (test edits pass _review_test_edits; run_tests experiment tool), escalate to fallback model
│   ├── human_intervention_node() # Set HITL flags
│   ├── requirements_discovery_node() # LLM: 8-sector requirements discovery (delta-mode in CR sessions)
│   ├── architecture_discovery_node() # LLM: 8-sector architecture discovery (delta-mode in CR sessions)
│   ├── ingest_change_requests_node() # Parse change_requests/*.txt, assign CR-N IDs (FR-045)
│   ├── reverse_engineer_architecture_node() # One-shot SPEC_ARCHITECTURE.md synthesis on first contact (FR-046)
│   ├── write_spec_node() # Serialize discovery to .md files (delta-merge in CR sessions)
│   ├── route_after_start()       # Conditional (6 ordered outcomes): deploy chain / reverse_spec / ingest_change_requests / decomposition (skip_discovery) / requirements_discovery
│   ├── route_after_compiler()    # Conditional: green → acceptance_node (the legacy "security_scan_node" key is remapped) ; red → repair / HITL (budget, env_misconfig, llm_silent, zero-patch and repair caps) / test_generation (no tests collected)
│   ├── route_after_discovery()   # Conditional: write_spec / discovery loop (capped at max_discovery_iterations, FR-043)
│   ├── route_after_gatekeeper()  # Conditional: next phase / refinement loop
│   ├── route_after_security_scan() # Conditional: repair / HITL / compiler / end_of_session_regression_node (clean scan); downstream of that: deployment_node / installation_doc (no --deploy-dev, FR-044)
│   ├── route_after_hitl()        # Conditional (by hitl_trigger): compiler / decomposition / traceability / END
│   ├── _build_patcher_allowlist()# Conservative fallback when source root unclear (FR-041); includes Node-JS allowlist
│   ├── _platform_wheel_failure_diagnostic()  # uv "no wheels with a matching platform tag" → DEPENDENCY_NO_PLATFORM_WHEEL with the optional-dependency remedy (FR-090)
│   ├── _apply_toolchain_adaptation() # pip/npm network auto-enable gated by config opt-in (FR-042)
│   ├── apply_memory_cleanse()    # Compress verbose repair messages
│   ├── build_graph()             # Assemble full StateGraph
│   ├── route_after_diagnostics() # Conditional: repair (new non-baseline diagnostics only) / compiler; never escalates to HITL
│   ├── reverse_spec_node()       # LLM: reverse-engineer SPEC_* drafts for an existing codebase (flow=patch + generate_specs)
│   ├── story_reopen_node()       # LLM: reclassify DONE stories after a patch-flow spec revision (unaffected / reopen)
│   ├── spec_review_node()        # Independent doc-reviewer critique + revise of the freshly written spec (no-op if doc_reviewer_primary empty)
│   ├── code_review_node()        # Independent code-reviewer critique + patcher revise after a green compile (no-op if code_reviewer_primary empty)
│   ├── installation_doc_node()   # End-of-run docs/INSTALLATION.md synthesis (best-effort)
│   ├── route_after_installation_doc()  # Conditional: HITL (traceability gate, enforce=true) / END
│   ├── end_of_session_regression_node()  # One final full build/test run after security_scan, before deployment
│   ├── route_after_end_of_session_regression()  # Conditional: repair / HITL / deployment_node / installation_doc
│   ├── route_after_deployment()  # Conditional: installation_doc / repair / HITL (terminal, never re-enters security_scan)
│   ├── hitl_next_node()          # Map hitl_trigger → node the router re-enters on resume (shared with CLI auto-resume log)
│   ├── _review_test_edits()      # ADR-0010 step 4: mechanical gates + independent review for repair edits to test files
│   ├── create_initial_state()    # Initial AgentState with anchored system prompt at messages[0]
│   ├── set_gateway / get_gateway / set_gateway_config / get_gateway_config  # Process-wide Gateway injection
│   ├── apply_repair_iteration_cleanse()  # Trim mid-loop debugging chatter before repair round >= 2
│   ├── _infer_hitl_trigger() / _build_hitl_escalation_summary_prompt()  # Why-HITL label and escalation summary prompt
│   ├── _format_diagnostics_for_repair()  # Grouped diagnostics → repair prompt
│   ├── compile_graph()           # Compile StateGraph with optional checkpointer
│   └── _rewind_suspended_checkpoint()  # Resume: rewind a checkpoint that ended at END via hitl_suspend
│   └── run_graph()               # Async entry point (now threads dev_deployment, change_request_mode, …)
├── sandbox.py            # Sandbox execution engine
│   ├── SandboxBackend    # ABC for isolation backends
│   ├── UnshareBackend    # Linux namespace isolation
│   ├── DockerBackend     # Docker container isolation
│   ├── BareBackend       # No isolation (fallback)
│   ├── SandboxExecutor   # Orchestrator
│   ├── DiskLogStreamer   # Temp-file buffered log I/O
│   ├── MemoryLogStreamer # In-memory log accumulator
│   ├── filter_critical_errors()  # Regex log interceptor
│   ├── _execute_subprocess_with_timeout() # PGID-managed subprocess
│   ├── execute_build()           # Build in the sandbox; returns a LangGraph state fragment (BuildResult)
│   ├── BuildResult / DiagnosticObject / FixSuggestion  # Result, structured diagnostic, machine-applicable compiler fix
│   ├── create_backend()          # Factory: backend by name (auto / docker / unshare / bare)
│   ├── resolve_builder_image() / is_docker_launch_failure()  # Image resolution; "docker refused to launch" detection
│   ├── run_subprocess_kill_on_timeout()  # Subprocess reliably killed on asyncio timeout
│   └── BaseLanguageParser / register_parser / get_parser  # Parser hooks (registry also in parser_registry.py)
│   └── extract_diagnostics()     # Multi-language diagnostic parser
├── patcher.py            # Hybrid file modification engine
│   ├── PatchBlock        # Parsed patch instruction
│   ├── PatchResult       # Operation result
│   ├── TextPatcher       # Exact-match SEARCH/REPLACE
│   ├── TreeSitterPatcher # AST-aware rewriting
│   ├── HybridPatcher     # Auto-selects best strategy
│   ├── _awrite()         # Symlink guard: refuses os.path.islink targets + O_NOFOLLOW (FR-041)
│   ├── _classify_patch_failure() # Error → short tag (file missing / search miss / ambiguous / …)
│   ├── _already_applied() / _added_redefinition()  # Refuse a re-sent extension edit and a second definition (§5.112)
│   ├── parse_patch_blocks() # Extract blocks from LLM text
│   ├── BasePatcher / OperationType / Placement  # ABC; CREATE_FILE/REPLACE_BLOCK/... enum; insert placement
│   ├── apply_patch_blocks()      # Apply pre-parsed PatchBlocks through the same allowlist / hash / hybrid pipeline as process_llm_patch_output
│   ├── parse_read_blocks / strip_read_blocks  # <<<READ_FILE>>> request DSL
│   ├── parse_promote_deferred_blocks / strip_promote_deferred_blocks  # <<<PROMOTE_DEFERRED>>> error-code DSL
│   ├── normalize_dsl_markers() / normalize_xml_read_requests()  # Alias markers → canonical DSL
│   ├── render_patch_block() / summarize_parse_miss()  # Block → DSL text; explain empty parse when markers were present
│   └── sha256_file_bytes() / get_language_for_file()  # File-hash guard input; extension → grammar
│   └── process_llm_patch_output() # Primary integration point
├── patch_feedback.py     # Shared post-patcher LLM feedback composer (FR-079)
│   ├── compose_patch_feedback() # Status message + patch_failures + allowlist buckets
│   ├── _DIRECTIVE_BY_TAG # Per-classification corrective directive text
│   └── _store_patch_failure_error() # Cap regular errors at 3000 chars; preserve wider-context marker window
├── repair_control.py     # What repair does next: one pure decision over one history per failure episode (§5.123, ADR-0023)
│   ├── Limits / Decision         # The node_throttle settings it reads; stop reason, think, files to rewrite whole, stalled rebuilds
│   ├── observe() / record()      # Fold in a failing rebuild / how a repair round ended
│   ├── decide()                  # Asked by route_after_compiler, _infer_hitl_trigger and repair_node
│   └── is_repair_stop() / stalled_rounds() / reset()
├── repair_opinion.py     # The cheap model's second opinion on a failure that has not moved: prompt, parsing, wording as advice
├── repair_context.py     # Repair-loop message-array pruning and LLM condensing (FR-082)
│   └── condense_repair_messages()  # LLM-digest variant: dropped middle replaced by a cached cheap-judge summary at index 2; fail-open to prune
│   └── prune_repair_messages() # Keep msg[0:2] (system + initial task) + last 6 turns from round 4 onward
├── security.py           # Lifecycle & security: git guardian, command validator, HITL gate, and the multi-scanner security gate (gitleaks / bandit / semgrep / trivy with per-scanner status and a config-driven block/warn policy)
│   ├── GitGuardian       # Branch creation, commit, rollback
│   ├── CommandValidator  # Whitelist/blocklist command scanner
│   ├── set_command_validator / get_command_validator # Process-wide singleton (FR-034)
│   ├── create_command_validator_from_config()  # Built once in cmd_run / cmd_resume
│   ├── HITLGate          # Pre-execution sensitive operation confirmation
│   ├── SecurityFinding / ScannerStatus / ScannerOutcome  # Per-finding record; per-scanner status so a missing scanner is not silently "clean"
│   ├── SecurityScanPolicy / apply_policy()  # Config-driven block/warn partition
│   ├── run_gitleaks_scan / run_bandit_scan / run_semgrep_scan / run_trivy_scan  # Individual scanners (run_sast_scan = legacy bandit+semgrep bundle)
│   └── CommandValidationResult  # CommandValidator verdict
│   └── security_scan_node() # SAST + secret scanning gatekeeper
├── storage.py            # Checkpoint persistence
│   ├── HarnessAsyncSqliteSaver # LangGraph checkpointer with message redaction +
│   │                            # schema-version stamping on every aput / aput_writes
│   ├── CHECKPOINT_SCHEMA_VERSION / SCHEMA_VERSION_METADATA_KEY  # Version stamp (FR-016, FR-033)
│   ├── CheckpointCorruptedError / CheckpointSchemaMismatchError # Surfaced by cmd_resume pre-flight
│   ├── validate_checkpoint_schema() # Refuses future versions; warns on legacy unstamped blobs
│   ├── _deserialize_checkpoint_blob(strict=) # Strict mode raises instead of returning {}
│   ├── CheckpointSummary # Read-only state snapshot
│   ├── generate_session_id()
│   ├── inspect_session() # Read-only status inspector
│   ├── create_checkpointer()     # Factory for the checkpointer backend
│   └── purge_checkpoints()       # Delete ALL checkpoint rows (teane purge)
│   └── list_all_sessions()
├── api_contract.py       # The architecture's one API contract block, and the criteria checked against it (FR-104, §5.120, ADR-0018)
├── app_shell.py          # An empty app that builds and starts before any story; its placeholders count as unwritten (FR-106, §5.121)
├── layering.py           # The layers of a specification (foundation, interface, experience): findings, dependencies, file owners, layer notes, the already-built outline (FR-107, §5.122, ADR-0019)
├── appbuild.py           # Harness-owned build files for the frozen stack: templates, ownership, toolchain merge, hashed locks (FR-095, ADR-0015)
│   ├── BuildConfig / configure()        # `build.*`: images by digest, timeouts, environments
│   ├── detect_shape / sync_build_files  # server/ + client/ shape; render owned files
│   ├── sync_client_files()              # client toolchain; seeds index.html / main.tsx / index.css when absent (not owned)
│   ├── protect / refusal_for            # .teane/protected.json, enforced by the patcher and autofix
│   └── ensure_locks                     # requirements.lock (hashed) and package-lock.json, only when a manifest changes
├── appdeploy.py          # Build one image, verify it as a throwaway stack with evidence, promote that image (FR-095)
│   ├── build_image / build_diagnostics  # test stage + runtime; failures anchored on app files
│   ├── verify_stack / http_checks / scan_logs   # disposable compose project; evidence under ~/.harness/deploy/
│   └── promote / ensure_env_file        # local, Docker context, or registry (by digest)
├── deploy.py             # Containerization & deployment
│   ├── scan_workspace_telemetry() # Deterministic workspace scanner
│   ├── health_check_loop() # docker inspect polling
│   ├── render_access_hints()     # Deterministic "how to use the running app" text
│   └── teardown_containers()     # Stop/remove this workspace's stack (optionally volumes)
│   └── deployment_node() # Phase orchestrator
├── lintgate.py           # Deterministic format verification
│   ├── FormatterSpec     # Tool command spec
│   ├── lintgate_node()   # Pre-build format + lint runner
│   ├── LintGateResult / get_formatter_for_file / register_formatter / is_tool_available
│   └── register_formatters_from_config()  # Custom formatters from lintgate.formatters
│   └── _resolve_path()   # Workspace-relative path resolution
├── redactor.py           # Zero-knowledge secret scanner
│   ├── SecretScanner     # Regex + entropy-based detection
│   ├── RedactionResult   # Replacement stats
│   ├── redact_text()     # String redaction
│   └── set_redactor / get_redactor / create_redactor_from_config()  # Process-wide scanner from the redaction section
│   └── redact_messages() # Message list redaction
├── speculative.py        # Multi-variant compilation and repair fanout
│   ├── VariantResult     # Per-variant compilation result
│   ├── SpeculativeResult # Aggregate speculation result
│   ├── speculate_node()  # N-variant parallel compilation
│   ├── SpeculativeConfig / VotingConfig  # Strategy surface (selection_strategy incl. voted adversarial judges)
│   └── repair_fanout_should_engage() / maybe_run_repair_fanout() / RepairFanoutOutcome  # N-variant repair fanout when the no-progress streak hits the configured round count (once per climb; never raises)
│   └── _select_winner()  # first_success / fewest_changes / all_pass
├── impact.py             # Semantic dependency graph
│   ├── DependencyGraph   # Cross-file dependency scanner
│   ├── ImpactAnalyzer    # Pre-patch impact checker
│   └── create_impact_analyzer_from_config()  # Build ImpactAnalyzer from impact_analysis config
│   └── ImpactResult      # Warning + impacted files
├── skills.py             # Unified skill registry
│   ├── SkillBase         # ABC for all skill types
│   ├── ToolSkill         # LLM-invokable function
│   ├── PipelineSkill     # LangGraph node wrapper
│   ├── SubAgentSkill     # Autonomous mini-agent
│   ├── DocGenSkill       # Documentation sub-agent
│   ├── SkillType / SkillParameter / SkillSchema  # Skill metadata types
│   ├── register_builtin_skills() / register_docgen_skills() / load_user_skills_directory()  # Startup registration; user *.py skills dir
│   └── generate_documentation()  # Doc-generation helper behind DocGenSkill
│   └── SkillRegistry     # Global singleton
│   # NOTE: stack-aware skill filtering (FR-027) lives in
│   # graph.py:_parse_skill_frontmatter() — it reads the
│   # `applies_to:` YAML frontmatter on harness/skills/*.md
│   # files and intersects against the workspace tag set
│   # before loading skills into the prompt.
├── infra.py              # Infrastructure failures are not code defects: InfrastructureUnavailable, probes, classifier, wait-in-place, suspend marker, sleep detector (FR-091, ADR-0011)
│   ├── InfrastructureUnavailable   # BaseException — carries kind/detail/node/probes; never swallowed by node-level `except Exception`
│   ├── InfraConfig / configure()   # `infra.*` config, clamped; set_wait_forever() backs --wait-for-infra
│   ├── probe_network / check_disk / docker_ok / probe_kind   # active probes
│   ├── classify_output()           # strong (machine-only) vs weak (probe-confirmed) signatures; never classifies pytest session output
│   ├── wait_until_healthy / recover_or_suspend   # bounded in-place wait, then raise
│   ├── ClockWatch / run_until_wake / hold_awake  # host-sleep detection; caffeinate on macOS
│   └── write_marker / preflight_resume / format_suspension   # suspend-and-resume contract
├── hitl.py               # Pluggable HITL transport (FR-009)
│   ├── HitlChannel       # ABC: prompt / notes / confirm / wait_for_manual_edit
│   ├── StdinChannel      # Default — interactive terminal
│   ├── FileChannel       # Pre-recorded answers from a JSON file
│   ├── HttpChannel       # POST prompts to a webhook; receive answers as JSON
│   ├── get_channel / set_channel / reset_channel  # Process-wide singleton
│   └── HitlChannelUnavailable    # Transport down: HttpChannel fails closed instead of returning the default
│   └── _auto_approve()   # CI / HARNESS_AUTO_APPROVE / non-TTY auto-approve
├── observability.py      # Structured logging + JSONL session events
│   ├── JSONFormatter     # One JSON object per log line, with `extra=` merge
│   ├── configure_logging()  # Stderr + per-session JSONL (RotatingFileHandler,
│   │                          10 MB × 5 backups default; max_bytes=0 disables) + LangSmith (FR-040)
│   ├── emit_event()      # INFO-level structured event (successful / observational)
│   ├── set_active_session_id / get_active_session_id / active_session_scope  # Active-session context
│   ├── emit_session_end() / process_uptime_s()
│   ├── classify_incident_cause() # HITL/long-loop trigger → stable cause bucket (test_generation, patching_zero_patch, budget_exhausted, ...)
│   ├── emit_incident()           # Structured `incident` event: cause, $ spent, wall-clock, on_test_file
│   ├── summarize_incidents()     # Cause x cost distribution across session logs (test_share)
│   └── prune_session_logs()      # Retention by age / count (default 90 days, 500 sessions); never prunes the live session
│   └── log_failure()     # ERROR-level structured failure event (FR-029)
│                         # Catalogue: sandbox_start_failed, token_budget_exhausted,
│                         #            hitl_gate_blocked, llm_empty_response.
├── trust.py              # Workspace boundary enforcement + structured-output trust + outbound-URL (SSRF) and MCP-command validation
│   ├── safe_resolve()           # Block path traversal outside workspace_root
│   ├── is_path_allowed()
│   ├── validate_discovery_json()# Discovery-LLM trust gate: 1 MB byte cap + depth-10 walk (FR-039)
│   ├── validate_synthesized_spec()  # Manifest-synthesis trust gate (Bug 7 closure)
│   ├── validate_outbound_url()   # SSRF gate for LLM-supplied URLs (private/metadata hosts)
│   ├── validate_mcp_server_command()  # Allowlist/denylist for MCP server launch commands
│   └── strip_code_fences()
│   └── safe_subprocess_env()    # Scrub envrionment passed to sandbox subprocess
├── metrics.py            # Cost-metrics aggregation for `teane metrics` (FR-032)
│   ├── SessionMetrics    # @dataclass: per-session cost / tokens / errors / burn rate
│   ├── parse_jsonl_file()        # Tolerant line-by-line JSONL reader
│   ├── _sorted_session_log_files()  # Live <id>.jsonl + rotated .N backups in chronological order
│   ├── aggregate_session()       # Sum cost/tokens, count failures, compute window burn rate
│   ├── list_sessions()           # Distinct session IDs from filenames (dedups rotation suffix)
│   ├── project_exhaustion()      # Minutes until hard_cap_usd at current burn rate
│   ├── format_human / format_table / format_prometheus
│   └── write_atomic()    # <dest>.tmp → fsync → os.replace, atomic from a scraper's POV
├── parser_registry.py    # Diagnostic parser plugins (FR-026)
│   ├── PythonParser      # Traceback extraction; for `--tb=long --showlocals` it records each frame's source line and locals separately, and a failure re-anchored on an inner workspace frame shows THAT frame's locals (lumina run 01a22794: the malformed DB URL was in the inner frame's `url` local)
│   ├── JavaParser        # javac / maven / gradle diagnostic shapes
│   ├── TypeScriptParser  # tsc (React + Tailwind, Vite-built)
│   ├── GenericParser     # file:line:col: severity: message
│   ├── register_parser / register_extension_parser
│   ├── get_parser / get_parser_for_extension / list_registered_parsers
│   ├── PyrightJSONParser         # pyright --outputjson
│   └── MypyParser                # mypy text output
│   └── detect_and_parse() # Auto-detect + parse
├── mcp_client.py         # Model Context Protocol client (FR-051)
│   ├── McpServerConfig / McpPoolConfig
│   ├── StdioMcpClient    # JSON-RPC 2.0 over newline-delimited stdio
│   ├── McpClientPool     # Concurrent server startup; per-server lifecycle
│   ├── McpToolSkill      # ToolSkill subclass; mcp__<server>__<tool> names
│   ├── parse_mcp_blocks / strip_mcp_blocks  # <<<MCP_CALL>>> text-DSL
│   └── McpError
│   └── register_mcp_skills(pool)
├── web_tools.py          # WebFetchSkill / WebSearchSkill (FR-053)
│   ├── WebToolsConfig    # max_bytes / max_results / allow_private_ips / backends
│   ├── html_to_text      # Tag stripper + entity decode
│   ├── DuckDuckGoLiteBackend  # No-key search backend
│   ├── WebFetchSkill / WebSearchSkill   # ToolSkill subclasses
│   ├── parse_tool_blocks / strip_tool_blocks  # <<<WEB_FETCH>>>/<<<WEB_SEARCH>>>
│   ├── SearchBackend / SearchResult / ParsedToolBlock
│   └── register_backend / unregister_backend / registered_backends / make_search_backend  # Pluggable search backends
│   └── register_web_tool_skills(cfg)
├── github_integration.py # `teane gh` family (FR-054)
│   ├── gh_path / gh_available / gh_auth_status
│   ├── fetch_issue       # gh issue view --json
│   ├── ingest_issue_to_change_request  # Bridge → change_requests/CR-N-<slug>.txt
│   ├── create_pr         # gh pr create
│   ├── default_repo()            # owner/name from github.default_owner + github.default_repo config (None if either missing)
│   └── GhAuthStatus / GithubIssue / CreatedPullRequest  # Result dataclasses
│   └── post_pr_comment   # gh pr comment
├── repo_index.py         # Semantic retrieval index (FR-056)
│   ├── RepoIndexConfig   # backend / chunk_lines / top_k / inject_max_bytes
│   ├── Chunker           # File walker + line windowing
│   ├── _tokenize         # Identifier-aware (CamelCase + snake_case split)
│   ├── TfidfBackend      # Pure-Python TF-IDF (default)
│   ├── OpenAIEmbeddingsBackend  # Opt-in dense backend
│   ├── build_index / get_stats / clear_index / query_top_chunks
│   ├── IndexBackend / Chunk / RetrievalResult / IndexStats  # Backend ABC and data types
│   ├── make_backend()            # Backend factory (tfidf / openai_embeddings)
│   ├── update_index_for_files()  # Incremental re-index after patches
│   ├── render_results_for_injection()  # Retrieval results → planner prompt block
│   └── purge_workspace / purge_all
│   └── async_query_top_chunks  # asyncio.to_thread wrapper for planner
├── repo_memory.py        # Per-repo session log (FR-057)
│   ├── RepoMemoryConfig  # enabled / dir / max_bytes / inject_max_bytes
│   ├── repo_identity     # SHA-256 of git origin URL or workspace path
│   ├── read_repo_memory  # Returns trimmed file content for planner
│   └── memory_file_path()        # ~/.harness/memory/<repo_id>.md
│   └── append_session_note  # FIFO-trimmed atomic append
├── chat.py               # teane chat REPL (FR-058)
│   ├── ChatSession       # Dataclass with reader/writer injection points
│   ├── run_chat          # Top-level loop; handles slash commands
│   ├── _handle_user_turn # Per-turn LLM dispatch + tool loop
│   ├── _run_build        # /build executes configured build in sandbox
│   ├── _apply_patches_from_last  # /apply with HITL confirmation
│   └── _inject_repo_memory / _maybe_inject_repo_index
├── fanout.py             # Multi-agent fan-out (FR-060)
│   ├── AgentSpec / AgentResult / Verdict
│   ├── run_parallel_agents  # Bounded semaphore + budget reservation/refund
│   ├── run_with_verification  # Adversarial skeptic pattern
│   ├── _parse_first_json     # JSON-from-noise extractor for judge verdicts
│   ├── make_fanout_skill     # SubAgentFanoutSkill — exposes fan-out to planner
│   └── register_fanout_skill # Registered in SkillRegistry at startup
├── schedule.py           # Cron-driven daemon (FR-062)
│   ├── Schedule / Job / ScheduleConfig
│   ├── parse_schedule    # Hand-rolled cron subset (every Nm/h/d / daily / weekly)
│   ├── next_run          # Compute next firing time (UTC; tz-aware required)
│   ├── execute_job_once  # Subprocess + history + hooks
│   ├── ScheduleDaemon    # Main loop with in-flight tracking
│   │   ├── tick_once     # Fires due config jobs + due web one-shots
│   │   ├── _due_oneshots / _fire_oneshot  # Web one-shot integration
│   │   └── run_forever
│   ├── record_run_started / record_run_finished / history_for_job
│   └── find_inflight_runs / reap_orphan_run / last_run_for_job / build_run_command  # Crash-safe history helpers
│   └── _run_hook         # /bin/sh -c with HARNESS_JOB_* env vars
├── dashboard.py          # Read-only viewer + interactive web app (FR-063 / FR-064)
│   ├── DashboardConfig   # Host/port/token/csrf/writes_enabled/web_db_path
│   ├── list_sessions / cost_burn_series / list_memory_files
│   ├── repo_index_status / list_schedule_runs / read_memory_file
│   ├── resolve_expected_token / resolve_csrf_token / check_auth / check_csrf
│   ├── read_config_file / write_config_section_atomic   # Tier B
│   ├── write_memory_file / add_schedule_job_to_config
│   ├── spawn_harness_run / cancel_session               # Tier C
│   ├── tail_session_events  # Generator backing SSE stream
│   ├── dispatch(cfg, path)  # Pure routing function — tested without server
│   ├── make_request_handler # Factory closes over cfg + tokens
│   │   ├── do_GET / do_HEAD / _stream_sse
│   │   ├── do_POST          # Routes /config/* /memory/* /run/* /sessions/* /hitl/*
│   │   ├── _handle_config_save / _handle_memory_save / _handle_run_now
│   │   ├── _handle_run_schedule / _handle_cancel / _handle_note
│   │   ├── _handle_hitl_answer / _handle_hitl_webhook  # Blocking webhook
│   │   └── _handle_schedule_add
│   ├── list_running_sessions / spawn_harness_resume / tail_session_stdout / session_events
│   ├── summarize_sessions_window / SessionSummary
│   ├── list_docs / read_doc_file / render_markdown_minimal   # Docs viewer
│   ├── config_file_mtime_ns / remove_schedule_job_from_config
│   └── (do_POST handlers also include _handle_config_tree_save, _handle_config_preset_apply, _handle_preset_save/_delete, _handle_run_subcommand, _handle_run_resume, _handle_wizard_setup/_start, _handle_api_upload_spec, _handle_api_skills_upload/_delete, _handle_api_memory_new, _handle_session_purge)
│   └── start_server      # Returns ServerHandle (carries csrf_token for tests)
├── web_state.py          # Web app runtime state (FR-064)
│   ├── WebProcess / ProcessRegistry    # Spawned-subprocess tracking
│   ├── HitlQueue / PendingHitl         # Webhook ↔ UI bridge
│   ├── open_web_db / web.db schema     # audit_log / run_presets / web_oneshot_jobs / chat_notes
│   ├── queue_chat_note / consume_chat_notes / pending_chat_notes
│   ├── add_oneshot_job / list_pending_oneshot_jobs / mark_oneshot_consumed
│   ├── save_run_preset / list_run_presets / delete_run_preset
│   ├── get_process_registry / get_hitl_queue / reset_shared_state  # Process-wide singletons
│   └── claim_oneshot_job / find_oneshot_jobs_near / list_all_oneshot_jobs / prune_audit_log
│   └── append_audit / list_audit
├── diagnostics_gate.py   # Static diagnostics gate — read-only type-checkers between lintgate and compiler (FR-075)
│   ├── diagnostics_node()        # pyright/mypy (Python) + tsc --noEmit (TS/TSX) over batch files + reverse-dep closure
│   ├── capture_baseline()        # Detached HEAD-worktree fingerprint baseline (brownfield suppression, keyed to HEAD sha)
│   ├── detect_checkers() / run_checker() / diagnostic_fingerprint()
│   ├── fails_when_run()          # RULES / APPLICATION_RULES: which Python findings go to repair
│   └── CheckerSpec               # Per-checker command spec
│   └── _expand_with_impacted_lsp()  # LSP tier of impact expansion; None → DependencyGraph fallback (FR-077)
├── type_packages.py      # The application's locked packages as wheels, for the type checker (FR-075)
│   └── fetch() / venv_in()       # ~/.harness/type_packages/<workspace>/<lock hash>; None when they cannot be had
├── learned_fixes.py      # Fixes a green build proved, shown to repair when the same error fails again (FR-076, ADR-0024)
│   ├── signature()               # One error as it reads in any build; "" when it says too little
│   ├── observe() / changed() / green() / settled() / given_up()  # The ledger of one failing episode (pure)
│   ├── contents() / diff_since() # What a repair round changed
│   ├── Store                     # SQLite: note() / save() / hints() / repeats(); a fault is logged, never raised
│   └── as_hints() / as_report()  # Prompt section; text for `teane learned` and the end of a run
├── lsp_client.py         # Brownfield LSP navigation pool (FR-077) — Content-Length JSON-RPC clone of mcp_client.py
│   ├── StdioLspClient            # initialize/initialized handshake; 3-way msg classification (answers server→client requests)
│   ├── LspClientPool             # Tag-selected servers behind probe_workspace_health (venv / tsconfig+node_modules)
│   ├── set_active_pool / get_active_pool  # Module accessor — nothing in AgentState (resume-safe)
│   ├── find_references_by_symbol / find_definition_by_symbol / callers_of_file
│   ├── register_lsp_skills()     # lsp__find_references / lsp__go_to_definition ToolSkills
│   ├── LspServerConfig / LspPoolConfig / LspError / ProbeResult
│   ├── probe_workspace_health()  # Gate servers on venv / tsconfig+node_modules
│   ├── find_symbol_locations() / clear_active_pool() / strip_lsp_blocks()
│   └── parse_lsp_blocks()        # <<<LSP_CALL tool="..." symbol="...">>> DSL (planner tool loop)
├── spec_reconciler.py    # Story-mode requirement-ID authority (FR-074)
│   ├── story_spans()             # Where each story's text starts and ends
│   ├── parse_spec_requirements() # Parse SPEC_REQUIREMENTS.md into FEAT/STORY/STORY-NFR rows (criteria with their steps)
│   ├── reconcile_workspace_from_spec()  # Rewrite features/stories rows with spec-authored IDs, preserving LLM scope_files
│   └── _match_llm_to_spec()      # one assignment of stored stories to spec stories: title similarity, a same-key pair favoured by _KEY_MATCH_BONUS (_max_weight_assignment)
│   └── spec_reconciler_node()    # SPEC_REQUIREMENTS.md is authoritative; LLM output = scope_files enrichment only
├── spec_criteria.py      # One criterion, the same in the spec and the story database (FR-099, §5.118)
│   ├── parse_criteria() / statement()      # The only reader of the criterion markup; title + Given/When/Then
│   ├── sync_from_spec() / sync_workspace() # Spec → database: criterion steps and requirement bodies, drift report
│   ├── rewrite() / rewrite_refusal()       # The only way a criterion is changed: in the spec, guarded and read back
│   └── parse_hand_checks() / correction_refusal()  # The "Checked by hand" table; the guard for correcting a result
├── spec_check.py         # Check the specification before building from it (FR-100, §5.119, ADR-0017)
├── acceptance_gen.py     # Acceptance generator: the checks each criterion needs, its API scenario, and the in-process client conftest (ADR-0006, ADR-0016)
│   ├── generate_acceptance_scenarios()  # one dispatch per story; prompt states the DB / clock / credential contract
│   ├── discover_db_override / discover_clock_override / discover_auth_contract  # what the conftest can promise
│   ├── render_acceptance_conftest()     # `client` fixture: isolated DB, optional freeze_today(d, tz) / freeze_now(instant) — pins an instant on every function that reads the clock (one that returned a zoneless datetime still does), never on a helper derived from one — optional credential + anonymous() (FR-087)
│   ├── auth_contract_from_conftest()    # read the contract back from the conftest on disk (regeneration path)
│   ├── validate_scenarios()             # weak / tautological / unrunnable / own-literal-credential scenarios are dropped
│   ├── StoryAcceptanceContext / AcceptanceScenario / AcceptanceGenResult / AuthContract / DbOverride  # Data types
│   ├── gather_story_acceptance_context()  # Story + ACs + discovered routes/models/tables
│   ├── discover_routes / discover_response_models / discover_db_tables / discover_table_schemas / discover_app_factory / discover_db_env_var
│   ├── fallback_acceptance_scenarios()    # Offline TODO scaffolds (never a green-looking tautology)
│   ├── render_integration_file() / splice_integration_scenarios() / merge_integration_scenarios()  # a module keeps its other tests
│   ├── scenarios_in() / requests_unbuilt_route() / record_criterion_texts()  # run what is on disk again; is the route there; was the criterion reworded
│   ├── quarantine_criterion() / unquarantine_criterion()  # Criterion-level counterparts of quarantine_function
│   ├── gather_seed_context / build_seed_prompt / generate_seed_data_llm / validate_seed  # Seed-data generation
│   └── load_scenario_feedback() / record_scenario_feedback()
│   └── quarantine_function()            # tagged non-strict xfail marker (also used by blocker_parking, unit_birth)
├── acceptance_run.py     # Run-and-triage engine: passed / attributable / deferred:* / test-bug (conservative: doubt defers)
│   ├── run_acceptance()            # Run scenarios once in the sandbox via an injected runner
│   ├── classify_acceptance_failure() / is_collection_error() / parse_pytest_outcomes()  # Triage: attributable / deferred:* / test-bug
│   ├── AcceptanceRunResult / ACOutcome / TestOutcome / AcceptanceCollectionError
│   └── select_runnable() / unverifiable_outcomes() / hold_for_screen() / summarize()
├── screen_criteria.py    # Which criteria need a screen, which are unverified, and planned screen files never written (FR-096, ADR-0016)
│   ├── names_screen() / app_has_screens()                       # the deterministic floor
│   ├── sync_checks() / unverified() / format_unverified()       # store checks (only ever added); the end-of-run list
│   └── missing_screen_files() / missing_files_directive()       # one directive per story (patching_node)
├── screen_probe.py       # Open every screen in a browser with no model; faults to repair (FR-097, ADR-0016)
├── screen_probe_runner.py # Runs inside the sandbox: build the client, serve the app, drive Chromium or run the screen tests
├── screen_tests.py       # Which screen criteria can be tested, run, judge, record, repair (FR-098, ADR-0016)
├── screen_test_writer.py # Model calls: write a test from a criterion; review a first failure
├── screen_test_files.py  # tests/screen/: the story module, its conftest, the checks on a generated test
├── acceptance_node.py    # Graph node: generate → write suite → sandbox run → birth check → record → route (repair | review | unit tier)
│   ├── acceptance_node()           # Graph node (pass-through when acceptance.enabled=false)
│   ├── route_after_acceptance()    # Routes on flags the node set (repair | review); graph wraps it with the unit-tier hop
│   ├── _standing_scenarios() / _hold_until_built()  # Tests on disk to run in this pass; tests waiting for a route
│   ├── _park_over_cap()            # Over-cap attributable residue: deferral + tagged xfail quarantine, batch proceeds
│   └── _regenerate_birth_defects() # Feeds acceptance_birth
├── acceptance_birth.py   # Regenerate a scenario once when its failure PROVES the test is at fault (FR-088)
├── client_build.py       # The frontend must build: install, type-check and build every Node package the build command skipped, on a copy in the sandbox (FR-094, ADR-0014)
├── contract_probe.py     # App-contract checks run before scenario generation: test-mode branching, env-suppliable credential, configurable DB, direct clock reads, behavioural auth probe (FR-093, ADR-0013)
│   ├── scan_test_mode_branching / check_auth_configurable / check_db_configurable / scan_direct_time_reads   # static
│   ├── choose_probe_routes / render_auth_probe / findings_from_outcomes   # behavioural probe (run by acceptance_node in the sandbox)
│   └── to_diagnostics()      # findings → repair-loop diagnostics (CONTRACT_* error codes)
│   ├── find_birth_defects()     # test-bug / seed-schema / fixture-capability / auth-misuse, evidence in the failure only
│   ├── BirthDefect / BirthReport
│   └── clamp_birth_rounds / clamp_birth_max_criteria
│   └── run_birth_check()        # bounded rounds; fail-soft (a failing generator or sandbox changes nothing)
├── blocker_parking.py    # Park a failing-test blocker at a headless HITL cap instead of ending the run (FR-083)
│   ├── failing_tests() / failure_cause() / group_by_cause()   # node ids from diagnostics + raw output; causes, not tests, are the bound
│   ├── decide() / apply()          # Pure decision (refusal reasons) / mutate state + quarantine tests
│   ├── complete_failing_nodeids() / record_verified_state() / remember_before_patch() / remember_after_patch()  # What each red full run's code was (§5.113)
│   ├── FailingTest / ParkDecision / ParkOutcome
│   └── clamp_max_parked_blockers / clamp_max_tests_per_park / clamp_max_causes_per_park
│   └── park_blocker()           # quarantine marker + deferral + defects row; refusals terminate as before
├── test_experiment.py    # `run_tests` repair tool: observation and in-place trial with a journalled restore (FR-084)
│   ├── run_experiment() / Experiment / TestRun / ExperimentSettings  # Observation vs trial
│   ├── TrialWorkspace              # Journalled in-place trial (prior bytes saved outside the workspace)
│   ├── recover_interrupted_trial() # Restore after a killed trial
│   └── validate_selectors() / selector_command() / parse_outcomes() / prior_runs_note()
├── unit_birth.py         # Unit tier as characterization tests; failing at birth = the test is the suspect (FR-085)
│   ├── birth_gate()                # Run new unit tests; failing-at-birth go back to the author once, then quarantine; crashes stay with repair
│   ├── should_defer() / deferral() / pending() / mark_done() / active()  # Defer the unit tier until acceptance has run for the batch
│   ├── parse_failures() / BirthFailure / BirthOutcome / BirthSettings
│   └── stamp_acceptance() / acceptance_still_stands()
├── test_edit_review.py   # Mechanical gates + one independent reviewer dispatch for any repair edit to a test (FR-086)
│   ├── mechanical_gate()           # Deterministic refusals: delete/move test, drop assertion/marker, add skip/xfail/hook, always-true assert
│   ├── judge()                     # One independent dispatch: "after the edit, is the test still a real check?" (fails closed)
│   ├── failure_report() / record() / refusal_count()   # the reviewer's view of the failure; per-file refusal tally
│   ├── production_fault_reason() / refusal_message() / changed_tests() / criteria_touched()
│   └── ReviewSettings / FileEdit / Verdict / ReviewResult
├── test_generation.py    # Unit-test generation + generation-time gates (triage, contradiction, spec-consistency); defers the unit tier until acceptance has run
│   ├── test_generation_node()      # Generate unit tests for modified sources (each in its own stack), run every stack that got tests
│   ├── _plan_test_runs() / _run_tests()  # One sandbox run per stack with tests, each installing its own dependencies (§5.111)
│   ├── route_after_test_generation()  # Conditional: HITL (llm_behavior / env_misconfig) / repair (TEST_FAILURE) / lintgate
│   ├── _run_pre_repair_triage_gate() / _run_contradiction_gate() / _run_spec_consistency_gate()  # Generation-time gates
│   └── _ensure_js_test_env() / _ensure_pytest_importlib_config()  # Per-stack test environment setup
├── test_regeneration.py  # Test-author regeneration of one defective file — a generation-time function, no longer a graph node (ADR-0001, ADR-0010 step 4)
│   ├── test_regeneration_node()    # Function (not a graph node): rewrite one defective test file against its code contract
│   ├── build_regeneration_messages() / salvage_canonical_rewrite()
│   └── coverage_nonregression_ok() / count_test_functions / count_assertion_sites / symbol_coverage / public_symbols / has_code_linkage  # Non-regression guards
├── test_target.py        # `teane test`: the build's screen tests against the deployed image (FR-073, §5.125)
│   ├── run()                       # (exit code, report): prerequisites, the suite, change requests, criteria still unverified
│   └── format_report() / deployed_image_of()
├── screen_suite.py       # Every screen test against one application image: `teane test`, and the last step of a build (§5.125)
│   ├── extract_app()               # `docker create` + `docker cp <cid>:/app`; the image is not started, the deployed app not touched
│   ├── run() / SuiteResult         # passed, failed, unchecked (no answer), untested (no test), flaky, problem
│   └── record() / run_at_end_of_build()
├── test_defects.py       # Unmet criteria → one `change_requests/CR-DEFECT-*.md` per cause, for `teane patch` (FR-073)
│   └── group() / write()
├── flow_state.py         # Cross-flow completion markers (`teane test` prereq gate reads these)
│   └── record_flow_completion() / read_flow_completion() / check_test_prereqs()  # <workspace>/.teane/last_<flow>.json markers
├── web_forms.py          # Form schema derivation (FR-064)
│   ├── FormField / FormSection / FormParseError
│   ├── kind_for_type_tuple    # bool→checkbox, int/float→number, list/dict→JSON textarea
│   ├── build_section          # Pulls from _KNOWN_NESTED_KEYS + _TYPE_SCHEMA
│   ├── all_sections           # All top-level config sections
│   ├── parse_value / parse_section_post  # Form POST → typed Python values
│   └── renderable_dotted_keys # Coverage gate for the drift detector test
│   ├── RunFlag / run_flags / run_flags_for
│   ├── build_subcommand_argv_from_form() / build_run_argv_from_form()
│   └── ConfigGroup / grouped_sections()
├── _filelock.py          # Cross-platform whole-file lock helper (fcntl.flock on POSIX, msvcrt.locking on Windows)
│   ├── LOCKING_AVAILABLE # True when either backend imported; callers skip locking when False
│   ├── lock_exclusive_nonblocking()  # Raises BlockingIOError if held (same class the POSIX call sites catch)
│   ├── lock_exclusive_blocking()     # Blocks until acquired (Windows loops over msvcrt's ~10s per-call wait)
│   ├── unlock()          # Best-effort; swallows OSError for "already released" races
│   └── _msvcrt_lock()    # Locks byte 0 only, restores the file pointer -> whole-file mutex semantics
├── _platform.py          # OS-dispatch primitives: the one place the harness branches on the host OS
│   ├── is_windows() / is_linux() / is_macos()  # Detection; single mock point for Linux-side tests
│   ├── harness_temp_dir()        # /tmp/.harness on POSIX (kept byte-identical, not /var/folders on macOS); %TEMP% on Windows
│   ├── posix_shell_path()        # Cached `sh` probe (reset_posix_shell_probe() is the test hook)
│   ├── shell_argv()              # argv to run a command under a shell: sh -c "cd <wd> && cmd", or cmd /d /c fallback on Windows
│   ├── split_path_components()   # Splits on "/"; normalises backslashes only on Windows
│   ├── new_process_group_kwargs()# start_new_session=True (POSIX) / CREATE_NEW_PROCESS_GROUP (Windows)
│   └── kill_process_tree()       # killpg(SIGKILL) on POSIX, `taskkill /T /F` on Windows; force=False -> SIGTERM
├── arch_summary.py       # Reader for the machine-readable §11 jsonc summary embedded in SPEC_ARCHITECTURE.md
│   ├── load_arch_summary()       # Parse the LAST fenced jsonc/json block; None on any failure (prose-only fallback)
│   ├── _strip_jsonc_comments()   # Remove // comments while preserving "http://..." inside strings
│   ├── render_arch_preamble()    # Compact endpoint/component/contract preamble; per-consumer guidance (patcher / reviewer / test_generator)
│   └── EXPECTED_SCHEMA_VERSION   # Summary is rejected unless schema_version matches
├── architecture_inventory.py  # Structured file inventory + workspace layout: parse and cross-check
│   ├── FileEntry / InventoryParseResult   # One inventory file row / parse outcome (files or error)
│   ├── parse_inventory()         # First fenced JSON block with a "files" array wins; json-tagged fences tried first
│   ├── LayoutRoot / LayoutParseResult     # workspace_layout roots, test_placement, root_files
│   ├── parse_layout()            # workspace_layout block; derives roots from the files inventory when the block is absent
│   ├── InventoryDiagnostic       # MISSING_FROM_PLAN / EXTRA_IN_PLAN (advisory) / PATH_MISMATCH / MISSING_FROM_DISK
│   ├── cross_check_inventories() # Architecture inventory vs planning inventory (basename-aware path-drift detection)
│   ├── check_files_on_disk()     # Post-patch: every manifest file must exist
│   └── ARCHITECTURE_INVENTORY_INSTRUCTION / PLANNING_INVENTORY_INSTRUCTION  # Prompt text asking the LLM to emit the blocks
├── autofix.py            # Deterministic, zero-LLM autofix pass over diagnostics before repair/security LLM calls
│   ├── apply_autofixes()         # Per diagnostic: try each dispatcher in order, apply the first PatchBlock via TextPatcher; returns (unhandled, applied)
│   ├── AutofixResult             # One landed fix: diagnostic_index, fix_kind, rule_id, file, patch_block, apply_status
│   ├── autofix_system_message()  # One-shot "do not re-attempt these" note appended so the LLM skips what was already fixed
│   ├── _try_compiler_suggestion()# R1: machine-applicable suggested_fix -> REPLACE_BLOCK
│   ├── _try_missing_import()     # R2: undefined symbol with exactly ONE workspace definition -> INSERT_AT_BLOCK import (py / ts / java); stdlib + known third-party table
│   │   └── _module_available_to_workspace()  # Gate third-party imports on the sandbox / workspace manifests, not the harness venv; fails closed
│   ├── _try_shadowed_annotation()# Method named like a builtin + later annotation using it -> deferred annotations
│   ├── _try_security_autofix()   # R3: SCANNER:RULE_ID diagnostics routed via _SECURITY_FIX_TABLE
│   │   ├── _fix_bandit()         # Targeted flips (e.g. debug=True, shell=True with list args)
│   │   ├── _fix_trivy()          # Bump the version pin to FixedVersion in requirements.txt / package.json
│   │   └── _fix_semgrep()        # Layer 1: scanner-supplied fix -> REPLACE_LINE_RANGE; Layer 2: security_fix_rules table
│   ├── _try_missing_dep() / _try_deps_not_installed()      # MISSING_DEP / DEPS_NOT_INSTALLED -> append pip package(s) to requirements.txt (batched in one block)
│   ├── _resolve_install_name()   # import-name -> pip-name: config dependencies.install_name_overrides > built-in map > identity
│   ├── _try_missing_dep_pyproject() / _try_multiple_deps_pyproject()  # Same, editing pyproject.toml dependencies = [...]
│   ├── _try_missing_npm_dep()    # Add a missing npm package to package.json (dependencies vs devDependencies)
│   ├── _try_missing_init_py()    # PROD_IMPORT_SMOKE:ModuleNotFoundError on an on-disk package dir -> CREATE_FILE __init__.py
│   ├── _try_dep_resolution_conflict()  # DEP_RESOLUTION_CONFLICT -> strip all version pins from requirements.txt
│   ├── _try_asset_reference_fix()# R6: WEB_ASSET_REF -> rewrite broken local reference to suggested path (only if unique in the file)
│   └── web_asset_diagnostics_to_standard()  # Convert lintgate web_asset_errors into the standard diagnostic shape
├── batch_sizing.py       # Batch-grouping helpers (LLM proposal with deterministic fallback); pure, no DB/graph access
│   ├── DETERMINISTIC_BATCH_SIZE  # Default stories-per-batch (5); re-exported by story_loop as DEFAULT_BATCH_SIZE
│   ├── MAX_STORIES               # 20: above this the LLM path is skipped
│   ├── build_batch_sizing_prompt()  # Keys, titles and dep edges only; same-batch deps allowed if ordered
│   ├── validate_batches()        # Contiguous batch ids, every story exactly once, deps not in a later batch, intra-batch topo order
│   ├── deterministic_batches()   # Dependency-frontier layering
│   ├── _topo_sort_within_batch() # Stable topological sort of one batch's story_keys
│   ├── _llm_propose()            # Dispatch the sizing prompt to the planning LLM
│   └── propose_or_fallback()     # (batches, used_llm, budget); any failure falls back to deterministic_batches
├── best_of_n.py          # Trajectory-level best-of-N primitive (provider- and graph-agnostic)
│   ├── TrajectoryResult  # Outcome of one full solve: compiled_ok, changed_files, lines_changed, cost_usd, payload
│   ├── select_winner()   # Strategies first_success / fewest_changes / voted; only compiled_ok trajectories eligible
│   └── run_best_of_n()   # N injected solves under a semaphore; exception-isolated; stops launching once shared budget is spent
├── best_of_n_runner.py   # Opt-in wiring of best_of_n to real `teane` subprocess trajectories in git worktrees
│   ├── BestOfNConfig     # best_of_n config section (enabled, n, strategy, max_concurrency, diversity_mode, per_variant_budget_usd); is_active() = enabled and n > 1
│   ├── make_worktree() / remove_worktree()  # Per-variant `git worktree` on branch agent/bon-<sid>-v<N>; teardown never raises
│   ├── make_subprocess_variant_runner()     # Runs `teane ... -w <worktree>` as a child; sets TEANE_BEST_OF_N_CHILD=1 and HARNESS_AUTO_APPROVE=true; kills the process group on timeout
│   ├── reconstruct_child_argv()  # Strips -w / --workspace / --best-of from the parent argv
│   ├── is_best_of_n_child()      # Recursion guard (no fork bomb)
│   ├── apply_winner_diff()       # git apply of the winner's full delta (committed + uncommitted) vs the branch-point commit; fail-closed
│   └── run_best_of_n_build()     # Orchestrate N variants, apply winner; saves a rescue patch if the apply fails before worktree teardown
├── config_tree.py        # Generic JSON-tree form editor for config.json (renderer + POST parser)
│   ├── render_tree()            # Walks any JSON-like value → nested HTML form; every leaf carries hidden __path[] / __type[] fields beside __value[]
│   ├── parse_tree()             # Rebuilds the nested value from the parallel __path[]/__type[]/__value[] arrays (+ optional __container[] for empty containers); collapses duplicate bool entries ("true" wins)
│   ├── TreeParseError           # Raised on array-length mismatch, unknown type tag, bad int/float/JSON
│   ├── infer_collection_kind()  # Classifies dict_of_records / list_of_records / list_of_scalars / dict_of_scalars / none → decides which "+ Add" control to render
│   ├── default_record_schema()  # Blank record templates for known-empty collections (models, mcp/servers, schedule/jobs, web_tools/backends) so "+ Add" works on an empty list
│   ├── render_model_routing()   # Custom Role → Primary/Fallback tree for model_routing; model <select>s fed from the live `models` registry; emits the same flat paths so parse_tree round-trips unchanged
│   ├── _input_for_scalar()      # Typed inputs (bool = hidden value + JS-synced checkbox, int/float number, password mask for api_key/token/secret/password keys, textarea for long strings)
│   └── TYPE_STR / TYPE_INT / TYPE_FLOAT / TYPE_BOOL / TYPE_NULL / TYPE_JSON  # Type tags carried in __type[]
├── contract_tests.py     # Deterministic contract-test emitter, AST-only, no LLM (ADR-0003 Tiers 1-3)
│   ├── FieldSpec / ModelSpec    # One Pydantic field's declarative contract / one model
│   ├── parse_pydantic_models()  # AST parse: Field(max_length/min_length/ge/le/gt/lt), required-vs-optional, validator presence, aliases
│   ├── render_contract_test()   # Tier 1: valid construction, one required-omission test per field, max_length / ge / le boundaries; None when a required field cannot be synthesised
│   ├── emit_contract_tests()    # Writes <root>/tests/contract/test_<module>_contract.py; re-derives its own files, retires stale ones, never clobbers a file it did not write
│   ├── RouteSpec / find_fastapi_app() / parse_fastapi_routes()  # FastAPI route extraction incl. APIRouter prefixes (also reused by route_index)
│   ├── render_api_contract_test() / emit_api_contract_tests()   # Tier 2: empty body -> 422, non-numeric int path param -> 422; every assertion carries resp.text
│   ├── render_property_test() / emit_property_tests()           # Tier 3: Hypothesis model_dump round-trip, scalar-only models (caller gates it, default off)
│   ├── refresh_generated_contract_tests()  # Staleness sweep: re-derive every generated *_contract.py / *_property.py from the CURRENT model (run at top of compiler_node)
│   ├── UnexecutableCall / find_unexecutable_model_calls()  # Proves a happy-path Model(...) omits declared-required fields, so it can never construct
│   └── _has_python_source() / _looks_like_test()  # Tiers fire on any Python source in the batch, not only when Python is the primary stack
├── contract_tests_react.py  # Deterministic React/TS render smoke tests (ADR-0003 React tier)
│   ├── PropSpec / ComponentSpec  # Props interface parsed from tsx tree-sitter AST
│   ├── parse_react_component()   # `export default function X(props: NamedInterface)` only; None on parse error or any provider hook (_PROVIDER_HOOKS)
│   ├── render_smoke_test()       # @testing-library/react render with minimal valid props (string/number/boolean, [] for arrays, () => {} for functions)
│   └── emit_react_contract_tests()  # Writes <dir>/__tests__/<Name>.contract.test.tsx; leaves an existing file alone
├── dashboard_runlike.py  # Subcommand-aware subprocess spawner for the dashboard's Run page
│   ├── is_valid_subcommand()    # Accepts exactly build / patch / deploy / test / audit
│   └── spawn_harness_subcommand()  # Builds `teane <sub> -w <ws> [-p <prompt>] --session-id web-<uuid4[:12]> …`; no -p for audit; resolves the binary via shutil.which; pre-creates the JSONL log; sets HARNESS_HITL_WEBHOOK_URL/SECRET/TIMEOUT; registers a WebProcess; watcher thread records exit; audit row action=run_<subcommand>
├── dashboard_v5views.py  # Read-only story-model views (state.db v4/v5 + session JSONL) for the dashboard
│   ├── resolve_workspace_from_log()   # Workspace path from the log's first session_start event
│   ├── render_session_features_card() # "Features & stories" card (grouped by feature, build_kind / CR-id badges)
│   ├── render_session_batches_card()  # Batches of this session with commit SHA and build_kind
│   ├── render_session_test_results_card()  # Verdict from the last teane_test event + links to the CR-DEFECT files; prereq_failed → link to /run/deploy
│   ├── render_traceability_card()     # Coverage percentages + untraced / untested lists from traceability.audit_workspace()
│   ├── render_stories_index_page()    # GET /stories — one row per workspace with feature/story/batch/defect rollups
│   ├── render_stories_workspace_page()# GET /stories/<workspace_basename> — feature rollups, recent batches, defects
│   └── _open_state_db_readonly()      # sqlite `mode=ro` URI connection to ~/.harness/state.db; None → empty-state card
├── dashboard_workspace.py # Workspace-scoped dashboard views (read-only)
│   ├── render_workspace_status_widget()  # Build / Patch / Deploy tiles from <ws>/.teane/last_*.json + a "Run test" gate tile via flow_state.check_test_prereqs()
│   ├── render_workspace_traceability_page()  # Standalone /workspaces/<app>/traceability page (wraps render_traceability_card)
│   └── workspace_file_payload()       # Path-traversal-safe server for /api/workspace-file (the CR-DEFECT-*.md files only)
├── decomposition.py      # decomposition_node: approved SPEC_REQUIREMENTS.md -> features + stories in state.db (entry point of the story pipeline)
│   ├── decomposition_node()      # Read spec, ingest requirements, prompt planner, validate, persist, regenerate STORIES.md
│   ├── _ingest_requirements()    # Parse spec headings (req_ids) and UPSERT the requirements table before the planner runs
│   ├── _build_decomposition_prompt() / _build_decomposition_augment_prompt()  # From-scratch vs delta-only (change-request) planner prompts
│   ├── _payload_from_tool_calls() / _serialize_prose_via_tool()  # Strict tool payload; prose-recovery second phase
│   ├── _validate_stories_payload() / _validate_augment_payload() # Shape, ACs, req keys, feature refs, dependency graph
│   │   ├── _validate_story_requirement_keys()   # requirement_keys must exist in the registry (shape-only if registry is empty)
│   │   ├── _validate_features_payload() / _validate_stories_against_features()
│   │   └── _check_depends_on_acyclic()          # Membership + cycle check (forward refs allowed)
│   ├── _build_cycle_repair_prompt() / _build_unknown_req_repair_prompt() / _build_too_many_features_repair_prompt()  # One-shot targeted repairs
│   ├── scope_files hygiene       # _enforce_stack_on_scope_files, _drop_cross_domain_scope_files, _drop_cross_test_root_scope_files_in_decomposition, _drop_repo_root_test_mirror_when_package_nested_exists, _drop_test_only_scope_files_in_decomposition
│   ├── NFR embedding (ADR-0004)  # _classify_nfr, _classify_nfr_banded, classify_nfrs_cascade, _parse_nfr_class_markers, _inject_nfr_class_markers, _nfr_policy_registry, nfr_policy_titles, _embed_constraint_nfrs
│   ├── MAX_FEATURES_PER_PASS / MAX_STORIES_PER_AUGMENT_PASS  # Feature cap per pass (8); soft cap on the change-request augment path (50)
│   └── strip_json_fence()        # Tolerate a code-fenced JSON reply (also used by the review modules)
├── decomposition_review.py  # Decomposition-quality review (ADR-0007): deterministic + LLM tiers, optional AC remediation
│   ├── deterministic_findings()  # Pure checks: dangling / circular deps, zero-AC stories, blank ACs, duplicate stories
│   ├── review_decomposition_quality()  # Adversarial LLM pass on NodeRole.DECOMPOSITION_REVIEWER (right_sizing / overlap / ac_quality / dependency / balance)
│   ├── remediate_acceptance_criteria() # Fix each finding's named criteria in the spec, then sync the DB (titles kept; row ids survive)
│   ├── _remediable_findings() / _ac_is_remediable()  # Only ac_quality + rewrite_ac findings; [NFR:...]-tagged ACs excluded
│   ├── render_review_doc()       # docs/DECOMPOSITION_REVIEW.md
│   ├── decomposition_quality_review_node()  # Config-gated node; advisory unless decomposition.quality_enforce
│   └── route_after_decomposition_quality()  # Enforced gap -> END, else STORIES gate
├── diff_render.py        # Server-side unified-diff HTML renderer (difflib, no LLM) for the dashboard patch-approval card
│   ├── render_unified_diff()     # HTML-escaped hunks with .diff-add/.diff-del/.diff-ctx classes; truncates past max_lines
│   ├── render_patch_list()       # Stacks one diff block per patch entry in an approval payload; skips malformed entries
│   └── looks_binary()            # NUL-byte-in-first-1024 heuristic -> "Binary file" placeholder
├── docgen_prompts.py     # Cached loader for documentation-generation system prompts stored as markdown
│   ├── load()                    # Verbatim body of harness/skills/docgen/<name>.md; missing file raises FileNotFoundError (no stub fallback)
│   └── clear_cache()             # For tests that edit the files
├── error_explain.py      # Plain-English "why did this session end" cards for the dashboard
│   ├── ErrorExplanation  # Frozen dataclass: status, headline, cause, suggested_action
│   ├── explain_session_end()     # Event tail + stderr + exit code -> running / ok / crashed / killed explanation
│   └── _RULES            # Short ordered regex table (provider overload, bad key, rate limit, budget, Docker, disk full, signal, network); first hit wins, raw last line as fallback
├── gap_fill.py           # Requirement gap-fill: LLM-drafted covering stories written into the spec
│   ├── next_story_ordinal()      # max(STORY-n)+1 over `#### Story:` headings (STORY-NFR keys excluded)
│   ├── render_story_block()      # `#### Story:` heading + `**Parent feature:**` marker + As-a/I-want/So-that + gherkin ACs
│   ├── append_stories_to_spec()  # Appends blocks to docs/SPEC_REQUIREMENTS.md with fresh keys; returns assigned keys
│   ├── draft_gap_fill_stories()  # DECOMPOSITION role; one story per uncovered feature, parent_feature validated against the asked-for set
│   ├── review_gap_fill_stories() # DECOMPOSITION_REVIEWER role; accepts a subset, fails open on reviewer error or when the role is unset
│   └── requirement_gap_fill_node()  # LangGraph node: kind=="feat" gaps only, bumps loop_counter['requirement_gap_fill_cycles'], always routes back to spec_reconciler_node
├── link_check.py         # Pre-build relative-import resolver (JS/TS and Python)
│   ├── BrokenLink                        # source file, literal import spec, searched paths, language
│   ├── scan_workspace_for_broken_imports()  # Walk workspace; Node/Vite resolution (literal, +extensions, /index.*); Python `from .x import` via mod.py / mod/__init__.py
│   ├── _strip_js_comments() / _detect_vite_root()  # Mask comments before scanning; root for `/`-rooted imports
│   └── broken_links_to_diagnostics()     # LINK_BROKEN compiler_errors-shaped dicts (run by compiler_node before the sandbox build)
├── loop_counter_keys.py  # Single source of truth for loop_counter key groups that several reset sites must zero together
│   ├── PER_BATCH_CAP_COUNTERS    # patching, repair, compiler, review_spec, review_code, test_generation, test_generation_zero_emit
│   └── STALL_TRIPWIRE_KEYS       # "N bad rounds in a row" tripwires patching counts (zero-patch, all-allowlist-rejected); repair's history is `repair_control`'s
├── model_prices.json     # Shipped model/price catalogue (USD per 1M tokens + capability flags)
│   ├── "<provider>:<model_id>" entries # provider, model_id, context_window, input/output/cached/cache_creation costs, api_base_url, supports_thinking / supports_cache / supports_tools, thinking_budget_tokens; optional off_peak_multiplier / peak_windows_utc / peak_weekdays
│   └── "_comment" / "_version" / "_update_guide"  # Metadata keys, skipped by the loader
├── no_progress.py        # Global no-progress failsafe: budget spent without code changes escalates to HITL
│   ├── NO_PROGRESS_BUDGET_THRESHOLD_USD  # Default $1.50 of spend since last progress; set by node_throttle.no_progress_budget_usd
│   ├── update_and_check()        # Called by patching/repair nodes after each LLM turn; progress resets the marker, else trips at threshold; emits progress_tracker_warn on the trip
│   ├── tripped()                 # Read-only check used by routers
│   └── reset()                   # Re-baseline after operator intervention (human_intervention_node)
├── preflight.py          # `teane pre-flight` machine-readiness probe (no workspace or config needed)
│   ├── CheckResult               # name / status (pass|warn|fail|skip) / detail / section
│   ├── probe_python / probe_git / probe_home_writable / probe_temp_writable / probe_disk_space / probe_outbound_https  # REQUIRED
│   ├── probe_docker / probe_docker_buildx / probe_harness_builder_image / probe_unshare / probe_taskkill  # SANDBOX
│   ├── probe_xcode_cli / probe_long_paths / probe_git_longpaths_config  # Per-OS required checks
│   ├── probe_posix_sh / probe_curl / probe_uvx / probe_security_scanners / probe_formatters / probe_typecheckers / probe_lsp_servers  # RECOMMENDED
│   ├── probe_gh_cli / probe_node / probe_language_toolchains  # OPTIONAL
│   ├── probe_llm_api_keys()      # ENV, informational
│   ├── run_all()                 # Select the probe set by detected or overridden platform; quick=True skips the network probe
│   └── render_tty() / render_json()  # Sectioned checklist / stable JSON; exit code 1 only when a row is FAIL
├── presets.py            # Named config presets (Frugal / Balanced / Maximum quality) as dotted-key overlays
│   ├── PRESETS / PRESET_LABELS        # Name → {dotted key: value} tables and UI titles/taglines
│   ├── PresetChange / preview_preset()# Per-key before/after diff shown before Apply
│   ├── ApplyPresetResult              # ok / changed_keys / written_path / error
│   └── apply_preset()                 # Load config.json → overlay keys → validate_config_strict (on a _comment-stripped copy) → atomic tmp+os.replace write → emit preset_applied
├── pytest_plugins/       # Pytest plugin shipped into the sandbox (not imported by the harness itself)
│   ├── __init__.py              # Empty package marker
│   └── teane_diagnostics.py     # Self-contained plugin loaded with `-p teane_diagnostics`
│       ├── pytest_configure()/pytest_addoption()  # Off-switches: TEANE_DIAGNOSTICS env, `teane_diagnostics` ini option, disable_for_this_run()
│       ├── _extract_extra_lines()   # Shape-aware `[teane]` lines for httpx.Response, CompletedProcess, pathlib.Path, exception chains at the deepest user frame
│       ├── _on_exception_handled() / _start_swallow_recorder()  # sys.monitoring EXCEPTION_HANDLED recorder for exceptions swallowed by a broad except in workspace production code
│       └── debug mode (TEANE_DIAGNOSTICS_MODE=debug)  # pre-call locals snapshot, httpx/requests body cache, asyncio task-exception capture ([teane-debug] lines)
├── req_ids.py            # Shared requirement-identifier regexes, canonicaliser and spec parser
│   ├── FR_ID_RE / US_ID_RE / NFR_ID_RE / EPIC_ID_RE / FEAT_ID_RE / STORY_ID_RE / STORY_NFR_ID_RE  # Seven ID families (FR/US/NFR, still parsed, and EPIC/FEAT/STORY/STORY-NFR)
│   ├── normalize_dashes()        # Fold Unicode hyphen/dash variants to ASCII before any ID regex runs
│   ├── canonicalize_req_key() / canonicalize_story_key()  # Zero-pad to family width (STORY-1 == STORY-001)
│   ├── canonicalize_ac_key()     # STORY-1.AC-01 -> STORY-001.AC-1
│   ├── kind_for()                # ID -> requirements.kind
│   ├── ParsedRequirement / parse_spec_requirements()  # Heading parser with body capture; _parse_declaration_fallback salvages non-heading declarations
│   └── scan_requirement_tokens() # Every canonical ID mentioned anywhere in a text
├── retrieval_tools.py    # Read-only repository navigation tools for the native tool-use loop
│   ├── RETRIEVAL_TOOLS / RETRIEVAL_TOOL_NAMES  # grep, glob, list_dir, find_symbol, file_outline, semantic_search, git_blame, git_log
│   ├── usable_tools()            # The ones that can answer in this session; the rest are not offered
│   ├── RetrievalToolsConfig      # retrieval_tools config section: master switch + result/byte/timeout caps
│   ├── resolve_retrieval_call()  # Execute one call; never raises (errors become "Error:" strings); emits tool_call_succeeded / tool_call_failed
│   ├── _grep()                   # ripgrep when present, pure-Python fallback otherwise
│   ├── _find_symbol() / _file_outline()  # LSP workspace/symbol and documentSymbol
│   ├── _semantic_search()        # Queries the repo_index semantic index; hint when no index is built
│   └── _resolve_in_ws()          # Rejects paths that escape the workspace root
├── route_check.py        # Client-to-server HTTP route contract check
│   ├── ClientCall / BrokenRoute  # Statically-extracted call / call with no matching server route
│   ├── _normalize_path()         # Collapses `${id}`, `{id}`, `:id` to `{}`; drops query and trailing slash
│   ├── _has_static_prefix()      # Confidence firewall: calls whose first segment is dynamic are never checked
│   ├── extract_client_calls()    # Regex over JS/TS: fetch(), axios.<verb>(), axios({url, method})
│   ├── _load_committed_openapi() # openapi.json/yaml in the workspace root or common subdirs (YAML only if PyYAML importable)
│   ├── extract_server_routes()   # {(METHOD, normalized_path)} from an OpenAPI document
│   ├── match_routes()            # One BrokenRoute per unmatched call site, with the available routes attached
│   └── broken_routes_to_diagnostics()  # ROUTE_UNRESOLVED diagnostics (schema acquisition lives in graph._run_route_contract_check)
├── route_index.py        # Workspace-wide HTTP route -> source-file index (AST only), feeds repair-judge evidence
│   ├── build_route_index()        # (full_path_template, rel_file) per FastAPI route, composing APIRouter prefix and include_router prefixes across files
│   ├── _include_router_edges()    # Resolves `app.include_router(mod.router, prefix=...)` through the file's own imports
│   ├── request_paths_in_text()    # HTTP-looking path literals in a diagnostic's message/context, longest first
│   ├── route_modules_for_paths()  # Files registering a route an observed path would reach (most specific first)
│   ├── module_refs_in()           # Workspace files named by dotted STRING literals (e.g. `_APP_MODULE = 'server.app.main'`)
│   └── conftest_chain_for()       # The conftest.py files pytest would load for given test files
├── security_fix_rules.py # Layer-2 table-driven security autofix (absence-based findings with no scanner fix template)
│   ├── Rule              # Frozen dataclass parsed from YAML: scanner, rule_id, content, before_regex, fallback, idempotency_regex
│   ├── load_rules()      # Shipped YAML merged with optional {workspace}/security_fix_rules.yaml; workspace wins on collision
│   ├── apply_rule()      # Hash-pinned INSERT_AT_LINE PatchBlock; skips when the idempotency regex matches a non-comment line
│   └── try_rule_table_fix()      # Entry point used by autofix._fix_semgrep; fail-open (None) on any error
├── security_fix_rules.yaml  # Shipped rules: Dockerfile missing-user, last-user-is-root, missing-workdir, missing-healthcheck
├── semantic_review.py    # Semantic coverage review (P3): do a feature's stories actually satisfy its intent?
│   ├── _gather_feature_coverage()  # Feature intent + covering stories (title + ACs) from state.db
│   ├── review_semantic_coverage()  # DECOMPOSITION_REVIEWER verdict per feature: satisfied / partial / unsatisfied; flags one-sided client-server contracts
│   └── semantic_coverage_review_node()  # Advisory (log + event); with traceability.semantic_review_enforce sets exit_code=1
├── skills/               # Markdown prompt content injected into LLM system prompts (harness defaults; per-project override dirs mirror the layout)
│   ├── *.md (19 files)          # Stack skills with `applies_to:` frontmatter (build_files_owned — harness-owned build files, contract_auth / contract_database / contract_time / contract_app_shape — the app-contract conventions, python_native_dependencies — optional native-wheel dependencies, python_fastapi, python_django, react, makefile_*, unit_tests_*, postgresql_redis_mysql, java_spring_boot, web-app-assets); agent-standards.md and deployment.md have no frontmatter
│   └── docgen/                  # 7 doc-generation / discovery prompts (requirements_doc, arch_doc, requirements_discovery[_followup], architecture_discovery[_followup])
├── spec_constraints.py   # Carry documented field-length constraints from the spec data model into generated models
│   ├── parse_documented_lengths()  # Data-model table rows with numeric ranges -> min_length / max_length
│   ├── unconstrained_fields()      # Pydantic request-model str fields the spec bounds but the model leaves undeclared
│   └── constraint_diagnostics()    # compiler_errors-shaped SPEC_CONSTRAINT_NOT_DECLARED diagnostics
├── spec_files.py         # Shared product-spec / change-request file ingestion helpers
├── stack_policy.py       # The locked stack as data: FORBIDDEN_FRONTEND / FORBIDDEN_BACKEND (rendered into the prompt rule) and architecture_stack_violations() (FR-028)
│   ├── SPEC_FILE_EXTS            # .txt, .md, .pdf
│   ├── is_spec_file() / list_spec_files()  # Extension filter; sorted basenames at the top of a folder
│   ├── read_spec_file()          # UTF-8 (errors=replace) for text; pypdf for PDF
│   ├── consolidate_spec_files()  # A folder's spec files as one document, one `## <filename>` section each
│   └── read_product_spec()       # The workspace's `product_spec_dir` as one document (FR-101)
├── spec_slice.py         # Per-call spec context assembly (ADR-0008 item 3)
│   ├── tier1_preamble()          # Text before the first EPIC/FEAT/STORY heading
│   ├── cross_cutting_context()   # Region minus each story's heading span (keeps trailing cross-cutting sections and the architecture doc)
│   ├── scoped_slice()            # Requirement bodies for the in-scope stories plus parent feature/epic and ACs, read from state.db
│   ├── resolve_scope()           # current story, else batch_patched_story_keys, else the batch's stories from the DB
│   └── apply_to_messages()       # Narrow messages[0]'s spec region; extract inserted as a later message; unresolved scope returns the input unchanged
├── spec_usage.py         # Measurement: did an LLM call use the anchored spec region? (ADR-0008 item 2)
│   ├── split_spec_region()       # Locate the spec region in an anchored system prompt
│   ├── SpecIndex / build_index() # Requirement blocks of the region plus distinctive word shingles
│   ├── measure_call()            # cited (names an ID found only in the region) / echoed (reproduces region-only shingles)
│   └── maybe_emit()              # Emits spec_region_usage event, never raises; gateway calls it when debug.measure_spec_usage is on
├── stall_watchdog.py     # Off-event-loop watchdog that makes a wedged dispatch diagnose itself
│   ├── watch()           # Context manager around a dispatch; soft_seconds <= 0 disables; never raises, cancels or retries
│   ├── mark_phase()      # ContextVar-based phase marker, a no-op when nothing watches
│   ├── _monitor_loop() / _tick()  # Lazy daemon thread polling the in-flight register every 5s
│   ├── _dump()           # Writes ~/.harness/stalls/stall_*.txt: in-flight register, every asyncio task's await chain, all thread stacks (faulthandler)
│   ├── _arm_hard()       # faulthandler.dump_traceback_later as a GIL-proof backstop, armed only once a scope is already suspect
│   └── inflight_snapshot()       # (label, phase, elapsed) per watched scope
├── static/               # Packaged web-UI assets served by `teane web` at /static/ (operator override dir checked first)
│   ├── css/                     # app.css (layout/Carbon scaffolding) + tokens.css (design tokens + Carbon compat layer)
│   ├── js/dashboard.js          # Vanilla-JS enhancements: table sort/filter, toasts, CSRF form wiring, SSE streams, config-tree add/remove handlers
│   ├── icons/sprite.svg         # Carbon icon <symbol> sprite referenced as /static/icons/sprite.svg#i-<name>
│   ├── fonts/README.txt         # Empty vendor slot for IBM Plex Sans woff2 files (system-font fallback otherwise)
│   ├── vendor/                  # Pinned, locally served htmx 1.9.12, htmx-sse 1.9.12, Alpine 3.14.1 + LICENSES.md
│   ├── templates/starter-*.json # Three starter prompts (flask-todo, fastapi-notes, static-site) read by web_wizard.load_starter_templates()
│   └── favicon.ico
├── static_preflight.py   # Cheap static checks over the generated workspace, before the sandbox runs
│   ├── run_static_preflight()     # Entry point; returns compiler_errors-shaped diagnostics, never raises, capped by `limit`
│   ├── plan_findings()            # certain / opinion / advisory tiers: what fails the build, what skips the sandbox, what has expired
│   ├── _undefined_name_diagnostics()  # One `ruff --isolated --select F821` run -> STATIC_UNDEFINED_NAME (skips files using dynamic-name markers)
│   └── _module_level_assert_diagnostics()  # Bare module-scope `assert` in production code -> MODULE_LEVEL_ASSERT_IN_PRODUCTION
├── story_loop.py         # Per-batch orchestration nodes (state of record: state.db)
│   ├── batch_planner_node()      # Feature-first batch selection; no LLM; empty story DB routes to HITL
│   ├── story_loop_node()         # Cursor to next story; zero-patch auto-advance; batch_complete when exhausted
│   ├── _next_story_in_batch()    # in_progress first, then bs.sequence; skips patched stories and stories with unmet intra-batch deps
│   ├── story_complete_node()     # Per-story outcome: done / blocked at repair cap / left in_progress
│   ├── batch_commit_node()       # Seal a batch, optional BATCH-N git commit, reset batch-scoped cursor and per-batch counters
│   ├── traceability_node()       # Regenerate STORIES.md + TRACEABILITY.md (with arch coverage) and log an audit summary
│   ├── route_after_batch_planner() / route_after_story_loop() / route_after_story_complete() / route_after_batch_commit()
│   │   └── route_after_story_loop  # Batch exhausted: enters verification at the first un-passed gate from batch_gate_progress
│   ├── _commit_for_story() / _commit_for_batch() / _stage_and_commit()  # Git commit helpers
│   ├── _recover_batch_files()    # Rebuild a batch's modified files from disk (batches.started_at) after a resume
│   └── STORY_ZERO_PATCH_CAP      # Default 3; overridable via state['story_zero_patch_cap']
├── story_state.py        # SQLite state store for stories, batches, requirements, ACs and their links
│   ├── SCHEMA_VERSION            # 9; forward-only migrations (_migrate_v3_to_v4, v4_to_v5 are clean-slate; v5_to_v6 to v8_to_v9 are additive)
│   ├── open_story_db() / state_db_path() / app_name_for_workspace()  # Global DB (~/.harness/state.db, TEANE_STATE_DB override); rows scoped by workspace basename
│   ├── Features / requirements    # create_features, list_features, ensure_feature, create_requirements, list_requirements, ensure_requirement
│   ├── Stories                    # create_stories, list_stories, get_story, get_planned_stories, mark_in_progress / mark_done / mark_blocked / mark_reopened
│   ├── _assign_story_keys()       # Keep the planner's spec-style key when unused; else next free STORY-NNN; create_stories maps depends_on to stored keys
│   ├── Acceptance criteria        # create_acceptance_criteria, list_acceptance_criteria, get_ac_by_key, add_ac_checks, screen_criteria_unverified
│   ├── Link tables                # link_story_to_requirements (story_satisfies_req), link_test_to_ac (test_verifies_ac with provenance), link_file (file_links)
│   ├── Batches                    # start_batch, complete_batch, story_keys_for_batch, files_for_batch, set_batch_committed_sha
│   ├── Coverage queries           # requirements_without_satisfying_story (hierarchical roll-up), acs_without_verifying_test
│   ├── Acceptance deferrals       # record_acceptance_deferral, clear_acceptance_deferral, list_acceptance_deferrals (ADR-0006)
│   ├── seal_batch_atomically()    # One-transaction batch seal
│   ├── rollback_unlinked_done_stories()  # Downgrade done stories with no file_links to blocked
│   ├── record_defect / resolve_defects_for_story / record_test_run / record_commit
│   ├── purge_state_db() / purge_state_db_all() / workspace_is_agile_managed()
│   └── regenerate_markdown_views()  # Render docs/STORIES.md and docs/TRACEABILITY.md from the DB
├── style_guides.py       # Technology-specific style-guide loader for patcher/repair prompts
│   ├── load_style_guides()       # Project overrides ({workspace}/style_guides/) win over shipped harness/style_guides/ on filename collision
│   ├── _load_style_guides_markdown()  # Stack-tag filtering via applies_to frontmatter plus per-file byte cap
│   └── DEFAULT_MAX_FILE_CHARS / DEFAULT_MAX_TOTAL_CHARS  # 24576 / 49152
├── style_guides/         # Per-technology coding style guides (10 files: css, html, java, javascript, nodejs, python, react, sql, typescript, web-design-system)
│   └── <name>.md                # `applies_to: [tags]` frontmatter; loaded by style_guides.load_style_guides() into the patching prompt
├── task_dispatcher.py    # Async/sync shell-command runner with timeout, env control and bounded parallelism (no production caller)
│   ├── TaskDispatcher    # run_task / run_parallel / run_task_sync
│   └── TaskError         # Carries returncode, stdout, stderr
├── test_contradiction.py # Machine-checkable contradictions in generated tests (AST only)
│   ├── Contradiction              # One proven same-input / opposite-expectation pair
│   ├── find_contradictions()      # Single-file detector
│   ├── find_contradictions_across()  # Same normalised call required to raise in one test and succeed in another, across a batch (ADR-0002 gate)
│   ├── _BindingSubstituter / _normalize_call()  # Substitutes local bindings so `X(contact)` with different `contact` values is NOT "identical input"
│   ├── _TestFnScanner.state_dependent_sigs()    # A signature seen both bare and under pytest.raises in one test is state-dependent and proves nothing
│   ├── is_raises_call()           # Shared pytest.raises predicate (also used by contract_tests)
│   └── immutable_patch_reason()   # `patch()` targets on immutable built-in types (datetime.date, builtins.str ...) can never run
├── test_guides/          # Per-stack test-generation guidance (java, javascript, python, typescript)
│   └── <lang>.md                # `applies_to: [<stack>]` frontmatter; loaded by test_generation.py through the style-guides loader
├── test_hygiene.py       # Static checks on generated tests whose defects make correct production code look wrong
│   ├── module_level_client_diagnostics()  # TestClient(...) built at import in an env-configured app -> TEST_CLIENT_BOUND_AT_IMPORT
│   ├── naive_date_diagnostics()   # Standard-library date.today()/datetime.today()/now()/utcnow() (resolved through the file's imports, never an app's own clock) in tests against a UTC app -> NAIVE_LOCAL_DATE_IN_TEST, one per line; files using freezegun/time_machine are skipped
│   └── run_test_hygiene_checks()  # Both checks; never raises; advisory only (run_static_preflight and the test-author gate)
├── test_selfcheck.py     # Reviewer pass over a generated test's own computed expectations (ADR-0007 review-and-remediate shape)
│   ├── Finding                    # file, test, expectation, verdict, rule, correction
│   ├── build_selfcheck_messages() # Reviewer prompt: tests, mapped module sources, cross-cutting spec rules
│   ├── parse_selfcheck_findings() # Drops non-JSON, uncited, other-file and "not implemented yet" findings
│   ├── actionable()               # Only `contradicts` and `inconsistent` verdicts earn a correction
│   ├── build_remediation_message()# Author-facing correction prompt
│   └── review_generated_tests()   # One CODE_REVIEWER dispatch; never raises, skips when no reviewer is configured
├── test_triage.py        # Pre-repair test-failure triage (ADR-0005)
│   ├── FailureClass / TriageResult  # TEST_BUG vs CODE_GAP, with fingerprint, confidence, reason
│   ├── classify_diagnostic()      # Source-frame failure is always CODE_GAP; test-frame failure is TEST_BUG only on a high-confidence fingerprint
│   ├── _classify_test_frame()     # Fingerprints: undefined name, tuple row subscript, unresolved patch target, bad-symbol import, unfiltered caplog.records, TestClient re-raise
│   └── summarize_failures()       # Counts plus fingerprint histogram for repair-round telemetry and the triage gate
├── tool_dialects.py      # Recognise tool calls a model wrote as TEXT in foreign dialects
│   ├── extract_tool_invocations()  # Anthropic XML, Hermes/Qwen, Mistral, Llama python_tag, DeepSeek special tokens, Nemotron; then generic-JSON fallback; <think> spans stripped first
│   ├── to_read_file_dsl()        # Rewrite a read-style invocation as a canonical <<<READ_FILE>>> block
│   ├── unmapped_invocations()    # Invocations that cannot be translated, so the model can be told its syntax was not understood
│   ├── invocations_to_patch_blocks()  # Foreign-envelope edit calls -> PatchBlocks via tool_schemas.tool_call_to_patch_block
│   └── strip_reasoning()         # Remove <think>...</think> before extraction
├── tool_schemas.py       # Canonical native tool-use schemas mirroring the text DSL
│   ├── PATCH_TOOLS               # Model-facing: read_file, edit_file, create_file, rewrite_file, delete_file, move_file
│   ├── INTERNAL_ONLY_PATCH_TOOLS # delete_block, insert_at_block, insert_at_line, replace_line_range: defined and dispatchable, not advertised
│   ├── REPAIR_SIGNAL_TOOLS       # promote_deferred_diagnostics (repair only)
│   ├── DECOMPOSITION_TOOL        # submit_decomposition, used by decomposition_node
│   ├── to_anthropic_tools() / to_openai_tools()  # Provider wire-shape adapters
│   ├── to_strict_schema() / with_strict() / strip_strict()  # Close schemas (additionalProperties:false, all required) for strict mode; strip as the provider-rejection recovery
│   ├── to_anthropic_tool_choice() / to_openai_tool_choice()  # Canonical auto / required / <name> -> provider shape
│   ├── resolve_tool_choice_for_thinking()  # Downgrade a compelled choice to auto where thinking mode rejects it
│   ├── validate_tool_choice()    # Drop a choice that would 400 (no tools, unknown name)
│   └── tool_call_to_patch_block() / tool_calls_to_patch_blocks() / tool_call_to_dsl()  # Tool calls -> PatchBlock or text DSL; the point where native and DSL paths converge
├── traceability.py       # SQL-backed requirement and AC traceability audit (read-only query layer)
│   ├── UntracedRequirement / UntestedCriterion  # Gap records
│   ├── TraceabilityReport        # Totals, gap lists, req/ac coverage percentages
│   │   └── has_req_gap() / has_ac_gap() / has_failures()  # Split gap predicates vs the union
│   ├── audit_workspace()         # Two story_state queries; returns None when the workspace or DB is unusable
│   └── format_report()           # Markdown block
├── untrusted.py          # Prompt-injection defence for externally sourced text
│   ├── fence_untrusted() # Wrap content in BEGIN/END UNTRUSTED EXTERNAL DATA banners with a data-not-instructions notice
│   ├── neutralize_control_tokens()  # Split <<< / >>> and the fence banner phrase with zero-width spaces so injected text cannot forge a tool call or close the fence
│   └── CHANGE_REQUEST_PROVENANCE_NOTE  # Framing line for ingested change requests (task, but externally authorable)
├── vendor/
│   └── Dockerfile.builder       # Source of the pinned "kitchen-sink" sandbox builder image (ubuntu:22.04 + uv-managed Python 3.12, Node 20, pytest/jest toolchains, Python Playwright + Chromium; no JDK)
├── web_asset_scan.py     # Static asset-reference scanner for web apps
│   ├── AssetRefDiagnostic         # Unresolved reference, with a suggested path and compiler-style formatting
│   ├── scan_web_asset_references()# HTML (link/script/img/source/video/audio/a), CSS url()/@import, JS relative imports; skips remote/data/anchor refs
│   ├── _suggest_path()            # Unique-basename or one-character-stem match elsewhere in the workspace
│   └── main()                     # `python -m harness.web_asset_scan <ws>`: exit 1 + `file:line:col: error:` lines (used by the static-web Makefile skill; in-process via lintgate_node)
└── web_wizard.py         # Web-first onboarding wizard library (no HTTP)
    ├── wizard_state() / WizardState   # Home-page state: needs_setup / no_sessions / has_sessions (never raises; degrades to needs_setup)
    ├── build_default_config()         # Minimal valid config.json body for one provider/model
    ├── apply_wizard_choice() / ApplyResult  # Writes config.json atomically + (remote providers) API key to env.sh; validates strictly afterwards
    ├── write_env_sh()                 # Sourceable ~/.teane/env.sh (or $TEANE_HOME), single-quoted exports, mode 0600, merges with existing lines
    ├── DEFAULT_MODELS_BY_PROVIDER / PROVIDER_ENV_VAR  # anthropic / openai / deepseek / moonshot / ollama catalogue
    └── load_starter_templates() / StarterTemplate  # Reads static/templates/starter-*.json for the "no sessions yet" cards
```

### 3.2 Data Flow

**Startup (every flow).** User prompt + workspace → CLI; config load and strict validation; `GitGuardian` stashes a dirty tree and creates the patch branch (a no-op stub with `--git false`); the `SecretScanner` registers the global redactor; the Gateway is built from the model registry; `run_graph()` calls `create_initial_state()` and enters the graph.

**One graph.** `build_graph()` in `harness/graph.py` is the only `StateGraph` construction. It registers **37 nodes** (39 vertices counting START and END), 15 fixed edges and 24 conditional-edge sources (including START). The flows (`build`, `patch`, `deploy`, `test`) and the modes (acceptance on/off, discovery on/off, change-request mode) do not build different graphs: `route_after_start` picks the entry node, and conditional routers plus self-guarding nodes (config flags) decide what runs. A node that is a no-op unless a flag is on is marked PASS-THROUGH in §3.3.

#### Flow entry, discovery and the verification spine

```
route_after_start (START, first match wins)
  flow=deploy ............................. deployment_node ─► installation_doc_node ─► END
  flow=patch + generate_specs ............. reverse_spec_node ────────┐│
  change_request_mode ..................... ingest_change_requests ──┐││
  skip_discovery .......................... decomposition_node ──────┼┼┼─┐
  default (build) ......................... requirements_discovery ◄──┴┴┘ │ │
                                                  │                      │ │
   ┌─ DISCOVERY (REQUIREMENTS → ARCHITECTURE) ──────────────── ─────────┐  │ │
   │ *_discovery_node ─► discovery_interview_loop ⟲ (route_after_discovery)│ │
   │        ▲                    │ done/cap                            │  │ │
   │        └─ critical unknowns ┘ ▼                                   │  │ │
   │                      write_spec_node ─► spec_review_node (no-op w/o │  │ │
   │                      doc_reviewer_primary)                         │  │ │
   │                                 └─► human_gatekeeper_node ◄───────┘  │ │
   │      refine → *_discovery (or decomposition)                            │ │
   └──────────────────────────────────────────────────────────────────────┘ │
     approve: REQ → architecture_discovery                                  │ │
              ARCH → [story_reopen →] decomposition_node ───────────────────┘
              STORIES → batch_planner_node

 verification spine (run once per batch, entered from story_loop_node):
 patching_node → speculative_node(pass-through unless enabled) → test_generation_node
   → lintgate_node → diagnostics_node → compiler_node ─exit 0─► acceptance_node (no-op, no batch)
   → code_review_node(no-op w/o reviewer) → security_scan_node ─clean─►
   end_of_session_regression_node → deployment_node | installation_doc_node
   → installation_doc_node(no-op unless install_doc) → END
 failures anywhere on the spine → repair_node → diagnostics_node → compiler_node (loop)
 HITL (human_intervention_node) → compiler_node | END | decomposition_node | traceability_node
```

#### Batch topology, decomposition through end-of-session

```
decomposition_node ──fail──► human_intervention_node
   ▼
spec_reconciler_node ⟲ requirement_gap_fill_node (cap max_requirement_gap_fill_cycles)
   │ reconcile_failed / gap at cap ──► human_intervention_node
   ▼ (optional, flag-gated)
semantic_coverage_review_node ─► decomposition_quality_review_node ─► human_gatekeeper_node (STORIES)
   │ enforced gap ► END                      │ enforced gap ► END       │ approve
   ▼                                                                    ▼
┌──────────────────────────────► batch_planner_node ◄─────────────────────┐
│       all done / stalled ─► traceability_node          │ batch_planned    │
│                               (see tail below)         ▼                  │
│                                              story_loop_node ◄──┐         │
│                        batch not complete ───────► patching_node┘         │
│                        (per-story, sequential; HITL on no-progress)       │
│            batch_complete (resume markers: compile_passed / review_passed │
│                           can skip ahead to code_review / batch_commit)   │
│                                              ▼                            │
│        speculative_node (pass-through unless enabled)                     │
│              ▼                                                            │
│        test_generation_node ◄──────────────────────────────────┐          │
│          1st pass: DEFERS (unit tier waits for acceptance)     │          │
│          ▼ (also compiler_errors → repair_node; llm_behavior → HITL)       │
│        lintgate_node ─► diagnostics_node ─new type errs─► repair_node      │
│                              ▼                                  │          │
│        compiler_node ◄──────────────────────────────────────────┘          │
│          │ exit≠0 ► repair_node ► diagnostics ► compiler   (caps ► HITL)   │
│          │ no tests collected ► test_generation_node                       │
│          ▼ exit 0                                                          │
│        acceptance_node (pass-through unless acceptance.enabled)            │
│          ├ attributable, rounds left ──────────► repair_node ► diagnostics │
│          ├ unit tier pending ──────────────────► test_generation_node (2nd) ┘
│          │    (2nd pass: lintgate ► diagnostics ► compiler ► acceptance;
│          │     acceptance NOT re-run if born green and no repair since)
│          ▼ otherwise                                                       
│        code_review_node (no-op w/o code_reviewer_primary)                  
│          ├ repatched ► compiler_node ► acceptance_node ► code_review_node  
│          ▼ clean, current_batch_id>0                                       
│        batch_commit_node (seal: stories done, BATCH-N commit, reset state) ─┘
│
tail (batch_planner: nothing left):
  traceability_node ─► security_scan_node ─findings(<2 attempts)─► repair_node ► diagnostics ► compiler
        │ clean, first visit                  ▲ (compiler ► acceptance ► code_review ► security_scan again)
        ▼ (autofix edited green tree ► compiler_node first)
  end_of_session_regression_node ─fail─► repair_node (cap 3) ─► HITL
        │ clean (second security visit skips this gate)
        ▼
  destination (graph._resolve_post_eos_destination):
     --deploy-dev ................................ deployment_node (build, verify, promote)
     build of a packageable app, verify_image .... deployment_node (build and verify only)
     otherwise ................................... installation_doc_node
     failed deploy since repaired ................ deployment_node again, up to deployment.max_deployment_attempts, then HITL
  deployment_node: application failures ► repair_node; refused/environment/config/credential (blocked) ► END
```

#### Edge reference

Fixed edges (`add_edge`):


```
reverse_spec_node                   -> requirements_discovery_node
ingest_change_requests_node         -> reverse_engineer_architecture_node
reverse_engineer_architecture_node  -> requirements_discovery_node
requirements_discovery_node         -> discovery_interview_loop
architecture_discovery_node         -> discovery_interview_loop
write_spec_node                     -> spec_review_node
story_reopen_node                   -> decomposition_node
requirement_gap_fill_node           -> spec_reconciler_node
traceability_node                   -> security_scan_node
speculative_node                    -> test_generation_node
lintgate_node                       -> diagnostics_node
repair_node                         -> diagnostics_node          (never directly to compiler_node)
```

Conditional edges (router → target: condition):


**START** — `route_after_start` (module-level; precedence is first-match, top to bottom)
1. `flow == deploy` -> `deployment_node`
2. `flow == patch` and `generate_specs` -> `reverse_spec_node`
3. `change_request_mode` -> `ingest_change_requests_node`
4. `skip_discovery` -> `decomposition_node` (a patch never reaches this step: `teane patch` refuses to start without change requests, so a patch is taken by step 2 or 3)
5. default -> `requirements_discovery_node`
(`story_reopen_node` is not a START target; it is reached through the gatekeeper below.)

**discovery_interview_loop** — `route_after_discovery`
- `hitl_suspend` -> END
- `discovery_question_count >= max_discovery_iterations` (default 10) -> `write_spec_node`
- `user_done_with_critical` -> gate-matched discovery node (ARCHITECTURE -> `architecture_discovery_node`, else self-loop `discovery_interview_loop`)
- `discovery_complete` or (incomplete but 0 critical remaining) -> `write_spec_node`
- incomplete with critical unknowns -> gate-matched discovery node (REQUIREMENTS / ARCHITECTURE)

**spec_review_node** — `route_after_spec_review`: `skip_discovery` or `node_state.skipped` -> `human_gatekeeper_node`; non-empty `reviewer_followups` -> `discovery_interview_loop`; else -> `human_gatekeeper_node`.

**human_gatekeeper_node** — `route_after_gatekeeper` (by `current_gate` x `gatekeeper_action`)
- `suspend` -> END
- `refine`: REQUIREMENTS -> `requirements_discovery_node`; ARCHITECTURE -> `architecture_discovery_node`; STORIES -> `decomposition_node`
- approve/manual: REQUIREMENTS -> `architecture_discovery_node`; ARCHITECTURE -> `story_reopen_node` if flow==patch and DONE stories exist, else `decomposition_node`; STORIES -> `batch_planner_node`; anything else -> END

**decomposition_node** — `route_after_decomposition`: `decomposition_failed` -> `human_intervention_node`; else -> `spec_reconciler_node`.

**spec_reconciler_node** — `route_after_spec_reconciler`
- `reconcile_failed` -> `human_intervention_node`
- `early_req_coverage_gap`: if `traceability.gap_fill` (default True) and `max_requirement_gap_fill_cycles` > 0 and cycles < cap -> `requirement_gap_fill_node` (loops back to reconciler); else -> `human_intervention_node`
- else `traceability.semantic_review` -> `semantic_coverage_review_node`
- else `_decomp_quality_target`: `decomposition.quality_review` -> `decomposition_quality_review_node`, else `human_gatekeeper_node` (STORIES gate)
- (END is in the target dict but this router never returns it)

**semantic_coverage_review_node** — `route_after_semantic_review`: `semantic_coverage_gap` (enforced) -> END; else `decomposition_quality_review_node` if `quality_review` else `human_gatekeeper_node`.

**decomposition_quality_review_node** — `route_after_decomposition_quality`: `decomposition_quality_gap` -> END; else -> `human_gatekeeper_node`.

**batch_planner_node** — `route_after_batch_planner`: `batch_planned` -> `story_loop_node`; `decomposition_missing` -> `human_intervention_node`; else (all done or stalled) -> `traceability_node`.

**story_loop_node** — `route_after_story_loop`: not `batch_complete` -> `patching_node`. When `batch_complete`, consult `batch_gate_progress[batch]`: `compile_passed` false -> `speculative_node` (full chain); compile true & `review_passed` false -> `code_review_node`; both true -> `batch_commit_node`.

**patching_node** — `route_after_patching`: no-progress failsafe tripped -> `human_intervention_node`; `consecutive_zero_patch_rounds >= 2` and NOT story mode -> `human_intervention_node` (in story mode this rail is suppressed; the per-story cap owns it); `current_batch_id>0` and `current_story_id` set -> `story_loop_node`; else -> `speculative_node`.

**test_generation_node** — `route_after_test_generation`: `llm_behavior` or `env_misconfig` -> `human_intervention_node`; `compiler_errors` populated (TEST_FAILURE) -> `repair_node`; else -> `lintgate_node`. (A deferral return has neither, so a deferred unit tier flows on to `lintgate_node`.)

**diagnostics_node** — `route_after_diagnostics` (never escalates to HITL): -> `repair_node` only when status ok/partial, NEW diagnostics > 0, budget > 0, no-progress not tripped, `total_repairs < max_patch_repair_iterations`, and `diagnostics_rounds_since_compile <= diagnostics.max_rounds` (default 2); otherwise -> `compiler_node`.

**compiler_node** — `route_after_compiler` (first match)
1. `budget_remaining_usd <= 0` -> `human_intervention_node`
2. no-progress failsafe tripped -> `human_intervention_node`
3. `exit_code == 0` -> **`acceptance_node`** (router returns the legacy literal `"security_scan_node"`; the dict maps it to `acceptance_node`)
4. env_misconfig / build_command_blocked / build_env_timeout / build_command_cd_missing / llm_silent -> `human_intervention_node`
5. `no_tests_collected`: with source -> `test_generation_node`; without -> `human_intervention_node`
6. `repair_control.decide` says stop (§5.123) -> `human_intervention_node`
7. otherwise -> `repair_node`

**acceptance_node** — `_route_after_acceptance_then_unit_tier(route_after_acceptance)`: `acceptance_attributable` -> `repair_node`; else `code_review_node`, **except** when the batch deferred its unit tier and has not generated it (`unit_birth.pending`) -> `test_generation_node`.

**code_review_node** — `route_after_code_review`: `repatched` -> `compiler_node`; `current_batch_id > 0` -> `batch_commit_node`; else `current_story_id` set -> `story_complete_node` (legacy); else -> `security_scan_node` (monolithic).

**batch_commit_node** — `route_after_batch_commit`: always -> `batch_planner_node`.
**story_complete_node** — `route_after_story_complete`: always -> `story_loop_node`.

**security_scan_node** — `route_after_security_scan`
- budget <= 0 -> `human_intervention_node`
- findings present: `loop_counter["security_scans"]` (scans that found something) `>= hard ceiling` (`max_security_fix_attempts` x `hard_ceiling_multiplier`, default 2x3) -> HITL; `loop_counter["security"]` (the most repair rounds any finding still present has had, from `security_tries`) `>= max_security_fix_attempts` (2) -> HITL; else -> `repair_node`
- clean: `autofix_needs_reverify` (an autofix, or a finding silenced at its line) -> `compiler_node`; `compiler.pre_exit_verify` and `pending_mutations` and not yet verified -> `compiler_node`; `end_of_session_regression_repair == 0` (first clean visit) -> `end_of_session_regression_node`; else (`_resolve_post_eos_destination`-equivalent): see §5.110 — deployment succeeded or skipped -> `installation_doc_node`; failed and repaired -> `deployment_node` (cap `deployment.max_deployment_attempts`, then HITL); `dev_deployment`, or a build of a packageable app with `build.verify_image` -> `deployment_node`; else `installation_doc_node`
- (END is in the dict; router never returns it)

**end_of_session_regression_node** — `route_after_end_of_session_regression`: budget <= 0 -> HITL; `exit_code == 0` -> `_resolve_post_eos_destination` (same deployment/`installation_doc_node` decision as above); failing and counter >= `max_end_of_session_regression_cycles` (3) -> HITL; failing -> `repair_node`.

**deployment_node** — `route_after_deployment`: `deployment.success` or `deployment.skipped` -> `installation_doc_node`; `compiler_errors` and attempts < `max_deployment_attempts` (3) -> `repair_node`; at cap or neither success nor errors -> `human_intervention_node`.

**installation_doc_node** — `route_after_installation_doc`: not `traceability_blocked` -> END; blocked and `traceability_block_cycles < TRACEABILITY_BLOCK_CYCLE_CAP` (2) -> `human_intervention_node`; blocked at cap -> END (after rolling unlinked DONE stories back to blocked).

**human_intervention_node** — `route_after_hitl`: `hitl_suspend` or `hitl_abandon` -> END; trigger `decomposition_validation_failed`/`decomposition_missing` -> `decomposition_node`; trigger `traceability_block` -> `traceability_node`; anything else (including after a hint or manual edit) -> `compiler_node`. There is no HITL -> `repair_node` edge.

Edges present only in some modes/flows:
- Discovery chain (`requirements_discovery_node`, `architecture_discovery_node`, `write_spec_node`, `spec_review_node`, `human_gatekeeper_node` REQUIREMENTS/ARCHITECTURE): build flow without `skip_discovery`; patch flow with `generate_specs` (after `reverse_spec_node`); CR mode (after `ingest_change_requests_node`).
- Story spine (`decomposition_node` ... `traceability_node`): every build and patch; entered from the ARCHITECTURE gate or directly from START when `skip_discovery`.
- `story_reopen_node`: only via the gatekeeper ARCHITECTURE approve, flow=patch, DONE stories exist.
- `requirement_gap_fill_node`, `semantic_coverage_review_node`: gated by `traceability.gap_fill` / `traceability.semantic_review`. `decomposition_quality_review_node`: routed to only when `decomposition.quality_review` (node also self-guards).
- `acceptance_node` is on the compile-green edge in EVERY mode, but does real work only in batch mode with `acceptance.enabled`; deploy and test runs (no batch) pass straight through to `code_review_node`.
- `test_generation_node` re-entry from `acceptance_node`: only batch mode + `acceptance.enabled` + `test_generation.characterization_unit_tier`.
- `story_complete_node`: legacy; reached only if `current_batch_id == 0` and `current_story_id` set.
- Deploy flow: START -> `deployment_node` -> `installation_doc_node` -> END; application failures branch to `repair_node` -> `diagnostics_node` -> `compiler_node` -> ... which re-enters the post-compile tail, ending in `deployment_node` again.
- `teane test` does not enter the graph (§5.125).

> **Patch preconditions:** `teane patch` stops with an error (exit 2) when the workspace holds no source code, and (exit 1) when `change_requests/` holds no pending file, before any run starts.

### 3.3 State Mutation per Node

Keys written by each node, extracted from each node's returned state fragment. `ns` = keys inside `node_state`, `lc` = keys inside `loop_counter`; everything else is a top-level `AgentState` field (§6.1). Top-level lists are complete as far as static extraction can see; nested `node_state` / `loop_counter` lists for the large nodes (`repair_node` alone writes ~40 loop counters) are representative. `graph.` means `harness/graph.py`.

### Entry / flow-specific nodes

| node | function | responsibility | state keys written |
|---|---|---|---|
| `ingest_change_requests_node` | graph.ingest_change_requests_node | Reads `change_requests/` folder, replaces seed prompt with consolidated CR text | `messages`, `change_request_files`, `skip_discovery` (forced False), `stories_db_path`, `exit_code` (error path only) |
| `reverse_engineer_architecture_node` | graph.reverse_engineer_architecture_node | One-shot synthesis of SPEC_ARCHITECTURE.md for a repo that lacks one (CR mode). PASS-THROUGH (file-stat only) when `docs/SPEC_ARCHITECTURE.md` already exists; budget-gated by `change_requests.reverse_engineer_budget_usd` | `spec_architecture_path`, `budget_remaining_usd` |
| `reverse_spec_node` | graph.reverse_spec_node | flow=patch + `generate_specs`: reverse-engineer SPEC drafts from the codebase and the product specification folder (`spec_files.read_product_spec`) via planning LLM; appended to messages as a system note, NOT written to disk | `messages`, `budget_remaining_usd`, ns{error} |
| `story_reopen_node` | graph.story_reopen_node | Patch: LLM re-classifies existing DONE stories (unaffected / reopen) against the revised spec; flips DONE→REOPENED in the DB | `budget_remaining_usd`, ns{story_reopen_verdicts, story_reopen_reopened} |

### Discovery / spec / gate nodes

| node | function | responsibility | state keys written |
|---|---|---|---|
| `requirements_discovery_node` | graph.requirements_discovery_node | Planning-LLM cross-examination (8 sectors) → grouped questions JSON; follow-ups on later passes | `messages`, `budget_remaining_usd`, `discovery_questions`, `current_gate`="REQUIREMENTS", ns{discovery_complete, discovery_question_count, discovery_critical_remaining, current_node, error} |
| `architecture_discovery_node` | graph.architecture_discovery_node | Same, for architecture (8 sectors) | same keys, `current_gate`="ARCHITECTURE" |
| `discovery_interview_loop` | cli.discovery_interview_loop | Interactive stdin Q&A (Enter accepts suggested answer; /done, /skip, /suspend). Self-loops via router | `messages`, ns{discovery_complete, user_done_with_critical, discovery_critical_remaining, hitl_suspend/suspended_from on /suspend} |
| `write_spec_node` | graph.write_spec_node | Serialises the Q&A transcript to `docs/SPEC_REQUIREMENTS.md` / `SPEC_ARCHITECTURE.md` by `current_gate`; once the review has revised that document (`review_spec:<gate>`), adds the answers given since the last write (`spec_written_messages:<gate>`) under "Answers from the discovery interview" instead of replacing it (a later round joins that section); written atomically | `current_gate`, ONE of `spec_requirements_path` / `spec_architecture_path` (chosen by gate), ns{current_node, spec_written, spec_write_error} |
| `spec_review_node` | graph.spec_review_node | Doc-reviewer LLM critiques the spec, planning model revises. For REQUIREMENTS both are also given the product specification (every `.txt`/`.md`/`.pdf` in `product_spec_dir`, cut at `node_throttle.spec_review_product_spec_chars`) to find and restore dropped requirements (FR-101). After the rewrite, `_dropped_passes` (`harness/spec_dropped.py`) has the reviewer model say what of each listed item the document still does not state, sends only that back to the planning model up to `node_throttle.spec_dropped_restore_passes` times (written only when fewer items are missing and `_rewrite_losses` finds nothing), and appends what is left to the review file (`dropped_still_missing`); it runs before the layering passes, which then lay out what it added. File paths are then settled by reading the two documents (`harness/spec_paths.py`, FR-101): a planned Python file no `import` can name is renamed, and each story's `Module placement` follows the architecture's file inventory; `cmd_run` does the same before the architecture is written (names only) and before stories are planned. For ARCHITECTURE the reviewer (`_ARCHITECTURE_REVIEW_SYSTEM_PROMPT`) asks for `structural_gaps` instead: behaviour in SPEC_REQUIREMENTS.md that no component, endpoint, field, job or screen would own, never restated wording and never the controls, state or handlers inside a named component; contradictions are only the architecture disagreeing with a stated requirements rule, and a disagreement inside the requirements is marked `REQUIREMENTS-INTERNAL`. The rewrite (`_ARCHITECTURE_REVISE_RULE`) names the story by id, copies no requirement text, closes each gap with the smallest addition, leaves other sections as they are, follows the requirements' rules and never changes a rule to fit an example; the size before and after is logged. A cut-off rewrite is continued by whole lines (`_continue_on_length(document=True)` + `_join_document_chunks`, on `continue_on_length.planning`); one still incomplete is not written. Review of cf14b7b: the architecture review and rewrite read the requirements through `_requirements_for_review` (cut at `node_throttle.spec_review_requirements_chars`, assumptions and the `Checked by hand` table always kept); the requirements rewrite gets `_REQUIREMENTS_REVISE_RULE` (correct the example, never the rule; invent no decision); neither rewrite is given `followup_questions`, and the architecture's only `structural_gaps` and non-`REQUIREMENTS-INTERNAL` contradictions (`_critique_for_rewrite`); a rewrite that `_rewrite_losses` finds smaller than `node_throttle.spec_revise_min_size_ratio` of the original, or missing a section heading, or (requirements) an id outside the traceability matrix, a criterion title or a hand-check row, each compared after `_fold`, is not written (`rewrite_refused`); the rewrite call is `_dispatch_rewrite` (continuation, cut-off refusal); the write is atomic; the JSON repair asks for the review's own keys. Review cycles are counted per document (`review_spec:<gate>`, `loop_counter_keys.SPEC_REVIEW_COUNTERS`). Once the cycles are spent, answers left under "Answers from the discovery interview" are worked in by `_work_in_answers`. A review that fails still charges what it spent. For REQUIREMENTS, once no follow-up questions remain, the node runs the specification check (ADR-0017) before the human gate. PASS-THROUGH when `doc_reviewer_primary` is unset; DEPLOYMENT gate always short-circuits; only REQUIREMENTS/ARCHITECTURE reviewed | `reviewer_comments_requirements`, `reviewer_followups`, `discovery_questions`, `messages`, `token_tracker`, `budget_remaining_usd`, lc{review_spec, review_spec:<gate>}, ns{current_node, skipped} |
| `human_gatekeeper_node` | cli.human_gatekeeper_node | Per-gate HITL review menu (REQUIREMENTS / ARCHITECTURE / STORIES / DEPLOYMENT): approve / refine / manual / suspend | `messages` (refine feedback), `loop_counter` (resets patching/repair/compiler/total_repairs), `current_gate`, ns{gatekeeper_action, hitl_suspend, suspended_from} |

### Decomposition / story / batch nodes

| node | function | responsibility | state keys written |
|---|---|---|---|
| `decomposition_node` | decomposition.decomposition_node | LLM decomposes the approved spec into features/stories, persists to `.teane/state.db`, regenerates STORIES.md; augment mode when stories exist | `stories_db_path`, `arch_summary`, `current_gate`="STORIES", `budget_remaining_usd`, `exit_code` (error), ns{decomposition_complete, decomposition_failed, story_count, story_keys, feature_count, feature_keys, stories_md_path, summary, augment_mode, augment_existing_count, error} |
| `spec_reconciler_node` | spec_reconciler.spec_reconciler_node | Deterministic: spec IDs/titles/ACs are authoritative over the LLM's output; LLM contributes `scope_files` only. Flags early requirement-coverage gaps | `exit_code` (1 on enforced gap), ns{current_node, reconciled, skipped_reason, reconcile_failed, early_req_coverage_gap, error} |
| `requirement_gap_fill_node` | gap_fill.requirement_gap_fill_node | Drafts covering stories for uncovered FEATURE requirements, appends to spec, hands back to reconciler. Only reachable when `traceability.gap_fill` (code default True) and cycles < `max_requirement_gap_fill_cycles` | `loop_counter`{requirement_gap_fill_cycles}, `budget_remaining_usd`, `exit_code`, ns{current_node, gap_fill_cycle, gap_fill_story_keys} |
| `semantic_coverage_review_node` | semantic_review.semantic_coverage_review_node | Adversarial LLM check that stories satisfy each feature's intent. NOT self-guarded: skipped by routing unless `traceability.semantic_review`. Fail-open | `budget_remaining_usd`, `exit_code` (1 only if `semantic_review_enforce`), ns{current_node, semantic_coverage_findings, semantic_coverage_gap} |
| `decomposition_quality_review_node` | decomposition_review.decomposition_quality_review_node | ADR-0007 quality review of whole criteria + remediation written to the spec and synced to the DB; writes `docs/DECOMPOSITION_REVIEW.md`. PASS-THROUGH (`ns.skipped`) unless `decomposition.quality_review` (repo config: true; `quality_enforce` false) | `budget_remaining_usd`, `exit_code` (only if `quality_enforce`), ns{current_node, skipped, decomposition_quality_findings, decomposition_acs_remediated, decomposition_quality_gap} |
| `batch_planner_node` | story_loop.batch_planner_node | Deterministic DB: picks next feature-first batch of dependency-ready stories (up to `story_batch_size`), persists a `batches` row. No LLM | `current_batch_id`, `current_story_id`, `story_scope_files`, `batch_patched_story_keys`, `exit_code` (error), ns{current_node, batch_planned, all_complete, batch_id, story_keys, batch_size, feature_id, feature_key, decomposition_missing, stalled, outstanding_deps, done_count, total_count, reason, error} |
| `story_loop_node` | story_loop.story_loop_node | Advances cursor to next story in the batch; per-story zero-patch auto-complete (`STORY_ZERO_PATCH_CAP`=3); sets `batch_complete` when exhausted | `current_story_id`, `story_scope_files`, `story_modified_baseline`, `batch_patched_story_keys`, lc{story_zero_patch_rounds, consecutive_zero_patch_rounds}, ns{current_node, batch_complete, story_key, story_title, acceptance_criteria, auto_completed_story, auto_completed_zero_rounds, patched_in_batch, batch_id, blocked_count, reason, skipped} |
| `story_complete_node` | story_loop.story_complete_node | LEGACY per-story outcome recorder (mark done / blocked by `story_repair_cap`, optional per-story git commit). Only reached from `code_review_node` when `current_batch_id == 0` and `current_story_id` set (bypassing the batch planner) | `current_story_id`, `story_scope_files`, `story_modified_baseline`, `loop_counter`, ns{current_node, story_key, outcome, new_files, committed_sha, defect_id, skipped, reason} |
| `batch_commit_node` | story_loop.batch_commit_node | Seals a batch: marks stories done in one txn, counts blocked, optional `BATCH-N:` git commit, resets per-batch state | `current_batch_id`=0, `current_story_id`="", `story_scope_files`=[], `story_modified_baseline`=[], `batch_modified_files`=[], `batch_patched_story_keys`=[], `batch_gate_progress` (entry for sealed batch popped), `loop_counter` (per-batch counters reset, `story_zero_patch_rounds`={}, `progress_tracker` popped), ns{current_node, batch_id, stories_in_batch, marked_done, blocked_count, blocked_story_keys, batch_has_blocks, committed_sha, batch_files, skipped, reason} |
| `traceability_node` | story_loop.traceability_node | Regenerates `docs/STORIES.md` + `docs/TRACEABILITY.md` (+ architecture-coverage section) from the DB. Idempotent. In the graph it fires ONLY at end of the story loop (not per batch, despite its docstring) and on HITL re-entry | `arch_summary`, ns{current_node, skipped, stories_md, traceability_md, arch_coverage_emitted, audit_summary, reason} |

### Code generation / verification chain nodes

| node | function | responsibility | state keys written |
|---|---|---|---|
| `patching_node` | graph.patching_node | Patch LLM emits SEARCH/REPLACE tool-call patches, applied by the hybrid patcher; in story mode the story preamble carries ACs | `messages`, `modified_files`, `batch_modified_files`, `token_tracker`, `budget_remaining_usd`, `arch_summary`, `sticky_create_rejections`, lc{patching, consecutive_zero_patch_rounds, consecutive_all_allowlist_rejected_rounds, last_patching_story_id, story_zero_patch_rounds}, ns{current_node, patch_complete, patch_success, patch_fail, allowlist_rejections, patch_failures, allowed_paths, zero_rounds, current_story_id, files_seen_by_llm, llm_silent, hitl_trigger, budget_exhausted, error} |
| `speculative_node` | speculative.speculate_node | N parallel worktree variants, select winner. **PASS-THROUGH unless `speculative.enabled`** (repo config and code default: false) and the trigger (`after_n_repair_failures`) is met; fallback returns `ns.speculative.fallback=True` | `messages`, `modified_files`, `token_tracker`, ns{speculative:{...}} |
| `test_generation_node` | test_generation.test_generation_node wrapped by `graph._characterized_test_generation` | LLM unit-test generation for the just-patched source files + deterministic sandbox verification, one run per stack that got tests (§5.111). **Wrapper defers (writes nothing, charges nothing) when the batch's acceptance has not run yet** (`unit_birth.should_defer`: `test_generation.enabled` AND `test_generation.characterization_unit_tier` AND `acceptance.enabled` AND `current_batch_id>0` AND acceptance not yet seen for this batch); stamps `unit_tier_done_batch` on every return of a post-acceptance run. Returns `{}` when `test_generation.enabled` false; skips NFR/enabler-only batches | `messages`, `modified_files`, `generated_tests`, `exit_code`, `compiler_errors`, `token_tracker`, `budget_remaining_usd`, lc{test_generation, test_generation_zero_emit, unit_tier_deferred_batch, unit_tier_done_batch, unit_tier_born, unit_birth_quarantined, unit_birth_regenerated}, ns{current_node, test_generation:{status,...}, last_build_output, env_misconfig(+_symbol), llm_behavior(+_symbol)} |
| `lintgate_node` | lintgate.lintgate_node | Deterministic formatters/linters on the consumer-scoped file set (batch files in batch mode); creates-only formatting unless `lintgate.format_modified_files`. A linter's finding is kept with the content hash of the file it read, and repair is shown only those still true (`errors_now`). The planned-but-missing-file check covers the current batch | `messages`, ns{lintgate:{checked, formatted, linted, errors}, files_seen_by_llm} |
| `diagnostics_node` | diagnostics_gate.diagnostics_node | Read-only type-checker gate, HEAD-baseline diffed; NEW errors that would raise at run time go into `compiler_errors` (with fingerprint rotation). `ns.diagnostics.status="disabled"` pass-through when `diagnostics.enabled` false (repo config: true) | `compiler_errors`, `diagnostics_baseline`, `prior_diag_*` / `last_diag_*`, lc{diagnostics_rounds_since_compile}, ns{diagnostics:{status,new,total,...}} |
| `compiler_node` | graph.compiler_node | Clears the conditions the previous build set, then: deterministic sandboxed build/test run; classifies failures (env_misconfig, build_command_blocked, cd_missing, build_env_timeout, no_tests_collected); a re-patch whose review was cut short is put back to the copy from before it; on green: memory cleanse, clears `pending_mutations`, stamps `batch_gate_progress[batch].compile_passed`, resets stall tripwires | `exit_code`, `compiler_errors`, `prior_diag_*` / `last_diag_*`, `build_command` / `sandbox_config` / `allow_network` (only when adapted), `pending_mutations`=[] and `batch_gate_progress` (green only), memory-cleanse delta (messages), lc{compiler, diagnostics_rounds_since_compile reset, final_verify, missing_dep_consecutive_same, missing_dep_last_symbol, preemptive_rewire_used + stall-counter resets}, ns{current_node, static_preflight, last_build_output, env_misconfig(+_symbol), build_command_blocked(+_rule), build_command_cd_missing(+_dir), build_env_timeout, first_failure_*, no_tests_collected, no_tests_has_source, tests_not_collected, security_scan} |
| `acceptance_node` | acceptance_node.acceptance_node wrapped by `graph._acceptance_before_unit_tier` | ADR-0006/0016: record the checks each criterion needs, generate + run API scenarios for the batch's ACs against the compiled app (a pass on a screen criterion is recorded but the criterion stays `deferred:awaiting-screen` until its screen test passes), birth-check (regenerate scenarios that fail as broken tests), record outcomes in DB, park over-cap failures; then open every screen (§5.116) and run the screen tests (§5.117). **PASS-THROUGH unless `acceptance.enabled`** (repo config: true); also passes through when no stories in scope (batch 0), no runnable ACs, or no app client. Wrapper passes through without re-running when the unit tier was just born green and no repair ran since; stamps `acceptance_seen_batch` | `compiler_errors` (attributable failures appended, only in repair-round case), `loop_counter`{acceptance_repair, acceptance_repair_batch, acceptance_seen_batch, screen_repair, screen_repair_batch, screen_test_repair, screen_test_repair_batch}, `budget_remaining_usd`, ns{current_node, skipped, acceptance_attributable, acceptance_summary, screen_probe_status} |
| `repair_node` | graph.repair_node | Repair LLM with authority over code AND tests (test edits reviewed by `test_edit_review`); can call `run_tests`; deterministic autofix rules; asks `repair_control.decide` for the kind of round (§5.123) and `repair_opinion` for a second opinion | `messages`, `modified_files`, `batch_modified_files`, `token_tracker`, `budget_remaining_usd`, `promoted_codes_next_round`, `sticky_create_rejections`, lc{repair, total_repairs, repair_history, file_revert_counts, files_reverted_last, replace_block_misses_per_file, last_reflection_verdict (the second opinion), consecutive_zero_patch_rounds and consecutive_all_allowlist_rejected_rounds (cleared when an edit lands)}, ns{current_node, repair_context, repair_success, repair_fail, autofix, allowlist_rejections, patch_failures, allowed_paths, files_seen_by_llm, llm_silent, hitl_trigger, budget_exhausted, error} |
| `code_review_node` | graph.code_review_node | Independent reviewer LLM critiques the batch-scoped files; patcher may re-patch. Findings that repeat are merged and at most `node_throttle.code_review_max_findings` (20) are kept; a reply cut off at the token limit keeps the findings it finished. **PASS-THROUGH (`ns.skipped=True`) when `code_reviewer_primary` is unset, no gateway, cycle cap (`max_code_review_cycles`, default 1) reached, budget below `low_budget_skip_usd`, or no modified files in scope** | `modified_files`, `batch_modified_files`, `pending_mutations`, `reviewer_comments_code`, `token_tracker`, `budget_remaining_usd`, `batch_gate_progress` (`review_passed`, ONLY on the zero-findings path; skip paths do not stamp it), lc{review_code}, ns{current_node, skipped, repatched, findings_count, repatch_success, repatch_real_success, repatch_no_ops, repatch_total, code_review_revert_snapshot} |
| `security_scan_node` | security.security_scan_node | SAST + secrets (gitleaks/bandit/semgrep/trivy) + deterministic autofix; block-severity findings become `compiler_errors`. **Returns `{}` when `security_scan.enabled` is false** (default true) | `compiler_errors`, `modified_files` (autofix), `pending_mutations` (autofix appends), `arch_summary`, `messages`, `prior_diag_*`/`last_diag_*` (via fingerprint rotation), lc{security}, ns{security_scan:{passed, attempt, max_attempts, autofix_applied, autofix_needs_reverify, autofix_files, warnings, crashed_scanners, ...}} |
| `end_of_session_regression_node` | graph.end_of_session_regression_node | Phase G: ONE extra full build/test run after the first clean security scan; delegates by direct call to `compiler_node` (not via an edge) | everything `compiler_node` writes, plus lc{end_of_session_regression_repair}+=1, ns{current_node="end_of_session_regression", end_of_session_phase=True} |
| `human_intervention_node` | graph.human_intervention_node | HITL breakpoint: LLM escalation summary, then blocking `cli.hitl_menu_loop` (view/resume/hint/manual/budget/abandon/suspend). Returns the FULL state dict | `budget_remaining_usd` (`[b]` increase), `loop_counter` (iteration/trip counters reset, no-progress reset, `hitl_auto_resumes_*`), `messages` (injected hint), ns{hitl_trigger, hitl_escalation_summary, hitl_active, hitl_awaiting_input, hitl_resolved, hitl_suspend, hitl_abandon, hitl_auto_resume_cap_hit, hitl_terminated_reason, budget_terminated} |

### End-of-session / deployment nodes

| node | function | responsibility | state keys written |
|---|---|---|---|
| `deployment_node` | deploy.deployment_node | No model. Sync owned files → locks → build image → verify as a throwaway stack → (if `dev_deployment`) approval → promote (FR-095) | `compiler_errors` (application failures only), `messages`, lc{deployment}, ns{deployment:{success|skipped, phase, image, evidence, blueprint,...}} |
| `installation_doc_node` | graph.installation_doc_node | Synthesises `docs/INSTALLATION.md`; then runs the v5 traceability audit and sets `traceability_blocked`. **PASS-THROUGH (`{}`) unless `state["install_doc"]` is true** (= `--install-doc`, else `--new-build`; `teane patch` defaults it on). NB the traceability audit lives inside this node, so it is skipped too when `install_doc` is false | `installation_doc_path`, `budget_remaining_usd`, `exit_code` (on audit block), `loop_counter`{traceability_block_cycles}, ns{traceability_blocked, ...} |

**Fields not tied to one node.** `run_graph()` / `create_initial_state()` seed the configuration snapshots (`sandbox_config`, `lintgate_config`, `deployment_config`, `diagnostics_config`, `learned_fixes_config`, `test_generation_config`, `acceptance_config`, `decomposition_config`, `speculative_config`, `compiler_config`, `repo_index_config`, `llm_dispatch_config`, `harness_config`, `full_config`, `change_requests_config`) and the run flags (`flow`, `generate_specs`, `commit_on_story`, `story_batch_size`, `story_repair_cap`, `dev_deployment`, `change_request_mode`, `change_requests_dir_abs`, `archive_target_dir`, `install_doc`). `compiler_node` also overwrites `build_command`, `sandbox_config` and `allow_network` when it adapts the toolchain or image. `loop_counter` is written by most nodes (not by `lintgate_node`, `speculative_node`, `decomposition_node`, `spec_reconciler_node`, `traceability_node`, `batch_planner_node` or the discovery nodes); `node_state` by nearly all.

**Declared-key caveat.** LangGraph silently drops a returned key that is not declared on the `AgentState` TypedDict. Several keys that nodes return or read are not declared (see §6.1), so they do not persist across nodes.

---

## 4. Technology Stack

| Layer | Technology | Justification |
|-------|-----------|---------------|
| **Orchestration** | LangGraph ≥ 0.4.0 (dev venv: 1.2.9) | Stateful graph execution with checkpointing; `StateGraph(AgentState)` typed state schema. Undeclared state keys are silently dropped by the channel layer, so every key a node reads/writes must be declared on `AgentState`. |
| **Language** | Python ≥ 3.14 (`requires-python = ">=3.14"`) | Session/thread ids use stdlib `uuid.uuid7()` (time-ordered, new in 3.14); this replaced the abandoned third-party `uuid7` package, which is no longer a dependency. `teane doctor` fails below 3.14. |
| **Checkpoint persistence** | `langgraph-checkpoint-sqlite` ≥ 2.0.0 (brings `aiosqlite` transitively) + WAL mode | `HarnessAsyncSqliteSaver` subclasses LangGraph's `AsyncSqliteSaver`: adds message redaction before write, TTL garbage collection, schema-version stamp, tracked/daemonised aiosqlite worker thread. Crash-safe, zero-config. |
| **Application state stores** | stdlib `sqlite3` (synchronous), WAL + `busy_timeout=5000` | `state.db` (stories/traceability, schema v9), `web.db` (dashboard), `repo_index.db` (retrieval), `schedule.db` (job history). See §6.4–6.7. |
| **File I/O** | aiofiles ≥ 24.0 | Non-blocking disk ops in the patcher; lazily imported with a sync `open()` fallback when absent. |
| **AST Parsing** | tree-sitter ≥ 0.23 + tree-sitter-language-pack ≥ 1.8 | One wheel covers the locked stack (Python / Java / JS / TS / TSX) plus surrounding grammars; used by the patcher, impact analysis, React contract tests and the CLI. |
| **HTTP Client** | httpx ≥ 0.28 | Async client with connection pooling and per-call timeouts; used by every provider class and the embeddings backend. |
| **YAML** | PyYAML ≥ 6.0 | Loads the operator-editable Layer-2 security autofix rule table `harness/security_fix_rules.yaml` (degrades to an empty rule set if missing); also used (lazily) by the compose validator. |
| **PDF text extraction** | pypdf ≥ 4.0 | `.pdf` files in `product_spec/` and `change_requests/` are read via `harness.spec_files.read_spec_file`. |
| **Typing** | typing-extensions ≥ 4.12 | `TypedDict` state schema. |
| **Dashboard server** | stdlib `http.server.ThreadingHTTPServer` | `teane web`; zero web-framework dependency, binds 127.0.0.1 by default. |
| **Config** | One JSON file: `config/config.json` in the repo | Single canonical source; strictly validated at every CLI entry (exit code 2 on any error, before any LLM call). Comment keys (`_*`) stripped; `${TEANE_*}` / `${HARNESS_*}` placeholders expanded. See §8.2. |
| **Testing** | pytest ≥ 8 + pytest-asyncio ≥ 0.24 + pytest-cov ≥ 5 | Async test support; `make coverage` is for visibility only (no CI gate on the number). |
| **CI** | GitHub Actions workflow kept as `.github/workflows/ci.yml.disabled` | **Currently disabled** (renamed in 38c343f so the runner does not pick it up; restore with `git mv`). Its definition: `pytest tests/ -q --tb=short` on Python 3.14 / `ubuntu-latest` (blocking) plus `macos-latest` and `windows-latest` (advisory `continue-on-error`); a `quality` job runs `ruff check harness/ tests/` (blocking) with `ruff format --check` and `mypy harness/` advisory. |
| **Pre-commit** | pre-commit + two local hooks (`pytest tests/ -q --tb=short`, `ruff check harness/ tests/`) | Same suite + lint gate locally as the CI definition; installed with `make hooks-install`; bypassable with `--no-verify` for emergencies only. |
| **Linting** | ruff ≥ 0.8 | `line-length = 120`; the rule set is pinned to `E4, E7, E9, F` on purpose (an implicit-default widening once exploded the gate from 14 to 2543 findings); widening is a deliberate opt-in. |
| **Type Checking** | mypy ≥ 1.13, `strict = true`, `python_version = "3.14"` | Advisory pending typing backlog. |
| **Install pins** | none shipped | `requirements-prod.txt` was removed from the repo (commit 55f407e). `docs/installation.md` still describes regenerating one with `pip freeze`. |
| **License** | MIT (`LICENSE` at repo root) | `pyproject.toml` references the file so the wheel ships it. |
| **Sandbox (primary)** | Docker CLI | Strongest isolation; preferred by `backend: "auto"`. Pinned `harness-builder@sha256:…` kitchen-sink builder image (`sandbox.BUILDER_IMAGE`, with a local-tag fallback). |
| **Sandbox (fallback)** | Linux `unshare(2)` | Kernel namespace isolation without Docker. |
| **Sandbox (opt-in)** | bare subprocess | Zero isolation; opt-in via `HARNESS_ALLOW_UNSAFE_SANDBOX=true`. |
| **Secrets** | SHA-256 hashing + `harness/redactor.py` | Stable hash for traceability without exposing values. |
| **Release** | `make release` → `scripts/release.py` | SemVer bump → CHANGELOG roll → tag → push; refuses dirty trees. Requires a `CHANGELOG.md` with an `[Unreleased]` section, which is **not currently in the repo**. |

**Dependency Versions (pyproject.toml):**
```
# runtime  ([project].dependencies)
langgraph>=0.4.0
langgraph-checkpoint-sqlite>=2.0.0
aiofiles>=24.0.0
tree-sitter>=0.23.0
tree-sitter-language-pack>=1.8.0
httpx>=0.28.0
typing-extensions>=4.12.0
pyyaml>=6.0
pypdf>=4.0.0

# dev (extras = "dev")
pytest>=8.0.0
pytest-asyncio>=0.24.0
pytest-cov>=5.0.0
ruff>=0.8.0
mypy>=1.13.0
pre-commit>=3.7.0
msgpack>=1.0.0          # storage GC regression test; runtime falls back to JSON if missing
```
(`uuid7` removed. `aiosqlite` is not a direct dependency; it arrives via `langgraph-checkpoint-sqlite`. Optional, runtime-detected: `tiktoken` for exact token counts, `langsmith` for tracing.)

Package data shipped in the wheel (`[tool.setuptools.package-data]`): `model_prices.json`, `static/**` (css/js/icons/fonts/ico/png), `skills/*.md`, `skills/docgen/*.md`, `style_guides/*.md`, `security_fix_rules.yaml`. (`cli.json` is still listed in package-data but the file does not exist.)

## 5. Key Design Decisions

### 5.1 Hybrid Patcher: AST-Aware with Text Fallback

**Decision**: Use tree-sitter for AST-level structural patching on supported languages, with exact-match text SEARCH/REPLACE as universal fallback.

**Rationale**: Pure text-based SEARCH/REPLACE fails on whitespace/indentation drift between LLM-generated patches and actual files. AST-aware patching locates nodes by structural signature and replaces only the node's bytes, preserving all surrounding code. The text fallback ensures the system works on any file type without tree-sitter grammars installed.

**Trade-off**: Tree-sitter adds a native dependency. The fallback to TextPatcher is automatic and transparent, so the system degrades gracefully.

### 5.2 Disk-Buffered Log Streaming

**Decision**: Stream build output to NamedTemporaryFiles on disk rather than accumulating in memory.

**Rationale**: Large builds (heavy Java / multi-package npm) can produce gigabytes of output. Disk-buffered mode keeps RAM usage constant. The `DiskLogStreamer` enforces a 500MB max size limit, writes stdout/stderr to separate temp files, and reads back via line-by-line iteration. Temp files are auto-cleaned after execution.

**Trade-off**: Slightly higher latency for small builds due to disk I/O. In-memory `MemoryLogStreamer` is available as an alternative via `log_buffer_mode: "memory"`.

### 5.3 Cross-Model Speculative Repair Escalation

**Decision**: Repair uses `model_routing.repair_primary` until the ordinary attempts have had their chance, then `repair_fallback` in `repair_fallback_mode`. `repair_control.decide` says when (§5.123). The shipped fallback is `deepseek:deepseek-v4-pro-thinking`: the same model with thinking supported. An escalated call that fails, for any reason but an outage, is repeated on the primary (ADR-0022, ADR-0023).

**Second opinion**: once a rebuild made no progress, a cheap model (`harness/repair_opinion.py`) is shown the files the errors point at (`graph._reflection_failing_code`, `node_throttle.judge_source_chars`: whole file, else the blocks or lines around the reported ones) and names a cause and a fix. Repair gets it as advice, to be set aside where the code contradicts it. It stops nothing, and a fault in getting it leaves it out.

**Rationale**: Most compilation errors are simple (missing import, wrong type) and the cheap model can fix them. Only the hardest problems warrant the reasoning model's higher cost. This saves 60-80% of repair costs vs always using the expensive model.

**Trade-off**: A thinking round costs several times a plain one. The model is named per call (`model_override`), and `Gateway.dispatch` runs a role's fallback model in the fallback's mode.

### 5.4 Exhaustive Zero-Unknowns Discovery

**Decision**: Before any code is generated, the planning LLM cross-examines the developer across 8 structured sectors (requirements) + 8 technical sectors (architecture) + 4 deployment sectors, each with follow-up loops and critical/unknown tracking.

**Rationale**: LLMs produce better code when given exhaustive context. The multi-phase discovery eliminates ambiguous requirements before patches are generated, reducing downstream repair loops.

**Trade-off**: Adds significant pre-generation latency and LLM token cost. The interview runs only where there is no pre-flight specification (change-request mode): `create_initial_state` skips it whenever `cmd_run` synthesised or reused one.

**Open questions on a build from `product_spec/`** (`harness/spec_questions.py`, `cli._answer_spec_questions`): the reviewer's `followup_questions` and lines marked open are answered after the review and before the specification check; the contradictions the check left (`open-contradiction` rows) after it, followed by another check. With the flag the check leaves every contradiction it confirms as a row for the person (`ask_conflicts`, stamped `decide=ask`), including those between two rules, and one found after their answers is asked once more (`cli._settle_contradictions`, also after an edit at the requirements gate). An answered contradiction's row is removed before the rewrite, and put back if the rewrite is refused. One planning call drafts an answer to each from the product specification (for the architecture, the requirements), the workspace and stack, or experience, preferring the simplest. A draft that defers, postpones or drops something the product specification asks for is refused: a draft with such wording is checked against the product specification by one more call, asked again once with the reason, and left open if the second answer still takes it away (`spec_questions._keep_what_the_product_spec_asks`; a person's own earlier answer is not second-guessed). `--spec-discovery true` asks a person to confirm or replace each draft on the HITL channel (the check then leaves contradictions for them) and refuses to start when nobody can be asked; otherwise the drafts are applied and stated as assumptions. `graph._work_in_answers` folds them into the document, losing nothing (else they stay in an "Answers to open questions" section), and `docs/SPEC_QUESTIONS.md` records each. The record is added to, not replaced; a rebuild, which deletes `docs/`, carries a person's answers over (`spec_questions.person_answers` / `restart`), and they are given to later drafts. A `--reuse-specs` run asks only with the flag, about what is still open in the reused requirements and architecture. In the graph's interview (change requests, generated specifications) the same flag decides who answers (`cli.discovery_interview_node`, state `harness_answers_discovery`).

A run stopped at a question records the answers given as `person, to apply` and the rest as `*(open)*` in `docs/SPEC_QUESTIONS.md`; the next run that reuses the documents applies and answers them (`spec_questions.pending`), and requirement answers given then are worked into the kept architecture too. A question is recognised across runs by its text, or for a contradiction by its story and criterion (the two rules, in either order). A person's answer stands while the product specification is the one it was given for. Drafting takes `node_throttle.spec_questions_per_call` questions per call. With the flag, the graph's two requirements checks (after the review, and after a hand edit at the gate) also leave contradictions to the person (`graph._check_for_gate`).

**Patch approval** (`security.diff_approval_required`, `patcher.process_llm_patch_output`): set from the gateway config when the gateway is injected; each apply asks `approve` / `reject`, and only an approval writes. Speculative execution is off while it is set; repair-fanout candidates go to worktrees unasked and the chosen response is approved when applied.

### 5.5 Secret Redaction Before Every API Call

**Decision**: All outbound LLM messages pass through `SecretScanner.redact_messages()` before transmission. The redactor uses 15+ high-confidence regex patterns plus entropy analysis for unknown token formats. Of a `NAME = value` credential only the value is replaced, and only when it is a literal: a name, a call, an environment read or an empty string is code the model has to see (2026-12-17).

**Rationale**: Developers may accidentally include API keys, tokens, or credentials in their prompts or code context. The redactor acts as a safety net, preventing secrets from ever leaving the local machine.

**Trade-off**: Regex-based detection has false negatives (custom secret formats) and false positives (long random strings). The entropy-based fallback mitigates unknowns; the hash mode (`[REDACTED:sha256:xxxxxxxx]`) allows tracing without exposure.

### 5.6 Single Canonical Config, Strictly Validated

**Decision**: Exactly one config file is read: `config/config.json` in the Teane repo (resolved from the installed `harness` package location). There is no per-workspace override, no home-directory layer and no deep merge; a workspace `.harness_config.json` is ignored with a single INFO line, and `harness/cli.json` no longer exists. `discover_config()` strips `_*` comment keys, expands `${TEANE_*}` / `${HARNESS_*}` placeholders, then runs `validate_config_strict`, which collects every unknown key (with did-you-mean hints), wrong type, missing required field and missing API-key variable into one `ConfigError`; the CLI exits with code 2 before any lock, logging, gateway or LLM work.

**Rationale**: The earlier three-layer merge made it impossible to say which value a run used and let a stale workspace file silently change models or budgets. One file, validated in one pass, turns a typo into an immediate, complete error message instead of a mid-run surprise. Per-run variation is expressed through CLI flags and `${...}` placeholders.

**Trade-off**: Different projects cannot carry different configs without changing the repo's file; operators who want that edit `config/config.json` or use the dashboard's config editor, which writes the same file.

### 5.7 GitGuardian: Isolated Patch Branches

**Decision**: Every harness session creates an `agent/patch-{session_id[:8]}` branch off the current HEAD. On success, changes are committed and the original branch restored. On failure, the patch branch is deleted with checkout rollback.

**Rationale**: The harness must never corrupt the developer's working state. Stashing pre-existing changes + isolated branches + automatic rollback provides defense-in-depth against accidental destruction.

### 5.8 TypedDict-Only State Schema

**Decision**: `AgentState` is a `TypedDict` (for LangGraph compatibility). An earlier version of this codebase also defined a parallel `AgentStatePydantic(BaseModel)` and companion `TokenTrackerPydantic` / `DiagnosticObjectPydantic` / `MessagePydantic` classes. These were removed because they were never imported anywhere outside their own definition block — they added no runtime validation, imposed an optional `pydantic` dependency, and their claimed "dual schema" was fictional.

**Rationale**: LangGraph's `StateGraph` requires a TypedDict schema. State factories (`create_initial_state`) already provide safe defaults; Pydantic's per-field validation would add per-call overhead without catching bugs that TypedDict's structural contract (plus existing regression tests) doesn't already catch. The Pydantic option remains available as a future addition if a clear use case emerges.

### 5.9 Docker-First Sandbox Selection

**Decision**: Auto-detection now prioritizes Docker over unshare: `docker → unshare → bare`. Previously it was `unshare → docker → bare`.

**Rationale**: Docker provides stronger isolation boundaries (containers vs namespaces) with built-in resource limits (memory, CPU, PID caps). The `unshare` backend is still available as a faster fallback when Docker is unreachable. User-specified backends (`"unshare"`, `"docker"`, `"bare"`) bypass auto-detection entirely.

**Trade-off**: Slightly higher startup latency on container cold-start (~1-2s). The unshare backend remains the faster option on systems where Docker is unavailable or unnecessary.

### 5.10 Gateway Typo Resilience

**Decision**: When `_validate_routing_keys()` detects unregistered model names in config (likely typos), it no longer raises a blocking `ValueError`. Instead, it logs the error and auto-falls back to the configured `ollama_local_model` if available.

**Rationale**: Stopping execution for a typo in `config/config.json` is unnecessarily disruptive. Ollama is configured as a zero-cost fallback — using it keeps the graph alive while alerting the developer to fix their config. (Since §5.6, `validate_config_strict` rejects most unknown or unregistered routing keys at load time with exit code 2, before the gateway is built; this fallback is the second line of defence for whatever reaches the gateway.)

### 5.11 Repair Prompt Fallback Triad

**Decision**: The repair node now composes its prompt from three sources in priority order: (1) structured compiler diagnostics, (2) lintgate errors, (3) raw build output tail (last 2000 chars). If no structured diagnostics exist, the raw build output is appended.

**Rationale**: Many build tools produce output that doesn't match any structured parser (Makefiles, shell scripts, custom build systems). The raw output fallback ensures the LLM always has context to generate a fix, even when diagnostic parsing produces zero results.

### 5.12 Strict Format Reminders for Code Generation

**Decision**: Both `patching_node` and `repair_node` inject a `[CRITICAL FORMAT INSTRUCTION]` message immediately before the LLM dispatch call. This message shows exact patch block templates and forbids markdown, explanations, or text outside blocks.

**Rationale**: Smaller/faster models (used as `patching_primary`) often ignore the system prompt's format instructions when they're buried in a long initial prompt. A short, forceful reminder immediately before the call dramatically increases patch block compliance.

### 5.13 Code Quality Standards in Prompts

**Decision**: The system prompt (`messages[0]`) now includes a **Code Quality Standards** section (modularity, error handling, type hints, edge cases, production-ready code). Both format reminders include a one-line quality directive.

**Rationale**: Autonomous code generation without quality guardrails produces fragile, throwaway code. Embedding quality expectations in every LLM call ensures generated code is modular, well-typed, and production-ready.

### 5.14 HITL Raw Build Output Display

**Decision**: When the HITL menu shows "No compiler errors captured" but `node_state.last_build_output` exists, it now displays the raw build output (last 2000 chars) instead of leaving the developer blind.

**Rationale**: The developer needs to see what actually failed before choosing an action ([e] hint, [m] manual fix, [r] retry). Previously, with zero structured diagnostics, the HITL screen gave no actionable information.

### 5.15 First-Run Healthcheck (`teane doctor`)

**Decision**: A dedicated `teane doctor` subcommand surfaces the five environment preconditions that previously turned into silent first-run failures: git repo presence, API keys per routed provider, sandbox backend reachability, checkpoint DB writability, and config parse cleanliness. Each check returns one of PASS / WARN / FAIL with a colored marker; the command exits non-zero on any FAIL.

**Rationale**: Before doctor, users debugging a broken install had to read error messages buried in `teane run` logs. Surfacing the preconditions explicitly turns "why didn't anything happen?" into "your `OPENAI_API_KEY` is missing." Each check is also a smoke test for the underlying config path, so doctor doubles as a sanity check after editing `.harness_config.json`.

**Trade-off**: Adds five subprocess + filesystem probes (~50ms each, parallel where possible) per invocation. Acceptable for a deliberate operator command.

### 5.16 Pluggable HITL Transport

**Decision**: The HITL menu is rendered through an `HitlChannel` interface with three built-in implementations: `StdinChannel` (default — interactive terminal), `FileChannel` (pre-recorded answers from a JSON file, matched by prompt substring; specification questions only by entries of `"kind": "question"`; useful for replay and tests), `HttpChannel` (POST prompt → receive JSON answer; useful for remote operators / web dashboards).

**Rationale**: The original implementation hard-coded `input()` calls inside the gatekeeper nodes, which made every HITL site uniquely difficult to test. Routing through an ABC let us write deterministic tests against `FileChannel` and unblocked the still-deferred web dashboard (T4.1) without committing to it.

**Trade-off**: One extra indirection per prompt. The channel is a process-wide singleton, so non-CI tests reset it via `reset_channel()`.

### 5.17 Multi-Stack Coverage via `tree-sitter-language-pack`

**Decision**: Use the single `tree-sitter-language-pack` wheel covering the locked stack (Python, Java, JS/TS/TSX). Patcher, impact analyzer, and the `JavaParser` / `TypeScriptParser` all read from the same registry.

**Rationale**: One bundled wheel means one upgrade cadence, one release-note stream, and one dependency line. Adding a new parser inside the locked stack is now "register a parser" instead of "add a new dependency."

**Trade-off**: Slightly larger install footprint (~15 MB of bundled grammars). The footprint is paid once at install time, not per-run.

### 5.18 Stack-Aware Skill Filtering

**Decision**: Skill files in `harness/skills/` may declare an `applies_to: [tag1, tag2]` YAML frontmatter (parsed by `graph.py:_parse_skill_frontmatter`). At graph assembly, the workspace is fingerprinted to a tag set drawn from the locked stack (`python`, `java`, `spring`, `fastapi`, `flask`, `django`, `react`, `typescript`, `tailwind`); skill files whose `applies_to` doesn't intersect the workspace tags are excluded from the LLM prompt. Files without frontmatter always load (universal skills).

**Rationale**: A user working on a Spring Boot service should not see a 4000-character Django Channels skill in their prompt. Filtering at the frontmatter level keeps the prompt budget small without forcing the harness to "guess" relevance from filename pattern matching.

**Trade-off**: Skill authors have to remember to add the frontmatter — but the failure mode is permissive (no frontmatter → always load), so the worst case is a too-large prompt, not a missing skill.

### 5.19 Locked Stack Enforcement at Config Load

**Decision**: A `core_languages` block in `config/config.json` enforces the supported stack: `backend_language` ∈ {`Python`, `Java`} (blank → `Python`) and `web_language` exactly `["React", "TypeScript", "TailwindCSS"]` (blank → defaults). Unsupported values cause the harness to exit with code 2 at config-load time, before any logging, lock, or LLM-gateway initialisation. The `build_command` config key and `--build-cmd` CLI flag are REMOVED — the harness auto-wires the build command from workspace markers (`pyproject.toml` → `pytest`, `pom.xml` → `mvn -B test`, `package.json` → `npm install && npm run build && npm test`).

**Rationale**: A small, well-supported stack is easier to reason about end-to-end (skills, parsers, lint specs, sandbox images, deploy templates). The lock turns "which Dockerfile does this workspace get?" from a heuristic into a config-validated invariant.

**Trade-off**: Operators with workspaces outside the locked set must port them or use a different tool — there is no opt-out flag.

**Architecture on the stack (2026-12-08)**: the lock is also enforced on the generated design. The architecture call (`cli.synthesize_architecture`) gets the same `_render_core_languages_directive` rule as every planning and coding prompt, and its document is checked by `stack_policy.architecture_stack_violations` (layout `stack` hints, file inventory extensions); a departure is sent back for a rewrite up to `node_throttle.architecture_stack_fix_attempts` times, and a document still off the stack is not written. The architecture review (`graph.review_and_revise_spec`, ARCHITECTURE gate) is told the rule, gets the parsed departures as contradictions, and does not write an off-stack rewrite; a reused architecture off the stack is regenerated, and the regeneration's cost comes off the run's budget (each stack-fix rewrite gets what is left after the calls before it). If the regeneration fails, an off-stack document is moved aside to `SPEC_ARCHITECTURE.off_stack.md` and the next `--reuse-specs` run tries again from it; a failure in the review, after the new on-stack document was written, keeps the new document. With `architecture.enabled` false the reuse path writes nothing and moves an off-stack document aside. In the graph's `spec_review_node`, departures still on disk after the review (`stack_violations`) are logged and added to the follow-up questions. In a root that declares frontend tooling (`react`, `vite`, `playwright`, …) `node` and `bun` are the toolchain, not a backend; `.NET` and `C#` are caught. The inventory check is one-sided for Python on purpose: acceptance tests are pytest for every backend, so `.py` files in a Java build are not a departure. Only the greenfield architecture prompt carries the locked-stack inventory rule (`GREENFIELD_STACK_INVENTORY_RULE`); the brownfield snapshot describes the code as it is. Lumina 01a255c8 showed why: the architecture call alone was not told the stack, designed a vanilla-JS frontend, and that document was appended to every coding prompt of a React build. The forbidden lists live once in `stack_policy.py`, so the rule the model reads and the rule the check applies cannot drift.

### 5.20 Structured Failure-Event Catalogue

**Decision**: Failure sites emit structured events via `harness.observability.log_failure(name, **fields)` — an ERROR-level mirror of the existing `emit_event` helper. Each event carries a snake_case `event` field, so failures are grep-able from the per-session JSONL log by event name instead of by string fragment. The catalogue: `sandbox_start_failed`, `token_budget_exhausted`, `hitl_gate_blocked`, `llm_empty_response`.

**Rationale**: Logging was already comprehensive but inconsistent — every module invented its own `logger.error("...")` format, so an operator scanning a failure across modules had to grep multiple substrings. A named event catalogue makes the failure modes a first-class queryable shape: `jq 'select(.event == "token_budget_exhausted")'`. The catalogue also feeds `teane metrics`, which counts each event per session.

**Trade-off**: New failure sites need a name. The `log_failure` docstring lists naming conventions (`_failed`, `_exhausted`, `_blocked`) and the canonical catalogue, so authors can extend it without inventing new patterns.

### 5.21 Checkpoint Message Redaction (P0.1)

**Decision**: `HarnessAsyncSqliteSaver.aput` / `aput_writes` scrub the `messages` channel through `harness.redactor.redact_messages` before letting LangGraph's serializer touch it. Opt-out via `persistence.redact_messages: false`. Redactor crashes fail open (log a WARNING, persist the original) so a redactor bug can never block the checkpoint write itself.

**Rationale**: Pre-transmission redaction (5.5) already kept secrets out of outbound API calls, but the *checkpoint* was unguarded. A pasted API key landed at rest in `~/.harness/checkpoints.db` (msgpack blob) — a privacy/exposure hole if backups left the host. Scrubbing on the write path closes the hole without touching the in-memory state the running graph holds.

**Trade-off**: Operators who want verbatim transcripts (audit, replay) need to flip the opt-out explicitly. That's the safer default — silent loss-of-fidelity is preferred to silent loss-of-secrecy.

### 5.22 Patcher Symlink Guard + Conservative Allowlist (P1.1, P1.2)

**Decision**: The async writer in `harness/patcher.py` refuses to write through any path where `os.path.islink(target)` is true and uses `O_NOFOLLOW` on Linux/macOS to catch races. When the source-root heuristic can't decide on a project layout, `_build_patcher_allowlist` returns a conservative set (`src/`, `lib/`, `app/`, `pkg/`, `cmd/`, `tests/`, `test/`, `__tests__/`, plus `_ROOT_ALLOWLIST_FILES` and any `requirements*.txt`) and logs a WARNING so the operator can fix detection.

**Rationale**: A malicious LLM output (or a confused one) shouldn't be able to walk an attacker-controlled symlink out of the workspace, and a flat / unfamiliar workspace shouldn't open the harness up to whole-tree rewrites. Both are defence-in-depth — neither is the primary boundary, but together they collapse the blast radius of an LLM hallucination from "anywhere on disk" to "the part of the workspace that looks like source."

**Trade-off**: Windows native has no portable `O_NOFOLLOW`; the `islink` check is the only guard there (TOCTOU window, but small). The conservative allowlist may refuse a legitimate write in an exotic layout — that surfaces as a clear WARNING the operator can act on.

### 5.23 Network Auto-Enable Opt-In (P1.3)

**Decision**: `_apply_toolchain_adaptation` no longer auto-flips `allow_network=True` on detected pip/npm install commands unless `sandbox.auto_enable_network_for_install: true` is set. When the heuristic fires with the opt-in off, the function logs a WARNING pointing the operator at the config key.

**Rationale**: Auto-enabling network on heuristic match is a least-surprise *footgun* — it silently relaxes the sandbox boundary because the build command looks plausible-installish. The opt-in keeps the heuristic available for operators who know they want it while making the default match the principle of least privilege.

**Trade-off**: Operators who *do* rely on the heuristic must remember one config flag. The WARNING in the log makes the missing flag discoverable on the first session that hits it.

### 5.24 Pre-Flight Budget Refusal + Empty-LLM Handling + Waiting for the Provider (P1.4 / P1.5 / P1.9)

**Decision**: Three reliability primitives on the gateway path, working together:
- **Pre-flight budget** (`BudgetTooLowError`): estimate `(input_chars/4) × input_rate + 4000 × output_rate`; refuse before any HTTP call if the estimate exceeds `budget_remaining_usd`. WARNING when a call lands within 20% of the cap.
- **Empty-response retry** (`EmptyLLMResponseError`): retry up to two extra times on empty content; on exhaustion, `repair_node` sets `llm_silent=True` and `route_after_compiler` short-circuits to HITL instead of waiting for the 3-cycle repair cap.
- **Provider outage**: a provider that still answers 429 or 5xx after the fast retries is asked again with the `infra.*` backoff for `infra.in_place_wait_seconds`, then the session suspends (`InfrastructureUnavailable`, kind `provider_overloaded`). Until 2026-12-17 three such answers sent the next calls to the local Ollama model, and so did a budget under `force_local_below_usd`. A build's prompts are about 60,000 tokens and that model holds 32,768, so the diversion turned an outage into a failed run; both were removed.
- **Every charge counts**: each response is entered in the session tracker and the log when it arrives, one discarded for being empty included. Every graph node is wrapped (`graph._charging_what_it_spent`, `Gateway.settle`), so a node that caught a failed call cannot return the budget from before its earlier ones.

**Rationale**: Each closes a specific failure mode the pilot can hit in the first hour — runaway prompt overflowing the cap, a stuck provider returning empty bodies, persistent throttling. Doing all three on the same surface (the gateway) keeps the policy in one place and the routing simple.

**Trade-off**: The budget pre-flight is conservative (assumes worst-case 4000-token output); a few legitimate calls will be refused that *would* have fit. Operators can raise the cap. Empty-response detection treats `""` as the signal — a real LLM that legitimately returns an empty string (rare) gets retried twice unnecessarily.

### 5.25 Strict Checkpoint Deserialize + Schema Versioning (P1.6 / P2.4)

**Decision**: `_deserialize_checkpoint_blob(strict=True)` raises `CheckpointCorruptedError` instead of returning `{}`. `cmd_resume` pre-flights the most recent blob with `strict=True` and surfaces a clear operator message on corruption. `doctor` scans the 5 most recent rows. Every checkpoint metadata blob now carries `_harness_schema_version` (current `CHECKPOINT_SCHEMA_VERSION = 1`); `validate_checkpoint_schema` refuses futures (`CheckpointSchemaMismatchError`) and warns-then-allows legacy unstamped blobs.

**Rationale**: The previous "silently restore empty state" path was the worst possible failure shape — the graph appeared to resume but actually restarted from scratch, often clobbering the workspace with a fresh first patch. Strict mode + a clear operator message ("fresh start / restore backup / purge session") makes the recovery path explicit. Schema versioning future-proofs the on-disk format against the first MAJOR bump that adds a required AgentState field.

**Trade-off**: Operators with corrupted checkpoints now see a hard refusal instead of an opaque fresh-start. That's the desired outcome — see `docs/RUNBOOK.md` § 1 for the recovery recipe.

### 5.26 Single-Writer Workspace Lock (P1.7)

**Decision**: `cmd_run` acquires an `fcntl.flock(LOCK_EX | LOCK_NB)` on `<workspace>/.harness_session.lock` at startup. The handle is pinned in a module-level slot so the OS holds it for the process lifetime. `--force-lock` releases a stale lock and acquires fresh, logging a WARNING. Platforms without `fcntl` (Windows native) skip locking with a DEBUG log.

**Rationale**: Two `teane run` sessions on the same workspace were a real footgun — race on patch branches, fight over the build command, write to the same files. An advisory file lock is the cheap correct fix, and `--force-lock` gives the operator an escape hatch for the crashed-prior-session case (see `docs/RUNBOOK.md` § 4).

**Trade-off**: Windows native gets no enforcement — single-writer is the operator's responsibility there. We accept this rather than pull in `msvcrt.locking` (different semantics, more surprises).

### 5.27 Discovery JSON Trust Guards (P2.2)

**Decision**: `trust.validate_discovery_json` rejects payloads larger than 1 MB (UTF-8 byte length) before invoking `json.loads`, and rejects parsed trees deeper than 10 levels via a cycle-safe `_json_depth` walker. The existing per-question (10,000 chars) and module-count (50) caps remain.

**Rationale**: A malicious or runaway LLM could synthesize a 50 MB JSON or a billion-laughs-style nested object that hits Python's default 1000-frame recursion limit and crashes the process. The byte cap kills the obvious pathological input before parsing; the depth walk catches the rest.

**Trade-off**: A pathological-but-legitimate response above either cap is rejected. A normal discovery is depth ~4 and a few KB, so the margin is two orders of magnitude.

### 5.28 Log Rotation (P2.3)

**Decision**: `configure_logging` installs a `RotatingFileHandler` for the per-session JSONL by default (`maxBytes=10_000_000`, `backupCount=5`). Configurable via `logging.max_bytes` and `logging.backup_count`. Setting `max_bytes=0` falls back to plain `FileHandler` for operators pinning a single non-rotating file.

**Rationale**: The plain `FileHandler` had no upper bound — a long pilot session could silently fill the customer's disk over weeks. 10 MB × 5 backups gives ~50 MB per session for post-mortem coverage without unbounded growth.

**Trade-off**: A rotation in the middle of a session means the most-recent file is the *live* one, with older content in `.1`, `.2`, …; tools that read the JSONL (notably `teane metrics`) sort the rotated suffixes chronologically before iterating.

### 5.29 Process-Wide CommandValidator (P0.2)

**Decision**: `cmd_run` and `cmd_resume` build a `CommandValidator` via `create_command_validator_from_config(config)` and register it process-wide with `set_command_validator()`. `SandboxExecutor.__init__` falls back to the global default when no explicit validator is passed. Mirrors the redactor's global-scanner pattern.

**Rationale**: The validator existed but every `SandboxExecutor(...)` call site defaulted `command_validator=None`, and the inner guard short-circuited validation entirely on None. The runtime quietly ran without the defence layer that the codebase already shipped. A process-wide registration ensures every executor — including ones added in the future — picks it up without modification.

**Trade-off**: Tests that previously instantiated `SandboxExecutor` directly with `command_validator=None` and expected no validation now inherit the global if one is set; tests explicitly assert behaviour with and without the global. Explicit constructor argument still wins, so test isolation is unaffected.

### 5.30 Cost-Metrics Aggregation (P2.7)

**Decision**: `teane metrics` (CLI surface) plus `harness/metrics.py` (pure aggregation) reconstruct per-session cost, token, and error metrics by reading `<id>.jsonl` + `<id>.jsonl.*` rotated backups. Outputs: human (stdout), `--json`, `--prometheus`. Machine-readable outputs default to `~/.harness/metrics/` (configurable via `metrics.metrics_dir`) and are written atomically (`<dest>.tmp` → `os.replace`). Burn rate is computed over a trailing window (default 10 minutes); exhaustion is projected against `token_budget.hard_cap_usd`.

**Rationale**: Operators running multiple sessions had no way to see aggregate cost or "when will I hit the cap at this rate" without a hand-rolled jq pipeline. Doing it as a read-only CLI (instead of an HTTP daemon) matches the single-tenant pilot scope — a cron job emitting `--prometheus` is enough for node_exporter textfile-collector scrape, with no auth/network surface to harden.

**Trade-off**: Metrics live entirely on disk (the JSONL logs are the source of truth). Purging logs deletes the metrics record too — by design, since `teane purge --session-id` is the GDPR-deletion path. For longer-term retention, operators redirect `logging.log_dir` and `metrics.metrics_dir` to a managed location.

### 5.31 Opt-In Deployment Phase (`--deploy-dev`)

**Decision**: The deployment phase is gated by the CLI flag `--deploy-dev true|false` (default `false`), threaded into `AgentState["dev_deployment"]`. Without it a build still builds and verifies the image when `build.verify_image` is on, and never starts or promotes it (FR-095, §5.110). `deployment.enabled` in config turns `deployment_node` off altogether. The former `--cd-discovery` interview was removed; a stored occurrence of the flag is ignored with a warning.

**Rationale**: Users split cleanly into two camps — "generate code and ship via my own pipeline" and "bring it up locally." The old auto-deploy default surprised the first camp by mutating the workspace with Dockerfiles and starting containers. Making the phase opt-in respects both intents, and keeping `deployment.enabled` as an independent narrower gate avoids forcing the operator to choose between "no phase at all" and "phase including docker run."

**Trade-off**: Default behaviour changed — previously a clean security scan auto-rolled into deployment; now the run ends and the operator must re-run with `--deploy-dev true`. CI scripts and demo recordings that relied on auto-deploy need to add the flag. The `[cli] Code generated at <path>. Deployment phase skipped.` log line makes the new default visible on the first post-upgrade run.

### 5.32 Change-Request Folder Mode (FR-045 / FR-046)

**Decision**: Existing-project runs are file-driven via a `change_requests/` folder at the workspace root. `ingest_change_requests_node` walks the top-level `.txt` files (skipping `applied/`), assigns monotonic `CR-N` IDs that respect operator-supplied filename prefixes, concatenates the file contents under `# === CR-N: <path> ===` headers, and injects the result as the LLM's first user message. The CR IDs propagate through specs, source comments, test names / docstrings, deployment-blueprint `cr_attribution`, and the commit trailer. At session end `_archive_consumed_change_requests` moves the consumed files into `change_requests/applied/<session-id>/` with a `manifest.json` recording status (`success` / `cancelled` / `failed-build`). When the workspace has no prior `docs/SPEC_ARCHITECTURE.md`, `reverse_engineer_architecture_node` runs once (budget-gated by `change_requests.reverse_engineer_budget_usd`, default $0.50) to synthesize a baseline before discovery enters delta mode.

**Rationale**: Brownfield work is the dominant use case — the harness was created for greenfield scaffolding but operators kept reaching for it on existing repos. A file-driven, CR-N-tagged workflow gives the operator (and reviewers) a single artifact ID that links every spec line, source comment, test, and infra change back to one ask. `grep -rn "CR-7" .` after the session shows the entire footprint of a single change request, which is what code-review and audit need.

**Trade-off**: The change-request flow runs through the same HITL gates as greenfield, so users do not get to skip discovery just because the repo "already exists." Delta-mode discovery and gatekeeper short-circuits keep the friction proportional to the size of the change. The `applied/<session-id>/` archive accumulates over time; operators rotate or prune it manually.

### 5.33 Enter-to-Accept Discovery (FR-048)

**Decision**: Discovery prompts bake a default value into each question, and a bare Enter records the default as the answer. The optional org-wide `deployment_defaults` section that once pre-resolved deployment answers was removed (§5.126): of its fields only the published port was ever applied, and that is now `build.host_port`.

**Rationale**: Most answers on a project are the default; re-typing them was friction with no signal.

**Trade-off**: A default baked into a prompt cannot be set per organisation; a team that needs that edits the prompt's default in the spec.

### 5.34 Setup Wizard for a Bare `teane build|patch|deploy` (FR-047)

**Decision**: When `teane build`, `teane patch` or `teane deploy` is invoked without `-w` and `-p`, the CLI hands off to `harness/wizard.py:run_setup_wizard`. The wizard first asks new-vs-resume; for new it checks for missing provider API keys (entered with `getpass`, never echoed), then walks workspace → prompt → `--git` (defaults `false` so non-git workspaces work) → `--spec-discovery` (defaults `false`), and ends with a summary and a y/n/q confirm. `--new-build` is not asked: it is derived from the invoking command (a build resets the workspace; patch and deploy do not). Resume lists checkpointed sessions newest-first and re-enters `cmd_resume`. Direct flags bypass the wizard.

**Rationale**: The harness used to fail with an argparse error when invoked bare. Operators ran `teane build --help`, hand-built a command, and often missed `--git` or `--spec-discovery`. A wizard turns first-run discovery into a guided dialog without changing the contract for power users — flags still work.

**Trade-off**: Two paths to invoke the same `cmd_run` (wizard vs flags). Tests exercise both; the wizard is kept thin (it just resolves into the same `args` namespace `argparse` would have produced).

### 5.35 Single Kitchen-Sink Builder Image (FR-050)

**Decision**: `harness/vendor/Dockerfile.builder` ships a multi-stack base image covering the locked stack (Python + Java + Node — Node is present so the React + TypeScript + TailwindCSS web build runs in the same container). The old per-build-command image dispatch in `harness/graph.py` is retired — compiler, lintgate, and test-generation nodes all run inside the same container. The build command itself is auto-wired from workspace markers (`pyproject.toml` → `pytest`, `pom.xml` → `mvn -B test`, `package.json` → `npm install && npm run build && npm test`); there is no `build_command` config key or `--build-cmd` CLI flag. Slim toolchain images (`python:3.12-slim`, `node:20-slim`, `eclipse-temurin:21-jdk`) are still honoured as swappable bases when pinned in `sandbox.docker_image`.

**Rationale**: Per-command image dispatch was a constant source of cache thrash — a polyglot workspace (Python service + React frontend) needed two images, each with its own pip / npm cache, and the dispatch logic in graph.py grew an exception for every new stack. A single kitchen-sink image collapses the matrix, lets the prefix cache stay hot across compile / lint / test, and removes the dispatch code path entirely.

**Trade-off**: The builder image is ~3-4 GB on first pull. Once pulled, every subsequent build reuses the layer cache and per-build sandbox startup time drops by ~1.5s vs the dispatch path. Operators who want a smaller surface can still pin a slim image via `sandbox.docker_image` and accept the missing toolchains.

### 5.36 MCP Client over Hand-Rolled JSON-RPC (FR-051)

**Decision**: `harness/mcp_client.py` implements MCP client transport (stdio only in v1) via hand-rolled JSON-RPC 2.0 over newline-delimited JSON frames. No dependency on the upstream `mcp` Python SDK. Server commands flow through `harness/trust.py:validate_mcp_server_command` before any subprocess spawn. `McpClientPool` owns one `StdioMcpClient` per declared server; each tool advertised by `tools/list` registers as an `McpToolSkill` in the global `SkillRegistry` under the `mcp__<server>__<tool>` naming convention. Only `teane chat` can call them, so only it starts the servers. `{workspace}` in a server's command is the project being worked on; the shipped filesystem server is confined to it.

**Rationale**: MCP is the de-facto interop standard (Claude Code, Cursor, Continue.dev, Goose, Cline, OpenAI agents all speak it). Adding it unlocks the entire MCP server ecosystem (databases, browsers, GitHub, search) without writing one-off tool integrations. The hand-rolled JSON-RPC keeps the core install dependency-clean — the upstream SDK pulls in ~10 transitives. The protocol surface we need (initialize / tools/list / tools/call) is ~150 LoC.

**Trade-off**: We track the spec ourselves; spec evolution (e.g. WebSocket transport, prompts/resources/sampling capabilities) will land as additive code rather than via a library bump. v1 explicitly defers HTTP/SSE transport and the non-tools capabilities — most servers in the wild are stdio + tools.

### 5.37 Provider Prompt Caching + Prefix-Stability Hasher (FR-052)

**Decision**: `harness/gateway.py:AnthropicProvider.chat_completion` rewrites `payload["system"]` to list-of-blocks form with `cache_control: {"type": "ephemeral"}` when the model carries `supports_cache=True` and the gateway flag `prompt_cache_enabled=True`. The first user message gains a second cache breakpoint when ≥ 4 KB. Independently of provider, `Gateway.dispatch` runs a prefix-stability hasher (`hash_stable_prefix`) over the first `stable_messages` messages (default 2; the specification check passes 1, since only its system message is shared) keyed by `(session, cache_family or role)` and emits a `cache_prefix_drift` observability event when consecutive calls disagree. OpenAI / DeepSeek auto-cache cost accounting was already wired in `extract_usage` + `compute_cost`; the hasher surfaces silent cache misses against those providers too.

**Rationale**: Caching is the dominant cost optimisation available — Anthropic prefix caching alone cuts long-session cost 60-90% on repeat dispatches. The hasher exists because OpenAI / DeepSeek auto-caches fire only on byte-identical prefixes; one whitespace drift in the planning blueprint silently kills the hit. The drift event makes the leak observable.

**Trade-off**: Anthropic's list-of-blocks payload shape is a request-side change; `prompt_cache_enabled=false` is the single-flag rollback if a future API change rejects the shape. The drift hasher's `(session, role)` key is heuristic — it correctly catches the common cases (impact analysis context, READ_FILE results, planning blueprint) but misses cross-role caching opportunities.

### 5.38 Web Research Tools via Text-DSL (FR-053)

**Decision**: `harness/web_tools.py` ships `WebFetchSkill` + `WebSearchSkill` as `ToolSkill` instances. The planner emits `<<<WEB_FETCH url="...">>>` / `<<<WEB_SEARCH query="...">>>` blocks; `harness/graph.py:_run_tool_loop` intercepts them, dispatches via `SkillRegistry`, appends the result back as a `user` message, and re-dispatches up to `tool_call_cap_per_dispatch` rounds. Default search backend `duckduckgo_lite` requires no API key. Outbound URLs gate through `harness/trust.py:validate_outbound_url` (SSRF guard). Content-type allowlist + `max_bytes` cap on every fetch.

**Rationale**: Peer agents routinely fetch docs and search the web; the harness had no primitive. Text-DSL keeps consistency with the existing patcher DSL (`<<<READ_FILE>>>`, `<<<CREATE_FILE>>>`) and avoids waiting on the unfinished native-function-calling wiring. The SSRF guard is hard-required — the LLM could otherwise trick the harness into hitting AWS metadata endpoints.

**Trade-off**: Text-DSL means the LLM can emit malformed blocks; the parser is regex-bounded so malformed blocks fall through as literal text. When native function-calling lands the same `ToolSkill.to_tool_schema` JSON is reusable; the migration is additive.

### 5.39 GitHub Integration via `gh` CLI (FR-054)

**Decision**: `harness/github_integration.py` shells out to the `gh` CLI for issue read, PR create, PR comment. No new Python dep. The `teane gh issue --repo X --number Y` subcommand writes the issue body into the workspace's `change_requests/CR-<N>-<slug>.txt` so the existing change-request flow (PR-1 → PR-3) handles the planning + patching. Authentication flows through `gh auth status` — we don't store tokens.

**Rationale**: The `gh` CLI is the canonical GitHub interface; it handles auth, rate limits, and API surface evolution. Using it directly means we don't ship our own GitHub client and avoid the maintenance tax of an OAuth flow + token storage. Wiring into the existing CR flow means the harness's change-request machinery (delta-aware planning, CR-N markers in patches, archive on success) just works for issue-driven sessions.

**Trade-off**: Operators must have `gh` on PATH; corporate environments without it need to install it separately. The harness can't ship a vendored binary because `gh`'s platform variants are non-trivial.

### 5.40 Runtime-Extensible Skills Directory (FR-055)

**Decision**: `register_builtin_skills(config)` walks `~/.harness/user_skills/` (or the path named by `skills.user_skills_dir`) and imports every non-`_`-prefixed `*.py` file via `importlib.util.spec_from_file_location`. Each file's module-level body runs at import time; calls to `harness.skills.register(MySkill(...))` populate the global skill registry; calls to `harness.web_tools.register_backend(name, factory)` populate the web-search backend registry. Per-file try/except wraps each import so one bad file logs and is skipped. The legacy default `~/.harness/skills/` is honoured as a fallback when the new default doesn't exist but the legacy directory does — a one-time INFO log fires so operators know to migrate.

**Rationale**: Pre-shipped stack scaffolds (`harness/skills/*.md` inside the installed package) are reference documents the planner reads — not user-extensible. The user dir was originally also called `~/.harness/skills`, which collided with the bundled folder's name and led operators to drop `*.py` files in the wrong place. Renaming the user dir to `~/.harness/user_skills/` removes the ambiguity without forcing existing installs to migrate eagerly. Letting operators drop `*.py` files into the directory matches the Claude Code skills loader pattern and keeps the plugin model boringly simple — no manifest files, no entry point declarations, just import + register.

**Trade-off**: Running arbitrary Python at startup is a foot-gun if `~/.harness/user_skills/` is world-writable; the doctor doesn't probe this. Operators are expected to treat the directory like their `~/.bashrc` — trusted source.

### 5.41 Repository Semantic Retrieval (FR-056)

**Decision**: `harness/repo_index.py` ships two backends behind an `IndexBackend` ABC: `TfidfBackend` (default, zero-dep, deterministic, identifier-aware tokenisation that splits CamelCase / snake_case into sub-tokens) and `OpenAIEmbeddingsBackend` (opt-in via `OPENAI_API_KEY`; falls back to TF-IDF on missing key). Index storage: SQLite at `~/.harness/repo_index/repo_index.db` with `(workspace_id, file_path, chunk_index, file_sha, content, vector_json)`. The patching and repair dispatches call `async_query_top_chunks` (`_inject_repo_index_grounding`) once per dispatch and injects the top-K chunks as a system message capped at `inject_max_bytes`. CLI: `teane index {build, status, clear}`.

**Rationale**: `harness/impact.py` is AST-only ("which symbols reference this function"); semantic retrieval complements it with "which other code chunks are semantically similar to the prompt". TF-IDF is the right default — deterministic, no API cost, no model download, identifier-aware tokenisation works surprisingly well on code. OpenAI embeddings is the upgrade path; both backends share the same storage schema so swapping is config-only.

**Trade-off**: TF-IDF's relevance ceiling is lower than dense embeddings; the gap shows on prompts that paraphrase concepts ("auth flow" vs `def authenticate(...)`). Operators who care upgrade by flipping `repo_index.backend=openai_embeddings`.

### 5.42 Per-Repository Session Memory (FR-057)

**Decision**: `harness/repo_memory.py` writes a flat markdown log per repository at `~/.harness/memory/<repo_id>.md`, where `repo_id` is the first 16 hex chars of `sha256(git remote get-url origin)` (or the workspace path when no remote). Each session ends with an append (prompt summary, modified files, exit code) atomically via `tempfile + os.replace`. `teane chat` reads it into its session as an extra system message; the build and patch prompts do not. FIFO trim by `## Session` boundary keeps the file under `memory.max_bytes`.

**Rationale**: LangGraph checkpoints resume one thread only — there's no per-repo "what we learned last time". A small markdown log gives the planner continuity across sessions for free. The `git remote get-url origin` identity makes the log portable across clones of the same repo so cross-machine continuity works without operator config.

**Trade-off**: The memory file is markdown, not structured data — the planner reads it as opaque context. We could persist structured fields (sectors discussed, files touched, design decisions) but the cost of schematising outweighs the value when the planner can pattern-match on prose.

### 5.43 Interactive Refinement REPL (`teane chat`) (FR-058)

**Decision**: `harness/chat.py` opens an interactive stdin loop that reuses the Gateway, redactor, web/MCP `_run_tool_loop`, repo-memory injection, and (when enabled) repo-index injection. Patches are NEVER applied automatically; the LLM emits SEARCH/REPLACE blocks but they only land when the operator types `/apply` and confirms. Slash commands: `/help`, `/exit`, `/clear`, `/files`, `/apply`, `/build`, `/save`, `/budget`, `/memory`. The REPL accepts dependency-injectable reader/writer hooks so unit tests drive it with scripted input.

**Rationale**: `teane run` is autonomous; `teane chat` is the inverse — conversational back-and-forth where the operator stays in control. Reusing the gateway / redactor / tools means budgeting, secret stripping, and web/MCP all keep working. The dependency-injection on reader/writer is the test-affordance pattern from `harness/hitl.py:HitlChannel`.

**Trade-off**: In-memory only in v1 — closing the REPL loses the conversation. `--resume` is a clean follow-up; persistence would land in the existing checkpoint store.

### 5.44 Multi-Agent Fan-Out Primitive (FR-060)

**Decision**: `harness/fanout.py` provides `AgentSpec` / `AgentResult` / `Verdict` dataclasses, `run_parallel_agents` with bounded asyncio semaphore concurrency + shared-budget reservation/refund, and `run_with_verification` for the adversarial-skeptic pattern (one finder + N skeptics; majority vote). The runner is exposed to the planner as a `SubAgentFanoutSkill` registered in `SkillRegistry`; the planner can emit `<<<FANOUT_QUERY prompts='[...]'>>>` for N parallel queries.

**Rationale**: Speculative execution (`harness/speculative.py`) and `SubAgentSkill` already had fan-out for narrow purposes; lifting it into a reusable primitive lets future graph integrations (parallel discovery per sector, parallel test generation per module, parallel security-fix attempts per finding) build on the same machinery. The reservation/refund accounting prevents N concurrent dispatches from overspending the cap.

**Trade-off**: Budget accounting is per-call, not per-stage — a fan-out can spend the whole remaining budget if every agent's `budget_hint` is high enough. Operators control this via the per-call `max_concurrency` and `budget_hint` knobs.

### 5.45 Configuration-Driven Speculative Execution (FR-061 — rebuild)

**Decision**: `harness/speculative.py:speculate_node` exposes six independent strategy axes via config: `trigger` (when to engage), `diversity_mode` (how variants differ), `cost_strategy` (cost shape), `selection_strategy` (who wins), `salvage_strategy` (what to do when all fail), `voting` (judges for `selection_strategy=voted`). The default config (`trigger=after_n_repair_failures`, `diversity_mode=model`, `cost_strategy=cheap_first_sequential`, `selection_strategy=first_pass`, `salvage_strategy=none`) targets positive ROI by holding speculative back until sequential repair has stalled and by using cheaper models. `_upgrade_legacy_config` maps old-shape configs to byte-identical legacy behaviour with a one-time WARNING.

**Rationale**: The original speculative shipped disabled because the fixed pipeline (3 same-model variants at temp 0.3 → first-pass → merge-on-fail) had negative ROI: variants converged on the same wrong solution, merge salvage produced incoherent workspaces, repair couldn't recover. The rebuild factors out the orchestration decisions so operators can pick a strategy that fits their workload.

**Trade-off**: Six axes is a lot of config surface. The shipped defaults are chosen carefully; documentation and the `harness/web_forms.py` schema derivation keep the surface manageable.

### 5.46 Cron-Driven Scheduled Job Daemon (FR-062)

**Decision**: `harness/schedule.py` ships a foreground daemon (`ScheduleDaemon`; `teane web start` runs it on a background thread, `BackgroundScheduler`, so there is no separate `teane schedule` command, and the dashboard's Schedule page reads its history) that ticks every `tick_seconds` (default 60s), polls config-declared jobs in `schedule.jobs` AND web one-shot jobs in `~/.harness/web.db:web_oneshot_jobs`, and fires due jobs as `teane` subprocesses with their own per-job log file. History persists to `~/.harness/schedule.db`. The cron syntax subset (`every Nm/h/d`, `hourly :MM`, `daily HH:MM`, `weekly DAY HH:MM`) is hand-rolled, no `croniter` dep. Notifications are generic shell hooks (`on_success` / `on_failure`) with `HARNESS_JOB_*` env vars exported.

**Rationale**: Recurring runs ("regenerate failing tests every night", "open the security review every Monday") are high-value workloads. A foreground daemon under systemd / docker is simpler than reinventing process management. The hand-rolled cron subset covers >90% of real use cases; full POSIX cron is a clean follow-up. Generic shell hooks let operators wire Slack/Discord/PagerDuty/email in one curl line without us shipping per-vendor notifier code.

**Trade-off**: Hand-rolled cron means we don't support `30 2 * * mon` — operators who need the full mini-language must either restructure or wait for the croniter follow-up. In-flight tracking is per-daemon-process; two daemons reading the same `schedule.db` would double-fire. Operators run one daemon per scheduler.

### 5.47 Web Dashboard — Read-Only Tier (FR-063)

**Decision**: `harness/dashboard.py` runs a stdlib `http.server.ThreadingHTTPServer` (default bind `127.0.0.1:8729`). Routes render the harness's on-disk state: sessions list + per-session detail (from `~/.harness/logs/*.jsonl`), cost burn-down chart (Chart.js via CDN), scheduled-job history (from `~/.harness/schedule.db`), repo-index status (from `~/.harness/repo_index/repo_index.db`), per-repo memory files. Routing is a pure `dispatch(cfg, path)` function so tests exercise it without standing up a server. Optional bearer-token auth via `dashboard.token_env`; the server refuses to start when the named env var is empty (fail-closed).

**Rationale**: Operators wanted to see session history, cost, and scheduled-job state without tailing JSONL files. The dashboard is one artefact (no editor extension to install). Server-rendered HTML + Chart.js CDN keeps the build story trivial (no npm). Localhost-only default + opt-in token auth covers both single-user laptop and remote-access scenarios safely.

**Trade-off**: Stdlib `http.server` is sync + threaded; high-traffic scenarios would prefer aiohttp/starlette. For single-operator dashboard load it's plenty.

### 5.48 Interactive Web App — Tier B + C (FR-064)

**Decision**: `teane web` (with the default `dashboard.writes_enabled: true`) extends the read-only dashboard with: form-based config editing (forms derived from `harness/web_forms.py:build_section` which walks `harness/cli.py:_KNOWN_NESTED_KEYS` + `_TYPE_SCHEMA`), memory-file editing, schedule-job CRUD, a "New run" form supporting both "Run now" (`harness/dashboard_runlike.py:spawn_harness_subcommand` spawns subprocess + registers PID in `harness/web_state.py:ProcessRegistry`) and "Schedule it" (appends to `~/.harness/web.db:web_oneshot_jobs` which the schedule daemon picks up), SSE event stream at `/api/sessions/<id>/events`, HITL bridge via the existing `harness/hitl.py:HttpChannel` (the dashboard registers as the webhook URL and blocks the harness's POST while the UI displays the prompt, signalling back when the operator answers), and per-session chat notes queued for the next HITL gate. Write paths require a CSRF double-submit cookie + `X-CSRF-Token` header.

**Rationale**: Form-based config editing eliminates a class of operator errors (typos, wrong types) without us hand-curating a per-section UI — the forms are *derived* from the strict validator, so new config keys appear in the UI the day they land in `_TYPE_SCHEMA`. The HITL bridge reuses `HttpChannel` rather than reinventing — `HttpChannel` already exists exactly for this scenario; the dashboard is its first consumer. CSRF double-submit cookie is the simplest defence against cross-origin form submission while remaining usable from vanilla JS.

**Trade-off**: One Python file owns ~2,500 LoC of mixed HTTP + HTML + Python. A future split into a `harness/dashboard/` package is straightforward. The HITL "block the webhook handler until the operator answers" pattern relies on threaded request handling (works because `ThreadingHTTPServer`); under aiohttp it would be a long-poll. Both work.

### 5.49 Web App State Layer (`harness/web_state.py`)

**Decision**: A separate module owns the dashboard's runtime state so `harness/dashboard.py` stays focused on HTTP routing + rendering. `web_state.py` holds: `ProcessRegistry` (`{session_id → WebProcess}` of spawned subprocesses with TTL after termination), `HitlQueue` (`{request_id → PendingHitl}` with `threading.Event` to release blocked webhook handlers), and a small SQLite schema at `~/.harness/web.db` with tables `audit_log`, `run_presets`, `web_oneshot_jobs`, `chat_notes`. The schedule daemon imports `list_pending_oneshot_jobs` / `mark_oneshot_consumed` to drain the one-shot table during its tick.

**Rationale**: Splitting state from HTTP makes the unit tests trivial — `tests/test_web_state.py` exercises the contracts without standing up a server. The web.db is operator-local and never shared across hosts; the four tables are intentionally narrow.

**Trade-off**: An in-memory registry means the dashboard restart drops the live process tracking; the watcher threads that mark `exit_code` survive only as long as the dashboard. Operators who need persistence run the schedule daemon for everything (cron-style) and use the dashboard purely for observability.

### 5.50 Per-Batch Verification Topology (FR-065 — replaces per-story chain)

> *Amended 2026-11-29: the chain below omits `diagnostics_node` (between `lintgate_node` and `compiler_node`), `acceptance_node` and the deferred unit tier, and a clean `code_review_node` re-patch loops back through `compiler_node`; the current post-compile flow is in §5.70 and §3.2.*

**Decision**: Story-mode used to run the entire `patching → speculative → test_gen → lintgate → compiler → code_review` chain once **per story**. The redesign reframes stories as a *coverage mechanism* (ensure every requirement gets implemented) and batches as the *unit of verification*. Stories within a batch patch sequentially via `story_loop_node → patching_node → story_loop_node`; when `_next_story_in_batch` returns `None` the loop sets `batch_complete=True` and `route_after_story_loop` enters the verification chain ONCE for the batch:

```
batch_planner_node
  → story_loop_node ⇄ patching_node      (per story, sequential patching)
                  ↓ (batch exhausted)
  → speculative_node → test_generation_node → lintgate_node
                                                ↓
  → compiler_node → code_review_node → batch_commit_node
                                            ↓
  → batch_planner_node (try next batch)
       ↓ (no more batches)
  → traceability_node → security_scan_node
                            ↓ (clean, first visit)
  → end_of_session_regression_node
       ↓ (clean)
  → deployment_node / installation_doc_node
```

A new `batch_modified_files: list[str]` state field is populated by `patching_node`, `repair_node` and `code_review_node` returns with the files they changed (`_changed_files`), also those an earlier batch had changed before. Consumer nodes (`code_review_node`, `test_generation_node`, `lintgate_node`) read their inputs through `_scope_files_for_consumer(state)` which returns `batch_modified_files` when `current_batch_id > 0` and the list is non-empty, else falls back to the cumulative `modified_files`. The session-wide list stays the source of truth for git staging and traceability.

**Rationale**: A 3-story batch dropped from running the verification chain 3 times to running it once. Per-story file scoping eliminates the "batch-2 review re-reads files batch-1 already reviewed" redundancy. The no-batch behaviour (deploy and test runs, or before a batch is planned) is preserved bit-for-bit — every helper degrades to the historical behaviour when `current_batch_id == 0`.

**Trade-off**: Failure attribution at compile/review time is now batch-level rather than story-level. The harness compensates by stamping `file_links.batch_id` at apply time (schema v2 migration) so a per-batch repair can still join compile errors back to the owning story via `story_state.files_for_batch(batch_id)`.

### 5.51 Batch Sealing Node (FR-066)

**Decision**: A new `batch_commit_node` in `harness/story_loop.py` fires after `route_after_code_review` (when `current_batch_id > 0`) and after `route_after_story_loop` (when `batch_complete=True` and verification gate markers say everything passed). It marks every constituent story `done` in a single transaction, resolves their open defects, and — when `commit_on_story=True` — runs `_commit_for_batch` to produce one `BATCH-N: STORY-1: title1; STORY-2: title2` git commit. The SHA is persisted to `batches.committed_sha`. The node clears `current_batch_id`, `current_story_id`, `batch_modified_files`, and the per-batch loop counters before returning, so the next batch starts from a clean state.

**Rationale**: Per-story commits produced log noise (1 commit per story × 5 stories per batch = 5 commits for one logical unit of work). Sealing at the batch boundary gives operators a single commit per dependency-layered slice. Resetting counters at the batch boundary also gives the per-batch repair budget the right semantics — a batch has up to N repair attempts, not N attempts × stories-per-batch.

**Trade-off**: The `commits.sha` column is the PRIMARY KEY, so a batch commit produces ONE row with `story_id=None` (the message lists every constituent story). `TRACEABILITY.md` joins through `batches.committed_sha` + `batch_stories` to map a commit back to its stories rather than via `commits.story_id` directly.

### 5.52 End-of-Session Regression Gate (FR-067)

**Decision**: A new `end_of_session_regression_node` in `harness/graph.py` runs the build/test pack one final time after `security_scan_node` exits clean for the first time, before any deployment path. It delegates to `compiler_node` for execution but stamps `node_state.end_of_session_phase = True` and uses its own counter `loop_counter.end_of_session_regression_repair` capped by `gateway.config.max_end_of_session_regression_cycles` (default 3). `route_after_security_scan`'s clean path intercepts on first visit (`end_of_session_regression_repair == 0`) and routes through the EoS node; on second visit (counter > 0) it skips EoS and routes directly to the deployment destination, preventing an infinite `security_scan ↔ EoS_regression ↔ repair_node ↔ compiler ↔ code_review ↔ security_scan` loop.

**Rationale**: The per-batch test pack runs INSIDE each batch's verification chain. After the last batch seals, `security_scan_node` may emit findings, route through `repair_node`, and re-enter `compiler_node` — landing patches AFTER the last green test pass. Without an end-of-session regression those security-repair patches could ship a regression. The gate is also a defensive against any other post-batch mutation (e.g. a future hook that touches code between batches and deploy).

**Trade-off**: Adds one extra full-pack run (~30s–2min depending on stack) on every successful session. There is no switch that skips the gate: `max_end_of_session_regression_cycles` only bounds how many repair rounds a failing run may trigger before HITL, and `end_of_session_repair_diagnostic_cap` (like its inventory counterpart) only sets the file-slice cap used by `_repair_file_caps` for end-of-session repair rounds. On failure the repair loop returns through `repair_node → diagnostics_node → compiler_node → acceptance_node → code_review_node → security_scan_node`, not back through the end-of-session node; the second `security_scan_node` visit skips the gate because its counter is already non-zero. A clean-but-autofixed tree is re-verified by `compiler_node` BEFORE the gate (`autofix_needs_reverify`). The single extra run is cheap relative to a botched deploy.

### 5.53 End-of-Session Repair Authority (FR-068)

**Decision**: When `node_state.end_of_session_phase` is True, `repair_node`'s `_repair_file_caps(state)` helper returns `(30, 150)` instead of the default `(12, 50)`, widening both the diagnostic-file slice cap and the workspace-inventory snapshot cap. The escalation gate also forces `use_escalation = True` on the first repair attempt (toggle: `gateway.config.end_of_session_force_reasoning_model`, default True) rather than burning cheap-model rounds. An additional EoS-aware framing block is prepended to the repair prompt explicitly pointing the LLM at shared utilities the security-scan repair may have amended.

**Rationale**: Per-batch repair sees 12+50 files because the failing test is almost always traceable to the batch's own patches. End-of-session repair has a different failure shape: a security fix touched a shared utility, breaking tests in code the LLM didn't directly modify. The cascade source isn't in the diagnostic file list; the LLM needs cross-file visibility. Bigger caps + reasoning model from the start = one-shot diagnosis that lands the fix.

**Trade-off**: Larger prompts cost more tokens per call. The reasoning model is ~5× the price of the cheap model. End-of-session repair runs at most 3 times per session, so the upper-bound cost is bounded. Operators can disable `end_of_session_force_reasoning_model` to fall back to repair-count-driven escalation.

### 5.54 CR-Mode Impact-Aware Repair Context (FR-069)

**Decision**: `harness/impact.py:DependencyGraph` gains two new helpers — `high_fanout_files(top_k, min_fanout)` returns the workspace's most-depended-on files (counted as distinct importers of any exported symbol) and `immediate_callers_of(file_paths)` returns one-hop callers of a set of files. When `state["change_request_mode"]` is True, `repair_node`'s `_cr_impact_augment(state, diag_files)` helper widens the file-pull list by up to +6 entries: the intersection of `high_fanout_files` with `modified_files` (so we only surface utilities THIS CR touched) plus immediate callers of every failing file. A CR-aware framing block tells the LLM that the augmented file list is the primary suspect set.

A pre-existing bug fix landed alongside: `DependencyGraph._scan_file` used to skip text-based import extraction when tree-sitter parsed symbols successfully, leaving `_dependents` empty for Python/JS/TS files. The fix always runs `_text_extract_imports` so the reverse index populates for any tree-sitter-supported stack, restoring `ImpactAnalyzer.analyze_and_warn` for what was the most common failure mode.

**Rationale**: A CR that says "add `--version` flag" might amend `cli.py`'s argument parser, which is imported by 20+ subcommand modules. A failing test in `test_other_subcommand.py` looks unrelated to the CR, and the repair LLM seeing only that test file would propose patches to the test instead of the parser. Augmenting the context with high-fanout files + callers exposes the cascade source.

**Trade-off**: The augmentation is best-effort — any analyzer exception is swallowed and the helper returns `[]`. The +6 cap keeps the prompt bounded.

### 5.55 Mid-Batch Resume via Per-Gate Progress Markers (FR-070)

**Decision**: A new `AgentState.batch_gate_progress: dict[str, dict[str, bool]]` field tracks per-batch verification-gate state, keyed by `str(current_batch_id) → {gate_name → True/False}`. `compiler_node` sets `compile_passed=True` on the first clean exit when `current_batch_id > 0` — which in the current flow is BEFORE `acceptance_node` and the deferred unit tier, so those two are not covered by a marker; `code_review_node` sets `review_passed=True` only on the zero-findings path of a review that actually ran (its skip paths — no `code_reviewer_primary`, cycle cap, low budget, no files — never stamp it). `route_after_story_loop` (when `batch_complete=True`) consults the active batch's markers:

- `compile_passed` False → `speculative_node` (full chain re-runs)
- `compile_passed` True, `review_passed` False → `code_review_node` (skip ahead)
- both True → `batch_commit_node` (resume hit batch_commit itself)

`batch_commit_node` pops the sealed batch's entry from `batch_gate_progress` before returning. Two helpers — `_batch_gate_passed(state, gate)` and `_mark_batch_gate(state, gate)` — keep the dict immutable across updates so the LangGraph checkpointer can compare snapshots cleanly.

A crash during acceptance or the unit tier therefore resumes at `code_review_node` (`compile_passed` true, `review_passed` false) and skips both for that batch.

**Rationale**: The `HarnessAsyncSqliteSaver` checkpointer (`harness/storage.py:221`) snapshots state after every node transition, so LangGraph's standard resume mechanics already restart the graph at the last node. But within a batch's verification chain, the per-node resume doesn't reflect "compile + review passed before crash" — the routers used to always re-enter at `speculative_node`. Markers tell the router which gates can be skipped, turning the resume from "re-run everything in the verification chain" into "re-enter at the gate where the crash actually happened."

**Trade-off**: The markers live only in the checkpointed state, not in a separate `batch_gates` DB table. Cross-session inspection (e.g. dashboard view of "which batch is at which gate") requires reading the most recent checkpoint, not querying the story DB directly. The original Phase K plan called for a v3 schema migration to mirror progress into `batch_gates`; this was deferred as nice-to-have since the checkpointer covers the resume case.

### 5.56 Intra-Batch Story Dependency Ordering (FR-071)

**Decision**: When a batch holds stories with a dependency relationship, the patcher MUST process them in topological order. *Status 2026-11-29: items 1–3 below describe `harness/batch_sizing.py`'s LLM batch proposal and validator, which are exercised only by tests — production batching is `story_loop.batch_planner_node` (feature-first, up to `story_batch_size` dependency-ready stories; see §5.75), and `story_loop` imports only the `DETERMINISTIC_BATCH_SIZE` constant from `batch_sizing`. Only item 4 is live.* Four layered enforcements were designed:

1. **`batch_sizing._topo_sort_within_batch`** runs over each emitted batch's `story_keys`, performing a stable topological sort over intra-batch dep edges. Ties preserve input order so a batch already in topo order is returned unchanged.
2. **`batch_sizing.build_batch_sizing_prompt`** instructs the LLM that same-batch deps are allowed but the dep must be listed before its dependent in `story_keys`.
3. **`batch_sizing.validate_batches`** relaxes the prior "deps must be in a strictly earlier batch" rule, allowing same-batch deps when ordered correctly. Out-of-order deps within a batch return a `must come BEFORE its dependent` error so the validator falls back to deterministic batching.
4. **`story_loop._next_story_in_batch`** defensively skips stories whose intra-batch deps aren't yet `done`, even when the recorded `bs.sequence` order is correct — a corrupted DB row or a resumed session mid-rewind shouldn't be able to surface a story before its dep finished.

**Rationale**: Without ordering, two cohesive stories (e.g. `STORY-1: Add User model` and `STORY-2: Add User auth that uses User model`) had to live in separate batches or the patcher might process STORY-2 first against missing code. With ordering enforced top-to-bottom, operators get the cohesion they want (one logical feature = one batch) without correctness compromises.

**Trade-off**: Validation rejection now triggers a deterministic-batching fallback. The LLM batch proposal is generally better at grouping but the deterministic backup is correct by construction — fall-back is a small quality dip on a rare error path.

### 5.57 Static Diagnostics Gate (FR-075)

**Decision**: A read-only `diagnostics_node` (`harness/diagnostics_gate.py`) sits between `lintgate_node` and `compiler_node`, and on the `repair_node` re-entry edge (safe there precisely because it never rewrites files, unlike lintgate whose reformatting would break SEARCH/REPLACE anchors). It runs pyright (`--outputjson`; mypy text fallback) on Python and `tsc --noEmit --pretty false` on TS/TSX over the batch's files plus their reverse-dependency closure, parses output into the existing `DiagnosticObject` shape (`PyrightJSONParser`/`MypyParser` in `parser_registry.py`), and suppresses pre-existing brownfield errors via a detached HEAD-worktree fingerprint baseline (line/column-insensitive fingerprints; keyed to the HEAD SHA so `batch_commit_node` advancing HEAD moves the "pre-existing" frontier). NEW error-severity diagnostics are emitted through `compiler_errors` with the mandatory `_rotate_diag_fingerprints_delta` rotation, so `repair_node`, autofix, and the reflection judge consume them with zero new code. `route_after_diagnostics` never escalates to HITL and is doubly bounded (shared `total_repairs` cap + `diagnostics.max_rounds` per compile cycle, reset by `compiler_node` and `batch_commit_node`). Java is exempt: javac needs the full Maven/Gradle classpath, so the build IS Java's type check.

Three things decide whether the checker says anything useful. **What is new:** in a git repository, the HEAD baseline; in a build without git, every file, since the build wrote them all; in a patch session without git nothing can be told apart and nothing is reported. **How the code will run:** pyright is started in a scratch directory whose `pyrightconfig.json` names the application's Python version and, as extra paths, the workspace and the packages of `server/requirements.lock`, which `harness/type_packages.py` fetches as hash-checked wheels into `~/.harness/type_packages` (nothing is executed). A workspace's own pyright config or virtualenv is used instead when it has one. `tsc` is skipped when the package's `node_modules` is not on the host; the client build type-checks in the container. **What is a fault:** only findings that raise when the line runs (`RULES`, plus `APPLICATION_RULES` outside tests), imports only when they name the workspace's own modules. A finding shown to repair `max_rounds` times is not shown again in the session.

**Rationale**: `repair_loop_limit` and `persistent_build_failure` are the top HITL triggers. A type error caught in ~1s at the gate is repaired in-loop instead of burning a minutes-scale compile round (or escalating). Reusing the `compiler_errors` channel means the entire existing repair machinery — deterministic autofix spans included — works on gate output unchanged. Up to 2026-12-16 the gate had run 245 times in builds and reported nothing: lumina has no git history, so every finding counted as old. Its passing code gives 26 pyright errors with the right version and packages, none of them a fault, hence the rules.

**Trade-off**: One extra checker pass per patch/repair round (1.3 s on lumina, plus one fetch of about 13 s per lock). The rules leave out real type errors that only sometimes raise; the tests are there for those. Whole-project `tsc` may exceed its timeout on large repos — fail-open by design; the gate then contributes nothing for TS and the event log says so loudly.

### 5.58 Fixes Proved by Earlier Builds (FR-076, ADR-0024)

**Decision**: `harness/learned_fixes.py` follows each failing error under `loop_counter["learned_fixes"]`: `compiler_node` and `repair_node` report what is failing (`graph._learn_from_failure`), `repair_node` the diff of each round. On a green build the edits after which an error was gone are stored as its fix (`graph._learn_from_green`). Only the check that found an error can say it is gone (`settled`, called through `graph.learn_from_gate`): what acceptance found is settled by `batch_commit_node` and dropped when its criterion was deferred, a security finding by a clean scan in which that scanner ran, a deployment failure by a deployment that succeeds. An error hidden by one that stops the build, or not mentioned by a build that stopped before its tests ran, is not gone. `repair_node` shows stored fixes for what is failing now (`## Fixed before`, at the end of the prompt) and counts whether they helped. The end of a run and `teane learned` list errors that came up in several runs.

**Rationale**: 28 % of the repair prompts of 18 logged runs held an error an earlier run had already worked on. The one-line post-mortem guesses this replaces were read by no build.

**Trade-off**: errors that say too little to be recognised are not learned from; a stored change can hold more than the fix; one application's code can be shown while repairing another's, unless each has its own `learned_fixes.path`. Parking a blocker and resuming a session discard the ledger: the errors did not end by being fixed.

### 5.59 Brownfield LSP Navigation Pool (FR-077)

**Decision**: `harness/lsp_client.py` is a deliberate section-for-section clone of the MCP client (same subprocess lifecycle, pending-future correlation, shutdown/atexit semantics — the cli pool registry is duck-typed over both) with protocol-level divergences: Content-Length framing, the `initialize`/`initialized` handshake, three-way message classification (server→client requests like `workspace/configuration` MUST be answered or pyright stalls), `didOpen`/`didClose` brackets around positional queries, and a one-shot per-client readiness grace that also covers `references` (servers index asynchronously — the first cross-file query can legitimately return empty). Servers: pyright-langserver + typescript-language-server, selected by workspace stack tags and gated by an environment-health probe (Python: `.venv`/`venv` present; TS: `tsconfig.json` + `node_modules`) because builds run in Docker and a dep-less host server returns unresolved-import garbage. Brownfield only (`flow != "build"`); consumers: two planner ToolSkills via `<<<LSP_CALL>>>` blocks plus three harness prefetch sites (gate impact expansion, repair caller maps, CR impact augment), each with three-tier fallback LSP → `DependencyGraph` → nothing. Nothing about the pool lives in `AgentState`; no auto-restart.

**Rationale**: Brownfield change requests are dominated by blast-radius questions, exactly where the tree-sitter `DependencyGraph` is weakest (500-file scan cap, stem-match false positives). LSP is authoritative there and its weaknesses (half-built greenfield projects) never apply because greenfield never starts it. jdtls is deferred to Phase 2 — it can't be spawned as a plain `--stdio` binary, and its payoff for this harness is diagnostics (already covered for Java by the compiler), not navigation.

**Trade-off**: On `teane resume` the checkpointed prompt and actual pool availability can disagree — fail-open in both directions (skills answer with a polite error; an unadvertised pool still serves harness prefetch). Persistent servers add ~1 process per language per session, bounded by session-scoped lifecycle + atexit backstop.

### 5.60 Four-Target CLI + Closed-Loop E2E Testing (FR-072 / FR-073)

**Decision**: The legacy `run` verb is split into four targets. Three pin `args.flow` before delegating to the shared engine: `build` (greenfield reset), `patch` (brownfield reconcile; story decomposition on the same flow), `deploy` (compose synthesis + health checks). `test` is a command of its own (§5.125), gated on a deploy of the current source. Its failures become `CR-DEFECT-*` change-request files, making `build → deploy → test → patch` a closed loop with no operator authorship in between. `_resolve_cli_exit_code` maps outcomes to deterministic exit codes (0/1/2/3/4) for CI chaining.

**Rationale**: `flow` is now the single dimension the harness branches on for target-specific behavior (deployment edges, test prereqs, brownfield-only subsystems like the LSP pool) — every flow that builds decomposes into stories.

**Trade-off**: Four entry points share one engine (`cmd_run`), so target-specific pinning must happen before delegation — a new target must pin `flow` first or inherit build semantics.

### 5.61 Spec Reconciler — Requirement-ID Authority (FR-074)

**Decision**: `spec_reconciler_node` treats `SPEC_REQUIREMENTS.md` as the sole authority for feature/story IDs in story mode. LLM decomposition output is consumed ONLY as `scope_files` enrichment; IDs are reconciled against the spec, dropped enabler stories are recovered, `story_satisfies_req` parent traceability is repopulated structurally, and `traceability_block` escalation cycles are capped.

**Rationale**: LLMs rename and invent requirement IDs under paraphrase pressure; every downstream traceability join (TRACEABILITY.md, batch sealing, the end-of-session audit) breaks silently when IDs drift. Structural reconciliation makes drift impossible rather than detectable.

**Trade-off**: A genuinely new requirement surfaced mid-decomposition is forced through a spec update instead of being minted ad-hoc — deliberate friction.

**Keys carried through (2026-12-08)**: what the reconciler carries over from a decomposition story (its `scope_files`, its folded `[NFR:...]` criteria, its `requirement_keys`) is found by matching the stored story to a spec story, first on key. `create_stories` used to number stories in arrival order, so a planner that listed STORY-013 fourth (lumina 01a255c8) had every later story stored under its predecessor's key, and the key match handed each spec story its neighbour's files: Quick Insights wrote the import service. Two layers now prevent it. `create_stories` keeps the planner's key when it is a spec-style key not yet used in the workspace (`_assign_story_keys`; others get the next free `STORY-NNN`, and `depends_on` follows the stored key). `_match_llm_to_spec` makes one assignment of stored stories to spec stories for the whole decomposition (`_max_weight_assignment`, Kuhn–Munkres): a pair's weight is the title similarity, plus `_KEY_MATCH_BONUS` (0.5) when the keys are the same, and a pair with different keys counts only at `_MATCH_THRESHOLD` or above. A same-key pair is therefore kept unless the titles say the keys were swapped, a reworded title under its own key keeps its match ("Edit a birthday record" under STORY-006 is not taken by STORY-008 "View individual record details"), and no spec story can be given two stored stories. A spec story matched to a stored story of another key is logged ("not matched by key"); stored stories left over are the existing SPEC DRIFT warning. The earlier per-story test (`_belongs_elsewhere`) decided each story on its own and could hand one stored story to two spec stories (review of cf14b7b). `story_spans` ends a story at the next heading of fewer `#` than its own, outside code fences, so the last story no longer runs into the traceability matrix. Either layer alone restores the 01a255c8 plan exactly. Keys in use are compared canonically, so a legacy raw `STORY-1` row also holds `STORY-001`.

**Dependencies and requirement links carried through (2026-12-08)**: the reconciler rewrites every story row, which cascades away decomposition's `story_satisfies_req` links, and wrote `depends_on = '[]'`; it read the planner's requirement keys from a `requirement_keys` field that stored stories do not have, so none survived, and the batch order ignored the planned dependencies on every build. Before the rewrite it now reads each stored story's links (`story_state.requirement_keys_by_story`) and writes them again on the spec story it matched, and renames each `depends_on` entry to the spec key of the stored story it names (`_carried_dependencies`; one naming a story no spec story matched is dropped and logged). The reconcile log and summary count both (`depends_on_carried`, `depends_on_dropped`).

### 5.62 Unattended-Run Hardening (FR-078)

**Decision**: Three layers added after headless budget-drain incidents: (1) consecutive headless HITL auto-resumes are capped; at the cap the run stops as a suspend, keeping the work (no `[q]` confirm ping-pong; §5.114); (2) a pre-patch anti-drift screen rejects patch blocks before application on `[screen:over-cap]` / `[screen:stuck-reread]` / `[screen:repeat-search]` signatures; (3) patcher Guard 4 rejects `REPLACE_BLOCK`/`DELETE_BLOCK` against essentially-empty files.

**Rationale**: Every HITL that fires unattended is either a budget drain or a stalled session (see the north-star: hands-off operation). These guards convert the observed loop-fixation classes from "diagnosed after N wasted rounds" to "rejected pre-flight" — enforcement over advice.

**Trade-off**: Pre-flight rejection can occasionally block a legitimate unusual edit pattern; the screens emit reason-tagged errors so the LLM can adapt within the same round rather than silently retrying.

### 5.63 Per-File Patcher Rejection Feedback to LLM (FR-079)

**Decision**: `harness/patch_feedback.py::compose_patch_feedback` composes the post-patcher status message that both `patching_node` and `repair_node` append to `state["messages"]`. It converts every non-allowlist failure into a `(file, operation, tag): directive` line via `harness.patcher._classify_patch_failure` and a static `_DIRECTIVE_BY_TAG` map. Allowlist rejections stay in their own bucket; parse-miss (fail_count==0) still emits the cc9ab6a diagnostic.

**Rationale**: Finsearch session 156032347 stalled 9 stories because the LLM's post-patcher feedback was a bare "Failed to apply N patch(es)." — no filenames, no reasons. The LLM had no signal to switch strategy (e.g. CREATE_FILE when the target didn't exist yet) and re-emitted the same broken block round after round. Centralising the feedback in one helper (a) fixes both nodes at once, and (b) makes future directive additions ship in one commit.

**Trade-off**: Directive text is prescriptive — a novel failure class not in `_DIRECTIVE_BY_TAG` falls back to `_DEFAULT_DIRECTIVE` ("read the error text and adjust"). Extending coverage means adding tag → directive rows as new classifications land in `_classify_patch_failure`.

### 5.64 Flow-Aware Traceability Gate (FR-081)

**Decision**: `harness/traceability.py::TraceabilityReport` exposes `has_req_gap()` and `has_ac_gap()` separately from the union `has_failures()`. The end-of-session gate in `installation_doc_node` gates on `has_req_gap` in every flow but on `has_ac_gap` only when `state["flow"] == "test"`. `has_failures()` retained for backwards compat.

**Rationale**: Unit tests generated during `teane build` / `teane patch` link to code modules, and a build cannot always close every criterion (an unmet dependency; a screen check it does not run yet, §5.115). Forcing build/patch to gate on AC coverage produced an unfixable headless auto-resume loop — `traceability_node` re-runs the same audit against unchanged DB state, HITL fires, auto-resume routes back to `traceability_node`. Finsearch 156032347 hit the 2-cycle cap with 25/124 ACs untested; the run exited unsuccessfully despite every UT passing.

**Trade-off**: Build/patch can report "clean exit" with ACs unverified for reasons other than the screen. Mitigated by the per-batch soft warning and the end-of-session report. Unverified screen criteria do make the run partial (§5.115).

### 5.65 System-Prompt Diet (FR-082)

**Decision**: Two independent transforms bound the tokens shipped to the LLM per round without breaking prefix-cache economics:

1. `harness/cli.py::_slim_spec_for_prompt` strips planner-only labels (`Business driver`, `Success metrics`, `Priority`, `Estimated size`, `Wave`, `Iteration`) from the RSD once at load time, before the string prepends the immutable system prompt. Every code-relevant field survives (assumptions, story titles, scope, out-of-scope, dependencies, ACs). Applied at both spec-load sites — the reuse-docs path AND the interactive-review path.

2. `harness/repair_context.py::prune_repair_messages` runs on every `repair_node` invocation. When `loop_counter["total_repairs"] > 3`, it keeps `messages[0:2]` (system + initial user) and the last 6 turns; everything between is dropped.

**Rationale**: Finsearch session 156032347 shipped a 243 KB system prompt on 139 LLM calls (85% overall cache hit). Cache economics hid the raw cost, but the LLM still had to attend over 243k tokens per repair round — attention dilution + fixation on stale assistant turns (STORY-042 spent 10+ rounds arguing with a hallucinated `del _store[key]` branch that only lived in a round-4 assistant message). The slim-spec transform runs once so the cache anchor stays byte-identical; the pruner keeps the anchor pinned at `messages[0:2]` so cache survives across rounds.

**Trade-off**: Aggressive pruning risks losing signal the LLM would have used from a middle turn. Conservative parameters (`prune_after_round=3`, `keep_tail=6`) — cover 3 free-context rounds first, keep enough tail context to see the last 2-3 patcher exchanges once pruning kicks in.


### 5.66 Acceptance Suite Owns the Credential (FR-087)

**Decision**: When the app authenticates requests, the generated acceptance conftest provisions the credential instead of leaving each scenario to invent one. `acceptance_gen.discover_auth_contract` reads the app's source for an environment variable the app takes its credential from (a `BaseSettings` field named like a token or API key, or a literal `os.environ` read) and a place the app reads the credential from a request (`acceptance_gen.find_auth_schemes`: a bearer scheme such as `HTTPBearer(...)` or `OAuth2PasswordBearer(...)`, `APIKeyHeader(name=...)`, a `Header` parameter with or without an alias, `Annotated[..., Header(...)]`, or a `request.headers` read of a credential-named header such as `X-Api-Key` or `Authorization`); when the app reads several credentials, the one named like the header is chosen (`X-Api-Key` takes `…_API_KEY`); both halves or no contract. `contract_probe.check_auth_configurable` uses the same `find_auth_schemes`, and the behavioural probe also checks that the configured credential is accepted (`CONTRACT_AUTH_REJECTS_CONFIGURED_CREDENTIAL`). `render_acceptance_conftest(auth=...)` sets the variable to a fixed test credential before the app is imported, the `client` carries the header on every request, and `client.anonymous()` is the same app and database with none. The scenario prompt states the contract, `validate_scenarios` drops a scenario that writes its own literal credential and expects success, and the regeneration path reads the contract back from the conftest on disk.

**Rationale**: lumina run 01a226da. The spec required a bearer token on every endpoint and the app implemented it; the conftest provisioned none and each scenario chose its own (an environment lookup with a `test-token` fallback, a hard-coded `Bearer test-token`, or nothing), so 23 tests failed `UNAUTHORIZED`. Repair, unable to touch the tests, bent production toward a token that matched none of them. Who owns the credential is a fact about the test environment, which no blame mechanism downstream can know; a deterministic fixture removes the failure class instead of arbitrating it.

**Trade-off**: Discovery is static and name-based. An app that authenticates by a mechanism it cannot see (a login flow, a token minted at setup) gets no contract and the prompt tells the generator not to invent one, so those apps keep today's behaviour. The fixed credential could fail a minimum-length or format check in an unusual app (it is 43 characters, obviously not a secret).

### 5.67 Acceptance Birth Check (FR-088)

**Decision**: After the first run of freshly generated scenarios, `acceptance_node` regenerates once each scenario whose failure itself proves the test is at fault — the classifier's `test-bug`, a `client.seed` rejection naming the real schema, a method the harness's own client lacks, or a 401/403 expected from the authenticated client without `client.anonymous()` — records the failure as scenario feedback the generator sees, and re-runs the suite. Ordinary assertion mismatches are not touched.

**Rationale**: The generator writes JSON and never runs it. The triage dropped a `test-bug` without a retry and deferred unrecognised shapes until a later batch regenerated them. An acceptance test is anchored on the spec, so "it failed" is not evidence it is wrong — the code may be behind — and treating it that way is the blame pendulum [[ADR-0010]] exists to stop. Evidence in the failure itself is the only trigger that does not move that boundary.

**Trade-off**: One extra generation dispatch per affected story and one sandbox run per round, on passes with a defect only. It recovers only defects with proof in the message; a test asserting a wrong value for a reason the message cannot show still reaches repair.

### 5.68 Park a Failing-Test Blocker at a Headless Cap (FR-083)

**Decision**: When a headless auto-resume cap is spent and the blocker is a bounded set of failing pytest functions, `harness/blocker_parking.py` quarantines them (tagged non-strict xfail), records deferrals and `defects` rows, and the graph resumes. The bound is the number of independent failure causes (failure messages normalised to the same text are one cause), with a test-count ceiling and a per-session park limit. Verification is empirical: if the same tests fail again they are already parked and the run ends one cycle later.

**Rationale**: Every recorded lumina run since September ended inside the test loop, one bounded set of failing tests costing every story after it (run 12 had 13 of 17 criteria verified and zero stories sealed). The park replaces "end the run" with "carry the failure as a recorded expected failure" at the point where the loop had already given up; it decides nothing about blame. It first counted tests (12); run 01a226da refused 23 tests that shared one `UNAUTHORIZED` cause, so the unit became the cause.

**Trade-off**: A story can seal `done` over a quarantined test. The record (deferral, defect row, event, a marker that clears itself on an acceptance XPASS) is the mitigation; a quarantined unit test does not yet self-clear. Cause grouping errs toward splitting (a bare exception name is never grouped), which only makes parking refuse sooner.

### 5.69 `run_tests` Tool in the Repair Loop (FR-084)

**Decision**: Repair gets one execution tool in its existing in-round tool loop. Alone it observes the workspace; alongside edit calls it is a trial — the edits are applied in place, the selectors run, and every file is restored to its exact prior bytes. Prior bytes are journalled outside the workspace first and `compiler_node` restores from the journal on entry. A passing trial ends the loop with its edits as the answer.

**Rationale**: The model decided blind: the facts that settle "is it the test or the code" usually need an experiment, and a sandbox run costs about two seconds. Trials are in place because the lumina workspace is not a git repository, so the worktree mechanism speculative execution uses is unavailable.

**Trade-off**: A trial writes to the live workspace for one sandbox run; the restore is journalled and in a `finally`, but it is a new way for the workspace to be wrong. A passing trial is accepted on the tests the model chose; the full build still runs afterwards.

### 5.70 Characterization Unit Tier and the Current Post-Compile Flow (FR-085)

**Decision**: In batch mode with acceptance enabled, the unit tier is generated after the batch's acceptance has run, against the code acceptance left behind, and a fresh unit test that fails is the suspect (regenerated once, then quarantined) — except a programming error from a production frame or a 5xx, which goes to repair.

```
patching → speculative → test_generation (defers: nothing generated) → lintgate → compiler
  compiler (clean) → acceptance_node
      ├─ attributable, rounds left ──→ repair_node → compiler
      ├─ batch has a deferred unit tier ──→ test_generation (unit tier) → lintgate → compiler → acceptance_node
      └─ otherwise ──→ code_review_node → batch_commit_node
```

**Rationale**: A unit test anchored on the code should characterize the code; [[ADR-0005]] measured 77% of repair calls spent on tests that were wrong when written. Acceptance is the independent oracle ahead of the unit tier. Acceptance is not re-run on the second pass when the tier was born green and no repair has run, since re-running regenerates every unverified scenario and could restart a repair loop on a criterion that was just parked.

**Trade-off**: A characterization test pins what the code does, including a defect acceptance missed, and the unit tier no longer checks code against the spec at all (acceptance does). The first compile of a batch runs without that batch's unit tests. Outside batch mode or without acceptance nothing changes.

### 5.71 Reviewed Test Edits; the Tamper Guard and Escape Ladder Removed (FR-086)

**Decision**: Repair may edit a test. `harness/test_edit_review.py` judges each edit before it is applied: mechanical gates (no deleted test or file, no removed or weakened assertion, no dropped `@verifies:`/`@tests:` marker, no added skip/xfail/`.only`, no new hook, no discovery or collection change, no always-true assertion), then one independent reviewer dispatch that sees only the diff, the bounded report of what the build currently says about that file (`repair.test_edit_max_report_chars`) and, for an acceptance test, the criterion text. A refusal is not a search-text miss (it never counts toward the stuck-file limit); refusals are tallied per file until a green build, escalate the model's message from the second one, and are named in the HITL advice. It fails closed and writes nothing. Evidence that the application is at fault (a framework default 404 body, a 2xx where a 4xx was asserted, a 500) refuses any edit to that test. The tamper guard, the `UNSATISFIABLE_TEST` escape ladder and its router diversions, and `test_regeneration_node` as a graph node were deleted, not flagged off.

**Rationale**: The escape ladder moved one blame boundary by hand, one incident at a time, with a costly error on each side, for three months. One agent that can fix whichever side is wrong, under a check that the test is still a real check, removes the decision instead of tuning it.

**Trade-off**: The reward-hack defence is weaker on purpose: four mechanical gates and a model's opinion, where the original prohibition was absolute. The reviewer is the same model family as the author unless `code_reviewer_*` is routed elsewhere, and `teane test` is the only backstop for a lenient approval. There is no off switch; recovery is from git (last commit with the old path: `1e5d1f6`).

### 5.72 HITL Trigger `all_allowlist_rejected` Requires an Allowlist Rejection (FR-089)

**Decision**: `graph._round_all_rejected_by_allowlist` is the single definition used by `patching_node` and `repair_node`: no real success, at least one allowlist refusal, and every non-success an allowlist refusal. A round of only resume-safe no-ops has no refusal and is counted by `consecutive_zero_patch_rounds` (`zero_patch_loop`).

**Rationale**: The check was `len(allowlist_rejections) == non_successes`, and a no-op round has both at zero. Run 01a226da tripped it 13 times on rounds inside the allowlist, charging the wrong class and telling the model its paths were outside the layout.

**Trade-off**: A relabel only. The loop it describes (repair re-emitting an edit already on disk) is unchanged and still ends on its own cap.

### 5.73 SQLite Story/Batch State Store with Typed Helpers
**Decision**: Work units live in a single harness-global SQLite database (`~/.harness/state.db`, or the `TEANE_STATE_DB` path), not in markdown or LLM output. Rows are scoped by a `workspace` column holding the workspace folder basename. Schema v6 has `features`, `stories`, `batches`, `batch_stories`, `defects`, `test_runs`, `file_links`, `commits`, `requirements`, `acceptance_criteria`, `story_satisfies_req`, `test_verifies_ac` (with `provenance`) and `acceptance_deferrals`. Graph nodes go through typed helpers in `harness/story_state.py`; the LLM never composes SQL. `docs/STORIES.md` and `docs/TRACEABILITY.md` are regenerated from the DB by `regenerate_markdown_views`, never edited directly. Migrations are forward-only.
**Rationale**: A queryable record makes coverage, resume and defect attribution joins instead of text scraping, and every view is reproducible from one source of truth.
**Trade-off**: The app name is the folder basename, so two workspaces with the same name collide. The v3 to v4 and v4 to v5 migrations are clean-slate and drop old rows, so upgrading operators must re-decompose.

### 5.74 Atomic Batch Sealing and Empty-Batch Parking
**Decision**: `story_state.seal_batch_atomically` applies all seal effects in one `BEGIN IMMEDIATE` transaction: stories to `done`, open defects resolved, batch-granular `file_links` stamped with `batch_id`, `batches.status` and `committed_sha`, and a `commits` row. The git commit stays outside, runs first, and its SHA is stamped in the transaction. A batch with zero modified files cannot have delivered anything, so its stories are parked `blocked` with an `empty_batch_seal` defect rather than marked done. The exception is `STORY-NFR-*` stories, which are marked done with a low-severity deferral defect because their verification is owed to `teane test`. `rollback_unlinked_done_stories` is the safety net that downgrades `done` stories with no `file_links` when the traceability gate fails the run.
**Rationale**: A crash between separate commits previously left a `running` batch with some stories done, which confused the planner on resume. Silent empty seals hid missing code from traceability.
**Trade-off**: File attribution is batch-granular, not per story.

### 5.75 Feature-First Batch Planning and Story Cursor
**Decision**: `batch_planner_node` makes no LLM call. It picks the lowest-id feature that has at least one dependency-ready story (`get_planned_stories` treats `planned` and `reopened` stories as candidates and requires every `depends_on` story to be `done`) and takes up to `story_batch_size` of them, so a batch never spans features. An empty story DB is routed to HITL and never treated as "all done". `story_loop_node` walks the batch through `_next_story_in_batch` (`in_progress` first, then `bs.sequence`). That function skips stories whose patching turn already ran and stories whose intra-batch dependencies are not yet `done`. After `STORY_ZERO_PATCH_CAP` consecutive zero-patch rounds a story is auto-completed so the batch cannot stall.
**Rationale**: Feature-scoped batches give coherent units for the per-batch verification chain. The cap and the DB-side dependency re-check prevent infinite patching loops and out-of-order stories after a resume.
**Trade-off**: A vacuous or mis-identified story is marked done with a warning rather than escalated.

### 5.76 Decomposition Pipeline: Structured Output, Recovery and Validation
**Decision**: `decomposition_node` ingests requirement headings into the registry first, then prompts the planning model with the spec and architecture. It attaches the schema as a strict tool in a non-compelled call and gives the model two attempts with a JSON-only nudge. If the model only emits prose, `_serialize_prose_via_tool` converts that prose into the payload with a compelled tool call and no re-planning. The validators check shape, at least one AC per story, `requirement_keys` against the registry (shape-only when the registry is empty but the spec cites IDs), feature references, and dependency membership and acyclicity. Cycles, unknown requirement keys and an over-cap feature count each get one targeted repair prompt before the node gives up. `scope_files` hints pass through hygiene filters before persistence. A non-empty story DB switches the node to a delta-only augment prompt.
**Rationale**: The planner's real failure mode was never serialising a correct plan, so recovery keeps that work instead of repeating it.
**Trade-off**: Several extra dispatches on failure paths. The feature cap (`MAX_FEATURES_PER_PASS`) and augment cap (`MAX_STORIES_PER_AUGMENT_PASS`) are module constants.

### 5.77 Constraint-NFR Embedding (ADR-0004)
**Decision**: NFR stories are classified `constraint` or `capability`. The deterministic classifier (`_classify_nfr`) scores keyword signals and resolves ties and silence to `capability`. `classify_nfrs_cascade` sends only the ambiguous band to an LLM and keeps the deterministic label if the LLM is absent or errors. When `planning.embed_constraint_nfrs` is on, `_embed_constraint_nfrs` appends each constraint NFR's criteria, as the spec states them (§5.118), to every functional story with overlapping `scope_files`. Each is tagged `[NFR:<policy-id>]`, and the NFR story is then dropped. An NFR with no scope or no overlapping story is kept as a standalone story.
**Rationale**: A constraint such as sanitisation is built and verified inside the functional pass instead of becoming a separate story that gets lost. The tag preserves single ownership and traceability.
**Trade-off**: Classification heuristics can be wrong, and the cascade adds an LLM call for ambiguous NFRs. The keep-when-unmatched rule trades some embedding coverage for never silently dropping a requirement.

### 5.78 Decomposition Reviews: Semantic Coverage and Craft Quality
**Decision**: Two optional reviews run after reconciliation and before the STORIES gate, both on `NodeRole.DECOMPOSITION_REVIEWER` and fail-open. `semantic_review` (`traceability.semantic_review`) hands each feature's intent and its covering stories' ACs to the reviewer and flags `partial` or `unsatisfied` verdicts, including one-sided client/server contracts; enforcement is `traceability.semantic_review_enforce`. `decomposition_review` (ADR-0007, `decomposition.quality_review`) combines zero-false-positive deterministic findings (dangling or circular dependencies, empty ACs, duplicates) with an LLM rubric, and writes `docs/DECOMPOSITION_REVIEW.md`. Both reviewers read each criterion whole (title and steps). The rubric counts a criterion with one setup and one action as atomic however many outcomes it checks; one that covers several scenarios is `split_ac`. With `quality_remediate`, only `ac_quality` / `rewrite_ac` findings are acted on. Each finding is sent with only the criteria it names (the reviewer's `criteria` field, else titles quoted in its problem, else, when it names and quotes none, all of the story's; a finding whose named criteria are not ones remediation may rewrite, or not in the story, is not sent and says why, `_named_criteria`), the criteria of any other story it cites (read-only) and the shared rules; the model says which finding each rewrite fixes, and a rewrite of a criterion the finding does not name is ignored. A finding that cites another story may correct an expected result or an input value (`spec_criteria.example_correction_refusal`); any other may only add precision (`rewrite_refusal`). When two findings rewrite the same criterion one rewrite is used, the cross-story one when only one is (its rule is the wider), and the other finding says which finding's rewrite was used. Each finding's outcome is logged and shown in the review doc, a `rewrite_ac` finding the pass did not take up says why (`_explain_unremediated`: severity outside `remediable_severities`, not fixable by a rewrite, remediation off or stopped), and only a finding whose rewrite was written is marked `remediated`. The rewrite is made in `SPEC_REQUIREMENTS.md` and synced to the database (§5.118), keeping titles, `ac_key` and ordinal, and `[NFR:...]`-tagged ACs are skipped. Structural actions (split, split_ac, merge, resize, add_dependency) are never applied, and the review doc says so in their Remediation cell.
**Rationale**: Structural checks cannot see hollow coverage or poorly written ACs. Rewriting only a criterion preserves story keys and test links.
**Trade-off**: Extra LLM spend. The reviewer is a different role but may share a model family with the planner.

### 5.79 Scoped Spec Context and Usage Measurement (ADR-0008)
**Decision**: `spec_slice.apply_to_messages` replaces the anchored spec region in `messages[0]` with its cross-cutting remainder (`cross_cutting_context`, which removes per-story heading spans) and inserts the in-scope story extract (`scoped_slice`, read from the requirements and ACs rows plus parent feature and epic) as a later message. By default the extract goes just before the last message, so the repair format reminder keeps the last word. It applies to the call only, never to the state. If the scope or the extract cannot be resolved, the full region is kept. Currently `repair_node` calls it when `planning.scoped_spec_context` is set. `spec_usage` measures, when `debug.measure_spec_usage` is on, whether each response cites or echoes content unique to the spec region and emits `spec_region_usage`.
**Rationale**: Measurement showed repair did not reproduce spec content while patching did, so only repair is narrowed.
**Trade-off**: Positioning and scope logic add complexity. Silent under-injection is guarded only by the keep-full-region fallback.

### 5.80 Requirement-ID Canonicalisation and Hierarchical Traceability Audit
**Decision**: `req_ids` is the single source for requirement identifiers across seven families (FR, NFR, US, EPIC, FEAT, STORY, STORY-NFR). Unicode dashes are folded to ASCII first, and numeric segments are zero-padded so `STORY-1` equals `STORY-001`; AC keys are canonicalised the same way. Spec ingestion, decomposition validation and test-marker parsing share it. `traceability.audit_workspace` reduces the audit to two queries: requirements with no satisfying story, and ACs with no verifying test. Coverage rolls up the hierarchy using the `**Parent feature:**` / `**Parent epic:**` markers in requirement bodies, so a feature or epic counts as covered when a descendant story is. `TraceabilityReport` keeps `has_req_gap` and `has_ac_gap` separate.
**Rationale**: A stylised dash in an LLM-written ID otherwise leaves the registry empty, and relying on structured feature links read as untraced a feature that stories actually covered.
**Trade-off**: Roll-up trusts the parent markers inside the requirement body.

### 5.81 Structured Spec Handoffs: Architecture Summary, Inventory and Field Constraints
**Decision**: Three modules turn architecture prose into machine-checked inputs, all fail-soft. `arch_summary.load_arch_summary` reads the last jsonc block of `SPEC_ARCHITECTURE.md` and returns `None` on a missing file, parse error or schema mismatch, so downstream nodes fall back to prose; `render_arch_preamble` turns it into a patching/review/test-gen preamble. `architecture_inventory` parses the file inventory and `workspace_layout` blocks and cross-checks architecture against planning (`MISSING_FROM_PLAN`, `PATH_MISMATCH`, `EXTRA_IN_PLAN`) and plan against disk. `spec_constraints` reads documented length ranges from the data-model table and reports request-model `str` fields that do not declare them (`SPEC_CONSTRAINT_NOT_DECLARED`); `static_preflight` calls it.
**Rationale**: Documented constraints and file paths that are never declared in code let generated tiers disagree. The property-test generator read the bare annotation and asserted that any string was valid, while the validation tests asserted the opposite, so repair oscillated.
**Trade-off**: Only numeric length ranges are extracted, and only simple `str` fields are checked.

### 5.82 Deterministic, conservative contract-test tiers
**Decision**: `contract_tests.py` and `contract_tests_react.py` emit tests with no LLM and no import of the code under test. A Pydantic model's `Field(max_length/ge/le...)` declarations yield construction, required-omission and boundary tests (Tier 1). FastAPI routes yield 422 contracts for an empty body and a non-numeric int path param (Tier 2). Scalar-only models can get a Hypothesis `model_dump` round-trip (Tier 3, opt-in). React components with a parseable `Props` interface get a render smoke test. **Rationale**: a declarative constraint is a machine-readable spec, so deriving the test removes the LLM's inconsistency over prose rules. The emitter covers a surface first, so the author is told not to re-test it. **Trade-off**: anything not provable is skipped. Validator-bearing models, non-scalar required fields, provider-hook components and arrow components all go to the LLM. Coverage is deliberately narrower than a human would write.

### 5.83 Staleness sweep: a derived test must not outlive its model
**Decision**: Every generated `*_contract.py` / `*_property.py` carries a marker and an `# @tests:` header. The emitters re-derive and rewrite their own files and delete one whose model is no longer derivable. `refresh_generated_contract_tests()` repeats that over everything on disk at the top of `compiler_node`, because the repair loop mutates models after the per-batch emit. An unparseable or empty source is left alone, and a file the harness did not write is never touched. **Rationale**: the code cites a case where a model gained a `@field_validator` mid-repair while the stale happy-path test kept asserting the old shape, and the judge named the same schema for 11 verdicts. The build is the single funnel every mutation passes through. **Trade-off**: the sweep deletes and rewrites files in the workspace on every build. It relies on file markers for ownership and is best-effort.

### 5.84 Generation-time test-quality gates: prove, then review
**Decision**: Before the build sees new tests, `test_generation_node` runs three gates that re-prompt the test author, up to a cap. (1) `find_contradictions_across` finds the same normalised call required both to raise and to succeed (the same gate also returns test-hygiene findings on the new files to their author). Local bindings are substituted into the signature, and signatures that depend on ambient state or prior state are excluded. (2) `find_unexecutable_model_calls` finds a happy-path `Model(...)` that omits declared-required fields; it is on by default (`unexecutable_call_review`). (3) `test_selfcheck` makes one CODE_REVIEWER call asking which spec rule fixes each computed expected value. **Rationale**: no production change satisfies a false assertion. Gates 1 and 2 are provable from the AST. Gate 3 covers what an AST cannot see, such as a wrong sort order or label. **Trade-off**: the reviewer never acts on a test that merely outruns the code (a keyword filter drops such findings), because remediating it would delete a valid requirement. That also means gate 3 misses real defects phrased that way. A missing reviewer model disables it.

### 5.85 Conservative TEST_BUG / CODE_GAP triage
**Decision**: `classify_diagnostic()` labels a failure `TEST_BUG` only when its innermost frame is a test file and a specific fingerprint matches (undefined name, raw-tuple row subscript, unresolved `patch` target, bad-symbol import, unfiltered `caplog.records` counting a third-party record, an exception re-raised through `TestClient`). Everything else is `CODE_GAP`, the residual bucket. The classifier feeds the optional pre-repair regeneration gate (`pre_repair_triage`, default false, `triage_gate_max_regens`), repair-round telemetry, and the check in `graph.py` that lets a triaged test file be mandated for edit. **Rationale**: behaviour assertions are often downstream symptoms of real code bugs, so triage must never mask one. The worst case is today's behaviour, where the failure goes to repair. **Trade-off**: low recall, and `CODE_GAP` is not evidence that production is at fault.

### 5.86 Cheap, false-negative-biased static seam checks
**Decision**: Several pure-static checks run before the sandbox and emit `compiler_errors`-shaped diagnostics. `link_check` (`LINK_BROKEN`) and `route_check` (`ROUTE_UNRESOLVED`) cover unresolved relative imports and client HTTP calls. `static_preflight` runs ruff F821 plus module-level asserts, and calls `test_hygiene`. `web_asset_scan` covers broken HTML/CSS/JS asset references. What a finding may do is bounded by how sure it is (`static_preflight.plan_findings`). Findings that cannot execute (`STATIC_UNDEFINED_NAME`, `MODULE_LEVEL_ASSERT_IN_PRODUCTION`) skip the sandbox only until repair has been shown them once; after that the build runs as well. Opinions about production code (`SPEC_CONSTRAINT_NOT_DECLARED`, `ROUTE_UNRESOLVED`) run beside the tests, fail the build for `compiler.static_finding_repair_rounds` repair rounds, then are recorded as defects. Test-hygiene findings never fail a build: the author of a freshly generated test gets them back once (the contradiction gate), and a failing test in the same file carries them as context. Link-check and prod-import failures still short-circuit. Every check never raises, returns nothing on any internal failure, and only reports high-confidence findings (e.g. `_has_static_prefix` skips dynamic URLs, and an OpenAPI schema with no routes is treated as unreliable). **Rationale**: the code states that a false diagnostic sends repair to edit a correct file, which is worse than a miss the build would catch anyway. Static finds cost milliseconds against a container build and several regeneration rounds. A false one must not be able to stop the tests: lumina 01a23d2a ran no test after one wrong hygiene finding, and ended there. **Trade-off**: known gaps are left unchecked (e.g. date-dependent tests without clock control). Route checking needs the schema from a committed OpenAPI file or a sandboxed `app.openapi()` call.

### 5.87 Route-aware grounding evidence for the repair judge
**Decision**: `route_index.build_route_index()` maps each FastAPI route template, with the `APIRouter` prefix and any `include_router` prefix from another file, to the file that registers it. `graph._related_files_evidence` uses it first. Paths found in a failing diagnostic's text resolve to route modules, then static imports are added, then the `conftest.py` chain plus modules named by dotted strings. **Rationale**: an acceptance test imports only `pytest` and reaches the app through a fixture, so an import walk finds no production file. The judge's rule of naming only grounded files then left the real defect unnameable (run 20, per the module docstring). The fix widens the evidence, not the permission. **Trade-off**: FastAPI-specific, AST-only, and capped by the related-files limit. Relative imports and dynamically built prefixes are not resolved.

### 5.88 Requirement gap-fill writes covering stories into the spec
**Decision**: When decomposition leaves a `feat` requirement with no covering story, `requirement_gap_fill_node` has the DECOMPOSITION model draft one story per feature. The draft is validated against the uncovered set, optionally reviewed by the DECOMPOSITION_REVIEWER role (which fails open), then appended to `docs/SPEC_REQUIREMENTS.md` as a `#### Story:` block with a `**Parent feature:**` marker. It routes back to `spec_reconciler_node`, bounded by `max_requirement_gap_fill_cycles` and `traceability.gap_fill`; beyond that cap the router goes to HITL. **Rationale**: the reconciler rebuilds the `stories` table from the spec on every pass, so a story survives only as a spec heading. Writing to the spec closes the gap durably, and the existing coverage check verifies it. **Trade-off**: the harness edits a human-authored spec file. Only feature-level gaps are auto-filled, and acceptance criteria use a generic Given/When/Then when the draft gives only a title.

### 5.89 Deterministic autofix before any LLM call
**Decision**: `autofix.apply_autofixes()` runs per diagnostic ahead of the repair and security-scan LLM turns. It tries a fixed dispatcher chain in order: compiler-suggested fix, missing import, security finding, a method shadowing a builtin that a later annotation in the same class uses (adds `from __future__ import annotations`), missing pip dependency, batched not-installed dependencies, missing `__init__.py`, missing npm dependency, pip resolution conflict, broken web asset reference. The first PatchBlock is applied through `TextPatcher`. Whatever stays unhandled goes on to the LLM, and `autofix_system_message()` tells it what was already fixed. **Rationale**: These fixes have one correct answer, and handing them to the LLM burned repair rounds. The code comments cite sessions that looped on exactly these cases (missing `__init__.py`, a bundled `DEPS_NOT_INSTALLED`). **Trade-off**: Every dispatcher is deliberately conservative, for example import insertion needs exactly one definition and third-party imports are gated on the sandbox environment. Anything ambiguous escalates, so coverage is narrow by design. `TextPatcher` is used directly rather than `HybridPatcher`, which skips the AST structural-uniqueness check.

### 5.90 Two-layer table-driven security autofix
**Decision**: `_fix_semgrep` first consumes the scanner's own fix template as a hash-pinned `REPLACE_LINE_RANGE`. If there is none, `security_fix_rules.try_rule_table_fix()` looks the rule up in `harness/security_fix_rules.yaml`, with an optional `{workspace}/security_fix_rules.yaml` override that wins on collision, and emits an `INSERT_AT_LINE` patch. The shipped table covers four Dockerfile rules. Bandit, gitleaks and trivy have hand-written fixers. `mutated_files` blocks line-coordinate fixes against files an earlier autofix already changed. **Rationale**: Absence-based findings such as a missing USER or WORKDIR give the LLM no anchor text and it thrashes. The fix is well known, and an idempotency regex that ignores comment lines keeps a rule from firing twice or being masked by a comment. **Trade-off**: Fixes are generic (USER 1000:1000, WORKDIR /app, a generic HEALTHCHECK), so operators must override them where they need specifics. Every failure path returns None, so a finding is never blocked, only passed on to the LLM.

### 5.91 Native tool schemas as the canonical edit vocabulary, with a trimmed model-facing menu
**Decision**: `tool_schemas.py` defines JSON-schema tools that mirror the text DSL. Providers receive them in Anthropic or OpenAI shape, and `tool_call_to_patch_block()` / `tool_call_to_dsl()` translate calls back into `PatchBlock`s or DSL text, so the patcher is unaware which path was used. Only six tools are advertised: `read_file`, `edit_file`, `create_file`, `rewrite_file`, `delete_file`, `move_file`. Four line- and anchor-based ops remain defined and dispatchable but internal (`INTERNAL_ONLY_PATCH_TOOLS`). Strict mode closes schemas, and `tool_choice` can compel a call. **Rationale**: The code comment measures 1,229 tool calls, where the four internal ops made up 1.4%. Each advertised tool is another choice to get wrong and a schema in every prompt. `autofix` and `security_fix_rules` still need those ops. **Trade-off**: `resolve_tool_choice_for_thinking()` downgrades a compelled tool to `auto` for models that reject forcing in thinking mode (DeepSeek), which loses the structure guarantee and requires every caller to keep a fallback path.

### 5.92 Text-dialect tool-call recovery
**Decision**: `tool_dialects.extract_tool_invocations()` parses tool calls written as plain text in six dialects (Anthropic XML, Hermes/Qwen, Mistral, Llama python_tag, DeepSeek special tokens, Nemotron). If none match, a guarded generic-JSON tier requires a string `name` plus an arguments mapping. `<think>` spans are stripped first so a call the model only considered is not run. `read_file` is rewritten to the DSL block. Edit-shaped calls become PatchBlocks through the same translator as native tool use. Anything else is reported by `unmapped_invocations()`, never guessed at. **Rationale**: A tool-less role or a model ignoring the `tools` array still asks for things, in whatever syntax it was trained on. The module docstring cites a run that lost four repair rounds and ended on `zero_patch_loop` because a read request in XML parsed as prose. **Trade-off**: Unrecognised formats still cost a round, though the model is told its syntax was not understood. Each new dialect needs a literal pattern entry, and only read and edit calls are actually executed.

### 5.93 Read-only retrieval tools in the patching/repair tool loop
**Decision**: When native tool-use is on, `graph._patch_tools_for_state()` offers `PATCH_TOOLS` plus the read-only tools of `retrieval_tools.py` that can answer in the session (`usable_tools`): always `grep`, `glob`, `list_dir`; `find_symbol` and `file_outline` with a language server; `semantic_search` with an index; `git_blame` and `git_log` in a git repository. They are resolved inside the tool loop and fed back as tool results, and they never become PatchBlocks. A `retrieval_tools` config section sets the master switch and caps. **Rationale**: Before this, the model could only `read_file` paths it already knew and could not discover anything. Every backend is best-effort (ripgrep, language server, semantic index, git), and a missing one returns a short "unavailable" string so the model moves on. Paths are confined to the workspace. In both the patching and repair loops (`graph._SearchLedger`) a call identical to one already answered in the turn is labelled as such; after `llm_dispatch.repeated_search_turns` turns in a row of nothing new, or when `patching_read_file_cap` is spent while the model is still asking, the search tools are withdrawn for one last dispatch so the turn ends in edits. A response that already carries edits is never replaced. **Trade-off**: Each tool adds a schema to the prompt and results are truncated to a byte cap. The withdrawal call changes the tool array, so it does not hit the prompt cache.

### 5.94 Stall watchdog that runs off the event loop
**Decision**: `Gateway.dispatch` wraps each dispatch in `stall_watchdog.watch()`. A lazily started daemon thread polls every 5 seconds. Once a dispatch outlives `stall_watchdog_seconds` (default 300; `stall_watchdog_seconds_per_role` overrides it per role, shipped as planning 600 and code_reviewer 420, above those roles' p99 call times) it writes a dump to `~/.harness/stalls/`, repeating every `stall_watchdog_repeat_seconds`. The dump holds the in-flight register with role and phase, each pending asyncio task's await chain, and every thread stack from `faulthandler`. After the first dump, `faulthandler.dump_traceback_later` is armed at `stall_watchdog_hard_seconds` as a backstop that still fires if the GIL is held. Setting `stall_watchdog_seconds` to 0 disables it. **Rationale**: `asyncio.timeout` runs on the loop and cannot explain a wedged loop or say what the await was. Two runs died to unexplained stalls, one of 68 minutes in a single HTTP read. **Trade-off**: It is diagnostic only: it aborts nothing, so a stalled run still depends on the separate total-request deadline. Dumps go outside `~/.harness/debug` so age-based pruning does not remove them.

### 5.95 Global no-progress failsafe
**Decision**: `no_progress.update_and_check()` is called after each LLM turn of the patching and repair nodes with a `progress_made` flag (for patching, `success_count > 0`). It stores `budget_at_last_progress` in `loop_counter["progress_tracker"]`. Once spend since the last progress reaches the threshold (`node_throttle.no_progress_budget_usd`, default $1.50), the tracker is marked tripped. The routers check `tripped()` and send the run to human intervention. One progress turn clears it, and `reset()` re-baselines after an operator resume. **Rationale**: This is a backstop for runaway loops no one has anticipated. The invariant is that no run keeps spending without producing code changes. **Trade-off**: It measures dollars rather than rounds, so it is blind to cheap but endless loops. Real progress rewinds the marker, so a loop that alternates one trivial success with failures can evade it.

### 5.96 Opt-in trajectory-level best-of-N
**Decision**: When `best_of_n.enabled` with `n > 1` (or `--best-of N`), `cli` fans out N independent `teane` subprocesses, each in its own git worktree. The child sets `TEANE_BEST_OF_N_CHILD` (recursion guard) and `HARNESS_AUTO_APPROVE`, with stdin detached from the tty. `best_of_n.run_best_of_n()` bounds concurrency, isolates exceptions, and stops launching new variants once the shared budget is spent. `select_winner()` picks among green trajectories by `first_success` or `fewest_changes`. The winner's whole delta is applied to the operator workspace, and a rescue patch file is saved if the apply fails. **Rationale**: Subprocess isolation avoids the process-wide singletons (command validator, redactor, LSP pool, session id) that the in-process graph relies on. **Trade-off**: Cost is roughly N times a single run, and it is off by default. The runner reports no cost, so `per_variant_budget_usd` is enforced by each child's own `--budget`. Diversity relies on sampling nondeterminism, since `diversity_mode` is not yet wired.

### 5.97 Untrusted-content fencing and control-token neutralisation
**Decision**: `untrusted.fence_untrusted()` wraps web fetch, web search and MCP tool results in BEGIN/END UNTRUSTED EXTERNAL DATA banners with a trusted notice that the contents are data, not instructions. `neutralize_control_tokens()` splits `<<<`, `>>>` and the banner phrase with zero-width spaces, so injected text cannot forge a patch or tool block or close the fence early. Ingested change requests are not fenced, because they are the task. They are neutralised and prefixed with `CHANGE_REQUEST_PROVENANCE_NOTE`. **Rationale**: Instruction-side hardening complements the execution-side guards (sandbox, command allowlist). The module itself states neither mechanism is a complete defence. **Trade-off**: It is a signal to the model, not an enforcement boundary. Neutralised markers stay human-readable, but tokens already split get another break. The real backstop remains the execution-side guards.

### 5.98 Generic Path/Type-Tagged Form Round-Trip for the Config Editor (`harness/config_tree.py`)
**Decision**: The Configure Harness page does not hand-code a form per config section. `render_tree()` walks any JSON-like value and emits nested HTML in which every scalar leaf carries parallel hidden `__path[]` (slash-joined, numeric segments = list indices) and `__type[]` (`str/int/float/bool/null/json`) fields next to `__value[]`; empty containers are preserved through `__container[]`. `parse_tree()` rebuilds the original nested value from those arrays on POST, raising `TreeParseError` on length mismatch or bad coercion. `infer_collection_kind()` decides which "+ Add" control a container gets, and `default_record_schema()` supplies templates for known collections (`models`, `mcp/servers`, `schedule/jobs`, `web_tools/backends`) when they are empty. `model_routing` has a custom Role to Primary/Fallback renderer that emits the same flat paths.
**Rationale**: Types travel with the value, so the form can reconstruct ints, floats and bools without consulting a schema, and any new config key is editable the day it exists. The strict validator in `cli.py` still runs at save time, so coercion mistakes are caught before the write lands.
**Trade-off**: Mixed-shape containers fall back to a raw JSON textarea. `_DEFAULT_RECORD_SCHEMAS` must be kept in step with the validator by hand (the file says so). A custom renderer such as `render_model_routing` is presentation-only and must keep emitting identical paths or the round-trip silently changes.

### 5.99 Presets as Additive Dotted-Key Overlays (`harness/presets.py`)
**Decision**: Frugal, Balanced and Maximum quality are plain dicts of dotted keys (`model_routing.planning_primary`, `token_budget.hard_cap_usd`, `speculative.enabled`, and so on). `preview_preset()` returns a before/after `PresetChange` per key; `apply_preset()` loads `config.json`, sets only those keys, runs `validate_config_strict` on a `_comment`-stripped copy (so the written file keeps its operator comments), writes via tmp file + `os.replace`, and emits a `preset_applied` event. The dashboard route `/config-ui/preset/apply` calls it and records a `preset_apply` audit row; bare `/config-ui` redirects to the preset page, and the full tree editor lives at `/config-ui/advanced`.
**Rationale**: A dotted-key table makes the preview diff trivial and the overlay additive, so an operator can apply Frugal on top of a heavily tuned config without losing unrelated tuning. The module carries no HTTP code so the wizard and the UI can share it.
**Trade-off**: Presets bake in concrete model names (DeepSeek v4 for Frugal/Balanced, `anthropic:claude-sonnet-4` for Maximum), so the table needs maintenance as models change, and an applied preset can enable features the operator had turned off (see CAVEATS).

### 5.100 Secrets Never Enter config.json: Wizard Writes a 0600 env.sh Sidecar (`harness/web_wizard.py`)
**Decision**: `wizard_state()` classifies the install as `needs_setup` (no config, unparseable config, or a routed model whose API-key env var is unset), `no_sessions`, or `has_sessions`, and degrades to `needs_setup` rather than raising. `apply_wizard_choice()` builds a minimal config for one provider, and for remote providers writes the key only to `~/.teane/env.sh` (or `$TEANE_HOME`) through `write_env_sh()`: names must match `^[A-Z][A-Z0-9_]*$`, values may not contain CR/LF/NUL, values are single-quoted with POSIX escaping, existing exports are updated in place, and the file is chmod 0600. The config is then written atomically and validated strictly.
**Rationale**: Keeping keys out of `config.json` lets that file live in a repository; the validation rules stop a pasted key from smuggling extra shell statements into a file the user will `source`.
**Trade-off**: The key is also exported into the dashboard process's `os.environ` so the validator can resolve it, and the sidecar lives under `~/.teane` while the rest of the state is under `~/.harness`. The strict validation runs after the config is already written, so a failure leaves the invalid file on disk.

### 5.101 Dashboard Run Page Spawns the CLI Through One Subcommand-Aware Spawner (`harness/dashboard_runlike.py`)
**Decision**: `spawn_harness_subcommand()` is the single path by which the dashboard starts a run. It accepts only `build/patch/deploy/test/audit`, uses `-w` for the workspace, omits `-p` for `audit`, resolves a relative binary name via `shutil.which` so a planted `./harness` cannot shadow the real one, and names the session `web-<12 hex of uuid4>`. It pre-creates the JSONL log so the SSE tail can start immediately, exports the HITL webhook URL/secret/timeout (timeout = dashboard wait + 30 s) so `HttpChannel` calls back into the dashboard, registers a `WebProcess` in `web_state.ProcessRegistry`, and a watcher thread records the exit code and an audit row. The audit action is `run_<subcommand>`. There is no `run` command and no `spawn_harness_run` shim (deleted 2026-12-18): the spawner starts `teane <subcommand>`, finds the binary with `resolve_binary` (an absolute name as given, else `PATH`, else beside `sys.executable`; the old default `harness` named no executable, so every web run failed to start), opens the child with `stdin=DEVNULL` (a prompt on an inherited tty would hang it) and removes the log files it pre-created if the child cannot start.
**Rationale**: The old spawner emitted the removed `run` subcommand; one function means every subcommand is tracked, cancellable (pgid captured at spawn) and auditable the same way.
**Trade-off**: The allowed-subcommand set is duplicated from the CLI parser rather than derived from it, and the audit subparser's narrower argument set is encoded as a special case.

### 5.102 Read-Only Story-Model Views and a Closed Allowlist for Defect Attachments (`dashboard_v5views.py`, `dashboard_workspace.py`)
**Decision**: The session-detail page and the `/stories` pages render from the global `state.db` opened with a SQLite `mode=ro` URI (a missing database yields an empty-state card, not a 500) and from the session JSONL (last `teane_test` event). Nothing in these two modules writes. `/api/workspace-file` is served by `workspace_file_payload()`: the realpath must lie directly in `<workspace>/change_requests/` and its name match `test_defects.FILE_RE` (`CR-DEFECT-*.md`), and every rejection returns the same 404 so "denied" is indistinguishable from "missing".
**Rationale**: The dashboard must be able to inspect a workspace while a build holds the write path, and defect bundles contain screenshots and traces that need to be reachable from the browser without exposing the filesystem.
**Trade-off**: Views are tied to the state.db schema; adding a defect artefact type requires editing the allowlist.

### 5.103 Sandbox Diagnostics Plugin that Surfaces Swallowed Exceptions (`harness/pytest_plugins/teane_diagnostics.py`)
**Decision**: One self-contained pytest plugin is bind-mounted into the sandbox (`/opt/teane_pytest_plugins` for Docker, the host directory for the bare backend) and activated by `PYTHONPATH` plus `-p teane_diagnostics` appended to `PYTEST_ADDOPTS`, both done by `sandbox._apply_teane_diagnostics_env` (idempotent, composes with operator values). It prints extra `[teane]`-prefixed lines on failures: httpx response bodies, subprocess streams, exception chains, and any exception that workspace production code caught with a broad `except` during the failing test, captured with `sys.monitoring` EXCEPTION_HANDLED and resolved to the matching handler clause. The `[teane]` prefix is what `parser_registry` greps to keep the lines. Disable it with `TEANE_DIAGNOSTICS=off`, the `teane_diagnostics = off` ini option, `disable_for_this_run()` from a conftest, or the host-side `TEANE_DIAGNOSTICS_INJECT=off`. Report size and traceback length come from `sandbox.swallowed_exception_report_max` / `swallowed_exception_traceback_lines` via env.
**Rationale**: "assert 500 == 200" hides the cause inside an object the app already discarded; showing the real traceback gives the repair model the cause.
**Trade-off**: The recorder needs Python 3.12+ `sys.monitoring` and silently does nothing without it. Every renderer swallows its own errors so the plugin cannot break a test run, at the cost of silent gaps.

### 5.104 Two-Tier, Tag-Filtered Markdown Prompt Assets (`skills/`, `style_guides/`, `test_guides/`)
**Decision**: Prompt guidance ships as markdown. Files carry an optional `applies_to: [tags]` frontmatter and load only when it intersects the workspace stack tags; files without frontmatter load unconditionally. Harness defaults live in the package and per-project directories (`{workspace}/skills/`, `{workspace}/style_guides/`) are loaded alongside or in place of them (a same-named style guide replaces the default). `skills/*.md` are loaded by `graph._load_skills_markdown` (8,000-character cap per shipped file, `{{coverage.*}}` placeholders substituted from config); `style_guides/` goes through `style_guides.load_style_guides` into its own prompt section with its own byte budget; `test_guides/` reuses the style-guide loader inside `test_generation`; `skills/docgen/` is read by `docgen_prompts.load` (workspace override first).
**Rationale**: Stack conventions can be revised without code changes, stay out of the prompt for stacks the workspace does not use, and are overridable per project.
**Trade-off**: A tag mismatch silently drops guidance, and an unreadable or missing directory degrades to an empty prompt section rather than an error.


### 5.105 A Dependency With No Wheel for the Sandbox Is Optional (FR-090)

**Decision**: Two layers. At generation time `harness/skills/python_native_dependencies.md` (loaded for Python workspaces) tells the model to prefer pure-Python or multi-platform packages and, when a native one is unavoidable, to keep it out of the unconditional requirements, import it inside `try/except ImportError`, log one warning and fall back when it is absent, and expose the policy as a setting with three states (`auto` default, `required`, `off`). At repair time the prod-import smoke check turns uv's resolver failure *"has no wheels with a matching platform tag"* into one `DEPENDENCY_NO_PLATFORM_WHEEL` diagnostic that names the package, the sandbox platform and the platforms the release supports, anchors on the manifest line that declares it, and states that remedy (`graph._platform_wheel_failure_diagnostic`).

**Rationale**: lumina runs 01a22794 and 01a22868. The spec required encryption at rest, the generated app depended on `sqlcipher3-binary`, and the sandbox — a Linux container whose architecture is the host's, aarch64 on Apple Silicon — could not install it, so nothing imported and every acceptance criterion was blocked. The repair model saw uv's message and platform hint and re-pinned versions; nothing told it that the answer is not a different version but an optional dependency.

**Trade-off**: where the optional package is absent the capability is off, and the app says so with a warning rather than failing. A requirement such as encryption at rest then holds only where the driver is installed, and `required` mode exists for deployments that must not run unprotected. Acceptance criteria that assert the protected behaviour cannot pass in a sandbox without the driver and end deferred or parked.

---

### 5.106 Infrastructure Failures Suspend the Session; They Are Never Repaired (FR-091, ADR-0011)

**Decision**: A failure whose cause is the machine, network or account is classified before it can reach a repair model. `harness/infra.py` defines `InfrastructureUnavailable` (a `BaseException`, so node-level `except Exception` cannot swallow it) and the detection used at three chokepoints: the gateway (a connection failure that survives the cool-off with no reachable fallback; a hung read when the network probe also fails; 429 and 5xx after retries; 401/402), `SandboxExecutor.run` (unambiguous machine signatures, or weak ones an active probe confirms, on non-test output; a name that does not resolve is unambiguous only beside one of `infra.probe_hosts`, since an application also names hosts that do not exist, and "read-only file system" is always weak), and writes (ENOSPC/EDQUOT/EROFS and SQLite "disk is full" in the patcher's atomic write and, via the cause chain, at the run boundary; a free-space preflight in `compiler_node`). A detected failure waits in place with backoff for `infra.in_place_wait_seconds`, then the same call is re-issued (at most `infra.max_in_place_recoveries` in a row); if it does not clear, `cli._suspend_for_infrastructure` commits the checkpoint, leaves the workspace untouched, writes `~/.harness/suspended/<session>.json`, prints one message with the cause, probe evidence and resume command, and exits `infra.suspend_exit_code` (75). `teane resume` probes the recorded cause first and refuses, or with `--wait-for-infra` waits. A provider call open across a host sleep (wall clock advanced, monotonic did not) is cancelled and re-sent, whichever of the open calls noticed the sleep first; the harness holds `caffeinate -i` on macOS.

**Rationale**: lumina `lumina-20261130`. DNS died mid-build; the sandbox's `dns error` was filed as `PROD_IMPORT_SMOKE` 13 times, the unreachable repair model's empty answer routed to HITL 6 times, and one call hung 15 minutes on a dead socket — 75 minutes, no code wrong. Pause/resume already existed; the missing piece was telling the machine's failures from the program's.

**Trade-off**: classification is by output signature plus a probe, so an unfamiliar phrasing is treated as a code failure until added; a weak signature on a network that is up for the host but down inside the container is retried a bounded number of times and then suspends. A closed lid on battery still stops the run, but is recovered on wake.

---

### 5.107 Compaction Never Strands a Tool Call, and the Gateway Heals What It Receives (FR-092)

**Decision**: `apply_memory_cleanse` and `apply_repair_iteration_cleanse` keep an assistant turn as context after dropping the turns around it; `_detach_tool_blocks` now renders that turn's `tool_use` blocks as text first, because the `tool_result` turn that answered them is gone. `Gateway.dispatch` additionally runs `_heal_tool_pairing` on every history before anything else: an unanswered call gets a placeholder result, an unmatched result is dropped, a well-formed history is returned as is. The guard is at the one boundary every dispatch crosses, so it also covers histories already in a checkpoint.

**Rationale**: lumina `01a22ceb`. A story's repair succeeded, the cleanse compressed 103 messages to 4 and kept the final assistant turn with its two tool calls, and the next repair dispatch opened with calls nothing answered. DeepSeek returned HTTP 400, the gateway classified a 400 as a configuration error (`HarnessConfigError`), and the run ended on its first repair round. Resuming the checkpoint with the fix continued from the repair node.

**Trade-off**: a retained turn is no longer a structured call, so the model sees what it did as prose, not as a call it can reason about by id; a placeholder result states that the result was not recorded rather than inventing one.

---

### 5.108 The App Contract: Conventions the Model Is Told, Probes the Harness Runs (FR-093, ADR-0013)

**Decision**: Four skills (`contract_auth`, `contract_database`, `contract_time`, `contract_app_shape`; `applies_to: [fastapi]`) state the infrastructure conventions the acceptance conftest relies on, each written to match what `acceptance_gen`'s discovery recognises. `acceptance_node` then runs `contract_probe` once per pass, before any scenario is generated: static checks for production code that branches on being under test, authentication with no environment-suppliable credential, a database the environment cannot relocate, and direct clock reads in the business-logic layer; and, when an auth contract is discoverable, a behavioural probe (an ephemeral module plus the real acceptance conftest in `tests/_contract_probe/`, run in the sandbox and deleted) asserting that a request with no credential and one with a wrong credential are rejected. A violation returns to the repair loop as a `CONTRACT_*` diagnostic naming file and line and the remedy; the pass returns before scenario generation. Contract repair has its own per-batch cap (`acceptance.contract_probe_repair_rounds`); once spent the batch continues with a warning.

**Rationale**: lumina's generated `security.py` and `api/deps.py` accepted a missing or any token whenever the database path looked like an acceptance temp file — repair had bent production code to make a failing test pass — and a test run cannot see that, because it runs in the mode the bypass is keyed on. More broadly, the harness and the app disagreed about auth, database and clock on every build, reconciled by ~1,080 lines of discovery. The lighter alternative to stack profiles (ADR-0012): the conventions and probes are the contract, without shipping a scaffold.

**Trade-off**: the model still writes auth and the database each build, so variance remains and is caught, not removed. The behavioural probe proves some probed route rejects an anonymous request, not that all do (which routes are public is a spec decision); the time check covers only the business-logic layer. If infrastructure-class defects do not fall to near zero after two clean runs, ADR-0012 is the fallback.

---

### 5.109 The Frontend Must Build (FR-094, ADR-0014)

**Decision**: After a green backend build, `compiler_node` builds every Node package the build command did not already build (`harness/client_build.py`): copied to `/tmp` inside the sandbox without `node_modules`, then `npm install` (`install_steps`, shared with the unit-test run, §5.111), `tsc --noEmit` when the build script does not run it, and `npm run build` or `vite build`. Failures are repair diagnostics and turn the compile red. An unresolved module is anchored on what has to change — the missing entry file, the importer (naming the file to create), or `package.json` for an uninstalled package — rather than on the manifest by default. An unchanged frontend that already built is skipped; a registry outage is infrastructure (§5.106); a timeout or sandbox error is recorded as unverified and neither passes nor fails. `teane resume` keeps the checkpoint's build command instead of recomputing one.

**Rationale**: command detection stops at the first backend manifest, so with `server/` beside `client/` the React app was never built. lumina's did not build (`postcss.config.js` loads `tailwindcss`, never declared in `package.json`) and every gate passed it. A separate gate rather than a longer build command, because the command is fixed when the workspace is still empty and is also used outside the compile.

**Trade-off**: a minute or more per changed frontend; it proves the client builds, not that it behaves; versions are still unpinned.

---

### 5.110 Build and Deploy Are the Harness's: One Image, Verified, Promoted (FR-095, ADR-0015)

**Decision**: For the frozen stack (FastAPI in `server/`, Vite + React + TypeScript + Tailwind in `client/`) no model produces a build or deploy file. `appbuild` renders `Dockerfile`, `.dockerignore`, `Makefile`, the server entrypoint and the client toolchain configs, forces the toolchain entries in `package.json`, and records owned paths in `.teane/protected.json`, which the patcher and autofix refuse to edit. The model's inputs are the libraries it lists, its settings class, its sources and `client/tailwind.theme.js`. The client's entry files (`index.html`, `src/main.tsx`, `src/index.css`) are written when absent and then belong to the application; `src/App.tsx` is never seeded, and every story whose scope is under `client/` is told it owns it, so that pages get mounted. Dependencies are locked (hashed `requirements.lock`, `package-lock.json`) when a manifest changes; base images are pinned by digest in `build.*`; the harness's test tools are pinned. `deployment_node` builds one image (running the tests inside it), verifies it as a disposable compose project — frontend served, client-route fallback, auth enforced, no `ERROR` or traceback in its logs, evidence saved — and only then promotes that same image: `up` locally, load into a Docker context, or push to a registry and run by digest. A remote environment needs a per-deploy confirmation. A repository with its own Dockerfile/compose that the harness did not build is run as written; one with neither is only touched with `teane deploy --adopt`. Verification takes the routes that need a credential from the running app's `/openapi.json`. The outcome is recorded in its own `deployment_status` channel (`security_scan_node` replaces `node_state`), and a failure nothing can repair (`blocked`) ends the run rather than reaching HITL, whose headless auto-resume had compiled and 'repaired' a refused repository. The client build type-checks via `tsconfig.build.json`, which excludes tests.

**Rationale**: the model wrote the Dockerfile that was preferred over the templates, the Node template ran `npm run build || true`, nothing was pinned, and the image deployed was not what had been tested. lumina's frontend did not build and its own Makefile was never run.

**Trade-off**: one application shape (no Flask or Java templates; those are not built into images), no generated reverse proxy or TLS (the `deployment_defaults` section was removed with the interview it fed; the published port and its address are `build.host_port` and `build.bind_address`). Rebuilds are not byte-identical — promoting one image makes that unnecessary. The per-compile client build gate (§5.109) is kept: the image build happens only at the end of a run.

---

### 5.111 Every Stack With Generated Tests Is Run, With Its Dependencies
**Decision**: `test_generation_node` decides what to run from the test files it wrote, not from the workspace's primary stack (`_plan_test_runs`). Each stack gets its own sandbox run, and each run installs what it needs, because every run is a fresh container. Python: the compile's own install composer, then pytest with `sandbox.test_timeout_seconds`. JavaScript/TypeScript: one run per package, installed on a copy (the workspace gets no `node_modules`), with the runner the package declares, one test file at a time, under the client build's timeout and memory limits. Java: `mvn -q test`. A run whose install failed says nothing about the tests: it is recorded as unverified and left to the compile. A failure routes to repair only where the build command runs that stack's tests again (Python and Java; JS/TS only when the command invokes `npm test`, Vitest or Jest). Otherwise it is logged, emitted as `unit_tests_failed_unconfirmable`, and the files stay as written. Triage and birth gates (§5.85, ADR-0010 step 3) act on the Python run. A mixed-stack batch is asked for tests in every stack it contains. **Rationale**: lumina 01a23d2a wrote nine Python tests, resolved the workspace to TypeScript, found no TypeScript test and ran nothing. The runs also had no dependencies installed, and Vitest's one-worker-per-CPU default exceeds the sandbox's process limit. **Trade-off**: in a Python + React app the compile does not run the frontend's unit tests, so a failing one is reported but neither repaired nor gating. Installing per run costs time.

### 5.112 A Re-sent Edit Does Not Stack Copies
**Decision**: Two checks at the one point every model edit passes (`HybridPatcher`). A `REPLACE_BLOCK` whose `replace` contains its `search` is refused as a failed no-op when the file already holds the full `replace` text everywhere `search` occurs, counting whole names only (`_already_applied`). That refusal is not counted as a search miss or as the model calling the file correct. Any patch that leaves a Python file with more copies of a module- or class-level definition than before is rolled back (`_added_redefinition`); decorated definitions count only when the copy is identical, and definitions inside `if`/`try` are not counted. **Rationale**: an "append after this block" edit still matches once applied. lumina 01a23d2a re-sent one and stacked three copies of a helper; edits to the first would have had no effect, and lint's redefinition warning stopped nothing. The first check also catches repeated statements, which define no name. **Trade-off**: a re-send that differs in whitespace gets past the first check; the second still catches it when it defines something.

### 5.113 Parking Restores the Last State the Whole Suite Judged
**Decision**: `compiler_node` records every red full-suite pytest run of a batch (`loop_counter["verified_states"]`: the failing tests, read from the unfiltered short summary and only when its rows match the closing counts), and `repair_node` records what it overwrites afterwards. `park_blocker` restores the recorded state whose failures are all among those failing now (fewest first, latest of equals), then parks only the tests failing in it; a park that marks nothing is rolled back. Only files repair patched are restored; nothing is restored over one of them that something else has since changed. States are dropped by a run whose tests all pass, by a park, and by a manual-edit resume. Targeted-tests-first (`compiler.targeted_tests_first`) now takes its selectors from the same complete list (`node_state["pytest_failing_nodeids"]`) instead of the diagnostics, which keep one failure per file and error type, and runs the full suite as soon as any selector passes. **Rationale**: lumina 01a23d2a rewrote one service for nine minutes to satisfy two impossible tests; only those two were re-run, three others broke unseen, and parking sealed in the damaged code. **Trade-off**: edits made while chasing are lost even if one was an improvement no test shows. A fix proved by a passing test is kept, because progress triggers a full run. States live in the checkpoint, sized by the files repair touched.

### 5.114 A Headless Gate Is Not a Developer
**Decision**: When nobody can be asked (`--hitl-repair=false`, `CI`, `HARNESS_AUTO_APPROVE` or no TTY), `hitl_menu_loop` prints no menu; it logs what the menu would have said as one record. A stop of repair's own (`repair_control.is_repair_stop`) is not resumed, since repair had every step. Nor is a second trip at the same failures (`graph._failure_identity`: each error and the failing tests, §5.123), or, where nothing fails, at the same kind of stop in the same batch (`loop_counter.hitl_last_auto_resume`). `hitl.auto_resume_cap` bounds the rest. The banner names the reason. Every stop the harness then makes by itself (out of budget, a spent auto-resume cap, an invalid decomposition) is a **suspend** (`cli._stop_headless_run`): nothing is rolled back, and `hitl_abandon` is set only by a developer choosing `[q]`. A budget stop still gives exit code 3. `node_state["hitl_terminated_reason"]` names the stop, so `route_after_hitl` and the log do not credit it to a developer; resume clears it and `budget_terminated`, and after a cap stop also clears the per-file stuck trackers. **Rationale**: the budget path picked `[q]`, whose confirmation is answered "no" with nobody to ask, so it re-entered the gate forever. Out of money is not a decision to discard the work. **Trade-off**: a resumed session keeps its checkpointed budget of zero; spending more needs a new run with a higher `token_budget.hard_cap_usd`. The auto-resume counts also stay spent, but a `teane resume` begins a fresh repair episode. Under `--git true` the unfinished work stays on the session's patch branch.

### 5.115 A Screen Criterion Is Not Verified by an API Test (FR-096, ADR-0016 phase 1)

**Decision**: Each acceptance criterion stores the checks it needs (`acceptance_criteria.checks`: `api`, `screen`). The scenario writer says; `screen_criteria.names_screen` adds `screen` when the title or its Given/When/Then names something seen or done on a page, whatever the model said (including `not-runtime`), in any app with a UI. Checks are only added; changed criterion text resets them. A screen criterion is verified only by a `screen` edge in `test_verifies_ac` (plus a `build`/`test` edge when it also needs `api`). Until then it is `deferred:awaiting-screen`, `STORIES.md` shows it beside the story's status, and `cli._report_screen_criteria` lists it after the graph and makes `build` / `patch` / `resume` exit partial (1) through `node_state.screen_unverified`, leaving the graph's exit code alone so `--git true` keeps the work. `patching_node` asks once per story for planned client files that were never written; `story_loop` gives it one more turn and then advances whatever it produced.

**Rationale**: lumina 01a23d2a recorded "Quick actions are hidden when contact channels are absent" and "Notification badge shows today and next 7 days count" as passed, with neither in the app.

**Trade-off**: A UI app's build exits partial while any screen criterion has no passing screen test (§5.117). The floor is a word list: an API rule that mentions the dashboard is also held. A wrong "screen" costs one later test; a wrong "API only" is a false pass.

### 5.116 Every Screen Is Opened in a Browser, With No Model (FR-097, ADR-0016 phase 2)

**Decision**: `acceptance_node` is `_verify_criteria` (the API checks) followed by `_probe_screens`, which is skipped while a repair is pending. `screen_probe` decides whether it applies (`.teane/serve.py`, a frontend, no PostgreSQL/Redis), copies `screen_probe_runner.py` and its config to `.teane/screen_probe/`, and runs it in one sandbox container after the usual dependency install, with its own memory and process limits. The runner builds the client, lays `server/`, `.teane/serve.py` and `client/dist` out in `/tmp` as the image does, starts uvicorn on loopback against an empty database with generated secrets, and drives Chromium with a fresh context per screen and no credential. Faults become `SCREEN_*` diagnostics routed to `repair_node` under a per-batch cap of their own; anything the harness could not check is `unverified`. The last result is kept in `.teane/screen_probe.json`, which skips an unchanged app that passed and lets `cli._report_screen_probe` make the run partial through `node_state.screens_broken`. The probe also records each screen's accessibility outline there, for the test writer.

**Rationale**: API tests drive the app in-process, so a page that never receives its credential, or throws while rendering, passed every check. Opening the page costs no model call.

**Trade-off**: The probe does not know what a screen should show (the screen tests of §5.117 do). Screens reached only through buttons or parameterized routes are not opened. A screen that calls an endpoint a later story builds is reported broken until then, bounded by the repair cap. Each changed batch repeats the client install and build.

### 5.117 Screen Criteria Are Tested in a Browser Inside the Build (FR-098, ADR-0016 phase 3)

**Decision**: `acceptance_node` runs `screen_tests.run` after the probe, unless a repair is pending. It takes the screen criteria with no `screen` edge (this batch's stories, plus earlier ones waiting for anything but a failed screen test) and holds those whose screen cannot exist yet: a planned client file missing and not yet asked for, or, for a story that plans none, an unbuilt story that does; also all of them when the probe could not run or the app did not start. `screen_test_writer` writes one Playwright test per remaining criterion from its text, with the component source and screen outlines as the way to find elements; `screen_test_files` refuses one that could pass falsely and keeps it in `tests/screen/test_story_NNN_screen.py`, rewritten only when the criterion's text changes (`criteria.json`). The harness-written `tests/screen/conftest.py` serves a fresh app and database per test, gives `page` no credential and `api` one for arranging data, and ignores or skips the tests in every other pytest run; the silent-drop guard and the `@verifies` sweep leave them alone. The probe's runner, in its test mode, runs each test in its own pytest process with retries. A first failure is reviewed by the writer, and a rewrite stands only with identical expectations; a failure only test code can raise removes the test. A pass is recorded with `screen` provenance. A failure goes to `repair_node` as `SCREEN_ACCEPTANCE_GAP` under its own per-batch cap, then is quarantined. A screen suite ruled impossible is handled by `test_regeneration` by removing the failing tests, which are written again on the next pass.

**Rationale**: only a browser can show that a user sees what the criterion says. Writing the test after the screen exists means it need not guess names, and writing it from the criterion keeps the code from deciding what is correct.

**Trade-off**: A model call per story to write and one per first failure. Each test pays a server start. A pass is not re-run by later batches, and a criterion whose test failed is left for the final run (phase 4). The writer sees the source, so a test can still be fitted to it in how it arranges data.

### 5.118 A Criterion Is the Same in the Specification and the Database (FR-099)
**Decision**: A criterion is a title (its `Scenario:` name) and the steps under it. `SPEC_REQUIREMENTS.md` is the source. The database stores both (`acceptance_criteria.text` and `.detail`), filled by `spec_criteria.sync_from_spec` at reconcile, in change-request mode (no wipe), before screen classification and after any rewrite; the sync also refreshes `requirements.body`. Every judge of a single criterion (both decomposition reviewers, screen classification, the screen test writer, the contradiction and test-edit judges) reads title and steps from the row. A rewrite is made in the specification only, by `spec_criteria.rewrite`: the title is never changed (a one-line criterion, which has no steps, has its line changed), and it is refused if it drops a quoted value, number, path, field name or capitalised name, drops a Then-clause or a negation, if the old steps hold a table or list, or if the file would not read back the same. Criteria the two sides disagree on are logged.
**Rationale**: the database held titles only. The reviewer judged "Invalid sort parameter" without seeing that the spec already said HTTP 400 and `invalid_sort`, rewrote the title in the database alone, and every lookup that found the steps by title then missed. The rewrite was also lost at the next reconcile.
**Policy copies (ADR-0004)**: decomposition decides which stories absorb a policy; the copies are the policy story's own scenarios (`nfr_policy_titles`), both at embedding and at reconcile, and take their steps from the policy block (a criterion the spec writes into a story keeps that story's steps). The copied steps are appended to the story's criteria text for the test writer and patching. Every copy owes its API check; a policy criterion owes one screen check, on its first copy in a story that plans a screen.
**Trade-off**: The reviewer prompt is larger (about twice, on lumina). The guards cannot prove two wordings mean the same. A policy with more scenarios than decomposition would have written costs more checks (lumina: 40 copies, was 30). Screens of the other copies are not checked for the rule. Wording is carried over from decomposition only for a policy the spec gives no criteria, and is then reported as drift.

### 5.119 The Specification Is Checked Before Anything Is Built From It (FR-100, ADR-0017)
**Decision**: `spec_check.check_spec` runs in `cmd_run` after the requirements are synthesized (before the review gate) or loaded with `--reuse-specs`, and before architecture. It asks the planning role to work through every criterion (batched by `spec_check.max_chars_per_call`) and, once, the decomposition reviewer (planning if none) to find contradictions between the statements (shared rules and story text, without the criteria); with reasoning on, that one call used its whole output budget and returned nothing. A value an example does not mention is open, not absent. A finding must quote text that is there, and a second call that is not told the first conclusion must agree. Contradictions are settled one at a time, each seeing the decisions already made. Corrections and decisions are each retried with the reason for refusal; under `max_findings`, conflicts are cut first. Every call starts with one system message (an introduction, the shared rules and the product specification) so the provider's prefix cache serves it after the first; a one-line primer with that message is sent first, and the readings start when it has finished (the provider caches a prefix only once a request carrying it has finished) or after `spec_check.cache_warmup_seconds`; a failed primer is not counted as a failed call, and one still running when the readings are done is awaited, so its cost is counted. The readings that find candidates are not essential calls either (`_Model.ask(essential=False)`): what they leave unread is recorded in `not_checked` and asked again, so a retry that succeeds leaves the check complete; a failed confirming call still makes it incomplete. The rules reading has no reasoning channel, so each row states what each statement requires for one input (`requires_a`, `requires_b`) and ends with the model's own verdict (`both_can_hold`); rows it found consistent, or whose requirements are the same, are dropped without a confirming call, and only then is the limit applied, so consistent rows cannot push a genuine one past it. It is told a limit of `max_findings` rows; a reply cut off at the output limit keeps its complete rows (`_salvage_rows`) and the report is stamped incomplete. Findings over `max_findings` are reported as `over_limit`, not as found and left unchanged, and make the check incomplete (a `not_checked` item and a warning), so the next run reads again rather than skipping an unchanged specification. Of duplicate findings, the first still to be confirmed is kept (`_unique`). A wrong-result finding may quote its own criterion's faulty value in as few as three characters (`_MIN_EXAMPLE_QUOTE_CHARS`; `bc2`); quotations of the rest of the specification need eight. In `resolve` mode a wrong expected result is corrected where its fault lies: in the result (`spec_criteria.correction_refusal`: Given and When unchanged, no fewer Then-clauses or exact values) or, when an input value breaks a rule so the example cannot test its title, in that value only (`input_correction_refusal`: step wording unchanged, and the Then lines exactly the old ones with each changed value carried through where they repeat it). Values are compared as whole tokens (`_tokens`: a decimal, a time, an id or a path segment is one token, so two changes inside one quoted path are two changes); `_changed_values` refuses a change of the request method, one value changed two ways or changed in one step and kept in another, and two values merged into one; `_then_refusal` requires every repeat of a changed value in a Then line to change the same way, except a number of one or two digits, which may recur by coincidence. Steps are compared without list markers (`_step_text`), quotations are found without them (`_flat`), and `rewrite` writes a correction in the old steps' list style. The second reading decides the fault (`_fault_of`: its `fault`, else what its `follows_rules` / `tests_title` verdicts imply), and a correction is accepted only when a blind reading finds it follows the rules and tests its title; a result correction that no longer tests the title is redone as an input correction. The specification is written through `example_correction_refusal`, which accepts either kind; a contradiction becomes an `ASM-NNN` assumption (not with a reused architecture, where it is only reported), and a criterion no build can verify, or a contradiction with no acceptable resolution, goes into the spec's `## Checked by hand` table. An open contradiction already in that table stays until a check settles it (corrected, decided, or dropped by a second reading) or its story no longer has that criterion (`_hand_rows`); a run whose first reading merely does not raise it again keeps it. The table is mirrored into `acceptance_criteria.manual` by `sync_from_spec`; those criteria get no scenario, screen test or repair and are not gaps. The CLI lists them at the end; an `open-contradiction` row makes the run exit `1`. `docs/SPEC_CHECK.md` records every finding; its first line (`_Stamp`) carries the hashes of the checked specification and product specification, the mode, whether decisions were made, and whether the check finished. A finished check covering the same input is not repeated (one with decisions covers one without); an unfinished one is repeated, at most `spec_check.max_incomplete_runs` times in a row on an unchanged text. A failed call is the outcome `failed` ("Not finished: a call failed"), never "not confirmed", and leaves the check unfinished. A failed check changes nothing and runs again next time.

**Third review (2026-12-09)**: `harness/contract_check.py` compares the names the requirements put between backticks (UPPER_CASE error codes and settings, snake_case fields and values) with the architecture; `review_and_revise_spec` adds what is missing to the critique's contradictions and `_contract_passes` runs up to `node_throttle.spec_contract_rewrite_passes` extra rewrites (each written only when it closes a difference, names or API contract, keeps the stack and loses nothing). The architecture prompt carries "Contract Rules" (the requirements' names, no invented rules, enum columns stored by value, static routes before `{id}`, caller- or device-supplied values named). `_rewrite_losses` also requires the architecture's file inventory and `workspace_layout` blocks, every layout root and most of the inventory's files (a stack fix renames some). `_dispatch_rewrite` unwraps an outer fence and runs `trust.validate_synthesized_spec`. `harness/spec_source.py` records, in `docs/.spec_source.json`, what the documents were made from and whether the stage finished; a default reuse needs a match. The reconciler reads titles as written and keys folded, dedupes by canonical key, ignores headings in fences and refuses to wipe the stored stories for a spec with none; `req_ids` and the reconciler read the same heading shapes. The quality review declares `add_dependency` findings that name `needs` (`apply_dependencies`) and never rewrites a criterion checked by hand. Spec-check corrections may drop backticks, a stamp for an incomplete check records its limits. A person's manual edit at the requirements human gate of the discovery flow goes through `requirements_check_node` (back to the gate when the check corrected it). A key alone matches a stored story only when they share an acceptance criterion or half the meaningful words of the shorter one, three tenths within one feature (`_key_match_supported`; the feature alone and character similarity were too weak, tightened 2026-12-10); `section_re` ignores headings in code blocks (`spec_criteria.fenced_blocks`, where a stray or unclosed fence hides nothing); `sync_workspace` reports unmatched criteria when they change.

**Review of cf14b7b (2026-12-09)**: the check also runs after the requirements gate in `cmd_run` (a refinement or a person's edit there is checked; an unchanged text is covered by the stamp) and, in the `--spec-discovery` flow, in `spec_review_node` when the requirements go to the human gate; `teane test` runs neither the check nor the architecture rewrite. At the end of a build `_report_spec_check` warns when `spec_check.unfinished` finds the specification not fully checked. Corrections are also refused when they change a field name (also a quoted JSON key), a path word that is not a record (`_role`: a record carries a digit, or its new value does, or the example names it outside the path, `_named`), a flag, or a status code (`_STATUS_WORDS` among the three tokens before it), or describe more than one scenario (`scenarios`); a value the example or its Then lines already hold is allowed and left to the confirming reading; a one-line criterion, also a one-sentence "Given …, when …, then …", is corrected as one line (`one_line_correction_refusal`); `rewrite` refuses a title two criteria of a story share and reads each change back. An open `Checked by hand` row carries `[as checked: <fingerprint>]` and is dropped when the criterion changes, its title goes, or a quoted statement is no longer in the specification; the quotes are looked for in the specification without the hand table, the traceability matrix and assumption "This settles" tails (`_source`). The hand table is the one headed `| Story | Criterion | Kind | … |` (`_hand_table`); a person's own table in the section is theirs, and without rows the table returns to the top of the section. Open rows are kept per fingerprint set, so two criteria sharing a title keep their rows. `unfinished` is quiet for a specification with no criteria. Remediation (§5.118) confirms each rewrite with a `spec_check.Confirmer` (one `_Model`, so readings side by side share the budget and its floor), removes the hand rows of the criteria it wrote, carries a finished stamp over (`restamp`), and on any failure after writing puts the specification, its stamp and the database back (`_record_rewrites`). The CLI gate is `_reviewed_and_checked`: the check runs only when the gate changed the text, and a text it corrects is shown at the gate again.
**Shared rules**: `acceptance_gen._cross_cutting_rules` uses `spec_slice.cross_cutting_context` (everything that is not a story body, minus the traceability matrix; assumptions survive trimming). The head above the first requirement heading was only the title when a spec opened with its epic.
**Trade-off**: A model judges the spec; it can miss a contradiction, and a wrongly accepted mark takes a criterion out of the build. The reasons for a mark are a closed list and every one is printed.

## 6. Data Model Overview

### 6.1 AgentState (Primary State Object)

Source: `harness/graph.py:96` `class AgentState(TypedDict, total=False)`, 80 fields. `create_initial_state` seeds the subset marked (init).
Note `loop_counter` is `dict[str, Any]` (not `dict[str,int]`): a few sentinel-string entries live in it.

```
AgentState                            (TypedDict, total=False — 80 fields)
│
│  ── core conversation / build loop ──
├── workspace_path: str              # Absolute path to target repo
├── messages: list[MessageDict]      # Conversation history; system prompt anchored at index 0 (init)
│   ├── role: "system"|"user"|"assistant"|"tool"
│   ├── content: Any                 # str, or Anthropic-style list of content blocks
│   ├── name: Optional[str]
│   ├── tool_calls: Optional[list[dict]]
│   ├── tool_call_id: Optional[str]
│   └── reasoning_content: Optional[str]   # DeepSeek thinking-mode echo on reconstructed assistant tool turns
├── system_prompt_no_spec: str       # Operating contract WITHOUT the spec prepended; whole-spec readers (decomposition) use this instead of messages[0] (ADR-0008)
├── modified_files: list[str]        # Paths edited this session (git-staging / traceability source of truth)
├── compiler_errors: list[DiagnosticObjectDict]
│   ├── file: str
│   ├── line: int
│   ├── column: int
│   ├── severity: "error"|"warning"
│   ├── error_code: str
│   ├── message: str
│   └── semantic_context: str
├── last_diag_fingerprints: list[str]    # Sorted "<code>::<message>" fingerprints of the CURRENT compiler run (rotated at top of compiler_node)
├── prior_diag_fingerprints: list[str]   # Fingerprints of the PREVIOUS run; groups in this set are force-promoted to top-N in the next repair prompt
├── last_diag_count: int                 # Raw error-diagnostic count, current run (second no-progress signal)
├── prior_diag_count: int                # Raw count, previous run
├── promoted_codes_next_round: list[str] # Codes the LLM asked to promote via <<<PROMOTE_DEFERRED>>>; consumed (cleared) after one round
├── token_tracker: TokenTrackerDict      # (init, zeroed) Only what nodes add; the repair cost and per-stage log lines read the gateway's session_tracker instead
│   ├── total_input_tokens: int
│   ├── total_output_tokens: int
│   ├── total_cached_tokens: int
│   ├── total_cost_usd: float
│   └── per_model: dict[str, dict[str, int|float]]   # Per-model breakdown
├── loop_counter: dict[str, Any]     # Per-node visit counters; init {patching, repair, compiler, total_repairs, review_spec, review_code}; more keys added lazily (test_generation, test_generation_zero_emit, stall tripwires…) plus a few sentinel-string entries
├── allow_network: bool              # Sandbox network permission (init)
├── build_command: str               # Auto-wired from workspace markers (no config key, no CLI flag)
├── budget_remaining_usd: float
├── budget_initial_usd: float        # Snapshot of the session cap at boot; HITL displays show "$remaining / $cap"; read-only after init
├── session_id: str                  # stdlib uuid.uuid7() string, or user-provided ([A-Za-z0-9._-]{1,64})
├── exit_code: int                   # Last compiler exit code; init -1
├── node_state: dict[str, Any]       # Node-specific routing metadata
│
│  ── documents / gates / discovery ──
├── current_gate: str                # "REQUIREMENTS"|"ARCHITECTURE"|"DEPLOYMENT"|""
├── spec_requirements_path: str
├── spec_architecture_path: str
├── skip_discovery: bool             # Forced True when a pre-approved product_spec/ spec_override exists
├── discovery_questions: dict[str, Any]  # Latest discovery JSON {modules:[{name,questions}], complete, summary}
├── reviewer_comments_requirements: str  # Doc-reviewer artifact (absent if reviewer slot unset)
├── reviewer_comments_code: str          # Code-reviewer artifact
├── reviewer_followups: list[dict[str, Any]]  # Discovery-shaped follow-ups for a second interview pass
├── generated_tests: list[str]       # Test files test_generation_node wrote (telemetry/status only)
│
│  ── per-node config sections threaded into state (loaded from config/config.json by run_graph) ──
├── sandbox_config: dict[str, Any]           # config["sandbox"]
├── lintgate_config: dict[str, Any]          # config["lintgate"]
├── diagnostics_config: dict[str, Any]       # config["diagnostics"] — static diagnostics gate (FR-075)
├── diagnostics_baseline: dict       # cached HEAD baseline for the diagnostics gate {commit, mode, fingerprints, shown}; shown = times repair was given each finding
├── learned_fixes_config: dict[str, Any]     # config["learned_fixes"] — fixes proved by earlier builds (FR-076); absent = off
├── deployment_config: dict[str, Any]        # config["deployment"]
├── test_generation_config: dict[str, Any]   # config["test_generation"]
├── test_regeneration_config: dict[str, Any] # config["test_regeneration"] (ADR-0001)
├── acceptance_config: dict[str, Any]        # config["acceptance"] (ADR-0006); node is a no-op when disabled
├── decomposition_config: dict[str, Any]     # config["decomposition"] (ADR-0007)
├── speculative_config: dict[str, Any]       # config["speculative"]
├── llm_dispatch_config: dict[str, Any]      # config["llm_dispatch"] (e.g. continue_on_length per role)
├── repo_index_config: dict[str, Any]        # config["repo_index"] — semantic retrieval
├── retrieval_tools_config: dict[str, Any]   # config["retrieval_tools"] — native tool-loop search tools
├── change_requests_config: dict[str, Any]   # config["change_requests"] (reverse_engineer_budget_usd)
├── run_prod_import_smoke_check: bool        # compiler.run_prod_import_smoke_check (default true)
├── run_route_check: bool                    # compiler.run_route_check — client↔server route contract check (default true)
├── pre_exit_verify: bool                    # config pre_exit_verify; force one extra compile before terminal exit if pending_mutations (default false)
├── harness_config: dict[str, Any]           # Merged config dict passed to create_initial_state; readers use .get("section", {}).get(...) (e.g. traceability.enforce, security.*)
│
│  ── post-green drift ──
├── pending_mutations: list[str]     # Files changed since the last green compile; cleared on exit_code==0 (audit #18)
│
│  ── flow / deployment toggles ──
├── flow: str                        # "build"|"patch"|"deploy"|"test" — pinned by the CLI target; first thing route_after_start reads; used by resume (FR-072)
├── generate_specs: bool             # patch flow: reverse-engineer SPEC_*.md before reconciling (inert elsewhere)
├── dev_deployment: bool             # Opt-in deployment phase gate (FR-044), set by --deploy-dev / `teane deploy`
├── deploy_environment: str          # build.environments entry to promote to (--environment); local when empty
├── confirm_promote: bool            # per-deploy yes for a remote environment (--confirm-promote); cleared once used
├── adopt_build_files: bool          # `teane deploy --adopt`: take over build files of a workspace teane did not build
├── deployment_status: dict          # deployment_node's last outcome; own channel because security_scan replaces node_state
├── clean_deploy: bool               # `teane deploy --clean`: tear compose stack down (volumes + orphans) before up
├── install_doc: bool                # End-of-run docs/INSTALLATION.md synthesis (build always sets it)
├── installation_doc_path: str       # Path installation_doc_node wrote; "" if skipped/failed (telemetry)
│
│  ── change-request mode (FR-045 / FR-046) ──
├── change_request_mode: bool        # True when change_requests/ was found / chosen
├── change_requests_dir_abs: str     # Resolved abs path of change_requests/
├── change_request_files: list[dict] # [{cr_id: int, original_name: str, abs_path: str}], sorted by cr_id
├── archive_target_dir: str          # change_requests/applied/<session-id>/
│
│  ── Stories (decomposition + per-batch verification; see §6.7) ──
├── stories_db_path: str             # Absolute path of the shared story DB (= story_state.state_db_path(), ~/.harness/state.db or $TEANE_STATE_DB)
├── current_story_id: str            # Story key being patched ("" outside story mode)
├── current_batch_id: int            # batches.id of the active batch; 0 = no batch planned yet
├── story_defects_open: int
├── story_scope_files: list[str]
├── story_modified_baseline: list[str]       # modified_files snapshot when story_loop picked the story (file attribution)
├── batch_modified_files: list[str]          # Files touched in THIS batch (per-batch gates read this, not modified_files); cleared at batch commit
├── batch_patched_story_keys: list[str]      # Stories already patched in the current batch (cursor advance); reset per batch
├── batch_gate_progress: dict[str, dict[str,bool]]  # {str(batch_id): {compile_passed, review_passed, …}} mid-batch resume markers (FR-070)
├── arch_summary: dict[str, Any]     # Structured summary parsed from SPEC_ARCHITECTURE.md §11 jsonc block; {} if absent
├── commit_on_story: bool            # agile_defaults.commit_on_story (git commit per green story)
├── story_batch_size: int            # agile_defaults.batch_size; factory default 5
└── story_repair_cap: int            # agile_defaults.repair_cap; factory default 3 (enforced only in legacy non-batch story mode)
```

The brownfield LSP pool (FR-077) deliberately stores NOTHING in `AgentState`
— graph code reaches it via `lsp_client.get_active_pool()`, so checkpoint
resume simply cold-starts (or skips) a fresh pool.

**Undeclared-key hazard (verified experimentally):** LangGraph silently drops state keys that are not declared on the TypedDict (a minimal `StateGraph` test: undeclared input key never reaches the node; undeclared key in a node's return never appears in the output). `compiler_config`, `impact_config`, `security_scan_config` and `sticky_create_rejections` were lost that way, so the `compiler`, `impact` and `security` sections of config.json changed nothing in a build; they are declared since 2026-12-17, and `tests/test_run_safety.py` fails on an undeclared `*_config` read. These keys are still read without a declaration, with the default in the code as the only value a graph run sees: `run_link_check`, `story_zero_patch_cap`, `force_speculative`, `hitl_auto_resume_cap` (config's `hitl.auto_resume_cap` is read beside it), and `test_scope`, `test_retries`, `test_overrides`, `test_no_cleanup` (`teane test` calls the node directly and passes them).

### 6.2 Checkpoint Schema (SQLite)

Source: LangGraph's own DDL (`langgraph/checkpoint/sqlite/aio.py`), confirmed against the live `~/.harness/checkpoints.db`.

```
Table: checkpoints
├── thread_id: TEXT            (PK composite, NOT NULL)
├── checkpoint_ns: TEXT        (PK composite, NOT NULL DEFAULT '')
├── checkpoint_id: TEXT        (PK composite, NOT NULL)
├── parent_checkpoint_id: TEXT
├── type: TEXT                 # serde type tag for the checkpoint blob
├── checkpoint: BLOB           # LangGraph serde (msgpack-family) — channel_values; `messages` redacted via harness.redactor before write; contains an ISO-8601 `ts` used by TTL GC
└── metadata: BLOB             # JSON (json.dumps) — LangGraph metadata plus `_harness_schema_version` stamp (current = 1)

Table: writes
├── thread_id, checkpoint_ns, checkpoint_id, task_id, idx   (PK composite)
├── channel: TEXT NOT NULL
├── type: TEXT
└── value: BLOB                # pending writes; `messages` writes redacted the same way
```
- There is **no `blobs` table** and **no `created_at` / `updated_at` columns** (remove them from the spec).
- Pragmas applied by `_configure_sqlite_pragmas`: `journal_mode=WAL` (falls back to `synchronous=FULL` with a warning if WAL does not take), otherwise `synchronous=NORMAL`; `busy_timeout=5000`; `foreign_keys=ON`.
- Versioning: `CHECKPOINT_SCHEMA_VERSION = 1`, `MIN_RESUMABLE_SCHEMA_VERSION = 1`, key `_harness_schema_version` in the metadata JSON. `validate_checkpoint_schema` rejects version > current (newer harness wrote it) or < min (incompatible); a missing stamp is a legacy checkpoint: warn and allow. Raises `CheckpointSchemaMismatchError`.
- GC: `HarnessAsyncSqliteSaver._run_gc` deletes whole threads whose latest checkpoint `ts` is older than `persistence.ttl_days` (factory default 30; `<= 0` disables) from `writes` and `checkpoints` in one transaction. Threads whose latest blob cannot be decoded are preserved, not deleted.
- Redaction: `persistence.redact_messages` (default true) controls `messages` redaction; on any redactor exception the saver fails safe and replaces message contents with a cleansed placeholder rather than writing raw text.
- Backends: `storage.create_checkpointer(backend=…)` supports `sqlite` (default) and `memory` (LangGraph `MemorySaver`); `redis` / `postgres` raise `NotImplementedError`. Path is `persistence.db_path` (config.json: `~/.harness/checkpoints.db`).
- `teane purge` deletes all rows from `writes` and `checkpoints` (one `BEGIN IMMEDIATE` transaction).

### 6.3 Model Registry

```
_MODEL_REGISTRY: dict[str, ModelSpec]
├── key: "provider:model_id" (e.g., "openai:gpt-4o", "deepseek:deepseek-v4-pro")
└── ModelSpec (dataclass)
    ├── provider: "deepseek"|"anthropic"|"openai"|"google"|"moonshot"|"ollama"
    ├── model_id: str
    ├── context_window: int
    ├── input_cost_per_1m: float                 # PEAK (undiscounted) rate, USD
    ├── output_cost_per_1m: float
    ├── cached_input_cost_per_1m: float          # cache READ rate
    ├── cache_creation_cost_per_1m: float        # cache WRITE rate (0 → derived as 1.25 × input)
    ├── off_peak_multiplier: float = 1.0         # applied to all four rates outside peak windows
    ├── peak_windows_utc: tuple[str, ...] = ()   # "HH:MM-HH:MM" UTC; end <= start wraps midnight
    ├── peak_weekdays: tuple[int, ...] = (0..4)  # Mon=0; peak applies only on these days
    ├── api_base_url: str
    ├── api_key: str                             # optional inline key (see §8.3 precedence caveat)
    ├── supports_thinking: bool
    ├── suppress_reasoning_when_off: bool        # send thinking={"type":"disabled"} for non-thinking roles
    ├── thinking_rejects_forced_tool_choice: bool  # downgrade a compelled tool_choice to "auto" under thinking
    ├── supports_cache: bool
    ├── supports_tools: bool                     # native function calling; false → text-DSL patching fallback
    ├── anthropic_version: str = "2023-06-01"
    ├── thinking_budget_tokens: int = 8000
    └── fixed_temperature: Optional[float]       # for models that only accept one temperature (Moonshot Kimi)
```
Methods: `is_peak(when)`, `rates_at(when) -> _Rates` (all cost calculation goes through it; `when` is the request start time in UTC).
Population order (later wins): (1) `harness/model_prices.json` catalogue loaded at import (22 entries across anthropic / openai incl. embeddings / deepseek / moonshot / ollama; `load_model_prices`, existing keys are not clobbered); (2) `config.json` `models` entries via `register_models_from_config`, merged OVER the catalogue baseline so a config entry may override only the keys it names; (3) explicit `register_model()` calls. DeepSeek entries declare `off_peak_multiplier 0.5` with UTC peak windows (weekday-only); other providers are flat.
Provider classes (`gateway._provider_classes`): `deepseek`, `anthropic`, `openai`, `google` (subclass of OpenAI-compat), `moonshot` (subclass of OpenAI-compat, default base `https://api.moonshot.ai/v1`), `ollama`.

### 6.4 Web App SQLite Store (`~/.harness/web.db`)

The dashboard's runtime state and operator-driven mutations persist
to a small SQLite at `~/.harness/web.db` (configurable via
`dashboard.web_db_path`). Four tables, deliberately narrow:

```
web_db
├── audit_log
│   ├── id INTEGER PK AUTOINCREMENT
│   ├── ts TEXT          # ISO8601 UTC
│   ├── action TEXT      # config_save | run_now | run_schedule | cancel | hitl_answer | …
│   ├── target TEXT      # section name / session id / job id
│   └── detail TEXT      # JSON-ish, opaque
├── run_presets
│   ├── name TEXT PK
│   ├── workspace TEXT
│   ├── prompt TEXT
│   ├── harness_args TEXT   # JSON list
│   └── created_at TEXT
├── web_oneshot_jobs
│   ├── id INTEGER PK AUTOINCREMENT
│   ├── name TEXT
│   ├── fire_at_utc TEXT     # ISO8601 UTC
│   ├── workspace TEXT
│   ├── prompt TEXT
│   ├── harness_args TEXT    # JSON list
│   ├── created_at TEXT
│   └── consumed_at TEXT     # NULL until schedule daemon fires it
└── chat_notes
    ├── id INTEGER PK AUTOINCREMENT
    ├── session_id TEXT
    ├── ts TEXT
    ├── note TEXT
    └── consumed_at TEXT     # NULL until prepended to next HITL extra_notes
```

The schedule daemon's `tick_once` reads `web_oneshot_jobs` alongside its
config-driven jobs; entries fire once and are marked `consumed_at`.
The dashboard's `_handle_hitl_answer` drains pending `chat_notes` for
the session and prepends them to the response's `extra_notes`, only for a
prompt that says it takes notes (`takes_notes`: the review gate and the
repair menu). Any other answer leaves them queued.

**Verified notes (2026-11-29).**

- Config key is `dashboard.web_db_path` (valid). `schedule.web_db_path` is read by `ScheduleConfig` but is NOT in `_KNOWN_NESTED_KEYS["schedule"]`, so setting it in config.json fails validation; the schedule daemon therefore always uses the default `~/.harness/web.db` unless constructed in code.
- Add indexes to the DDL block: `idx_audit_ts ON audit_log(ts DESC)`, `idx_oneshot_pending ON web_oneshot_jobs(consumed_at, fire_at_utc)`, `idx_notes_session_pending ON chat_notes(session_id, consumed_at)`.
- NOT NULL detail: `audit_log.ts/action/target` NOT NULL, `detail` nullable; `run_presets.workspace/created_at` NOT NULL, `prompt/harness_args` nullable; `web_oneshot_jobs.name/fire_at_utc/workspace/created_at` NOT NULL; `chat_notes.session_id/ts/note` NOT NULL.
- Pragmas: `journal_mode=WAL`, `synchronous=NORMAL`, `busy_timeout=5000`. Schema is `CREATE … IF NOT EXISTS` only (no version table, no migrations). Connections are opened/closed per call.
- Audit-log `action` values include (non-exhaustive): `config_tree_save`, `preset_save/apply/delete`, `run_<subcommand>`, `run_schedule`, `cancel`, `spec_upload`, `skill_upload/delete`, `memory_new`.

### 6.5 Repo Index SQLite Store (`~/.harness/repo_index/repo_index.db`)

Per-workspace semantic retrieval index. Two tables:

```
repo_index.db
├── repo_meta
│   ├── workspace_id TEXT PK  # SHA-256 hex prefix of absolute workspace path
│   ├── backend TEXT          # "tfidf" | "openai_embeddings"
│   ├── idf_json TEXT         # TF-IDF IDF vector serialised for query-time use
│   ├── built_at TEXT         # ISO8601 UTC
│   └── chunk_count INTEGER
└── repo_chunks
    ├── workspace_id TEXT
    ├── file_path TEXT        # POSIX-relative
    ├── chunk_index INTEGER
    ├── file_sha TEXT
    ├── content TEXT
    ├── vector_json TEXT      # Sparse TF-IDF dict OR dense embedding list
    └── PRIMARY KEY (workspace_id, file_path, chunk_index)
```

**Verified notes (2026-11-29).**

- Path is `<repo_index.index_dir>/repo_index.db`; default `index_dir = ~/.harness/repo_index`. (The module docstring still says `~/.harness/repo_index.db`; the code uses the directory form, as the spec heading already does.)
- `workspace_id` is the first **16** hex chars of SHA-256 of the absolute workspace path.
- Column constraints: `repo_meta.backend` NOT NULL, `idf_json` nullable (only set for the tfidf backend), `built_at` NOT NULL, `chunk_count` NOT NULL DEFAULT 0; `repo_chunks.file_sha/content/vector_json` NOT NULL. Add index `idx_repo_chunks_ws ON repo_chunks(workspace_id)`.
- Pragmas: WAL, `busy_timeout=5000`, `synchronous=NORMAL`. No version/migration table.
- Backends: `tfidf` (pure Python, default) or `openai_embeddings` (opt-in; reads `OPENAI_API_KEY`, endpoint `repo_index.openai_api_base`, default `https://api.openai.com/v1`, `/embeddings`).

### 6.6 Schedule History SQLite Store (`~/.harness/schedule.db`)

Per-job execution history persisted by the schedule daemon so
run history survives restarts:

```
schedule.db
└── schedule_runs
    ├── job_name TEXT
    ├── started_at TEXT       # ISO8601 UTC; PK component
    ├── ended_at TEXT
    ├── exit_code INTEGER
    ├── duration_sec REAL
    ├── log_path TEXT
    └── PRIMARY KEY (job_name, started_at)
```

---

**Verified notes (2026-11-29).**

- Add column `pid INTEGER` (in-flight tracking across daemon crashes). Add indexes `idx_schedule_job_time ON schedule_runs(job_name, started_at DESC)` and `idx_schedule_in_flight ON schedule_runs(ended_at, pid)`. Legacy tables are migrated in place by `_ensure_schedule_pid_column` (runs before index creation).
- Path is `schedule.history_db` (default `~/.harness/schedule.db`).
- There is no `teane schedule` CLI; the daemon runs inside `teane web start`. The history is read by the dashboard's Schedule page (`dashboard.list_schedule_runs`, `dashboard.schedule_db` points at the same file). Per-run logs land in `~/.harness/schedule_logs/<job>/<iso8601>.log` (`schedule.log_dir`).

### 6.7 Story State Store (`~/.harness/state.db`)

The story pipeline (decomposition, batches, per-batch verification, traceability, acceptance verification) persists to a single **harness-global, multi-workspace** SQLite file, `harness/story_state.py`. Path resolution (`story_state.state_db_path()`): `$TEANE_STATE_DB` if set (tests redirect it per `tmp_path`; an operator may point it at a shared mount), else `~/.harness/state.db`. It is opened with the stdlib `sqlite3` module, WAL, `synchronous=NORMAL`, `busy_timeout=5000`, `foreign_keys=ON`. The LLM never composes SQL; all access goes through typed helpers that take the workspace identifier explicitly. `AgentState.stories_db_path` carries the resolved path.

**Workspace scoping.** Every top-level table carries `workspace TEXT NOT NULL`, whose value is the workspace folder's **basename** ("app name", `app_name_for_workspace`; `""`, `.`, `..` raise). The DB is shared by every workspace teane has touched, and the basename is assumed unique machine-wide: two workspaces with the same folder name WILL share rows. Natural keys are unique per workspace (`UNIQUE(workspace, story_key)`, `UNIQUE(workspace, feature_key)`, `UNIQUE(workspace, req_key)`). Child/link tables without their own `workspace` column are scoped through their FK to a scoped parent. `--new-build` calls `purge_state_db(workspace)` (rows for that app only); `teane purge --all` calls `purge_state_db_all()` (every row, schema kept). `workspace_is_agile_managed()` (any `stories` row for the app) tells a workspace this harness built from one it did not (test-data and dashboard labels only).

**Key canonicalisation.** Story keys and requirement keys are stored zero-padded canonical (`STORY-001`, `FR-007`, `NFR-SEC-001`, `STORY-NFR-003`); AC keys as `<canonical story>.AC-<n>` (`STORY-003.AC-2`, tail not padded). `_canon` / `_canon_ac` (wrapping `harness.req_ids`) fold either spelling at every public helper boundary.

**SCHEMA_VERSION = 9** (`schema_meta(key, value)` row `schema_version`). Fresh DBs are created straight at v9 from `_SCHEMA_SQL`. `open_story_db()` ensures `schema_meta`, runs `_apply_migrations` BEFORE `_SCHEMA_SQL` (the DDL's indexes reference v4+ columns), then `executescript(_SCHEMA_SQL)`. Forward-only registry `_MIGRATIONS = [(4, v3→v4), (5, v4→v5), (6, v5→v6), (7, v6→v7), (8, v7→v8), (9, v8→v9)]`. v6→v7 adds `acceptance_criteria.checks` and turns a `deferred:needs-browser` row into a `screen` check with status `deferred:awaiting-screen`. v7→v8 adds `acceptance_criteria.detail` and v8→v9 adds `acceptance_criteria.manual`, both filled from the specification by the next sync.

| Version | Change | Migration behaviour |
|---|---|---|
| v1, v2 | Per-workspace DBs (v2 added `file_links.batch_id`, `batches.committed_sha`) | Not migrated; v3 explicitly ignores per-workspace DBs |
| v3 | Global multi-workspace DB: `workspace` column on stories/batches/defects/test_runs/file_links/commits; `story_key` unique only within a workspace; `build_kind` (`greenfield`\|`cr`) + `cr_ids` JSON on stories and batches | (base shape; no step) |
| v4 | Feature-first decomposition: new `features` table; `stories.feature_id` FK replaces free-text `epic`; `batches.feature_id` (a batch never spans features) | `_migrate_v3_to_v4`: **destructive** — drops all story/batch tables when `stories.epic` exists |
| v5 | Industry-grade traceability: new `requirements`, `acceptance_criteria`, `story_satisfies_req`, `test_verifies_ac`; JSON `stories.acceptance_criteria` column dropped | `_migrate_v4_to_v5`: **destructive** — drops all v4 tables when `stories.acceptance_criteria` exists (re-decomposition required) |
| v6 | ADR-0006: `test_verifies_ac.provenance`, new `acceptance_deferrals` table | `_migrate_v5_to_v6`: **additive** `ALTER TABLE test_verifies_ac ADD COLUMN provenance TEXT NOT NULL DEFAULT ''`, idempotent, preserves edges; `acceptance_deferrals` appears via the `CREATE IF NOT EXISTS` DDL |

### Tables (14, plus `sqlite_sequence`) — verified against the live file at v6; v7, v8 and v9 each add one column

```
state.db
├── schema_meta                        # key TEXT PK, value TEXT NOT NULL  (schema_version)
├── features
│   ├── id INTEGER PK AUTOINCREMENT
│   ├── workspace TEXT NOT NULL
│   ├── feature_key TEXT NOT NULL      # UNIQUE(workspace, feature_key); synthetic "change-request" for CR-bridged stories
│   ├── name TEXT NOT NULL, description TEXT, created_at TEXT NOT NULL
├── stories
│   ├── id PK AUTOINCREMENT, workspace NOT NULL, story_key NOT NULL   # UNIQUE(workspace, story_key)
│   ├── feature_id → features.id ON DELETE SET NULL
│   ├── title NOT NULL, description
│   ├── depends_on TEXT NOT NULL DEFAULT '[]'   # JSON list[story_key]
│   ├── scope_files TEXT NOT NULL DEFAULT '[]'  # JSON list[path]
│   ├── status TEXT NOT NULL DEFAULT 'planned'  # planned | in_progress | done | blocked | reopened
│   ├── external_ref TEXT
│   ├── build_kind TEXT NOT NULL DEFAULT 'greenfield'  # greenfield | cr
│   ├── cr_ids TEXT                    # JSON list[int] | NULL (change requests that created the row)
│   └── created_at NOT NULL, started_at, completed_at
├── batches
│   ├── id PK, workspace NOT NULL, session_id NOT NULL
│   ├── feature_id → features.id ON DELETE SET NULL
│   ├── started_at NOT NULL, completed_at
│   ├── status TEXT NOT NULL DEFAULT 'running'  # running | complete | complete_with_blocks
│   ├── committed_sha TEXT             # BATCH-N git commit when committed
│   └── build_kind NOT NULL DEFAULT 'greenfield', cr_ids TEXT
├── batch_stories                      # membership + order; PK(batch_id, story_id)
│   ├── batch_id → batches.id ON DELETE CASCADE
│   ├── story_id → stories.id ON DELETE CASCADE
│   └── sequence INTEGER NOT NULL
├── defects
│   ├── id PK, workspace NOT NULL, story_id → stories.id ON DELETE SET NULL, session_id NOT NULL
│   ├── severity TEXT NOT NULL         # free-form category (see below)
│   ├── summary TEXT NOT NULL, diagnostic_json TEXT
│   ├── status TEXT NOT NULL DEFAULT 'open'   # open | resolved
│   └── created_at NOT NULL, resolved_at
├── test_runs
│   ├── id PK, workspace NOT NULL, story_id → stories.id ON DELETE SET NULL, session_id NOT NULL
│   ├── phase TEXT NOT NULL            # intended tests_first | repair | final
│   ├── exit_code INTEGER NOT NULL, passed/failed/errors INTEGER NOT NULL DEFAULT 0
│   └── stdout_tail TEXT, created_at NOT NULL
├── file_links                         # PK(story_id, path, kind); the spine of code↔story traceability
│   ├── workspace NOT NULL
│   ├── story_id → stories.id ON DELETE CASCADE
│   ├── path TEXT NOT NULL, kind TEXT NOT NULL      # code | test | doc | infra (story_loop._classify_file)
│   └── batch_id → batches.id ON DELETE SET NULL    # batch that last touched the file (repair attribution)
├── commits
│   ├── sha TEXT PK, workspace NOT NULL, story_id → stories.id ON DELETE SET NULL (NULL for batch commits)
│   └── session_id NOT NULL, message NOT NULL, created_at NOT NULL
├── requirements                       # FR/NFR/US/… parsed from docs/SPEC_REQUIREMENTS.md
│   ├── id PK, workspace NOT NULL, req_key NOT NULL  # UNIQUE(workspace, req_key)
│   ├── kind TEXT NOT NULL             # fr | nfr | us | epic | feat | safe_story | safe_nfr_story | cr_synthetic
│   ├── title, body, source_path, source_line, created_at NOT NULL
├── acceptance_criteria
│   ├── id PK, workspace NOT NULL, story_id → stories.id ON DELETE CASCADE
│   ├── ac_key TEXT NOT NULL           # "STORY-003.AC-2"; UNIQUE(story_id, ac_key)
│   ├── text TEXT NOT NULL, ordinal INTEGER NOT NULL
│   ├── checks TEXT NOT NULL DEFAULT ''   # v7: '' not decided, else 'api', 'screen' or 'api,screen' (ADR-0016); reset when text or steps change
│   ├── detail TEXT NOT NULL DEFAULT ''   # v8: the Given/When/Then under the title, as the spec states it (§5.118)
│   └── manual TEXT NOT NULL DEFAULT ''   # v9: 'kind: why' from the spec's "Checked by hand" table (§5.119)
├── story_satisfies_req                # M:N story → requirement; PK(story_id, requirement_id); no workspace column
│   ├── story_id → stories.id ON DELETE CASCADE
│   └── requirement_id → requirements.id ON DELETE CASCADE
├── test_verifies_ac                   # M:N test → AC; PK(test_path, test_function_name, ac_id)
│   ├── workspace NOT NULL
│   ├── test_path TEXT NOT NULL, test_function_name TEXT NOT NULL DEFAULT ''   # '' = file-level marker (NOT NULL so the PK dedupes)
│   ├── ac_id → acceptance_criteria.id ON DELETE CASCADE
│   └── provenance TEXT NOT NULL DEFAULT ''   # '' unit-test marker, no longer written | 'build' in-build API acceptance run | 'screen' a passing screen test (ADR-0016, §5.117) | 'test' older `teane test` pass
└── acceptance_deferrals               # ADR-0006: ACs not verified this batch but NOT failed
    ├── workspace NOT NULL, ac_id → acceptance_criteria.id ON DELETE CASCADE   # PK(workspace, ac_id)
    ├── status TEXT NOT NULL           # a harness.acceptance_run STATUS_* value
    ├── detail TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL
```
Indexes: `idx_<table>_workspace` on every workspace-scoped table; plus `idx_stories_status (workspace,status)`, `idx_stories_feature (workspace,feature_id)`, `idx_stories_build_kind`, `idx_batches_feature`, `idx_batches_build_kind`, `idx_defects_story`, `idx_defects_status`, `idx_file_links_path`, `idx_file_links_batch`, `idx_commits_story`, `idx_requirements_kind`, `idx_ac_story`, `idx_ssr_req`, `idx_tva_ac`.

Relationship summary: `features 1─* stories`; `features 1─* batches`; `batches *─* stories` via `batch_stories`; `stories 1─* acceptance_criteria`; `stories *─* requirements` via `story_satisfies_req`; `acceptance_criteria *─* tests` via `test_verifies_ac`; `acceptance_criteria 1─0..1 acceptance_deferrals` (per workspace); `stories 1─* file_links / defects / test_runs / commits`. The SQL coverage audit (`harness/traceability.py`) joins requirements → stories → ACs → tests to surface untraced FRs and untested ACs; `regenerate_markdown_views` rebuilds `docs/STORIES.md` and `docs/TRACEABILITY.md` from the DB (teane never edits those files directly).

### The three tables the spec most needs to explain
- **`defects`** — queryable record of stories that did not cleanly complete. `status` is `open` until a later seal resolves it (`resolve_defects_for_story`, or `seal_batch_atomically` when the story finally seals `done`). `severity` is a free-form category string. Values written today: `repair_cap_exceeded` (story_loop, legacy non-batch story mode, also marks the story `blocked`), `empty_batch_seal` (batch sealed with zero modified files; stories `blocked`), `nfr_deferred_to_functional_pack` (NFR/enabler story in an empty batch is sealed `done` with an open low-severity note; verification owed to `teane test`), `traceability_rollback` (stories sealed `done` with no `file_links` downgraded to `blocked` when the traceability gate fails the session), `parked_at_hitl_cap` (ADR-0010 step 1, `blocker_parking`: failing-test blocker quarantined at a headless HITL cap), `failed_at_birth` (ADR-0010 step 3, `unit_birth`: unit test failing at birth). `diagnostic_json` carries structured context (compiler errors, exit code, repair total).
- **`acceptance_deferrals`** — written by `acceptance_node` for ACs it could not verify without failing them (prerequisite not built, needs a screen check, not runtime-testable, collection error, quarantined, no test could be written) and by `blocker_parking` (`deferred:quarantined`). Those blocked by a dependency are tried again by the first batch after their routes exist, those of a suite that did not collect by the next one (`acceptance_node._standing_scenarios`); the tests of every other unverified criterion run along, and one that passes verifies its criterion; a pass clears the row (`clear_acceptance_deferral`), except that an API pass on a criterion that also needs the screen leaves it `deferred:awaiting-screen`; TRACEABILITY renders them as pending-not-failed. `status` takes `acceptance_run.STATUS_*` values: `passed`, `attributable`, `deferred:blocked-by-dependency`, `deferred:collection-error`, `deferred:awaiting-screen`, `deferred:not-runtime`, `test-bug`, `deferred:quarantined`, `deferred:no-test`. (Rows persisted are the deferral/attributable statuses; passes go to `test_verifies_ac`.)
- **`test_verifies_ac`** — the edge from a test (file or function) to the acceptance criterion it verifies. Written by `acceptance_node` for passing in-build scenarios (provenance `'build'`, `INSERT OR IGNORE` so an existing edge is not overwritten; `acs_verified_with_provenance(…,"build")` lets later batches skip already-verified ACs). A screen criterion counts as verified only with a `'screen'` edge (`_AC_VERIFIED_SQL`, ADR-0016). `screen_tests` writes provenance `'screen'` for a passing screen test; `screen_suite.record` writes it again after the final run or `teane test`, and removes it (`unlink_ac_tests`) when the test fails there. A `@verifies` marker in a file links nothing by itself: only a passing run writes an edge, and unit tests never do (they carry `@tests`). Nothing writes `''` or `'test'` now (unit-test markers and an older `teane test` pass did); both are still read.

### Purge / lifecycle details
`purge_state_db` deletes child tables first (`test_verifies_ac`, `story_satisfies_req`, `acceptance_criteria`, `file_links`, `test_runs`, `defects`, `commits`, `batch_stories`) then `batches`, `stories`, `requirements`, `features`, all scoped by workspace; `acceptance_deferrals` is not named in either purge list and relies on `ON DELETE CASCADE` from `acceptance_criteria` (foreign keys are ON per connection). `seal_batch_atomically` performs the whole batch seal (story status, defect resolve, `file_links` upsert, batch status/`committed_sha`, `commits` row) in ONE `BEGIN IMMEDIATE` transaction; the git commit itself happens first, outside it.

---

## 7. Integration Points

### 7.1 Gateway ↔ Providers

- **Protocol**: HTTPS REST via `httpx.AsyncClient` (per-call timeouts from `llm_dispatch`; TLS verify setting configurable).
- **DeepSeek**: POST `{base_url}/chat/completions` (OpenAI-compatible JSON, Bearer auth); reasoning content echoed on later turns.
- **Anthropic**: POST `{base_url}/messages`, headers `x-api-key` and `anthropic-version` (per-model, default `2023-06-01`); system prompt extracted to the top-level field; prompt-cache directives.
- **OpenAI**: POST `{base_url}/chat/completions`, Bearer auth.
- **Google (Gemini)**: `GoogleProvider(OpenAIProvider)` against Gemini's OpenAI-compatible endpoint; key from `GEMINI_API_KEY`, then `GOOGLE_API_KEY`, then config.
- **Moonshot (Kimi)**: `MoonshotProvider(OpenAIProvider)`, default base `https://api.moonshot.ai/v1` (use `https://api.moonshot.cn/v1` for the mainland platform); key `MOONSHOT_API_KEY`; some models accept only one temperature (`fixed_temperature`).
- **Ollama**: POST `{base_url}/chat/completions`, no auth, cost forced to 0.
- Cross-cutting: prompt-caching (`llm_dispatch.prompt_cache_enabled`), provider retry/backoff, `<role>_fallback` model routing on empty content or persistent timeout, time-of-day pricing, `force_local_only` routing to Ollama.
- **Embeddings** (opt-in `repo_index.backend = "openai_embeddings"`): `POST {repo_index.openai_api_base}/embeddings` with `OPENAI_API_KEY`.

### 7.2 Sandbox ↔ Build Tools
- **Protocol**: asyncio subprocess with PGID management
- **Unshare**: `unshare --mount --pid --fork --mount-proc [--net] -- sh -c "<command>"`
- **Docker**: `docker run --rm --read-only --tmpfs /tmp:exec --memory=... --network=none|bridge -v ...`
- **Bare**: `sh -c "cd <workspace> && <command>"`

**Verified notes (2026-11-29).**

- Docker: `docker run --rm --name <container> --tmpfs /tmp:exec --memory=… --cpus=… --pids-limit=… --stop-timeout N [--user UID:GID on non-root Linux hosts] [--read-only (+ --tmpfs /root:exec when genuinely root) only when `sandbox.read_only_root` is true] --network none|bridge -v <workspace>:… [named cache volumes at /cache/{pip,uv,npm}] <builder image>`. The spec's literal `--read-only` is conditional, not unconditional. The teane pytest diagnostics plugin (`harness/pytest_plugins/teane_diagnostics.py`) is bind-mounted read-only at `/opt/teane_pytest_plugins` and enabled through `PYTHONPATH` / `PYTEST_ADDOPTS` unless `TEANE_DIAGNOSTICS_INJECT` is falsy.
- Unshare: `unshare --mount --pid --fork --mount-proc [--net] -- sh -c "<bind-mount caches; cd workspace; command>"` (matches the spec).
- Bare: unchanged. Auto-detection order: docker → unshare → (bare only with `HARNESS_ALLOW_UNSAFE_SANDBOX=true`, else error).
- Build subprocess environment is scrubbed of credentials (`trust.SCRUBBED_BUILD_ENV_VARS` + `*_PROXY` family) before launch.

### 7.3 Persistence ↔ LangGraph

- **Protocol**: `HarnessAsyncSqliteSaver` (alias `AsyncSqliteSaver` in `harness.storage`), a subclass of LangGraph's `AsyncSqliteSaver` / `BaseCheckpointSaver`.
- **Methods** (async): `aput(config, checkpoint, metadata, new_versions)`, `aput_writes(...)`, `aget_tuple(config)`, `alist(config, limit, before)`; the Harness overrides add message redaction (fail-safe cleanse), the `_harness_schema_version` metadata stamp, and `_run_gc`.
- **Journal**: WAL; aiosqlite worker threads are marked daemon and tracked so an unclosed connection cannot park interpreter shutdown.
- Read-only session inspection (`teane status`) goes through `storage.inspect_session` / `list_all_sessions`.
- Story/batch state is NOT in the checkpoint DB; it lives in `state.db` (§6.7) and is reached by `stories_db_path` in state.

### 7.4 File I/O
- **Primary**: aiofiles (async) for all patcher operations
- **Fallback**: sync `open()` when aiofiles is not installed
- **Temp Files**: `tempfile.NamedTemporaryFile` for sandbox log buffering

**Verified notes (2026-11-29).**

- Add: workspace single-writer lock (`<workspace>/.harness_session.lock`, `fcntl` on POSIX / `msvcrt` on Windows via `harness._filelock`), atomic writes via `harness.metrics.write_atomic` (temp + `fsync` + `os.replace`) for metrics output and change-request archive manifests, and `<path>.lock` file locks for per-repo memory files.

### 7.5 External Tools (Optional, Runtime-Detected)

- **gitleaks**, **bandit**, **semgrep**, **trivy** (`security.scanners`, default order gitleaks, bandit, semgrep, trivy; trivy cache `~/.harness/cache/trivy`)
- **ruff** (format + lint), **prettier** (JS/TS/TSX/JSX/CSS/HTML/JSON/YAML/Markdown), **google-java-format** (Java) — lintgate. They run on the host on files a model wrote, so prettier gets `--no-config` and mypy `--config-file=` (a config may name code to run), eslint is not used (its config is code), and the formatters and type checkers get `trust.safe_subprocess_env()`, without API keys
- **pyright**, **mypy**, **tsc** — static diagnostics gate (`diagnostics`)
- **pyright-langserver**, **typescript-language-server** — brownfield LSP pool (`lsp`; jdtls/Java not supported)
- **docker compose V2** (`docker compose …`); `deploy._compose_argv` falls back to the legacy `docker-compose` binary with an EOL warning when the V2 plugin is absent, and `teane doctor` still accepts either. (The spec's claim that V1 "is no longer probed" is incorrect.)
- **gh** (GitHub CLI; `github.gh_path` or PATH) — `teane gh …`, issue ingest, PR creation
- **git** (2.x+) — branch lifecycle, batch commits, worktrees for speculative / best-of-N
- **MCP servers** — stdio transport only, JSON-RPC 2.0 over subprocess stdin/stdout, spawned from `mcp.servers` through a command allowlist (npx, node, python*, uvx, docker + `mcp.command_allowlist`); tools registered as `mcp__<server>__<tool>`
- **Web research** (`web_tools`, default off): DuckDuckGo HTML endpoint by default (no key); extra backends via `web_tools.backends` / `api_key_env`; SSRF guard (`trust` URL checks, `allow_private_ips`)
- **LangSmith** (optional `langsmith` package; `logging.langsmith`) — see §8.3
- **HITL transports** (`harness/hitl.py`): `HttpChannel` (`HARNESS_HITL_WEBHOOK_URL`, used by the dashboard's `/hitl/webhook`), `FileChannel` (`HARNESS_HITL_FILE`), `StdinChannel` (default)

## 8. Deployment & Environment

### 8.1 Runtime Requirements
- Python ≥ 3.14 (`requires-python`; `teane doctor` enforces it). The floor exists because session and thread ids use the stdlib `uuid.uuid7()`.
- CI: the GitHub Actions workflow is currently disabled (`.github/workflows/ci.yml.disabled`); its definition runs pytest on Python 3.14 (Linux blocking, macOS and Windows advisory) plus a `ruff` quality job. See §4.
- Linux and macOS are the working targets; Windows + WSL2 is best-effort via the Docker backend. The `unshare` backend is Linux-only; the workspace lock uses `fcntl` on POSIX and `msvcrt` on Windows (`harness._filelock`).
- Git 2.x+ (branch lifecycle management, batch commits, worktrees for speculative execution and best-of-N).
- Sandbox: Docker daemon (preferred, also required for `teane deploy` and `teane test`), OR Linux user-namespace support (`unshare`), OR opt-in bare via `HARNESS_ALLOW_UNSAFE_SANDBOX=true`.
- tree-sitter grammars ship in-tree via `tree-sitter-language-pack`; no per-language install needed.

### 8.2 Configuration Files

| File | Location | Purpose |
|------|----------|---------|
| `config/config.json` | Teane repo root (`<teane_root>/config/config.json`, resolved from the installed `harness` package location via `realpath`) | **The only config file the harness reads.** No fallbacks, no per-workspace overrides, no merge. Missing file, bad JSON, unknown key, wrong type, missing required field or missing API-key env var → `ConfigError`, message to stderr, exit code 2 before any lock/logging/gateway/LLM work. |
| `config/config_help.md` | Repo `config/` | Operator reference for every setting (documentation only). |
| `harness/model_prices.json` | Shipped in the package | Price/capability catalogue seeding the model registry (§6.3). |
| `harness/security_fix_rules.yaml` | Shipped in the package | Operator-editable Layer-2 security autofix rule table. |
| `~/.harness/config.json` | — | **Not read by the loader.** Only the dashboard's config editor falls back to it when `dashboard.config_path` is unset and the canonical path cannot be resolved. |
| `.harness_config.json` | Workspace root | **Ignored** (legacy). If present, a single INFO line says it is ignored. |
| `harness/cli.json` | — | **Does not exist** (still referenced in package-data and stale docstrings). |

**Resolution/processing order inside `discover_config()`:** (1) read `<repo>/config/config.json`; (2) strip every key starting with `_` recursively (inline documentation; the top-level `_help` key is one); (3) expand `${TEANE_*}` / `${HARNESS_*}` placeholders in every string value (`${VAR}` or `${VAR:-default}`; unset **or empty** variable takes the default, with no default it is a `ConfigError`; nested placeholders rejected; only those two namespaces expand, other `${…}` pass through; a leading `~` is then expanded); (4) `validate_config_strict`: unknown top-level keys, unknown nested keys (with did-you-mean suggestions) for sections registered in `_KNOWN_NESTED_KEYS`, per-field types (`_TYPE_SCHEMA`), required fields, cross-references and API-key env presence. Shipped placeholders: `TEANE_VOLUME_ROOT`, `TEANE_BACKUP_PATH`.
**Required:** `product_spec_dir` (bare folder name), `models` (non-empty), `model_routing.planning_primary` / `patching_primary` / `repair_primary` (each a key of `models`), `persistence.db_path`, `token_budget.hard_cap_usd` > 0, `sandbox.backend` in the valid set; `core_languages` values are locked (backend `Python`|`Java`; web must include React + TypeScript + TailwindCSS, optional extra `radix-ui`). Optional routing fields, if set, must reference `models`; each referenced non-local provider needs `{PROVIDER}_API_KEY` set (or an inline `api_key`).

**Top-level config sections** (51 valid keys in `_KNOWN_TOP_LEVEL_KEYS`; `config/config.json` ships 45 of them, the rest are optional and default when absent). Sections marked * are absent from the shipped file.

| Section | Purpose |
|---|---|
| `core_languages` | Locked stack: `backend_language` (Python/Java), `web_language` (React+TypeScript+TailwindCSS) |
| `product_spec_dir` | Mandatory name of the workspace-root folder holding spec files (.txt/.md/.pdf) |
| `change_requests_dir`* | Name of the change-request folder (default `change_requests`) |
| `allow_network` | Default sandbox network permission (override per run with `--allow-network`) |
| `sandbox` | Backend (`auto`/`docker`/`unshare`/`bare`), image, memory/CPU/PID limits, timeouts, cache volumes, read-only root, swallowed-exception report caps |
| `token_budget` | Hard cap, context-window threshold, per-stage soft shares, synthesis/doc floors, `retry_charge`, budget `gates` |
| `node_throttle` | Iteration/cycle caps and repair-loop circuit breakers (repair rounds, review cycles, discovery, gap-fill, end-of-session repair, stuck-target/no-progress limits) and prompt sizes (preflight file content, product specification read by the reviewer) |
| `hitl` | Default per-gate HITL switches; headless auto-resume caps; ADR-0010 blocker parking (`park_blocker_on_cap`, `max_parked_*`) |
| `models` | Provider/model specs (override the shipped price catalogue) |
| `model_routing` | Per-role primary/fallback/mode model selection (planning, patching, repair, doc_reviewer, code_reviewer, decomposition, decomposition_reviewer) plus `ollama_local_model` / `force_local_only` |
| `llm_dispatch` | Per-call dispatch: token caps, continue-on-length, retries/backoff, request timeouts, prompt cache, stall watchdog, tool-choice |
| `llm_judgment`* | Kill switches for the cheap LLM-judgment touchpoints (escalation summary, rejection diagnosis, repair reflection, …) |
| `persistence` | Checkpoint DB path, TTL days, message redaction |
| `logging` | Level, log dir, console level, JSON stderr, LangSmith, rotation, retention/max sessions, delete-on-new-build |
| `redaction`* | Custom secret patterns for `SecretScanner` |
| `metrics` | `metrics_dir`, burn-rate window |
| `debug` | LLM-call dumps to `~/.harness/debug`, `dump_max_files`, spec-usage measurement |
| `retrieval_tools` | Read-only agentic search tools (grep/glob/list_dir/find_symbol/…) master switch + caps |
| `repair` | Repair-node tuning: structured diagnostic payload, test-window sizes, ADR-0010 `run_tests` tool knobs and test-edit review bounds |
| `best_of_n` | Opt-in trajectory-level best-of-N in isolated worktrees |
| `speculative` | Speculative execution / repair fan-out (trigger, strategy, variants, voting) |
| `lintgate` | Format modified files; strict missing-formatter behaviour |
| `diagnostics` | Static type-checker gate (pyright/mypy/tsc), rounds, scope |
| `lsp` | Brownfield LSP navigation pool |
| `security` | Scanner set, block/warn thresholds, allowlist rules, diff-approval gate, ceiling multiplier |
| `learned_fixes` | Fixes proved by earlier builds, shown to repair; repeated errors (ADR-0024) |
| `test_generation` | Unit-test generation + gates (triage, spec-consistency review, characterization unit tier, birth caps) |
| `test_regeneration` | Test-author regeneration (code linkage, coverage non-regression) |
| `acceptance` | ADR-0006 in-build acceptance verification (scenario/seed caps, repair rounds, birth check) |
| `decomposition` | ADR-0007 decomposition-quality review / enforce / remediate |
| `traceability` | End-of-run traceability gate (`enforce`, `enforce_reqs`, `enforce_acs`, gap-fill, semantic review) |
| `planning` | `embed_constraint_nfrs` (ADR-0004), `scoped_spec_context` (ADR-0008) |
| `fanout` | Parallel-agent fan-out defaults |
| `compiler` | Prod-import smoke check (it skips scripts that only run inside a host tool, such as Alembic's `env.py`: `graph._is_tool_hosted_script`), route check, targeted-tests-first (§5.113), advisory exit codes |
| `patcher` | Read-before-edit invariant, structured tool-use, root files |
| `coverage`* | Generated-app coverage gate (`min_pct`, `enforce`) |
| `impact`*, `languages`* | Accepted by the validator; no consumer reading these exact keys was found (see CAVEATS) |
| `web_tools` | Web fetch/search tools (default off), backends, SSRF guard |
| `mcp` | MCP client pool, servers, command allowlist |
| `skills` | `user_skills_dir` for runtime-extensible skills |
| `memory` | Per-repo session memory (dir, byte caps, compaction) |
| `github` | `gh_path`, default owner/repo |
| `dashboard` | `teane web` server: bind, auth/CSRF env names, writes, web.db path, docs dir |
| `schedule` | Scheduled-job daemon config: jobs, history DB, log dir, tick (CLI removed; consumed via the dashboard) |
| `repo_index` | Semantic retrieval index (backend, chunking, top_k, index_dir) |
| `deployment`* | `enabled`, `compose_file`, health-check interval/timeout |
| `change_requests`* | `reverse_engineer_budget_usd` (default $0.50) (FR-046) |
| `agile_defaults` | `batch_size`, `foundation_batch_size`, `commit_on_story`, `repair_cap` |

The `build_command` key was removed (the build command is auto-wired from workspace markers).

### 8.3 Environment Variables

Operator-facing environment variables the harness reads (verified by grepping every `os.environ`/`getenv` in `harness/`).

| Variable | Read in | Purpose |
|---|---|---|
| `DEEPSEEK_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `MOONSHOT_API_KEY` | `gateway.BaseLLM`, `cli.find_missing_api_keys`, `cli` doctor, `repo_index` (OpenAI) | Provider auth. Name is `{provider.upper()}_API_KEY` for any non-local provider referenced in `model_routing`; config validation fails (exit 2) when a referenced remote provider's var is unset and no inline `api_key` exists. |
| `GEMINI_API_KEY`, `GOOGLE_API_KEY` | `gateway.GoogleProvider` | Google Gemini auth (`GEMINI_API_KEY` preferred, then `GOOGLE_API_KEY`). Caveat: the config validator only checks `GOOGLE_API_KEY` for provider `google`. |
| `CI` | `hitl._auto_approve`, `cli` gate check, `deploy`, `security` | Non-interactive mode: HITL confirms auto-approve. Truthy set `{true,1,yes,on,y}` in `hitl`/`cli`; `deploy.py` and `security.py` compare strictly to `"true"`. A non-TTY stdin also auto-approves. |
| `HARNESS_AUTO_APPROVE` | same as `CI` | Force auto-approve for non-interactive runs (same truthy-set vs `"true"` difference). |
| `HARNESS_ALLOW_UNSAFE_SANDBOX` | `sandbox` backend auto-detect | `true` opts in to the zero-isolation `bare` backend when neither Docker nor `unshare` is usable. Disposable VMs only. |
| `HARNESS_HITL_WEBHOOK_URL` | `hitl.get_channel` | Select `HttpChannel`: POST HITL prompts and wait for a reply (dashboard-spawned runs export it pointing at `/hitl/webhook`). Highest-priority channel. |
| `HARNESS_HITL_WEBHOOK_SECRET`, `HARNESS_HITL_WEBHOOK_TIMEOUT` (default 30 s), `HARNESS_HITL_WEBHOOK_RETRIES` (default 2) | `hitl.get_channel` | Shared secret, response wait, and retry count for the HTTP channel. |
| `HARNESS_HITL_FILE` | `hitl.get_channel` | Select `FileChannel` (file-based prompt/answer exchange) when no webhook URL is set; otherwise `StdinChannel`. |
| `HARNESS_DOCTOR_SKIP_LIVE` | `cli` doctor | Truthy skips the live 1-token ping per provider in `teane doctor`'s API-key check (key-presence only). |
| `HARNESS_NO_EXIT_WATCHDOG` | `cli._arm_exit_watchdog` | `1`/`true` disables the 60 s forced-exit watchdog (shutdown debugging). Never armed under pytest (`PYTEST_CURRENT_TEST`). |
| `NO_COLOR` | `cli`, `preflight` | Suppress ANSI colour in `teane doctor` / status output. |
| `LANGCHAIN_API_KEY` | `observability._init_langsmith` | Required when `logging.langsmith=true`; otherwise tracing is skipped with an INFO line. |
| `LANGSMITH_PROJECT`, `LANGSMITH_TRACING_V2` | `observability._init_langsmith` | **Set by the harness via `setdefault`** (project `harness-<session[:8]>`, tracing `true`) once the key and `langsmith` package are present; an operator may pre-set them. (The old spec's `LANGCHAIN_TRACING_V2` is not used.) |
| `TEANE_STATE_DB` | `story_state.state_db_path` | Override the story-state DB path (default `~/.harness/state.db`). Used by the test suite for per-test isolation. |
| `TEANE_HOME` | `web_wizard._teane_home_dir` | Override the setup wizard's env-sidecar directory (default `~/.teane`, file `env.sh`). |
| `TEANE_TRIAL_JOURNAL_DIR` | `test_experiment._journal_dir` | Directory for the `run_tests` trial-edit restore journal (default `~/.harness/trials`). |
| `TEANE_BEST_OF_N_CHILD` | `best_of_n_runner` | `1` marks a best-of-N child process so it does not recurse. Set by the harness. |
| `TEANE_DIAGNOSTICS_INJECT` | `sandbox` | Host-side kill switch: falsy (`0/off/false/no/disabled`) stops injecting the `teane_diagnostics` pytest plugin into sandboxed builds. |
| `TEANE_DIAGNOSTICS` | `pytest_plugins/teane_diagnostics` (inside the sandbox) | Falsy value disables the plugin from within the run. |
| `TEANE_DIAGNOSTICS_MODE` | same plugin | `debug` enables extra plugin output. |
| `TEANE_SWALLOWED_MAX`, `TEANE_SWALLOWED_TB_LINES` | same plugin | Swallowed-exception report caps. **Set by the harness** from `sandbox.swallowed_exception_report_max` / `swallowed_exception_traceback_lines`. |
| `${TEANE_*}` / `${HARNESS_*}` placeholders in config.json | `cli._expand_env_placeholders` | Any variable in those two namespaces can parametrise a config string (`${VAR:-default}`). None is used in the shipped config (the deployment storage paths that used them were removed, §5.126). |
| Config-named variables | `cli` doctor / dashboard / mcp / web_tools | The *names* are config values: `dashboard.token_env` (bearer token; server refuses to start if named var is empty), `dashboard.csrf_token_env`, `web_tools.api_key_env` / `web_tools.backends[].api_key_env` (e.g. `TAVILY_API_KEY`), `mcp.servers[].api_key_env`, `acceptance.db_path_env` (the app's database-URL variable the acceptance conftest overrides). |
| `PYTEST_CURRENT_TEST` | `cli`, `graph` | Detect a running pytest session (skip watchdog / test-only branches). |

Not read but relevant: build subprocesses (sandbox, speculative, skills) run with credential variables scrubbed (`trust.SCRUBBED_BUILD_ENV_VARS`: provider API keys, `AWS_*`, `GITHUB_TOKEN`/`GH_TOKEN`, `DATABASE_URL`, `SSH_AUTH_SOCK`, `KUBECONFIG`, … and the `*_PROXY` family), so an LLM-generated test cannot read the operator's secrets.

**API-key resolution note:** keys may also live in `models["<provider>:<model>"].api_key` in config.json (committed value is `""`). `BaseLLM.__init__` resolves explicit arg → `{PROVIDER}_API_KEY` env → config field, but `gateway.create_provider` passes `api_key or spec.api_key` as the *explicit* argument, so a non-empty inline config key currently wins over the env var on that path. Treat env as the supported mechanism and keep config `api_key` empty. The setup wizard writes operator-entered keys to `~/.teane/env.sh` for the shell to source.

### 8.4 Generated Files (during execution)

Workspace files (`<workspace>/…`):

| Path | Written by |
|---|---|
| `docs/SPEC_REQUIREMENTS.md`, `docs/SPEC_ARCHITECTURE.md` | spec consolidation / write_spec / reverse-spec / `spec_reconciler` (SPEC_REQUIREMENTS is authoritative for requirement IDs) |
| `docs/STORIES.md`, `docs/TRACEABILITY.md` | `story_state.regenerate_markdown_views` — regenerated from `state.db`; never hand-edited |
| `docs/INSTALLATION.md` | `installation_doc_node` (end of run when `install_doc`; always for `teane build`) |
| `docs/DECOMPOSITION_REVIEW.md` | `decomposition_review` (ADR-0007) |
| `Dockerfile`, `.dockerignore`, `Makefile`, `.teane/serve.py`, `client/{vite,tsconfig,tailwind,postcss}` configs, `server/requirements.lock`, `client/package-lock.json`, `docker-compose.yml`, `.env`(`.example`) | harness templates (`appbuild`, `appdeploy`); never model-edited (FR-095) |
| Generated code, tests, `.gitignore` etc. | patching / repair / test_generation nodes (LLM-authored, applied by the patcher) |
| `tests/acceptance/` (`conftest.py` + per-story scenario tests) | `acceptance_node` (ADR-0006; dir is `acceptance.integration_dir`) |
| `<workspace>/.harness_session.lock` | single-writer lock (`fcntl`/`msvcrt`); holder pid line, truncated on exit |
| `<workspace>/.teane/last_build.json`, `last_patch.json`, `last_deploy.json` | `flow_state.record_flow_completion` (success markers only; absence == not completed). The deploy marker names the deployed image, and a build or patch that deploys writes one too |
| `<workspace>/change_requests/` | operator-authored `CR-N-<name>.txt` inputs (FR-045); `teane test` also writes `CR-DEFECT-<criterion>.md` files (`test_defects`) |
| `<workspace>/change_requests/applied/<session-id>/` | archive of consumed CR files + `manifest.json` (`status` success/cancelled/failed-build, linked modified files) |

Harness-home files (`~/.harness/…`):

| Path | Written by |
|---|---|
| `checkpoints.db` (+ `-wal`, `-shm`) | LangGraph checkpointer (§6.2) |
| `state.db` (+ `-wal`, `-shm`) | story/traceability store (§6.7) |
| `web.db`, `schedule.db`, `repo_index/repo_index.db` | dashboard store, schedule history, retrieval index (§6.4–6.6) |
| `learned_fixes.db` | fixes proved by builds, and the errors of each run (`learned_fixes`; `TEANE_LEARNED_FIXES_DB` overrides the path) |
| `logs/<session-id>.jsonl[.N]`, `logs/latest.jsonl` (symlink) | `observability` — per-session structured JSONL, rotated; pruned by `logging.retention_days` / `max_session_logs` |
| `debug/<sid>_<seqno>_<role>_<model>[__<tag>].txt` | gateway LLM-call dumps when `debug.dump_llm_calls` is on (capped by `dump_max_files`) |
| `stalls/stall_<UTC>_<label>_NN.txt` | `stall_watchdog` thread/task stack dumps |
| `metrics/<session-id>.{json,prom}` | `teane metrics --json/--prometheus` (dir = `metrics.metrics_dir`) |
| `memory/<repo_id>.md` (+ `.lock`) | per-repo session memory (`repo_memory`) |
| `schedule_logs/<job>/<iso8601>.log` | schedule daemon per-run logs (`schedule.log_dir`) |
| `user_skills/` | operator-supplied skill `*.py` (read, not written, by the harness; legacy `~/.harness/skills` still honoured) |
| `dashboard_static/` | optional static-asset override for `teane web` (`dashboard.static_dir`) |
| `web.lock`, `web.log` | `teane web` start/stop marker (PID) and server log |
| `cache/trivy/` | trivy vulnerability DB cache |
| `trials/` | `run_tests` trial-edit journals (`test_experiment`; `TEANE_TRIAL_JOURNAL_DIR`) |
| `best_of_n/<session[:8]>-winner.patch` | rescue patch when applying a best-of-N winner fails |
| `~/.teane/env.sh` | setup wizard sidecar of exported env vars (`TEANE_HOME` override) |

Note: `~/.harness/runs/` and `~/.harness/snapshots/` may exist on a machine but nothing in `harness/` writes them (operator-created).


### 5.120 One API Contract, Agreed Before the Code (FR-104, FR-105, ADR-0018)

**Decision**: `harness/api_contract.py` owns one fenced JSON block in SPEC_ARCHITECTURE.md (`api_contract` with `endpoints`, `common_errors`, `error_body`; `test_seams`). The synthesis prompt asks for it (`INSTRUCTION`, and `SEAMS_INSTRUCTION` for a Python backend). `unmet` lists, one entry per endpoint, status, code and parameter: no block while the requirements name requests (the application's own: not another host, a wildcard, `/`, or one ruled out in assumptions or out-of-scope text); an unreadable block; an endpoint with no success status or example; a request with no endpoint; and, for a criterion whose When step names one endpoint, the first status of its Then step, the error codes with it and, for a success, an undeclared query parameter; a 401 while `test_seams.auth` is null. `contract_check.contract_divergences` includes these, so the review and `_contract_passes` close them. A contract pass is written only when `closes_gaps` (fewer unmet entries and missing names, or a block that can now be read) and `loosened` finds no declared type opened up to any text; a rewrite that drops most endpoints or `test_seams` is refused. Example values not of their declared type (`misfits`) are never given to a rewrite. What is left is written to `docs/API_CONTRACT_CHECK.md`. The acceptance-test writer gets the block whole (`StoryAcceptanceContext.api_contract`), outside the capped architecture excerpt. A `teane patch` run changes code the block no longer describes, so `patching_node` retires it (`api_contract.supersede`, `.teane/contract_superseded`, committed or rolled back with the change) and the test writer is no longer given it; a new build wipes `.teane/`. Once the workspace has code, no block is asked for where there is none. Two further `unmet` items read the response: a response key a story names for an endpoint (`story_bodies`: a requirements line naming one request and a 2xx body in braces) that the contract's success body lacks (`body`), and an endpoint whose success body holds more than one list and has no `notes` saying what each holds and whether a record is in more than one (`notes`). The second exists because code and tests were each written from a different reading of `today` beside `groups` (lumina 01a2682c); the acceptance prompt tells the test writer to arrange data and assert by `notes`.

**Trade-off**: request bodies and response fields are not compared, a criterion with a code block between its steps is not read past it, and a leftover difference does not stop the build.

### 5.121 An App That Builds and Starts Before Any Story (FR-106, ADR-0018)

**Decision**: At the start of `patching_node` in a new build, `app_shell.seed` writes an empty application for each half whose entry file the inventory names (`server/app/main.py`, `client/src/App.tsx`) and which has no source, records what it wrote in `.teane/shell.json`, and `graph._ensure_app_shell` locks, installs, calls `create_app()` and builds the client. A failure is logged and the build goes on. While a shell file is unchanged (the client entry files the sync seeds included) `CREATE_FILE` replaces it. Wherever the harness asks whether work exists (source-file checks, batch recovery, test generation, screen checks) a file it owns or an unchanged shell file does not count (`app_shell.scaffold`). The story scope check first sets aside what the story has nothing to do to (`app_shell.nothing_to_write`: harness files and the shell's complete files: `__init__.py`, `clock.py`, `main.tsx`, `index.css`, `index.html`); a story whose scope is only those is not judged. While `main.py` or `App.tsx` is unchanged it is shown to the patching model, the inventory check reports it as missing, `_client_build_gate` fails a frontend that has components but an empty `App.tsx` (`APP_NOT_MOUNTED`), and a run that ends so is partial (`app_unwritten`). "Unchanged" ignores spacing, semicolons, quotes and trailing commas, so a formatter does not write a file. The shell's files are committed and rolled back with the run's (`cli._git_paths`) but kept out of `modified_files`, so the story that first writes one has it in its batch. `GitGuardian` leaves ignored paths out of `git add`, which fails when one is named. `build.app_shell` (default true) turns it off.

**Trade-off**: it proves the toolchain, not the stories' code.

### 5.122 Specify and Build in Layers (FR-107, ADR-0019)

**Decision**: `harness/layering.py` reads the requirements' layers: the foundation as one epic (`**Layer:** foundation`, listed first), each feature of the other epics declaring `interface` or `experience`, every story taking its feature's layer, an experience story naming what it builds on (`**Uses:**`). `divergences` lists, certain because read from the text, what is wrong (no layer, wrong epic or order, an experience story that owns an endpoint contract or asserts an HTTP status, two owners of an endpoint, a missing `Uses`, no logging-and-tracing enabler for an application with endpoints). `review_and_revise_spec` adds them to the requirements critique (its rewrite is given the Layers instructions and may regroup epics), and `_layering_passes` rewrites again (also called before the review by `graph.settle_layering`, so a run with no reviewer, or whose critique failed, is still layered; a rewrite of an unlayered document is written when it fixes the structure even if per-story findings remain), up to `node_throttle.spec_layering_rewrite_passes` times, each pass written only when it closes at least one finding without making more, and loses nothing (`_rewrite_losses(regroup=True)`: epics may change; features, stories, criteria and hand-check rows may not). `layering.check` runs after the requirements stage's other rewrites, writes what is left to `docs/LAYERING_CHECK.md`, and stops the run (before the planner) only when a feature or story has no layer or a generated document declares none. `spec_reconciler._apply_layers` stores features sorted by layer, writes each story's dependencies from the layers (`layering.dependencies`; the planner's upward edges are dropped), and gives every unowned file of the architecture inventory to the story that owns its layer (`scope_additions`). `batch_planner_node` takes at most `agile_defaults.foundation_batch_size` stories for a foundation batch; `batch_commit_node` stops the run at the seal that blocks a foundation story (`foundation_blocked_keys`, `route_after_batch_commit` to `traceability_node`, exit code 1). `_build_story_preamble` gives each story its layer note and an "Already built" outline (`node_throttle.layer_outline_chars`), so it edits a file rather than writes a second copy. Foundation criteria get no acceptance scenario (`deferred:not-runtime`, "foundation: covered by unit tests", decided by layer in `acceptance_node`); interface criteria get HTTP scenarios and experience criteria screen tests (`screen_criteria.sync_checks` adds `screen` to every experience criterion and to none below it); each layer's unit tests are for its own files. `cli._report_layers` ends the run with what was completed, partial or not started. `spec_source` records `layers: 1`, so older documents are regenerated. **Overlapping stories (ADR-0021)**: after layering, `graph.settle_overlap` (`harness/spec_overlap.py`) shows one planning call every story's criteria and the pairs that read alike (`node_throttle.spec_overlap_similarity_percent`), and applies the criteria it proposes to remove or cut down when both criteria exist, the covering one stays, neither is an `[NFR:...]` copy, a story keeps at least one criterion and a reduction states no new value (`spec_criteria.remove_criterion`, `spec_criteria.rewrite`); no story is removed. `node_throttle.spec_overlap_passes` (default 2, 0 = off); the record is `docs/SPEC_OVERLAP.md`. **Reachability**: in an application with endpoints, a screen story that needs a server function no endpoint story names is a layering finding (`layering.unreachable`), so the rewrite adds the endpoint and records the assumption; contracts are read from `**Contract:**` lines and `**Contracts:**` lists.

**Trade-off**: the strict order puts the first screen late (the empty app is built and started first, FR-106); a blocked foundation story ends the run; the foundation's unit tests describe the code as written (the unit tier is characterisation, ADR-0010); a document with no layer is built as before only when it was not generated in this run.

### 5.123 One Repair Decision (FR-007, FR-008, ADR-0023)

**Decision**: `harness/repair_control.py` keeps one history per failure episode under `loop_counter["repair_history"]`. `graph._repair_history` folds in each failing rebuild, `repair_node` records how each round ended (landed, autofix, outside the layout, not landed, not readable), and `decide()` answers for the router, the stop's label and the node alike. Progress means a failure gone for the first time or a new low in their number; an error is identified by file, code and message in code, and by its line in a test (`graph._error_identity`). When everything failing gives way to fewer, other failures the tally is set aside (`behind`) and taken up again if any of the old ones return, since one fault can hide the rest. The steps are: ordinary rounds; a file whole, once, after `stuck_target_limit` rounds of misses; thinking after `repair_thinking_after_rounds`; stop after `max_patch_repair_iterations` rebuilds without progress, `max_outside_allowlist_rounds`, or the round ceiling. Type-checker rounds count toward the ceiling, not as rebuilds, and a build that is not moving gets one of them per rebuild at most, answered by the ordinary model without a second opinion. An episode ends with a green build, a landed review patch, a sealed or parked batch, or a resume.

**Rationale**: it replaces a dozen counters, each added after one incident, which stopped each other's remedies: on lumina 01a27566 the distraction gate fired before thinking could start. The incidents are kept as a table of build sequences in `tests/test_repair_control.py`.

**Trade-off**: repair gives up sooner, and headless there is no resume into the same episode. A failure only the acceptance tests show follows a green build, so each of its rounds is a new episode, bounded by `acceptance.max_repair_rounds_per_batch`.

### 5.124 What the Model Is Told Must Be So (code base review, 2026-12-17)

**Decision**: every message a repair or patching turn acts on is checked against the files as they are.
- *Failures*: the pytest parser returns a diagnostic per failing test (parametrised ids with spaces included), joins the rows of the summary to their blocks by test name, kind (failed, or could not be set up) and file, and keeps two failures on one line apart when their codes differ (`parser_registry`).
- *Files*: a file counts as shown by the hash of the whole file, carried across the rounds of a turn; an empty file is shown as existing and empty; a read cut by its limit says so.
- *Edits*: `patcher` applies what it can of a batch and names what it put back; a deletion that found nothing is missed, and one that differs only in quotes, indent or a final semicolon is made.
- *Opinions*: a linter's finding is dropped once its file has changed, and code-review findings are merged and capped, the least serious dropped first.
- *The request*: the repair prompt is marked (`_REPAIR_REQUEST`), and only the message the conversation opens with counts as the request: compaction never puts one of the harness's own messages in its place.
- *The end of a turn*: past `llm_dispatch.patching_emission_rounds` a turn goes on, to 30 rounds at most, only while its edits land and files the story planned are still missing.

**Rationale**: the 2026-12-16 review reproduced each of these giving the model a false or missing fact, which it then spent rounds on.

**Trade-off**: the checks add hashing and a little prompt text to every round.

### 5.125 The Built Image Is Tested With the Build's Own Tests (FR-073, ADR-0016 phase 4)

**Decision**: `screen_suite.run` takes every screen criterion (`screen_tests.every_criterion`), sets apart those with no test or a test for an earlier wording, copies `/app` out of an image into `.teane/screen_probe/app`, and has the probe's runner serve that copy and run the tests in one sandbox container, with the image's `server/requirements.lock` installed. `--runxfail` makes set-aside tests count. `record` writes or removes the `screen` edge; a failure becomes `deferred:awaiting-screen` with its test no longer set aside, which `screen_tests.select` picks up in the next patch. It has two callers. `deploy._deploy` runs it after `verify_stack` in a build or patch, where it only records (`run_at_end_of_build`). `cli.cmd_test` calls `test_target.run`, which first asks `flow_state.check_test_prereqs` (a clean deploy naming its image, whose recorded source hash is still the workspace's), then writes the failures with `test_defects.write` and decides the exit code from them and from `traceability`'s unverified criteria. The result is the `teane_test` event (`screen_suite` for the final run), which the session page shows.

**Rationale**: the earlier command had no tests to run, went through the whole build graph to say so (with no specification on disk it began writing one), and wrote its defects where `teane patch` does not look. The tests exist since phase 3; what remained was to run them on what ships.

**Trade-off**: the application comes from the image but runs in the sandbox's operating system, on an empty SQLite database. `verify_stack` covers the image's own start; the data in a deployment is covered by nothing. Editing the set-aside tests changes the source hash, so the next deploy builds the image again.

### 5.126 Deploy Review: Outages, Rollback, Secrets and the Published Address (FR-095)

**Decision**: An outage while the stack is verified or promoted is waited out and, if it does not clear, ends the run as `InfrastructureUnavailable` (ADR-0011) instead of going to repair as an application fault: `appdeploy.run_with_recovery` wraps the image build, `compose up` in verification, `docker push`/`save`/`load` and `compose up` in promotion, and `_wait_healthy` raises when the daemon itself is down. The classifier now recognises Docker's registry failures (`dial tcp … no such host`, `i/o timeout`, `failed to resolve source metadata`, `toomanyrequests`). Promotion replaces the running stack in place; when the new one does not start or does not become healthy, the compose file of the version that was running (read back before it is overwritten, and only when this harness wrote it for the same project with a different image) is restored and started again, and a first deploy that fails is stopped; the diagnostic says which happened. `compose_text` is the one place the compose file is rendered: it names the project (`name: harness-<hash>`), so plain `docker compose` in the workspace reaches the stack, and `promote` and the approval preview show the same text. The operations printed after a deploy are `appdeploy.compose_command` (`docker [--context c] compose -p <project> [-f file]`). A repository's own compose file is health-checked by container id from `compose ps --quiet <service>`, because Compose names containers `<project>-<service>-<n>`. A generated `.env` is added to `.gitignore` (batch commits stage everything). The application's port is published on `build.bind_address` (default `127.0.0.1`) except on a remote Docker host, which has to be reachable. The image tag no longer changes for `*.db`, `*.sqlite*`, `.mypy_cache` or `.ruff_cache`, which `.dockerignore` leaves out of the image.

**Rationale**: found reviewing `teane deploy`; the first three were reproduced with scripts, the rest by reading the code. None has been run against real Docker.

**Trade-off**: a rollback cannot restore data a `--clean` deploy removed, and says so; the printed commands are longer.

### 5.127 Patch Review: Change Requests Are Read First, Failed Runs Keep Them, Git Keeps the User's Work (FR-044, FR-045, FR-049)

**Decision**: `teane patch` fixes found reviewing the patch target (reproduced with scripts unless marked read):

1. **Requests are read first.** `route_after_start` takes `change_request_mode` before `generate_specs`, and `ingest_change_requests_node` hands on through `route_after_ingest` (aborted -> END; patch with `generate_specs` -> `reverse_spec_node`; else the one-shot architecture pass). Before, a patch whose specification was missing (the normal brownfield case) went to `reverse_spec_node` and never read, numbered or archived a request, and could exit 0 having done nothing.
2. **Unusable requests stay pending.** `spec_files.read_change_request_file` rejects an empty, binary, non-UTF-8, text-less-PDF or over-`change_requests.max_file_chars` file. Those files are named on stderr and left where they are, unnumbered; none usable, or an id collision, sets `change_requests_aborted` and ends the run (nothing numbered, bridged or archived).
3. **A failed run keeps its requests.** Only a finished (`success`, or `partial` when the exit is not clean) or cancelled run archives them; a failed one leaves them pending, so the retry reads them again and the restored `CR-n-` file no longer collides with an archived id. A second archive call does not replace an existing manifest. `teane gh issue` numbers past archived requests too.
4. **Reopened stories take the revised criteria.** The reopen verdict is parsed tolerating a code fence or prose (an unreadable reply is reported, not taken as "nothing to reopen"); verdicts for keys that are not done stories are ignored; for each reopened story `spec_criteria.refresh_story_criteria` removes criteria the spec retitled or dropped (with their verification edges) and adds new ones, then `sync_from_spec` refreshes the steps. The `new` verdict was never implemented and is gone from the docs.
5. **Workspace checks follow the wizard.** The "exists / holds source code / specifications present" checks are `_patch_preflight`, run from `cmd_run` once the workspace is known (and from `cmd_patch` when `-w` is given), so a bare `teane patch` no longer checks the directory it was typed in. Messages name commands that exist (`teane patch`, `teane build`), and the post-run `--deploy-dev` hint is not printed after a patch.
6. **Best-of-N for a patch.** Variants are made from `HEAD`, which lacks uncommitted inputs, so `seed_worktree` copies the change requests, `docs/` and the product specification folder into each; after a winner is applied the parent archives the originals.
7. **Git (`--git true`; `GitGuardian` is shared, the changes are bug fixes).** Only the stash this session made is popped (found by its message; a stash the user made earlier stays), the session lock file does not make a tree dirty, and `teane resume` takes over the original run's stash instead of stashing in-flight edits. A branch of the same 8-character name made by another session is not reused or deleted (suffix `-2`, `-3`; a resume reuses its own). A patch with `--git true` refuses to start (exit 2) when there is no branch to put it on (not a repository, detached HEAD) instead of editing in place. A rollback no longer deletes a file that was untracked or ignored before the run began (an edited `.env`); it is left as the run edited it and logged. A failed commit leaves the workspace on the patch branch with the stash kept, and says so. A failed patch commits what it completed on its branch, goes back to the user's branch and names the branch (the story database marks those batches done, so deleting their code left it claiming work that was gone); a successful one names the branch to merge. `story_loop` commits of a patch stage only the files the run modified, and never the session lock.
8. **Files keep their style.** `_awrite` keeps the replaced file's permission bits and a pure CRLF file's line endings; a file that is not UTF-8 text is a failed patch with that message (`NotTextError`), not a crash that rolled the run back. `refusal_for` compares owned files without regard to case (macOS `makefile`). A patch cannot delete `.env` / `.env.*` (other than `.example`/`.sample`/`.template`) in a workspace the harness did not build. The lint gate never formats pre-existing files in a patch, whatever `lintgate.format_modified_files` says, and its lint-only pass no longer runs `--fix`. A new file gets `0666` minus the process umask (normally `0644`), not the `0600` of the temp file it is written through: every file the patcher created before 2026-12-18 was `0600`, which the non-root user of a built image could not read, so the deploy stack check failed with `PermissionError: server/app/__init__.py` (lumina 01a27566).

**Rationale**: a patch edits a codebase the user owns, so what the harness cannot undo (their stash, ignored files, file modes, requests not yet done) must not be touched. Items 1-3 are what made a normal first patch do nothing.

**Not changed**: new change-request stories get keys from the same sequence as the specification's (`STORY-NNN`), so a story the spec names `STORY-004` can be filed as `STORY-007` in the database; there is no pre-patch test baseline; a patch does not build or verify an image; early refusals still exit 1, not 2; `--force-lock` still waits for a live holder.

**Trade-off**: a failed patch leaves a branch the user may not want (one `git branch -D` away); a request that cannot be read stops the run instead of being skipped silently.

### 5.128 Web Interface Review: Spawning, Wizard, Network Rules, Config Saves and Log Reading (FR-063, FR-064)

**Decision**: fixes found reviewing `teane web` (2026-12-18), each reproduced before it was fixed:

1. **Runs start.** The dashboard and the scheduler start `teane <build|patch|deploy|test|audit>` (see §5.101); a one-shot job and a `schedule.jobs` entry carry a `subcommand` (default `build`; `web_oneshot_jobs.subcommand` is a migrated column). One-shot times are stored in UTC and a past time is refused. `teane web start` hosts the scheduler (`schedule.BackgroundScheduler`: one thread, one event loop); it fires config jobs only while `schedule.enabled` and skips a job whose workspace already has a run. The old `teane schedule` command and daemon unit are gone. A resume needs a session id that matches `[A-Za-z0-9][A-Za-z0-9._-]{0,63}` and has a log, and is refused with 409 while that session runs.
2. **The wizard changes a copy of the real config.** `apply_wizard_choice` loads the existing config (and refuses to continue if it is missing or unreadable), keeps it untouched when the chosen provider is already routed to, otherwise points every `*_primary`/`*_fallback` slot at that provider's model, validates the result before writing, keeps the old file as `config.json.bak-<time>`, and writes the key to `~/.teane/env.sh`. The old stub config it used to write over the user's file is deleted. `teane web start` loads `env.sh`. Starting a build from the wizard into a workspace that holds anything besides `product_spec/` is refused with 409; `build` through `/run/build` needs the `--yes` form flag, as the CLI does.
3. **Page scripts load in order.** `dashboard.js` runs before Alpine (Alpine reads the components `dashboard.js` registers on `alpine:init`; the other order left every Alpine page blank). Markdown links in rendered docs and memory files pass a full-match allowlist (`http(s)://`, `/path`, `#anchor`, relative) and external links carry `rel="noopener noreferrer"`.
4. **Network rules.** With no token and no `allow_unauthenticated_bind`, a request's `Host` must be a loopback name, the bind host or an `allowed_hosts` entry (403 otherwise: DNS rebinding); a POST with an `Origin` for another site is 403; every page carries `X-Frame-Options: DENY`, a `frame-ancestors 'none'` CSP and `Referrer-Policy: no-referrer`; the declared body is capped by `max_request_bytes` (413, checked before reading) and an idle connection is dropped after `request_timeout_seconds`. The HITL webhook never takes a browser `Origin` and always needs the shared secret (a random one is made per start when none is configured and exported to every spawned run). Mobile-URL access stores a SHA-256 digest of the token in its cookie, not the token. `teane web stop` and the single-instance gate treat a marker whose pid now runs a different command line (recorded as `command`) as stale, so a recycled pid is never signalled. The audit trail redacts `api_key|token|secret|password` values.
5. **Config saves do not collide.** `write_config_section_atomic` and `add_schedule_job_to_config` hold one lock across read, change and write, write through a temp file of their own (`<file>.<pid>.<random>.tmp`; before, 12 overlapping saves corrupted `config.json` in 47 of 60 trials), and the tree-editor save needs `__base_mtime_ns` and at least one field for the section. An empty list round-trips as a list (`[]:path` marker; it came back as `{}` and `mcp`/`speculative`/`schedule` could not be saved), a deleted middle entry leaves no `null`, and an index larger than the number of submitted fields is refused. `validate_config_strict` rejects a section that is not an object.
6. **Logs are read as data.** A session's log is `<id>.jsonl` plus its rotated `<id>.jsonl.N` parts, read oldest first (`iter_session_events`); cost is summed over every call (the chart used to stop at 5000 events per session) and merged into at most `dashboard.cost_burn_max_points` points with an exact running total; a non-numeric or non-finite cost/token/exit code counts as 0 and an unreadable timestamp is skipped. The session page shows the first 60 and last 140 events with a time column (`ts` as well as `timestamp`) and says how many it left out. A log written within `dashboard.live_log_window_seconds` with no `session_end` is a live run even when the dashboard did not start it. Live views start `dashboard.sse_replay_lines` lines before the end of the file, read only finished lines (a half-written line is left for the next pass), start over when the file shrinks (rotation) and stop after the idle limit. Query-string values reach page handlers (`?preset=`, `?workspace=`, `?path=`; a path segment wins over a query parameter of the same name); a preset fills the Run form, flags included (`form_values_from_argv`).

**Rationale**: the interface looked complete and tested well but had never started a run: its own tests used a stub binary and never read a real log. Every item here was a path where the page did something other than what it said (a run that never starts, a config that was overwritten, a chart missing most of the spend).

**Not done**: sensitive config values are still written into the editor page as password inputs; the Run forms still lack some CLI flags (`--reuse-specs`, `--best-of`, `--environment`, `--confirm-promote`, `--adopt`, `--clean`, `--force-lock`, `--wait-for-infra`); the page script and style CDNs carry no integrity hash; the pages are not laid out for a 375 px screen.

**Trade-off**: the Host rule makes a reverse proxy that rewrites `Host` need `allowed_hosts`; the cost chart merges neighbouring calls on a long build instead of drawing each.

### 5.129 Foundation Criteria Are Reported Apart; Screen Failures Are Not Blamed Without Evidence (FR-081, ADR-0016, ADR-0019)
**Decision (lumina run 01a28cfb, 2026-12-20, part 1 of 2)**: `traceability.audit_workspace` splits the criteria with no verifying test by the owning story's layer (`layering.layer_of_story`, never the deferral text). A foundation story's criteria have no acceptance test by design (ADR-0019 item 7), so they go to `TraceabilityReport.foundation_covered`, not to `untested_acs`; `total_acs` and `verified_acs` are counted without them, so the coverage figure is over the criteria that can have an independent test. `format_report` (the build banner and `teane audit`), the dashboard card, the batch audit summary and `teane test` (`report["foundation"]`) list them under "covered by unit tests only, not independently verified". A layered app therefore no longer exits partial from `teane test` because of criteria that can never gain an acceptance test, and an interface or experience criterion with no test is still untested. A document with no layers is unchanged (`layer_of_story` returns `None`).

**Part 2 (screen failures, same run)**: a failing screen test is the application's fault only when someone has read the test and the page and found the test right.
- *Review.* `screen_tests.birth_review` asks the reviewer about every test that fails and has never passed (a passed criterion is not selected again, so that is every failure of the screen run), each time it fails and not only when the test is first written; after a repair round it says the application was changed `N` time(s) and the test still fails. `screen_test_writer.review` has three answers: `test` (rewritten, never to expect something else), `application` (the reviewer answered and found the test right; its reason is kept) and `undecided` (no answer, or a rewrite that was refused). Its prompt no longer says "when in doubt answer application".
- *Status.* Only `application` (and "the app did not start") goes to repair, recorded `attributable`. `undecided`, a rewritten test that still fails, a failure with no review, and an `application` failure still failing when the repair rounds are used up are recorded `deferred:unproven-test` ("cause not established"), quarantined and passed over: no repair, no change request. `teane test` (`screen_suite`) writes a change request only for a criterion whose test has passed on a screen before (or that an earlier `teane test` recorded as failing against the image); a never-passed failure is `UNPROVEN` in its report.
- *Evidence.* `screen_tests.failure_summary` keeps the first line plus the lines that name the locator, the expected and actual value and the test's line, cut to `acceptance.screen_failure_detail_chars`; the criteria report prints the whole record (it was cut to 160 characters).
- *Clock.* `screen_test_files.ClockPlan` finds the application's clock seam (`acceptance_gen.discover_clock_override`, the one the API tests pin) and reads `acceptance.screen_pinned_date`. With a seam, the conftest starts the application through a generated launcher (`screen_serve.py`, written beside the test's own database, never into the workspace or the image) that reuses `acceptance_gen._render_frozen_clock`, pins the clock from `TEANE_SCREEN_NOW` and again on `POST /__teane/now`; the default `page` has Playwright's clock installed at the same moment (it keeps running from there) in UTC; `today` is that date. The new fixture `at(moment, tz)` pins the server and returns a new page in zone `tz`, for a criterion that states a date or zone. Without a seam nothing is pinned, `at` fails with `TEANE_CLOCK_CANNOT_BE_PINNED`, and the writer is told to list such a criterion under `cannot_express`. A test may not call `page.clock.set_fixed_time`/`install`/`fast_forward` and the like (they move only the browser's clock, so the page and the server then disagree about the date). Each test record in `tests/screen/criteria.json` keeps the clock the test was written for (`clock`: the pinned moment, `at`, or `real`); a test written for another clock is written again by the next build or patch, and `teane test` lists it as untested rather than running it. The seam scan (`acceptance_gen._discover_module_clock`) now really skips `tests/` and hidden directories: it used to sort the whole walk first, so the harness's own `tests/screen/conftest.py` `today` fixture was found as the application's clock.

### 5.130 Replies Are Streamed, for Every Provider (FR-003)

**Decision (lumina run 01a28cfb, 2026-12-20)**: the gateway receives each reply as a stream, and this is a property of the gateway, not of one provider. `BaseLLM._send(path, payload, kwargs, wire=...)` is the one place a provider posts. `wire="openai"` covers DeepSeek, OpenAI, Moonshot, Google and Ollama (chat-completions chunks, `stream_options.include_usage` so the last chunk carries usage); `wire="anthropic"` covers Claude (messages events: thinking, text and tool-use blocks, usage split between `message_start` and `message_delta`). A new provider that speaks either wire gets streaming by calling `_send`; a third wire needs one accumulator class (`_OpenAIStream`, `_AnthropicStream`), nothing else.

Each accumulator rebuilds the dict a non-streamed call returns, so usage, cost, reasoning, tool calls and `raw_response` dumps are unchanged downstream. Rules: a stream that ends without a finish reason (OpenAI) or `message_stop` (Anthropic) raises `httpx.RemoteProtocolError`, which `retry_with_backoff` already treats as a dropped connection, so a cut reply is resent and never returned; an `error` event inside the stream raises `ProviderEmbeddedError`; a 4xx/5xx has its body read before `raise_for_status` so the rate-limit and error handlers still see headers and text; a server that ignores `stream` and returns JSON is accepted as it is; a stream with no usage is priced from an estimate (with a warning) rather than at zero.

Why: DeepSeek cut non-streamed thinking calls mid-reply (67 cuts in run 01a28cfb, each resent from scratch, about two hours lost); the probe of 2026-12-20 completed 1 of 4 non-streamed and 4 of 4 streamed, with the longest gap between chunks 1.4 s. Anthropic refuses large `max_tokens` without streaming, so the same switch is what lets a Claude route work at the configured output caps.

Timeouts: while streaming, the read timeout of a call is `min(per-role read timeout, llm_dispatch.stream_idle_timeout_seconds)`, default 180: the longest the reply may stay silent, not the longest it may take. `total_request_timeout_seconds` still bounds the whole attempt. A provider used directly (a test double) does not stream (`BaseLLM.stream_responses` is False until the gateway stamps it), and `llm_dispatch.stream_responses=false` restores one request and one body for every provider.

Checked live on 2026-12-20 against `deepseek-v4-pro`: a thinking reply and a tool-call reply streamed and parsed identically to the non-streamed call. Not exercised against Anthropic, OpenAI or Ollama servers (the wire is covered by tests that replay their documented events); not proven by a full build.

