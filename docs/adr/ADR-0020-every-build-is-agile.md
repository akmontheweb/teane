# ADR-0020: Every Build Is Agile

**Status:** Implemented in the working tree 2026-12-12 on the author's instruction ("we dont need the non-agile build ... all builds will be using the agile methodology"). Not proven by a build.
**Date:** 2026-12-12
**Related:** [[ADR-0019]] (layers exist only in the agile flow), [[ADR-0008]] (scoped spec context)

## Context

`teane build` and `teane patch` took `--agile` (and a top-level `agile` config key). Without it the harness skipped decomposition and ran the original single-pass flow: a flat ISO 29148 requirements document (`FR-NNN`), a waterfall discovery interview, and one pass of patching and verification over the whole application. Nothing since ADR-0006 was built for that flow: acceptance, screen tests, unit birth, blocker parking, traceability and the layers of ADR-0019 all need stories. The shipped config had `agile: true` for a long time, and every lumina run used `--agile true`.

## Decision

1. The `--agile` flag is removed from `build` and `patch`; argparse rejects it. The `agile` config key is removed (an unknown top-level key fails validation, as for any removed key). The per-knob settings stay in `agile_defaults`.
2. `args.decomposition_enabled` and the `decomposition_enabled` state field are removed. `_resolve_agile_args` becomes `_resolve_story_args`: it only seeds `story_batch_size`, `story_foundation_batch_size`, `commit_on_story` and `story_repair_cap` from `agile_defaults`.
3. Routing is unconditional. START with `skip_discovery`, and the ARCHITECTURE gate, go to `decomposition_node` (or `story_reopen_node` first for a patch on a workspace with DONE stories). Change requests always become stories. The reverse-engineered requirements are always SAFe-shaped.
4. Deleted: the Path B (ISO 29148) half of `requirements_doc.md`, the `{AGILE_MODE_DIRECTIVE}` placeholder and `docgen_prompts.apply_agile_directive`, `requirements_discovery_waterfall.md`, the `agile=` parameters of `synthesize_requirements`, `skills._get_docgen_prompt` and `generate_documentation`, the `agile` key of `spec_source.fingerprint` (reuse is still invalidated by the other inputs and by `layers`), the non-agile wording of the traceability HITL hint, and the waterfall tests. `teane patch` always updates `INSTALLATION.md` unless `--install-doc false`, because the end-of-run traceability audit lives in that node.
5. Deploy and test flows never used stories and still do not. The story database is opened for every run now; the commit warning at session start is limited to `build` and `patch`.
6. Kept on purpose: `test_data_gen.detect_flow_kind`, the dashboard's Agile/Waterfall label and `story_state.workspace_is_agile_managed`. They describe a workspace this harness did not build (or built before stories), which `teane test` and the dashboard can still be pointed at. They are not part of a build.

## Consequences

- A script that passes `--agile true` fails at once with an argparse error. The lumina command is now `teane build -w ~/Projects/lumina --reuse-specs false -y`.
- Documents recorded by an earlier run carry an `agile` key in `docs/.spec_source.json`; the key is ignored.
- Nodes still carry `current_batch_id == 0` / `current_story_id == ""` guards. They serve deploy and test runs and a node reached before a batch is planned, and are not dead code.
