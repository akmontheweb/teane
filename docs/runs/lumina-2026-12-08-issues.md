# lumina build — run of 2026-12-08

| | |
|---|---|
| Session | `01a255c8` |
| Harness commit | `0ec3134` |
| Started | Tue 2026-12-08 18:42 IST (off-peak) |
| Command | `teane build -w ~/Projects/lumina --reuse-specs false --agile true -y` |
| Log | `~/.harness/runs/lumina-20261208.log` (stdout: `lumina-20261208.stdout`) |
| Budget | $12.00 session cap |
| Status | **stopped** 19:21 IST by request, in batch 113 (STORY-013 coding), $0.90 spent; issues 7 and 8 fixed in `c4baffd`, issues 1–6 fixed afterwards; none yet proven by a build |

First build with fresh specifications since the specification check (ADR-0017), the "Checked by hand" criteria, the requirements reviewer reading `.md` product specs (FR-101) and continuation of a cut-off spec rewrite.

"Confirmed" means checked in code or in the generated files; "likely" means inferred from logs. All eight issues are fixed (7 and 8 in `c4baffd`, 1–6 in the commit after it); none is yet proven by a build.

## What worked

- **The reviewer sees the whole product spec (FR-101).** At 18:47 it listed 15 product-spec requirements as missing or weakened, including the "Quick Insights" zone, the greeting template on quick actions, the "This Saturday" countdown and the "Include birth year" switch. The rewrite restored all four: Quick Insights is its own story (STORY-013), and R1 to R5 in the decisions table record them. Soft delete is now an explicit decision (out of scope for v1) instead of a silent assumption.
- **The rewrite fit in one reply** (24,832 of 32,768 output tokens), so continuation was not exercised.

- **Spec check result** (19:04:56, `docs/SPEC_CHECK.md`, 74 criteria): 3 expected results corrected, 2 contradictions settled by an assumption (ASM-016, ASM-017), 0 to check by hand, 1 not confirmed, the rules-against-rules pass not checked (issue 3), so the report is stamped incomplete. Judged by hand:
  - STORY-002 "30-day horizon with correct grouping": **correct.** 2026-03-10 is a Tuesday; 12 March is "This Thursday" and 20 March "Next Friday" under the spec's own countdown rule, not "In 2 days" / "In 10 days".
  - STORY-007 "Missing record returns not found" and STORY-009 "Delete missing record": **wrong in effect** — issue 4.
  - ASM-016 / ASM-017 (`abc-123` is not a UUID or integer, so tests use a valid id): **right**, and the better treatment of the same kind of fault as issue 4.
  - STORY-NFR-002 "Local encryption guidance" not marked for hand checking: a second reading found part of it testable. Reasonable.

## Timeline

| IST | Step | Cost |
|---|---|---|
| 18:42–18:46 | Requirements written from the product spec (41,245 chars) | $0.050 |
| 18:46–18:47 | Review: 15 dropped requirements | $0.013 |
| 18:47–18:52 | Rewrite (66,210 chars) | $0.059 |
| 18:52–19:04 | Spec check: 74 criteria in 7 calls, plus the contradictions pass (issue 3) | |
| 19:04–19:07 | Architecture written (23,094 chars) | $0.042 |
| 19:07–19:08 | Architecture review: 15 "dropped" requirements (issue 5) | $0.020 |
| 19:08–19:10 | Architecture rewrite (38,956 chars) | $0.037 |
| 19:10–19:14 | Stories planned: 4 features, 16 stories; STORY-NFR-002 (encryption) folded into STORY-010/011/012 | $0.068 |
| 19:14 | Story-quality review: 15 findings, 9 criteria rewritten (issue 6) | $0.018 |
| 19:14 | Batch 113 starts: STORY-001, 002, 003, 013 (dashboard feature); $11.34 left | |
| 19:14–19:18 | STORY-001/002/003 code written, every patch applied | ~$0.15 |
| 19:18–19:20 | STORY-013 (Quick Insights) given the import files (issue 7); writes `import_service.py` | |

## Issues

### 1. Spec check calls get no prompt-cache discount — cost, minor, likely

- **What happened:** every `spec_check:examples` call logs `messages[0] is not a system message` and `cache prefix drift`, and reports `cache_hit=0`, including calls sent after earlier ones had finished.
- **Root cause (likely):** `spec_check._Model.ask` sends a single user message holding the instructions, shared rules, product spec and the batch's stories. The shared part (most of the ~8,700 input tokens) is the same in every call, but there is no system message for the gateway's cache markers, and the first four calls start at the same instant, before anything is cached.
- **Impact:** small. About 60,000 input tokens billed at the uncached price for the whole check, a few cents.
- **Potential solution:** put the instructions, rules and product spec in a system message and the batch in the user message; optionally send the first batch alone so the rest can hit the cache.
- **Correction:** a response at 18:56:26 did get `cache_hit=4992` of 8,736, so the prefix cache does work for later calls. The first calls miss, most likely because four start together.
- **Fixed (2026-12-08):** every spec-check call starts with the same system message (shared rules + product specification); the user message carries only the call's own text. The first reading runs alone for up to `spec_check.cache_warmup_seconds` (default 10) so the cache is filled before the rest start. The calls pass `stable_messages=1` to `Gateway.dispatch`, so the drift check compares only the shared system message and stops reporting every call as drift.

### 3. The contradictions pass looped and its whole reply was lost — spec check, real, confirmed

- **What happened:** the single call that looks for contradictions between statements (`spec_check:rules`, decomposition-reviewer role, no reasoning) ran 18:55:54–18:59:50 (235 s) and stopped at the 32,768-token output limit with 141,472 characters. It did not parse (`Unterminated string ... char 141430`), so the pass returned nothing: `[spec-check] rules call failed`.
- **What was in it** (`~/.harness/debug/01a255c8_0011_decomposition_reviewer_deepseek-v4-pro.txt`): 208 rows covering only 23 distinct pairs of statements, 87% repeated lines. 203 rows were `"contradiction": false` with decisions like "Both statements agree ... No conflict." Four were marked true; none looks real (`days` "must be 1 for the today-only feed" vs `days` 1–365; the same timezone rule stated twice; `birth_day` 1–31 vs 422 for 31 February; `days` inclusive of today vs 1–365).
- **Root cause (confirmed in `spec_check._rules_prompt`):** the reply format gives every row a `contradiction` field that may be false, and nothing limits the number of rows. The prompt says "never list a pair to show that it agrees", but a field for the answer "no" invites rows that say no. The model listed agreeing pairs, then repeated them until the limit. A cut-off JSON reply is discarded whole, so even the rows that were complete are lost.
- **Impact:** this run has no check for contradictions between statements (the per-criteria pass still ran). Probably little was lost this time, given the four rows above, but that is not checked. It also cost $0.074 and four minutes.
- **Potential solutions**, best combined:
  1. Ask only for contradictions, with no false option; keep the self-check by requiring the concrete input and what each statement demands for it (the confirmation call already rechecks each one).
  2. State a row limit (e.g. `max_findings`) and say to stop there.
  3. On a cut-off reply, keep the rows that are complete instead of discarding all of them.
  4. Stop the call early when its output starts repeating (the harness already measures repetition for continuation).
- **Fixed (2026-12-08):** the rules reading asks only for contradictions (no `contradiction` field), states a limit of `spec_check.max_findings` rows and that an empty list is expected; a reply that does not parse keeps its complete rows (`spec_check._salvage_rows`) and the report is stamped incomplete. No streaming, so the call cannot be stopped mid-output; the stated limit is what bounds it.

### 4. Two "not found" corrections changed what their scenarios test — spec check, real, confirmed

- **What happened:** the spec check corrected STORY-007 "Missing record returns not found" and STORY-009 "Delete missing record" from `404 NOT_FOUND` to `400 INVALID_ID`, reasoning that `missing-999` is not a UUID or integer, so it is a malformed id.
- **Why it is wrong in effect:**
  - The scenarios exist to test the not-found path. Their titles still say so, and the stories' error paths list `record not found → 404 NOT_FOUND`. Neither story now has a scenario for a well-formed id that does not exist.
  - STORY-008 "Update missing record fails" uses the same `missing-999` and still expects `404`, so the spec now gives one id two answers.
  - The fault was in the example's *input* (a placeholder id that does not fit the id format), not in its expected result.
- **Root cause (confirmed):** a correction may change only the Then lines (`spec_criteria.correction_refusal`: Given and When must be identical). When the wrong part is the Given's value, the only correction allowed reverses the scenario's purpose. The same fault with `abc-123` went down the contradiction path instead and got the right outcome (ASM-016/017: "use a valid id"). Which path a finding takes depends on how the model labels it, and the correction guard does not check the result against the scenario's title or against sibling scenarios that use the same input.
- **Impact:** the build will write tests that expect 400 for reading or deleting a missing record, so the 404 path is untested for those two stories, and STORY-008 contradicts them. This is now in lumina's spec and the story database for this run.
- **Potential solutions:**
  1. When the finding is that an example's input does not fit a format rule, settle it as an assumption about the example's value (as ASM-016/017 did), not as a corrected result.
  2. Add to the correction guard: refuse a correction whose expected result no longer matches the scenario title, or that gives a different result from another scenario with the same Given.
  3. Allow a correction to change a Given's literal value (an id or a date) when that value is the fault, keeping everything else identical.
- **Fixed (2026-12-08):** a finding names its fault (`result` or `input`), decided by the second reading. An input fault changes only Given/When values, keeping step wording and every Then line (`spec_criteria.input_correction_refusal`); a correction is accepted only when a blind reading finds it follows the rules *and* tests its title, and a result correction that fails the title check is redone as an input correction. The report shows the fault.

### 7. Stories got another story's files — build plan, serious, confirmed

- **What happened:** 19:18, STORY-013 "View Quick Insights zone" was planned with `server/app/services/import_service.py` and `client/src/pages/ImportExport.tsx`. Quick Insights is on the dashboard. At 19:19:14 the harness reported "planned screen file(s) missing (ImportExport.tsx) — asking once". The Quick Insights step then wrote a 239-line `import_service.py`, which is the CSV/vCard import feature (STORY-011/012).
- **The planner got it right:** in the planning reply (`~/.harness/debug/01a255c8_0027_planning_*.txt`), STORY-013's files are `birthdays.py`, `birthday_service.py`, `birthday_repository.py` and `Dashboard.tsx`.
- **What the database holds:** comparing every story in `~/.harness/state.db` with the planning reply:

  | Story | Files stored (they belong to) |
  |---|---|
  | STORY-004 Create record | STORY-013's (Dashboard.tsx) |
  | STORY-005 Browse directory | STORY-004's |
  | STORY-007 View record | STORY-005/006's |
  | STORY-008 Update record | STORY-007's |
  | STORY-010 Export | STORY-008/009's (no `export_service.py`) |
  | STORY-011 Import CSV | STORY-010's (`export_service.py`) |
  | STORY-013 Quick Insights | STORY-011/012's (import files) |

  STORY-006, 009 and 012 only look right because their neighbour's files happen to be identical. STORY-001–003 and the three NFR stories are right.
- **Root cause (confirmed):**
  1. The planner listed the stories in its own order: 001, 002, 003, **013**, 004 … 012, then the NFR stories.
  2. `story_state.create_stories` ignores the key the planner gave each story. It numbers them in the order received, via `_next_story_key`, so the planner's STORY-013 was stored as STORY-004, its STORY-004 as STORY-005, and so on up to its STORY-012 as STORY-013.
  3. `spec_reconciler._match_llm_to_spec` then rebuilds the stories from the spec. It takes each spec story's files from the stored story with the **same key** (exact key match wins before any title check), so each spec story took the files of the planner story one position earlier.
  4. The NFR stories came out right only because their stored keys (STORY-014 to 016) do not exist in the spec, so they fell through to the title match.
  5. The log line "16 matched by key/title" hides this.
- **Likely not new:** any run where the planner reorders, inserts or drops a story would shift keys the same way.
- **Impact:**
  - Most stories in batches 2–4 will be steered toward the wrong files.
  - The "planned screen missing" check will push stories to create screens that belong to other stories.
  - Code lands under the wrong story (the import service was written by Quick Insights), so tests and traceability are attributed to the wrong story.
  - Story counts from this run are not a fair measure of the rest of the fix stack.
- **Potential solutions:**
  1. Keep the planner's key through to the reconciler. Either store the planner's `story_key` when it is a spec key, or have `create_stories` return planner key → stored key and give the reconciler the planner's stories rather than re-reading the database.
  2. In `_match_llm_to_spec`, accept an exact key match only when the titles also agree, and otherwise fall back to the title match.
  3. Log each story whose files came from a story with a different title.
- **Fixed (`c4baffd`, 2026-12-08):** 1 + 2 + 3.
  - `story_state.create_stories` keeps the planner's spec-style key when it is unused (`_assign_story_keys`). Otherwise the story gets the next free `STORY-NNN`, and `depends_on` follows the stored key. The old allocator also handed out STORY-005 after a STORY-NFR-004 row; that is fixed too.
  - `spec_reconciler._match_llm_to_spec` accepts a key match only when the stored title is closest to that spec story, and warns otherwise.
  - The reconcile log now reports how many stories matched by key, by title and not at all.
  - Replaying this run's planning reply through the new code gives all 17 stories their own files. Either layer alone does.

### 8. Architecture says plain JavaScript; the build writes React + TypeScript — spec, real, confirmed

- **What happened:**
  - `SPEC_ARCHITECTURE.md` describes a "static vanilla-JS frontend": `client/js/app.js`, `dashboard.js`, `directory.js` and so on, Vitest tests in `client/js`, and a manifest entry with `"stack": "vanilla-js"`.
  - The story planner wrote `client/src/pages/*.tsx`.
  - The build is writing React + TypeScript (`client/src/App.tsx`, `pages/Dashboard.tsx`, `tailwind.theme.js`).
- **Root cause (confirmed):**
  - `config.json` `core_languages.web_language` is React, TypeScript, TailwindCSS and radix-ui.
  - The story planner's prompt carries that as a rule ("Forbidden: plain JavaScript"). Its reasoning notes the conflict ("the spec architecture says vanilla JS") and follows the config.
  - The architecture call (`01a255c8_0024`) does not get the rule; its only hint is an example `"stack": "react"` in the manifest sample. Its reasoning: "Could use simple static SPA with vanilla JS? But the prompt says stack hint e.g. react", and it chose vanilla JS.
  - The architecture review didn't flag it, because it doesn't see the config's stack either.
- **Impact:**
  - Every coding call gets a 39,000-character architecture that names files, a router and test commands (`npx vitest run client/js`) that don't exist.
  - That conflicts with the story's own files. Risks: wasted tokens, half-built `client/js` files, or the wrong frontend test and build setup.
  - Screen tests (ADR-0016) need a frontend that builds and serves, and the architecture describes a different one.
- **Potential solutions:**
  1. Give the architecture call the same stack rule from `core_languages` that the story planner gets.
  2. Have the architecture review check the document against that rule.
  3. Fail the architecture step if its manifest `stack` contradicts the configured web language.
- **Fixed (`c4baffd`, 2026-12-08):** 1 + 2 + 3.
  - The architecture call's system message carries the same stack rule as the planning and coding prompts.
  - `harness/stack_policy.py` checks the document: layout `stack` hints, plain-JS source files, forbidden languages. Its forbidden lists are also what the prompt renders, so the two cannot drift.
  - An off-stack architecture is sent back for a rewrite, up to `node_throttle.architecture_stack_fix_attempts` times (default 1). If it is still off the stack, nothing is written.
  - The architecture review is told the rule, and parsed departures are added to its contradictions. A rewrite that departs is not written.
  - A `--reuse-specs` architecture off the stack is regenerated, or moved aside to `SPEC_ARCHITECTURE.off_stack.md`.
  - The inventory instruction's examples (`src/main.js`, "Express REST API") were on another stack and are now on the locked one.
  - This run's architecture is caught: the `vanilla-js` root and 12 `client/js` files.

### 5. Architecture review makes the architecture restate the requirements — spec quality, pre-existing, confirmed

- **What happened:** 19:08:14, the architecture review listed 15 "dropped" requirements, all user-visible behaviour the architecture doesn't repeat: the "Turning X today" badge, the countdown labels, the Settings radio options, the "Include birth year" switch, search ranking, delete-prompt wording and others. The rewrite then added them, growing `SPEC_ARCHITECTURE.md` from 23,094 to 38,956 characters. Both documents go into every build call's system prompt (104,559 characters together).
- **Same in earlier runs:** 2026-11-29 grew 26,965 → 51,253 and 33,058 → 41,150, each time with exactly 15 "dropped" items.
- **Root cause (confirmed, `graph.review_and_revise_spec`):**
  - For the architecture review, the requirements spec is given as the source of truth so the reviewer can catch *contradictions* (the Feb-29 case).
  - The shared reviewer instructions also ask it to list anything in the source of truth that the document under review "fails to preserve", in `dropped_requirements`. An architecture is not meant to repeat every screen detail, so almost everything qualifies.
  - The list is capped at 15. Getting exactly 15 every time means the reviewer always has more than that.
  - The log line says "missing/weakened in the original product spec". For this review the comparison is with the requirements spec, not the product spec.
- **Impact:**
  - About 16,000 more characters in every build prompt. Most of it is cached, so the cost is small.
  - The bigger risk is a second copy of each behaviour, which can drift from the requirements. For example, the rewrite paraphrased STORY-010's CSV escaping into the architecture. A drifted copy is the kind of conflict ADR-0017 and the "spec and database in sync" rule were meant to prevent.
  - Not checked yet: whether the 15 restated items now differ from the requirements anywhere.
- **Potential solutions:**
  1. For the architecture review, take `dropped_requirements` out of the prompt. Ask instead for behaviour the architecture *contradicts* or leaves with no component to implement it (a gap in structure, not missing restated text).
  2. Tell the rewrite to point at the requirement by story id rather than copying its wording.
  3. Fix the log line to name the document actually compared against.
- **Fixed (2026-12-08):** solutions 1–3. The architecture review has its own system prompt asking for `structural_gaps` (behaviour with no component to implement it; restated wording explicitly excluded, also from `completeness`); the rewrite is told to name stories by id and copy no requirement text; the log names SPEC_REQUIREMENTS.md, and an architecture critique's stray `dropped_requirements` is not reported as drops.

### 6. Story-quality fixes don't fix what the review found — spec quality, pre-existing, confirmed

- **What happened:** 19:14:49, the story-quality review (ADR-0007) raised 15 findings. 11 of them qualified for an automatic rewrite, including:
  - STORY-007 and STORY-009 now expect 400 for a missing record while STORY-008 expects 404 (issue 4, caught independently);
  - STORY-002 uses a group label "Next Month or Later" that the grouping rule doesn't define;
  - STORY-012's non-ISO BDAY criterion contradicts itself;
  - STORY-006's age filter doesn't say how age is counted.

  The rewrite pass then changed 9 criteria. Every change only put quote marks around text that was already there ("Birthday Today", "hiking", "Are you sure you want to delete Alice Wonder?"). None of the flagged problems was touched. The log still says "Remediated 9 acceptance criterion(s) … across 11 flagged story(ies)".
- **Root cause (confirmed, `decomposition_review.remediate_acceptance_criteria`):**
  - The rewrite call receives *every* criterion of each flagged story (`ac_key`, story title, criterion title, steps), but not the finding. It is never told which criterion is wrong or why.
  - Its prompt asks it generally to make each criterion "name a concrete, observable outcome" and to keep every value and expected result. With no problem named, the only safe change left is cosmetic tightening of criteria nobody flagged.
  - A fix like 400 → 404 would change an expected result, which the prompt forbids. So even with the finding included, issue 4's case could not be fixed here.
- **Other observations:** 4 rewrites were refused by the value-keeping guard ("it drops 35", "it drops 15, 1991"), which is correct behaviour.
- **Impact:**
  - The review's findings reach the build unfixed: the 404/400 conflict and the undefined group label will become tests.
  - The log reports the findings as dealt with.
  - Quoting the strings is harmless and slightly helpful for screen tests.
- **Potential solutions:**
  1. Send each finding with the criterion it names (match on criterion title), and only those criteria. Leave unflagged criteria alone.
  2. Let the rewrite change an expected result when the finding is a conflict with another story's criterion, and include that criterion as context. Or route such findings to the spec check's assumption path.
  3. Log per finding whether it was addressed, instead of a count of rewritten criteria.
- **Fixed (2026-12-08):** solutions 1–3. The reviewer names each finding's criteria; the rewrite gets each finding with only those criteria, the cited stories' criteria read-only and the shared rules, and says which finding each row fixes. A finding citing another story may correct a result or an input value (`example_correction_refusal`); others may only add precision. Per-finding outcome logged and in `docs/DECOMPOSITION_REVIEW.md`; only a written fix marks a finding remediated.

### 2. Stall watchdog fires on a normal spec-check call — noise, known, confirmed

- **What happened:** 18:57:03, `[stall-watchdog] dispatch-planning ... for 300s` logged at ERROR, with a thread dump, for a spec-check call started at 18:52:03. Its three siblings took 3.5 minutes each with reasoning on.
- **Root cause:** `llm_dispatch.stall_watchdog_seconds` is 300. The spec check's reasoning calls (15,000–18,000 output tokens) routinely run 3.5–5 minutes, so the watchdog logs an ERROR on healthy calls. Already noted as under-tuned before this run.
- **Impact:** a false ERROR line and a dump file; no effect on the run.
- **Potential solution:** raise `stall_watchdog_seconds` (e.g. 600), or give it a per-role value like `total_request_timeout_per_role` so reasoning roles get more room.
- **Fixed (2026-12-08):** `llm_dispatch.stall_watchdog_seconds_per_role`, shipped as planning 600 (p99 506s in the dumps) and code_reviewer 420 (p99 308s); 0 turns a role's watch off.
