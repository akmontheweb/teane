# lumina build — second run of 2026-12-08

| | |
|---|---|
| Session | `01a25661` |
| Harness commit | `2b0c7a1` |
| Started | Tue 2026-12-08 21:29 IST (off-peak) |
| Command | `teane build -w ~/Projects/lumina --reuse-specs false --agile true -y` |
| Log | stdout: scratchpad `lumina-build.log`; session log `~/.harness/logs/01a25661-5351-74ae-93a3-e878a7a24987.jsonl` |
| Budget | $12.00 session cap |
| Status | **stopped** 22:17 IST by request, in batch 114 acceptance repair, $1.85 spent |

First build with all eight fixes from the [first run of the day](lumina-2026-12-08-issues.md) (issues 7–8 in `c4baffd`, 1–6 in `2b0c7a1`). lumina was wiped to `product_spec/` first, so the specs are fresh.

"Confirmed" means checked in code or in the generated files; "likely" means inferred from logs. All seven issues are fixed (uncommitted, 2026-12-08); none is yet proven by a build. Replayed against this run's own spec, 10 of the 12 input corrections in SPEC_CHECK.md are now accepted. The other 2, the soft and hard deletes, now get "must change there the same way" back on their retry instead of a wrong reason.

## Checks for the eight fixes

| # | Fix | What to look for | Result |
|---|---|---|---|
| 1 | Spec-check prompt cache | spec-check calls after the first show cache hits; no "cache prefix drift" warnings | **Mostly works.** No drift warnings from the spec check. Every confirm/correct call hit 3,712–4,480 cached tokens. The four finding calls launched after the 10 s warm-up all missed (issue 4). |
| 2 | Per-role stall watchdog | no stall warnings on healthy planning / code_reviewer calls | **Works.** No watchdog warnings so far, including the 3–5 min spec-check and architecture calls. |
| 3 | Contradictions pass | short row list, not cut off; SPEC_CHECK.md not stamped incomplete | **Half works.** Not cut off and the report is complete, but the reply had 32 rows (cap 30), of which 26 were not confirmed (issue 3). |
| 4 | Input-fault corrections | missing-record examples corrected in the input, still expect 404 (`Fault: in the input`) | **Mostly blocked.** The faults are classified right (9 × `Fault: in the input`), but only 1 correction was written. 7 were refused by a bullet-formatting bug and 1 by a design gap (issues 1–2). |
| 5 | Architecture review | logs structural gaps, not requirement drops | **Half works.** It logs structural gaps, not drops, but most of the 15 gaps are UI wiring detail and the architecture grew 39k → 57k chars (issue 5). |
| 6 | Finding-scoped remediation | DECOMPOSITION_REVIEW.md has a Remediation column with real fixes | **Works as reporting; fixes little.** The column is there and honest: 1 of 21 eligible findings fixed, 13 "the model proposed no change" (issue 6). |
| 7 | Story keys | reconcile line "N matched by key, M by title", files/criteria on the right story | **Works.** "15 matched by key, 0 by title, 0 spec stories unmatched". |
| 8 | Locked stack | architecture uses React; no stack-rewrite loop | **Works.** The first architecture draft was already a React SPA, so no rewrite was needed; `client/src` is `.tsx`. |

## What worked

- **Story keys (fix 7):** all 15 stories matched by key; coding batch 1 is STORY-001/002/003/011 with files on the right stories.
- **Stack (fix 8):** React + Vite client and FastAPI server from the first draft.
- **No stall warnings (fix 2)** on any call, including ones of 3–5 minutes.
- **Spec-check fault classification (fix 4, first half):** every id-format fault was recognised as a fault in the input, with a correct "the 404 is right, the id is wrong" explanation. The one correction that got through (STORY-007 "Deleting unknown id returns not found") is exactly the intended fix: a valid UUID, still expecting 404.
- **Spec-check report is complete:** no `spec-check incomplete` stamp, rules pass not cut off.
- **Remediation reporting (fix 6):** DECOMPOSITION_REVIEW.md now says per finding whether it was fixed.
- **First coding batch compiled** after 4 repair rounds on `client/src/index.css`, then moved to acceptance tests.

## Timeline

| IST | Step | Cost (cumulative) |
|---|---|---|
| 21:29 | Build started | $0.00 |
| 21:31–21:36 | Requirements synthesis + review/revise (one 26k-token rewrite) | $0.07 |
| 21:36–21:50 | Spec check: 74 criteria, 6 finding calls + confirm/correct | $0.56 |
| 21:50–21:56 | Architecture (hit the output cap once, one continuation) | $0.65 |
| 21:56–22:01 | Architecture review (15 structural gaps) + rewrite (27.7k tokens out) | $0.65 |
| 22:01–22:04 | Decomposition, reconcile, decomposition review + remediation | ~$0.75 |
| 22:05–22:11 | Batch 1 (STORY-001/002/003/011) coding, 4 repair rounds, build green | $1.41 |
| 22:11–22:13 | Batch 114 acceptance: 21 criteria, 0 verified (18 attributable, 3 awaiting a screen test) | $1.47 |
| 22:13 | Acceptance repair round 1/2. Cause is a genuine app bug: the SQLAlchemy `Enum` stores the value `Friend` but reads by name (`FRIEND`), so every read is a 500. The diagnostics enrichment surfaced the swallowed `LookupError` with its traceback. | |

## Issues

### 1. Input corrections are refused because the spec writes steps as bullets — high, confirmed

The spec writes every Gherkin step as a markdown bullet (`- Given …`, `- Then …`). The model's corrections drop the `- `. `spec_criteria._then_split` keeps the bullet in each line, so `input_correction_refusal` sees `- Then the system returns HTTP 404…` ≠ `Then the system returns HTTP 404…` and refuses with "it changes the expected result", even though the Then lines are word-for-word the same.

- 7 of 9 input-fault findings ended in "Open contradictions" with `no correction was accepted (it changes the expected result)`. The one that was accepted (STORY-007 "Deleting unknown id…") is the one where the model happened to keep the bullets.
- `correction_refusal` has the same flaw for its Given/When comparison.
- Same root cause, second symptom: the example's quotation check (`_flat` / `_quoted`) keeps the `- ` too, so a model quoting the steps on one line without bullets is "not in the specification". **STORY-004 "Valid record is persisted"** (`birth_year=1815` against the rule "`birth_year` … between `1900` and the current local year") was dropped that way. It is a genuine fault and its correction (`birth_year=1991`, still 201) was right.
- Effect: the spec goes into the build with ids `bc1`, `bc2`, `bc3`, `missing-id` where ids are UUID/Int, and with a `1815` example the rules forbid. Acceptance tests built from these either use invalid ids or invent their own. Issue 7 is what the 1815 one did next.

**Fixed:** `spec_criteria._step_text` compares steps without list markers or bold; `spec_check._flat` drops line markers before matching a quotation; `rewrite` writes a correction in the old steps' list style.

### 2. An input value that the expected result repeats cannot be corrected — high, confirmed

"Confirmed soft deletion…" sets up `id=bc2` and expects `DELETE /api/v1/birthdays/bc2`. An input correction must leave every Then line unchanged, so the id cannot change consistently; the model changed the Given and left `bc2` in the Then, which is wrong either way. Affects STORY-007 soft/hard delete and "Unconfirmed deletion" (3 of the 8 open ones), independently of issue 1.

The rule should be: a Then line may change only by substituting the same old → new values that the Given/When lines changed. The correction prompt should say to substitute every occurrence.

**Fixed:** `input_correction_refusal` accepts Then lines that equal the old ones with each changed input value substituted (`_changed_values`, `_core_change`, `_substitute`); a Then line left with the old value is refused with a reason the retry is given; the correction prompts say to change a repeated value everywhere.

### 3. The contradictions pass still returns mostly non-contradictions — medium, confirmed

The reply had 32 rows despite "List at most 30 rows" and "an empty list is the expected answer". After confirmation: 4 "found and left unchanged", 26 "not confirmed". Each row costs a confirm call. Not cut off this time, so fix 3's main goal held; the stated limit was ignored and the pass's precision is poor.

**Fixed:** each row states `requires_a`/`requires_b` for its input and ends with the model's own `both_can_hold`; rows it found consistent or with equal requirements are dropped without a confirming call. Over-limit findings are now `over_limit` ("Over spec_check.max_findings, not confirmed"), not "Found and left unchanged".

### 4. The cache warm-up wait is too short to help the finding calls — low, confirmed

The first finding call took 3 min (21:36:14 → 21:39:22). The other four started at 21:36:24 after the 10 s warm-up and all had `cache_hit=0`; the first spec-check call to hit the cache was at 21:41:36, after the first call had finished. DeepSeek appears to make the prefix usable only once the request that wrote it completes. The cost is small (~30k uncached input tokens). Every confirm/correct call later hit 3.7k–4.5k cached tokens, so the shared system message works.

**Fixed:** a one-line primer with the shared system message is sent first; the readings start when it finishes or after `spec_check.cache_warmup_seconds` (now 30). A failed primer does not make the check incomplete.

### 5. The architecture review asks for UI wiring and the architecture grows 46% — medium, confirmed

All 15 structural gaps are framed the right way, as missing components. Most are implementation detail a coder adds anyway: "no explicit toggle component or state field", "no hook that triggers the tel: URL on tap", "no explicit sort control". The rewrite (27,740 output tokens) took the architecture from 39,013 to 57,123 chars. That text goes into every coding and repair prompt: the system spec is 122k chars, and the repair scoper keeps a 68,789-char preamble.

Two genuine ones were in the list: the rate limiter and the audit-log call from export.

**Fixed:** the review prompt says a named component's controls, state, props, handlers, calls and log statements are never gaps; the rewrite is told to close each gap with the smallest addition and leave unnamed sections as they are; the size before and after is logged. The rewrite still regenerates the whole document, so growth is now measured, not bounded.

### 6. Most decomposition findings are ones remediation cannot act on — medium, confirmed

21 findings were eligible and 1 was fixed (STORY-010.AC-7). 13 were "not addressed: the model proposed no change for it". Almost all of the 13 are "bundles X with Y, non-atomic" complaints. The remediation contract is one rewrite per criterion and cannot split a criterion in two, so the model rightly proposes nothing. The reviewer keeps producing findings that the only automatic fix cannot apply. The 5 high "missing dependency on STORY-003" findings are not remediation-eligible at all.

**Fixed:** the rubric defines atomic as one setup and one action, however many outcomes are checked; several scenarios in one criterion is `split_ac`, advisory like the other structural actions; the review doc marks structural findings "advisory: not applied automatically".

### 7. The architecture review "fixed" a requirements rule by contradicting it — high, confirmed

The architecture review listed as a contradiction: requirements allow `birth_year=1815` (the STORY-004 example), the data model says 1900–current. The rewrite resolved it in the architecture by changing the rule to "`birth_year` may be from `1` to the current local year … `birth_year=1815` is valid" (SPEC_ARCHITECTURE.md:151, :451). SPEC_REQUIREMENTS.md still says 1900–current in four places (:48, :70, :600, :611 `INVALID_YEAR`). Coding and acceptance prompts now get both.

The spec check should have corrected the example (issue 1 dropped it). The architecture should not redefine a requirements rule.

**Fixed:** issue 1's fix lets the spec check correct the `1815` example before the architecture is written. The architecture review lists as contradictions only places where the architecture disagrees with a stated requirements rule, marks a requirements-internal disagreement `REQUIREMENTS-INTERNAL`, and the rewrite is told never to change a rule to fit an example.

## Review of the day's fixes (2026-12-08, after the run)

Three reviews read `c4baffd`, `2b0c7a1` and the uncommitted fixes above, and ran most findings against lumina's data. Every finding below is **fixed** (uncommitted, 2026-12-08) and covered by tests; none is yet proven by a build.

| # | Finding | Severity | Fix |
|---|---|---|---|
| A | The reconciler's key-match guard dropped a correct match whenever another spec title was slightly closer: STORY-006 "Edit a birthday record" lost its files, criteria and links to STORY-008 | medium | Refuse a key match only on evidence of a swap (`_belongs_elsewhere`) |
| B | Input corrections matched values by characters: `1.5` → `2.5` read as `1` → `2`; times, short numbers, a changed `GET`/`DELETE`, two ids merged into one, and two changes in one path were all judged wrongly | high | Whole-token values (`_tokens`, `_changed_values`, `_then_refusal`) |
| C | The rules row cap was applied before the reading's own consistency verdicts, so 26 consistent rows could push a genuine contradiction out | high | Cap after the drops; genuine rows past it are `over_limit` |
| D | Over-limit findings never made the check incomplete; an open contradiction was erased whenever its story was read again | medium | Over-limit marks the check incomplete; table rows stay until settled or their criterion is gone |
| E | Remediation fell back to every criterion when a finding's named ones matched none, so an unrelated rewrite could mark a high finding fixed; a second rewrite of the same criterion was dropped and misreported | medium | `_named_criteria` returns nothing with a reason; duplicates prefer the cross-story rewrite and say which was used |
| F | The stack check called `react-vite (node toolchain)` and `playwright/node` a Node backend, and missed `C# / .NET` | medium | Runtimes in a frontend-tooling root are the toolchain; `.NET`/`C#` caught; `.py` in Java builds documented as allowed |
| G | Three network-recovery redispatch paths dropped `stable_messages`, giving false cache-drift warnings | low | Passed through |
| H | `stall_watchdog_seconds_per_role` accepted misspelt roles and string values silently | low | Rejected by config validation; the gateway warns on what it drops |
| I | A `--reuse-specs` architecture rebuild: cost not subtracted, ran with `architecture.enabled` false, renamed a new on-stack file aside when only its review failed, never retried after a failure; stack-fix rewrites got the whole budget again | low | All fixed; `architecture.enabled` is now a valid config key (validation used to reject it); requirements synthesis cost is subtracted too |
| J | The spec check ignored the second reading's verdicts without a `fault`, dropped a quotation of just the faulty value (`bc2`), marked a retried-then-successful reading incomplete, and waited on a hung primer | low | `_fault_of` infers; 3-character minimum within the criterion; finding calls non-essential; primer cancelled |
| K | The planner's `depends_on` and requirement links never survived the reconciler (older than today): every story was re-written with `depends_on = []` and links read from a field stored stories lack | high | Read before the wipe, carried onto the matched spec story, dependencies renamed to spec keys |
| L | The brownfield architecture snapshot was told to follow the locked stack | low | `GREENFIELD_STACK_INVENTORY_RULE`, greenfield only |
| M | Legacy raw keys (`STORY-1`) did not count as taken, so `STORY-001` could be duplicated | low | Compared canonically |
| O | The review's `stack_violations` were returned and never read | low | `spec_review_node` logs them and adds them to the follow-up questions; the CLI review path raises on them |
| P | The review doc left the Remediation cell blank for `rewrite_ac` findings the pass never took up | low | `_explain_unremediated` gives the reason |

**What to look for in the next build:**
- The reconcile log line ends "N dependencies carried, M dropped" with N > 0.
- `stories.depends_on` is non-empty for planned dependencies.
- `story_satisfies_req` includes the planner's FR links, not only identity, feature and epic links.
- SPEC_CHECK.md lists over-limit findings under "Not checked" if there are more than 30.
- DECOMPOSITION_REVIEW.md has no blank Remediation cells.

## Review of cf14b7b (2026-12-09)

A review of the commit above, focused on how the specification is strengthened before a build, found these faults. All are fixed in the working tree; none is yet proven by a build.

| # | Finding | Severity | Fix |
|---|---|---|---|
| 1 | The reconciler decided each stored story on its own, so one stored story could be matched to two spec stories; the last story's span ran into the traceability matrix | high | One assignment for the whole decomposition (`_max_weight_assignment`, same-key bonus); a story ends at the next shallower heading outside fences |
| 2 | A failed confirming or correcting call was recorded as the second reading disagreeing, so a finding was dropped as "not confirmed" | high | New outcome `failed`; the check stays incomplete |
| 3 | Corrections could rename a field, a route segment or a flag, carry a status through, reuse a value the setup holds for something else, or describe a second scenario; one-line criteria had no correction path; a title shared by two criteria was rewritten blindly | high | Refused (`_role`, `_changed_values`, `scenarios`); `one_line_correction_refusal`; shared titles refused and every change read back |
| 4 | Remediation wrote rewrites no second reading had seen, marked a finding fixed when only one of its criteria was written, and treated any mention of another story as licence to change an expected result | high | `confirm_example` before writing; "partly addressed"; `conflicts_with` gates the exception |
| 5 | More stories than `max_stories_per_review` were silently not reviewed, and a failed review prompt read as a clean review | high | Chunked review; failures named in the review doc |
| 6 | The requirements rewrite was not told to correct examples rather than rules, was handed the questions for the human author, and was written even when it lost stories, criteria, assumptions or hand-check rows | high | `_REQUIREMENTS_REVISE_RULE`; `_critique_for_rewrite`; `_rewrite_losses` refuses; `node_throttle.spec_revise_min_size_ratio` |
| 7 | The architecture review read only the first 60,000 characters of the requirements (without assumptions or open contradictions past the cut), and its rewrite was not given the requirements at all | high | `node_throttle.spec_review_requirements_chars` with assumptions and hand table always kept; the rewrite gets the requirements |
| 8 | A refinement or manual edit at the requirements gate went to the architecture unchecked; the `--spec-discovery` flow never ran the check and its interview overwrote the reviewed document; requirements and architecture shared one review-cycle count | high | Check after the gate and before the discovery human gate; answers added to the reviewed document; `review_spec:<gate>` |
| 9 | Open hand-check rows outlived the criterion or statements they were about; quotes could come from the check's own notes | medium | Fingerprint `[as checked: …]`; rows dropped on change; `_source` excludes the hand table, traceability and "This settles" tails |
| 10 | An unchanged specification whose check cannot finish was paid for on every run; the first `--reuse-specs` run re-read an unchanged specification | medium | `spec_check.max_incomplete_runs`; stamp records `decide`, which covers a check without decisions |
| 11 | Budget leaks: a failed review's spend, a failed architecture synthesis, a refinement, and the primer (cancelled) were never charged | medium | All charged (`ArchitectureFailed.budget_usd`, refine returns its cost, primer awaited) |
| 12 | `teane test` ran the check and could rewrite the architecture of the application it verifies | medium | Skipped for flow `test` |
| 13 | A skipped or failed check emitted no event and the run said nothing at the end | low | Event always emitted; `SPEC CHECK` warning at the end of a build |
| 14 | The JSON repair of a broken critique asked for keys the review does not use, losing its dropped requirements and gaps | low | Asks for the review's own keys |
| 15 | Spec writes (synthesis, refinement, NFR tags, review rewrite, discovery) were not atomic; `messages[0]` kept the pre-remediation text | low | `write_atomic` everywhere; `messages[0]` refreshed after remediation |
| 16 | `cli.py` kept its own copy of `slim_spec_for_prompt`, which dropped Success metrics; ADR-0007 still named `quality_auto_remediate` | low | Moved to `spec_slice`; metrics kept; ADR fixed |

**What to look for in the next build:**
- No "lost content" warning from `[spec_review]`, or, if one, the unrevised spec kept and the lost items named.
- SPEC_CHECK.md: any "Not finished: a call failed" section is empty; the stamp says `decide=true`.
- The `--reuse-specs` run after it logs "the specification has not changed since it was checked".
- DECOMPOSITION_REVIEW.md: no "partly addressed" without a named criterion; rewrites written only after confirmation.
- No `SPEC CHECK` warning at the end of the build.

### Second review (2026-12-09), of the fixes above

Three independent reviews of the fixes found 19 more faults, all fixed (working tree, not build-proven):

| # | Finding | Severity | Fix |
|---|---|---|---|
| R1 | A one-line criterion written as one "Given …, when …, then …" sentence could never be corrected | medium-high | Allowed when the old line has that form too |
| R2 | An open row for one of two criteria sharing a title was dropped on the next run | medium | Fingerprints kept per title as a set |
| R3 | A JSON key rename (`"name":` → `"nick":`) passed as a value change | medium | Quotes skipped when finding a field |
| R4 | `/contacts/export` → `/contacts/import` passed; `/users/bobby/…` → `/users/alice/…` was refused | medium | A path word is a record only with a digit or when the example names it |
| R5 | "the response status is 400" was not read as a status | low-medium | Status words among the three tokens before |
| R6 | The refusal of a value already in the example or the Then line contradicted the correction prompt | low-medium | Removed; prompt reworded; the confirming reading judges |
| R7 | A spec with no criteria warned "not checked" on every build | low | `unfinished` quiet then |
| R8 | The hand table lost its place once emptied, and a person's own table was read as rows | low | `_hand_table` finds the module's own table |
| R9 | Confirming readings side by side each got the starting budget and could spend past the floor | medium | `spec_check.Confirmer` shares one budget |
| R10 | A failure after remediation wrote the spec left it rewritten while reporting nothing written | low-medium | Spec, stamp and database put back |
| R11 | Mixed fence styles shifted fence pairing and cut a story short | low | CommonMark-style fence matching |
| R12 | A CRLF spec was never refreshed in the prompt; a bad byte raised out of the node | low | Universal newlines, `errors="replace"` |
| R13 | A criterion taken over by another finding read "not rewritten" | low | Counted, and named |
| R14 | `_rewrite_losses` refused restyled rewrites (curly quotes, `&`, bold headings, `STORY-1`) | medium | `_fold`; canonical ids; tolerant section heading |
| R15 | Interview answers went to the gate raw when no review cycle was left; the transcript's own headings blocked its first rewrite | medium | `_work_in_answers`; transcripts compared by ids and criteria only |
| R16 | The gate re-ran an unfinished check on an unchanged spec; corrections after approval were not shown | medium | `_reviewed_and_checked` |
| R17 | Spend lost on a stack-fix dispatch failure, an empty refinement, and a failed discovery review | low-medium | Charged |
| R18 | `NFR-SEC-001` ids and bodies dropped behind a traceability entry went unnoticed; the architecture was refused for dropping copied requirements | low | Qualified ids; ids read outside the matrix; architecture ids not compared |
| R19 | The reset registry still reset only the old shared counter | low | `SPEC_REVIEW_COUNTERS` |

Left as known limits: sections below level 2 are guarded only by the size ratio; an open row whose story is deleted entirely still stays (as before).

### Third review (2026-12-09, later): four independent reviews of all spec generation and strengthening work

Four reviewers read the generation pipeline, the spec check, the decomposition and database sync, and, separately, the specs lumina actually generated. They found 37 faults and weaknesses. All 37 are fixed (32 in `98ec8e8`, five in the follow-up below; none build-proven). "Caught before?" says whether the machinery already in place would have found it.

**What lumina's generated specs still got wrong** (found by reading the files, then checked against the machinery):

| # | Defect in the generated specs | Caught before? | Fix |
|---|---|---|---|
| E1 | The architecture stored `Enum` columns by member name, so a stored `Friend` read back as `FRIEND` and every read was a 500 (the batch-114 failure) | No | Architecture prompt "Contract Rules": store the value string (`values_callable` or a plain string column) |
| E2 | The architecture used other names than the requirements for the same things: `50_plus` for `50_69`, `name_asc` for `alpha_asc`, no `DUPLICATE_ID`, `next_week`/`this_week` groups missing; also a different upcoming window, response shape, birth-year range, import body and delete behaviour | No: the reviewer misses them, and the rewrite is never read against the requirements | `harness/contract_check.py`: every backticked error code, setting, field and value the requirements name must appear in the architecture; the gaps go to the rewrite as certain contradictions and up to `node_throttle.spec_contract_rewrite_passes` extra rewrites run while any are left. On lumina's files it finds 13 missing names. The prompt also says never to invent a rule the requirements do not state |
| E3 | A `{id}` route could take `/export`, `/today` and `/upcoming` | No | Prompt rule: static paths registered first |
| E4 | "Cross-month grouping" expects `next_month_or_later` for a date the rules put in `next_week`; the check found it and then dropped it because "both can hold" | Found, then lost | The confirming reading asks whether ONE result satisfies both; two groups, statuses or orders for one input cannot |
| E5 | Two criteria need a caller the spec cannot create (a key without full access); "preferably", "omitted or nulled" in a Then | No | New reason for a hand check: `unreachable-state`; also `load-at-scale` and `fault-injection` (the 500-user load target, a failing database) |
| E6 | The time zone is "the device's" in the requirements and the server's environment in the architecture | No | Prompt rule: name the request field or setting that carries any value taken from the caller or device |
| E7 | Stories that use STORY-003's module did not declare it; the review found five such dependencies and applied none | Found, advisory only | `add_dependency` findings now name the stories needed (`needs`) and are applied when the story exists, is not the story itself, is not declared and closes no cycle |
| E8 | An invented rate limit (10 per minute) would trip about 14 import/export calls of the acceptance run | Partly | Prompt rule: a rule the requirements do not state is not added; where needed it is a setting that can be raised |

**Pipeline**

| # | Finding | Severity | Fix |
|---|---|---|---|
| P1 | A stale specification was reused: editing `product_spec/`, switching `--agile` or the stack still built the old document on a non-interactive run | high | `docs/.spec_source.json` (`harness/spec_source.py`): product hash, agile, backend, `embed_constraint_nfrs`, `architecture.enabled`, and whether the stage finished. A default reuse needs a match; an explicit `--reuse-specs true` only draws a warning |
| P2 | A run that stopped between requirements and architecture left a pair every later reuse run took for finished, building with no architecture | medium | The record is written incomplete after the requirements and complete after the architecture; incomplete means regenerate |
| P3 | An architecture rewrite could replace the file-inventory and `workspace_layout` blocks by prose and pass every check | medium | `_rewrite_losses` requires both blocks, every layout root and most of the inventory's files (a stack fix renames some) |
| P4 | Rewrites skipped the id, heading, size and language checks and an outer ```markdown fence was written as the document | medium | `_dispatch_rewrite` and the gate's refinement unwrap the fence and run `validate_synthesized_spec` |
| P5 | The gate's refinement told the model to keep a structure the spec does not have, with no loss check | medium | The prompt keeps every heading, id, table and class marker the feedback does not touch; `_rewrite_losses` refuses a refinement that loses content |
| P6 | `_work_in_answers` could write an off-stack architecture | low-medium | The locked-stack check |
| P7 | `teane resume` never reported an unfinished spec check | low | `_report_spec_check` |
| P8 | The revise prompt said "address every item" where the rule before it says not to settle some | minor | Reworded |

**Sync and decomposition**

| # | Finding | Severity | Fix |
|---|---|---|---|
| S1 | `STORY-1` and `STORY-001` were one story to the reconciler and two to the spec reader | medium | `story_spans` dedupes by canonical key; the requirement of a story listed twice is its first heading (it was the last) |
| S2 | A story heading with a colon, or a section number, was read by one parser and not the other | medium | One vocabulary in both |
| S3 | A story heading inside a code fence made a phantom story and cut the real one short | low-medium | Fence-aware |
| S4 | A non-breaking hyphen in a criterion title was folded in the database and not in the spec: corrections and hand marks for it never matched | medium | Titles are read from the text as written; only keys are folded |
| S5 | A spec with no parseable story headings wiped every stored story | medium | The reconcile refuses and says what a heading is |
| S6 | Remediation rewrote criteria checked by hand, and the mark stayed on the old title | medium | They are left alone (an open contradiction is the exception: the rewrite settles its row) |
| S7 | A failure after a rewrite left renamed titles in the database | medium | They are put back |
| S8 | The `Checked by hand` table, with its fingerprints, went into every story's acceptance prompt | medium | Removed from the shared rules (10,254 to 8,273 characters on lumina) |
| S9 | The decomposition review and remediation ignored the budget floor; newlines in a finding broke the review table | low | Floor; cells flattened |

**Spec check and criteria**

| # | Finding | Severity | Fix |
|---|---|---|---|
| C1 | The right correction (a UUID for `missing-id`) was refused when the model dropped backticks or added a full stop | medium-high | Compared again without that markup, which is stricter about words: a status change still fails |
| C2 | A one-line correction with a list marker or bold was written as `- - text`; one in a blockquote could not be located | medium-low | Normalised and located through the quote |
| C3 | Steps with a code block (a request body) were cut short and a correction left the old tail behind | medium | Refused |
| C4 | A restyled hand-table header (bold, "Story ID") parsed as no table and a second one was written | medium-low | Header cells are compared without emphasis |
| C5 | The same contradiction found again with the quotes swapped became a second row | low-medium | One row |
| C6 | An unverifiable reading settled an open contradiction row, and a mark replaced it | low | Only a finding of the same kind settles it |
| C7 | An incomplete check stayed skipped after `max_findings` was raised; a decision could be recorded twice; a non-UTF-8 spec raised out of the report | low | Limits in the stamp; skipped duplicates; caught |

**The five that were first left, fixed afterwards**

| # | Finding | Fix |
|---|---|---|
| L1 | A manual edit at the discovery human gate went to the architecture unchecked | `requirements_check_node`: `route_after_gatekeeper` sends a "manual" at the REQUIREMENTS gate there; the check runs on the edited text (a text it already checked costs nothing); a text the check corrected goes back to the gate, otherwise on to the architecture |
| L3 | A key match bound a stored story with an unrelated title (STORY-005 "Configure logging sinks" taking STORY-005 "Delete a record"'s files) | A key alone no longer matches when both stories have a description and the title (`_KEY_TITLE_FLOOR`), the feature and what the user wants (`_want`, `_KEY_WANT_FLOOR`) all disagree; a reworded story keeps its key because the feature or the want still agrees. Without a description the key stands as before |
| L4 | `section_re` read a `## Checked by hand` heading inside a code block as the section, or ended a section at a `# comment` there | `section_re` masks the headings of fenced blocks; `fenced_blocks` and `in_fence` moved from `spec_reconciler` to `spec_criteria` and are shared |
| L5 | `sync_workspace` said nothing about criteria left on one side unless it also changed one | It reports the unmatched rows when they change from the last report for the workspace, so once and not every batch |

**L2: `--spec-discovery true` did nothing on the build path (fixed 2026-12-10)**

The earlier note said the flag ran the pre-flight and then discarded its spend. It did not: `create_initial_state` sets `skip_discovery = True` whenever a `spec_override` exists (since `ed27f96`), so the interview never ran after the pre-flight, and the reviewer's questions for the author were dropped. Akhila's intent for the flag: a person answers the specification's questions before it is finalised; and when discovery is skipped the harness finds the best answer itself, keeping it simple. Now (FR-103, `harness/spec_questions.py`): the reviewer's questions, lines marked open and the check's open contradictions are each answered, by a person with the flag (a recommended answer shown) and by the harness without it, worked into the document and recorded in `docs/SPEC_QUESTIONS.md`. Lumina's current requirements hold 8 open contradictions this step would take up. Not build-proven.

### Review of `b52d2fa` (2026-12-10): faults in the answering of questions, and in the five fixes above

Two independent read-only reviews found that the statement "All 37 are fixed" did not hold: L2's feature failed in cases its tests did not cover, L3's guard still bound 41 of 110 unrelated lumina story pairs, and L4 introduced a regression. All are fixed; none is build-proven.

| # | Finding | Severity | Fix |
|---|---|---|---|
| Q1 | With `--spec-discovery true`, a contradiction between two rules was only reported: no row, so no question | high | `ask_conflicts`: left as an open row and asked; stamped `decide=ask`, which a report-only check does not stand for |
| Q2 | Every dashboard answer was replaced by the prompt's default: the reply had no `answer` field (older than this feature, gates included) | high | The reply carries `answer`; a question may be submitted empty; queued chat notes are never part of an answer |
| Q3 | An answered contradiction stayed open when the criterion's wording did not change | high | The answered row is removed before the rewrite, restored if the rewrite is refused |
| Q4 | A stray code fence hid every later section (regression from L4) | high | An inline backtick span opens nothing, a quoted fence ends with its quote, a fence never closed hides nothing |
| Q5 | A reused or rewritten architecture was never asked about | medium | `_reusable_architecture(ask_person=…)` |
| Q6 | Answers could be lost: the record was replaced, and a rebuild deleted it | medium | Added to; a person's answers survive the rebuild and are offered again |
| Q7 | The temporary answers section counted against the rewrite's size guard | medium | Left out of the comparison |
| Q8 | "to be confirmed by the user", a `TBC` status and answers not yet worked in were asked as open | low | Narrower markers; literals, the answers section and the hand table are skipped |
| Q9 | Ctrl-D recorded the drafts as the person's answers | low | Stops the run |
| Q10 | `HARNESS_HITL_FILE` runs were refused with the flag | low | Allowed; an uncovered question stops the run |
| Q11 | In change-request mode the interview asked whatever the flag said | low | The harness answers without the flag |
| Q12 | A manual edit at the gate used up a refinement | low | Not counted |
| Q13 | L3's guard was weak; the want ended at any full stop; one bad row lost every draft | low | Shared criterion, half the meaningful words, or three tenths within one feature (4 of 210 unrelated lumina pairs bind, 15 of 15 identical); ends at "so that" or the line; complete rows are salvaged |

Found while fixing Q11, and older than any of this work: the interview's answers never reached the written specification, because `_discovery_sections` dropped every message with "discovery" in its first 50 characters, the answers among them. Fixed.

A third review, of these fixes before they were committed, found eight more faults in them, all fixed: a queued chat note merged into a dashboard answer turned `SUSPEND` into text; a channel lost part-way lost the answers already given; the question about a contradiction on a story did not quote the two statements; the narrowed markers missed "to be decided by the product owner" and "before launch"; Ctrl-D still accepted every recommendation in the discovery interview; a stray bare fence followed by a bare block still hid sections; the first tightening of the key match dropped genuine rewordings; and an earlier answer overrode a product specification that had changed since.

## Review of `372d1a5` (2026-12-10)

| # | Fault | Fix |
|---|---|---|
| T1 | A standalone NFR story was dropped although the story carrying its criteria matched no spec story: requirement uncovered | Only folds on matched stories count |
| T2 | An unclosed gherkin block still hid sections; the table could be written into a code block | The stray fence is found whatever its language (Markdown blocks excepted); the insert point skips code |
| T3 | A person's answer to a contradiction was not recognised in new wording, and a draft could erase it | Recognised by story and criterion; stands while the product spec is unchanged; kept on record when overruled |
| T4 | A `HARNESS_HITL_FILE` approval entry answered every requirements question | Specification questions are answered only by `"kind": "question"` entries |
| T5 | `done`, `skip` and `suspend` as answers ran commands | Commands are `/done`, `/skip`, `/suspend` |
| T6 | After a stop, a reusing run lost the answers given and most open questions | Recorded as to apply or open, and taken up by the next run |
| T7 | The graph's checks decided contradictions although a person was to answer | They ask; a stop saves the run at the gate |
| T8 | The dashboard showed an interview question as its id only | The whole question is the prompt |
| T9 | Interview answers were not recorded and were cut at 3000 characters | Recorded as the person's; not cut |
| T10 | Questions over the cap vanished; answers on a reuse run left the architecture stale | `spec_questions_per_call` drafts them all; requirement answers are worked into the architecture |
| T11 | `security.diff_approval_required` was never passed to the code that writes files; the gate failed open | Wired; only an approval writes |
| T12 | `dashboard.hitl_webhook_secret` rejected every prompt | The dashboard verifies the harness's signature |
| T13 | Ctrl-C or Ctrl-D at an approval gate approved | Stops the run, approving nothing |
| T14 | Dashboard chat notes never reached the harness | Sent beside the answer and added at the gate and repair menu |

All are fixed in the working tree; none is build-proven.


## Review of `b9cff8a` (2026-12-10)

T13 above was only half true: under `asyncio.run`, Ctrl-C at a prompt did not stop the run (Ctrl-D did).

| # | Fault | Fix |
|---|---|---|
| U1 | A run saved at the review gate resumed without its requirements check | Resumed into the check (`suspended_from = "spec_check"`) |
| U2 | Ctrl-C at a prompt was swallowed under asyncio | The prompt takes Ctrl-C itself |
| U3 | Trial applications of a patch asked for approval | Trials ask nobody |
| U4 | A person's answer was overruled with no product specification to compare | It stands unless the specification changed |
| U5 | A stopped run could lose answers given, or reopen settled lines | Carried answers are recorded; a line is open only while the text holds it |
| U6 | Approval required but nobody to ask: only `run` refused; best-of-N bypassed it | `resume` refuses too; best-of-N is off |
| U7 | Any dashboard answer consumed queued chat notes | Only prompts that take notes |
| U8 | A suspended interview lost the answers given | Kept; only unanswered questions are asked again |
| U9 | A reused specification with no architecture got none | It is written |
| U10 | U2 covered only prompts on the main thread; the review gate, interview and patch approval still swallowed Ctrl-C | A prompt on another thread waits in short steps and sees it |
| U11 | `--best-of` turned best-of-N back on under patch approval | The flag is ignored there |
| U12 | A resume with nobody to ask decided points a person had already answered | The stored answers are applied first |

## Spec-stage changes to cut repair (ADR-0018, 2026-12-10)

API contract block shared by both writers and checked against the criteria; requirements limited to what the product notes call for; test seams declared in the architecture; an empty app built and started before the first story. The last of these would not have prevented this run's four stylesheet repairs: the model wrote that file.
\n

## Review of `a5df97b` (2026-12-11)

| # | Fault | Fix |
|---|---|---|
| V1 | A story that wrote nothing passed when its scope held a file the shell wrote (`requirements.txt`, `__init__.py`) | An unchanged shell file is no evidence; complete ones are set aside first |
| V2 | A story scoped only to harness files (`Makefile`) was always judged unwritten | Not judged |
| V3 | A `teane patch` run kept giving the test writer the old API contract as overriding the code; an architecture with no block could be given an invented one | Retired when a patch run writes code; none asked for once there is code |
| V4 | The check dropped codes on lines with "event", "log in" or "metric", and the status after "without ..." | Only recorded codes are dropped, by clause; negation must govern the status |
| V5 | A contract rewrite was refused for moving an endpoint under an API prefix, or removing one whose path ended like another | A moved endpoint is matched only to a path that was not there before |
| V6 | An ignored path made the final `git add` fail | Ignored paths are not named |

Fixed in the working tree; none is build-proven.

## First live run of ADR-0018 (lumina 01a2682c, 2026-12-12)

Stopped by me at 09:08 IST, $1.16. The specs passed every check then made (12 endpoints, nothing unmet, no invented sign-in, bad example ids corrected by the spec check) and the empty app built and started.

| # | Fault | Fix |
|---|---|---|
| W1 | STORY-001, STORY-002 and the architecture described the `/upcoming` body three ways; whether today is in `groups.this_week` was never said; code and screen tests disagreed and STORY-002's two screen checks failed | The check compares the response keys stories name with the contract and requires `notes` on a body of several lists |
| W2 | The harness's own screen conftest used `date.today()`, which its own hygiene check flags | `today` is the UTC date and the browser context is pinned to UTC |


## Second run of ADR-0018, stopped for ADR-0019 (lumina, 2026-12-12)

Stopped by me in batch 117 at $0.96 of $12; the specs were good (12 endpoints, nothing unmet, no invented requirements, `/upcoming` a flat list). The order of the build was the fault: the first story to run (STORY-003) had to write the database session, config and models nobody owned (16 of the 33 source files had no story), three of its patches rolled back for undefined names, and its criteria were deferred because the pages they describe did not exist. REST and screen stories overlapped, each owning the same create, update and delete.

Fix: ADR-0019 (layers: foundation, interface, experience), implemented in the working tree: `harness/layering.py`, requirements instructions and Gate 10, the review's layering findings and `_layering_passes`, features stored by layer with rule dependencies and file owners, small foundation batches, a stop on a blocked foundation story, "Already built" in each story's prompts, layer-aware acceptance and screen checks, a layers report at the end. Not build-proven.
