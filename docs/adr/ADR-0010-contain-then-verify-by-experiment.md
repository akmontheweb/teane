# ADR-0010: Contain Failure, Then Verify by Experiment — Rethinking the In-Build Test Loop

**Status:** Accepted. **All four steps shipped. The first live run (`01a226da`, 2026-11-29) ended at 3/16 stories and exposed three defects around the steps, since fixed — see Live result. The fixed build has not yet been validated live.** Steps 2–4 were built ahead of Step 1's live result at the maintainer's direction, so the first live run exercises all of them and cannot attribute a change in story count to one. Steps 1–3 each have an off switch. Step 4 does not: at the maintainer's direction the tamper guard and the escape ladder it replaces were deleted outright, on the grounds that three months of fixes had not made them work — see Step 4 and Consequences.
**Date:** 2026-11-28
**Deciders:** Teane harness maintainers
**Related:** [[ADR-0001]] (test-author regeneration), [[ADR-0003]] (deterministic test tiers), [[ADR-0005]] (shift-left test quality), [[ADR-0006]] (in-build acceptance — Step 1 extends its `_park_over_cap` containment to the level where runs actually die). Builds on `hitl_menu_loop` (`cli.py`), `acceptance_gen.quarantine_function`, `story_state.record_acceptance_deferral` / `record_defect`.

## Context

Nearly every failure of the last three months has been in test execution. That
is not a backlog of unrelated bugs. Every lumina run on record since September
terminated inside the generate-tests → run → attribute-blame → repair loop, and
each on a *different* mechanism:

| Run | Result | Terminated by |
|---|---|---|
| 5 | 12/16 | killed by hand (best result on record) |
| 6 | 4/16 | HITL class counter ratcheted 1→6 across five *resolved* blockers |
| 8 | 0/16 | test regeneration spent both attempts writing nothing |
| 9 | 0/16 | generated unit test with wrong arithmetic; coverage gate refused its removal |
| 11 | 4/16 | acceptance test asserted the spec's shorthand; regeneration reproduced it |
| 12 | 0/16 | regenerated test could not run (`patch('datetime.date.today')`) |
| 13 | 0/16 | repair produced 123k characters of deliberation and no patch |
| 14 | 0/16 | not examined for this ADR |
| 16 | 0/16 | harness declared a correct test unsatisfiable after four declines |
| 20 | 4/16 | harness generated a wrong contract test, guarded it, bent correct code to it |
| 01a21db1 | 0/18 | evidence flicker; three correct tests declared unsatisfiable |
| 01a226da | 3/16 | first run with Steps 1–4. Acceptance suite had no authentication contract (23 tests failed `UNAUTHORIZED`); the park refused them because it counted tests, not causes |

Since run 5 the story count reads 4, 0, 0, 4, 0, 0, 0, 4, 0. In the same
period, of 152 commits, 115 are fixes and 92 touch this loop. Each fix was
validated live, and the next run died one step over. `repair_node` is now
5,274 lines and reads or writes 80 distinct `loop_counter` keys.

The fixes also swing. `7252c6f` forces the `UNSATISFIABLE_TEST` escape after
declined offers, to stop thrash; run 16 then blames a correct test; `e64be1c`
adds an evidence veto; run 20's set-wide veto blocks a genuinely unsatisfiable
test; `5adb3ac` makes the veto per-file; run 01a21db1 forces the escape inside
an evidence flicker; `8b5db6c` makes evidence sticky. A further veto was built
and reverted the same day because it re-blocked run 20's case. That is one
decision boundary being moved by hand, one incident at a time, with a costly
error on each side of it.

Four structural causes sit under all of it.

1. **There is no oracle.** Code, tests, the reflection judge and the reviewers
   are one model (`deepseek-v4-pro`, `non_thinking`). Generated tests are
   tamper-guarded as if they were true. When test and code disagree, blame is
   inferred from failure *text* — regex fingerprints, one AST shape, a judge
   that reads logs. The facts that settle the question usually need an
   experiment, and nothing in the loop can run one.
2. **The model has no execution tool.** `tool_schemas.py` offers edit and read
   tools only. A patch is verified by the next full outer cycle. Sandbox runs
   average about two seconds (201 builds in 6.6 minutes across runs 11–12), so
   this is not a cost constraint. Run 01a21db1 spent 176 repair dispatches on
   roughly 13 rounds: the model already loops, blind.
3. **Authority is split.** Repair may not edit tests. The test author may not
   edit code, gets two attempts, and regenerates from the same possibly-wrong
   source. A one-line test fix costs a distraction streak, an offer, three
   declines, a forced escape, a router hop, regeneration and its gates.
4. **Failure is not contained.** With `hitl.repair: false`, every HITL trip
   auto-resumes, and when a session, class or blocker cap is exhausted
   `hitl_menu_loop` sets `hitl_abandon` and the run ends. Run 12 had 13 of 17
   criteria verified and sealed zero stories. [[ADR-0006]] already parks an
   over-cap acceptance failure and seals the batch — but only when control
   returns to `acceptance_node`, and the inner repair loop that dies on a cap
   never returns there.

A fifth point is narrower. The unit tier is anchored on the code under test
(one test file per source file, `# @tests:`), yet a unit test that fails at
birth defaults to `CODE_GAP` and goes to repair, which may only change the
code. [[ADR-0005]] measured 77% of repair calls fighting such tests.

**Forces at play:**

- **The objective is a working application.** Story count is the measure; a
  run where every mechanism behaves and no story seals is a failure.
- **North-star: autonomous processing.** A run that stops for a human who is
  not there has failed. Parking with a record is autonomy; termination is not.
- **The tamper guard exists for a reason.** Letting the code author rewrite
  tests to go green is the reward hack [[ADR-0001]] was written to prevent.
  Any design that loosens it must replace the protection, not drop it.
- **A parked defect must stay visible.** Sealing a story over a quarantined
  test is honest only if the record says so and the quarantine clears itself.
- **This model is weak at tool calling.** Run 13 and the dialect fixes of
  September show it. Anything that leans on a longer tool loop is a risk.

## Decision

**Change the shape of the loop in four ordered steps, keeping its parts.** Step
1 is decided and built. Steps 2–4 are the intended direction; each waits on the
live result of the step before it.

### Step 1 — Park the blocker and continue (shipped)

*Amended 2026-12-04: where this step says the run terminates, it now stops as a
resumable suspend with nothing rolled back.*

When a headless auto-resume cap is exhausted, and the thing blocking the build
is a bounded set of failing tests, quarantine those tests and resume instead of
abandoning the run.

- **Where.** `hitl_menu_loop`, where a headless run gives up on a test it
  cannot fix: the cap-exhausted branch. (There was a second such place, for a
  test file "no node may author"; Step 4 removed the condition, since repair
  may now edit any test.) Budget exhaustion and decomposition failure still
  terminate.
- **What is parked.** The failing pytest node ids, taken from the diagnostics
  and from the raw build output (the diagnostic dedup keys on file and error
  code, so it under-reports). Each function gets the existing
  `teane-quarantine` non-strict `xfail` marker through
  `acceptance_gen.quarantine_function`.
- **When parking is refused,** and the run terminates as before: no failing
  test can be identified; a test module fails to collect; a failure is not a
  Python test; the failing set holds more than
  `hitl.max_parked_causes_per_blocker` independent failure causes (many
  unrelated failures mean a broken build, not a blocker; tests sharing one
  normalised failure message are one cause) or more than
  `hitl.max_parked_tests_per_blocker` tests; `hitl.max_parked_blockers` is spent; or every failing test is
  already parked, which means the previous park did not turn the build green.
- **Verification is empirical.** Nothing tries to prove in advance that the
  park will work. The resumed compile says so. If the same blocker returns,
  there is nothing new to park and the run terminates one cycle later.
- **The chase is undone (2026-12-04).** While the same tests keep failing the
  compile re-runs only those, so repair's edits are checked against nothing
  else; lumina run 01a23d2a broke three tests that way over nine minutes and
  saw it only after the park. Each red full-suite run of a batch is now
  remembered with the failing tests it showed, together with what repair
  overwrites afterwards. Before parking, the harness restores the remembered
  state that fails nothing which is not failing now (fewest failures first) and
  parks only the tests that failed in it. Only files repair patched are
  restored, and nothing is restored when one of those has since been changed by
  something else. A run whose tests all pass drops every remembered state. To keep those states honest, the targeted re-run
  covers every failing test the run listed, not only the diagnosed ones, and
  runs the full suite as soon as any of them passes.
- **The record.** An acceptance test's criterion gets an `attributable`
  deferral, so the batch reports it unverified. Every parked test gets a
  `defects` row with severity `parked_at_hitl_cap`. The park is logged as a
  banner, emitted as a `blocker_parked` event, and kept in
  `loop_counter["parked_blockers"]`.
- **Staying parked.** `acceptance_node` regenerates unverified scenarios on
  every entry, which would drop the marker and start another inner repair loop.
  So a park that includes an acceptance test also spends the batch's
  `acceptance.max_repair_rounds_per_batch`; on re-entry the existing
  `_park_over_cap` path quarantines whatever is still attributable and seals.
- **Caps keep their meaning.** No counter is reset by a park. The class budget
  is refunded by the existing progress rule when the parked blocker is gone
  and a new one appears. Once the session cap is spent, each later blocker is
  parked on its first escalation rather than retried.

### Step 2 — Give the repair model a `run_tests` tool (shipped)

One execution tool in repair's existing in-round tool loop
(`_dispatch_tools_as_dsl`); the mechanics live in `harness/test_experiment.py`.

- **What it runs.** The build command itself with the model's selectors
  appended, in the same sandbox, so the environment is the one the judging
  compile will use. Offered only when that is possible: native tool mode, a
  pytest build whose last shell step is pytest, no positional path arguments.
  Otherwise the tool is withheld rather than offered and refused.
- **Two forms, told apart by the rest of the turn.** On its own, `run_tests`
  runs against the workspace: an *observation*. Alongside edit calls it is a
  *trial*: the edits are applied, the selectors run, and every touched file is
  put back to its exact prior bytes.
- **Trials are in place, not in a copy.** Lumina is not a git repository, so
  the worktree mechanism `speculative.py` uses is unavailable, and an in-place
  trial sees the real paths and dependencies. The prior bytes are journalled
  outside the workspace first; `compiler_node` restores from the journal on
  entry, so a process killed mid-trial cannot leave trial edits to be judged.
- **A passing trial is the answer.** When every edit applied, every selected
  test passed and no test file was edited, the loop stops and that turn's
  edits go through repair's normal apply — tamper guard, screens and
  bookkeeping included. The model is not asked to emit them twice.
- **A failing trial is not a repair round.** It is fed back inside the same
  dispatch chain. The escape ladder and the no-progress counters see only what
  the iteration finally applies. This is the inner generate → run → revise
  loop the outer cycle was standing in for.
- **Trials and tests.** A trial may include an edit to a test. As first
  shipped such an edit was never kept, and a passing test-only trial was
  recorded as evidence for a later `declare_unsatisfiable_test`. Step 4
  replaced both: a passing trial that edits a test is accepted like any other,
  and its test edit then goes through the test-edit review in repair's apply.
  Passing never approves it — a test rewritten to pass always passes.
- **Bounds.** `repair.run_tests_max_per_round` sandbox runs per repair
  iteration, shared across the iteration's dispatches; every tool turn also
  counts against `llm_dispatch.patching_read_file_cap`. Out of runs, a turn
  that carries edits is taken as the answer, so the budget never costs the
  model its work.

### Step 3 — Make the unit tier characterization tests (shipped)

A unit test is anchored on the code. `harness/unit_birth.py` makes the tier
behave that way, in batch-mode builds with `acceptance.enabled`.

- **Order.** `test_generation_node` is still reached straight after patching,
  and now defers: nothing generated, no iteration charged. The batch compiles
  and runs its acceptance tests. When acceptance has nothing more to ask of
  repair — passed, or parked what it could not pass — the router sends the
  batch to generate its unit tier, which then rejoins the chain at lintgate →
  compile. Acceptance is not re-run on that second pass if the tier was born
  green and no repair has run since; re-running would regenerate every
  unverified scenario and could restart a repair loop on a criterion Step 1
  had just parked.
- **Blame at birth.** A freshly generated unit test that fails is the suspect.
  Its file goes back to its author once, through the [[ADR-0001]]
  regeneration node (already anchored on the code contract), with the failing
  node ids and the actual result. What still fails is quarantined with the
  `teane-quarantine` marker and a `defects` row. None of it reaches repair.
- **Unless it exposed a crash.** A programming error raised from a
  *production* frame (`NameError`, `UnboundLocalError`, `AttributeError`,
  `TypeError`, `ImportError`, `ModuleNotFoundError`, `SyntaxError`,
  `IndentationError`, `RecursionError`, `NotImplementedError`), or a 5xx in
  the assertion, is the code's fault whatever the test expected, and goes to
  repair as before. The list is narrow on purpose: `ValueError`, `KeyError`
  and HTTP errors are things code raises deliberately. The same exception
  raised in the *test's* frame is the test's fault.
- **The author is told.** The generation prompt says the code has passed
  acceptance and expected values are to be read off the source.
  `spec_consistency_review` is skipped in this mode: it exists because a false
  expectation could not be fixed once the build was red, which is no longer
  true, and it would pull tests toward the specification and away from the
  code they describe.
- **Property tier off.** `test_generation.property_based_tests` is `false` in
  the shipped config again. [[ADR-0003]] required that until its
  false-positive rate was measured; it never was, and the config had drifted.
- **Bounds.** `birth_max_regen_files` files per birth get the second chance.
  More than `birth_max_suspect_tests` suspects at one birth is treated as a
  broken generation or environment, and the gate stands down.
- **Not covered.** Outside batch mode, or without an acceptance tier, nothing
  changes: there is no independent oracle ahead of the unit tests. The birth
  rule is Python-only; a JavaScript unit tier is deferred the same way but its
  failures still go to repair. A test from an *earlier* batch that fails now
  is a regression, not a birth, and is left alone.

### Step 4 — One agent, with authority over test and code (shipped)

Repair may edit a test as well as the code. `harness/test_edit_review.py`
judges each such edit before it is applied; `_review_test_edits` in
`repair_node` calls it at the two places the tamper guard used to stand.

- **Mechanical gates, no model.** An edit may not delete or move a test file,
  remove a test, reduce any one test's assertions or the file's total, drop a
  `@verifies:` marker or leave fewer `@tests:` markers, add a skip / xfail /
  quarantine / `.only` marker, add a pytest hook, add to `collect_ignore`,
  add a deselecting option or change a `pytest.ini` discovery key, or
  introduce an assertion that is always true. Python is checked per test
  function by AST; JavaScript and TypeScript by file-level counts. Every rule
  is one-directional: a test getting stronger passes.
- **Evidence outranks the judge.** When a test's own failing output proves the
  application is at fault — the framework's default 404 body, a 2xx where a
  4xx was asserted, a 500 — no edit to that test is entertained, and a judge's
  "edit the test" does not make it the round's target. This is the one screen
  from the deleted ladder that was kept, in a new role: there it vetoed an
  escape, here it refuses an edit. lumina run 11 is why.
- **One independent question.** A separate dispatch on the code-reviewer role
  sees only the diff and, for a test marked `@verifies:`, the criterion's
  text — none of the repair conversation. *After the edit, is the test still
  a real check?* For an acceptance test: does it still verify that criterion
  as written. For a unit test: does it still check the same behaviour at
  least as specifically. It is told to reject when it cannot tell.
- **Fails closed.** A rejection, a file the reply does not name, a reply that
  will not parse and a dispatch that fails are all refusals. A refused edit
  comes back to the model as a failed patch that says why.
- **Writes nothing.** To see the file as it would land, the review applies the
  edit under the journalled snapshot Step 2's trials use and puts it back.
  Only repair's real apply writes.
- **Still exempt.** A test file that does not parse or does not collect, and
  the harness's own generated acceptance `conftest.py`. These were the tamper
  guard's carve-outs and the argument for each is unchanged.
- **Allowed is not directed.** The harness orders repair at a test — in
  MUST-MODIFY or the PERSISTENT BLOCKER directive — only when the file is
  exempt, when triage has positively identified a test-authoring defect in
  it, when the judge asks for that test to be edited, or when the judge's
  `wrong_test` names a test on one side of a proved contradiction. A test the
  judge merely names as where the failure surfaces is never mandated: an
  assertion failure is *reported* at the assertion line, so the judge names
  it on nearly every round. Its prompt no longer forbids recommending a test
  edit; it forbids recommending a *weakening*.
- **A proved contradiction has a way forward again, and an end.** The judge's
  `wrong_test` ruling makes that test the round's target, ahead of any
  implementation pointer. The proof is retired at the first compile that
  shows neither side's failures.

**What was deleted.** At the maintainer's direction, everything that existed
because repair could not edit a test:

- the tamper guard (`_reject_test_patch_blocks`) and its feedback text;
- the escape ladder: the `PROTECTED TEST LOCATION` banners, the
  `UNSATISFIABLE_TEST` offer and its floor, the model's declaration and the
  `declare_unsatisfiable_test` tool, the declined-offer floor that forced the
  escape, and the production-fault evidence veto with its sticky memory;
- the router's diversions to a separate test author (declared, contradictory,
  suite-order-polluted, judge-recommended), `route_after_unsatisfiable`, the
  un-runnable-test quarantine route, the adjudicated-contradiction early
  return, and `test_regeneration_node` as a graph node;
- the contradiction latch and suite-pollution record, whose only reader was
  that router;
- regeneration's "specification is authoritative" mode and its
  proof-sanctioned removals, and the AST prover functions that fed them;
- the HITL triggers `unsatisfiable_test` and `unauthorable_test_blocker`;
- config keys `node_throttle.max_unsat_offers_before_forcing`,
  `repair.sticky_production_fault_evidence`, and `test_regeneration.enabled`
  / `.max_attempts_per_test` / `.tier_b_auto`.

About 3,500 lines of harness code, some 2,500 of them in `graph.py`, and
about 4,600 lines of tests that exercised them.

**What was kept, and why.** `test_regeneration_node` survives as a function:
the triage gate and the birth gate call it at generation time, which is
authorship, not repair. The windowing of failing test files and the
production-first ordering of the repair prompt survive as cost policy; their
original justification ("repair cannot edit them") is gone and their comments
say so. `find_contradictions` survives as the single-file form of the
contradiction check the generation gate still uses.

**A review of the first cut found ten defects, all fixed before commit.**
Eight came from one cause: deleting the guard and the ladder also deleted
protections and state resets that happened to live inside them — the filter
that kept test lines out of the persistence directive, the consumer of the
judge's `wrong_test`, the production-fault screen, the only place a proved
contradiction was ever cleared. The other two were holes in the new gates
(assertions in helpers; `collect_ignore`), plus a crash path in which the
review adopted a killed trial's edits as its baseline. The lesson for the
next deletion of this size: list what each deleted block *enforced*, not
only what called it.

**Two things changed that were not asked for,** both forced by removing the
branch they sat in:

- The asserted-correct and truncated-round detectors lived inside the
  escape-offer branch, so they ran only on rounds where an offer was made,
  while the zero-patch tripwire read their flags every round. They now run
  every round. A round that hit the output cap is no longer counted as a
  refusal on any round, not only on offer rounds.
- Regeneration's spec-authoritative mode was switched on by a substring match
  for `"spec"` in the reason. With only the generation-time gates left as
  callers that was a hazard — a failure message containing "inspect" would
  have told the author to distrust the code it was asked to describe — so the
  mode was removed rather than left unreachable.

### Config (Step 1; all config-driven per no-hardcoded-caps)

| Key | Default | Meaning |
|---|---|---|
| `hitl.park_blocker_on_cap` | `true` | Park instead of terminating. `false` restores the old behaviour exactly. |
| `hitl.max_parked_blockers` | `12` | Parks allowed per session, clamped [0, 200]. `0` also disables parking. |
| `hitl.max_parked_causes_per_blocker` | `8` | Most distinct failure causes one park may carry, clamped [1, 200]. Tests failing with the same normalised message count once (run 01a226da: 23 tests, one `UNAUTHORIZED` cause, refused under the old test count). |
| `hitl.max_parked_tests_per_blocker` | `60` | Sanity ceiling on tests one park may quarantine, clamped [1, 500]. Was `12` and was the only bound. |

### Config (Step 2)

| Key | Default | Meaning |
|---|---|---|
| `repair.run_tests_tool` | `true` | Offer the tool. `false` restores the edit-and-read-only surface exactly. |
| `repair.run_tests_max_per_round` | `4` | Sandbox runs per repair iteration, clamped [0, 20]. `0` also withholds the tool. |
| `repair.run_tests_max_selectors` | `10` | Selectors per call, clamped [1, 50]. |
| `repair.run_tests_timeout_seconds` | `120` | Sandbox timeout for one run, clamped [10, 1800]. |
| `repair.run_tests_max_output_chars` | `6000` | Failure output returned to the model, clamped [500, 40000]. |
| `repair.run_tests_trial_edits` | `true` | Allow the trial form. `false` leaves observation only. |
| `repair.run_tests_accept_passing_trial` | `true` | A passing trial ends the loop with its edits. `false` makes the model re-emit them. |

### Config (Step 3)

| Key | Default | Meaning |
|---|---|---|
| `test_generation.characterization_unit_tier` | `true` | Generate the unit tier after acceptance and apply the birth rule. `false` restores the previous order and blame rule exactly. |
| `test_generation.birth_max_regen_files` | `3` | Test files handed back to the author per birth, clamped [0, 50]. `0` quarantines without a second chance. |
| `test_generation.birth_max_suspect_tests` | `25` | More suspects than this and the gate stands down, clamped [1, 500]. |
| `test_generation.property_based_tests` | `false` | Was `true` in the shipped config, against [[ADR-0003]]. |

### Addendum to Step 3: the acceptance birth check

Step 3 gave UNIT tests a birth gate. Acceptance tests — the ones that gate
story completion — had none: the generator writes one JSON blob and never
runs it. `harness/acceptance_birth.py` is the narrow version, run by
`acceptance_node` right after the first run of freshly generated scenarios.

An acceptance test failing at birth is NOT presumed wrong (it is anchored on
the spec; the code may be behind). A failure is a *birth defect* only on
evidence in the failure itself: the classifier's `test-bug`; a `client.seed`
rejection (its message names the schema that really exists); a call to a
method the harness's own client lacks; or a 401/403 expected from the
authenticated client without `client.anonymous()`. Each is regenerated once
with the failure recorded as scenario feedback, then the suite is re-run.
Every ordinary assertion mismatch stays with repair.

| Key | Default | Meaning |
|---|---|---|
| `acceptance.birth_check_rounds` | `1` | Regeneration rounds per pass, clamped [0, 3]. `0` disables. |
| `acceptance.birth_check_max_criteria` | `12` | Defective scenarios one round regenerates, clamped [1, 200]; the rest are logged as skipped. |

Cost: one generation dispatch per affected story plus one sandbox run per
round, only on passes that contain a defect. Report: the
`acceptance_birth_check` event and the `[acceptance] birth check:` log line.

### Config (Step 4)

| Key | Default | Meaning |
|---|---|---|
| `repair.test_edit_max_files_per_round` | `3` | Test files one repair iteration may edit, clamped [1, 50]. The excess is refused. |
| `repair.test_edit_max_diff_chars` | `12000` | Largest per-file diff the reviewer is asked to judge, clamped [1000, 200000]. Larger is refused, not truncated. |

There is no key to turn the review off. With the guard deleted, "off" could
only mean applying test edits unreviewed or refusing them all with no exit.

## Options Considered

### Option A: Keep fixing the ladder

Each incident gets a targeted fix. This is what the last 92 commits did. The
fixes are individually sound and validated; the run results show no trend, and
the boundary between "blame the test" and "blame the code" keeps moving.

### Option B: Raise the caps

Buys more retries on the same blocker. `5bda93e` already did this once; run 6
then died on the larger number. It delays the termination without changing
what happens at it.

### Option C: Contain first, then change how blame is settled (this ADR)

Stop a single unfixable test from ending the run, then give the model the
means to settle blame by running things, then remove the tier and the split
that generate most of the false failures.

### Option D: Replace the pipeline with a general agent that has a shell

One agent, a sandbox shell, tests as feedback. This is what most current
coding agents do and it removes causes 1–3 at once. It also discards the
decomposition, traceability, gating and cost machinery that works, and leans
hardest on the tool-calling this model is weakest at.

### Option E: Drop in-build tests and rely on `teane test`

Removes the loop. It also returns to the state [[ADR-0006]] was written to
leave: behavioural defects found only after everything is built.

## Trade-off Analysis

Option A has had a fair trial and the trend is flat. B has been tried. E gives
up the acceptance tier, which found real defects in runs 16 and 20. D is the
cleanest end state but the largest bet on the weakest capability, and it is
all-or-nothing.

Option C reaches most of D's end state in steps that each stand alone. Step 1
changes no decision the loop makes; it only replaces "end the run" with "park
and continue" at a point where the loop has already given up. It cannot make a
run seal fewer stories than it does today, and `false` restores today's
behaviour byte for byte.

What Step 1 costs is honesty pressure. A story can now seal `done` over a
quarantined test. [[ADR-0006]] already accepts that for acceptance failures
over the repair cap; this widens it to the unit tier and to the HITL level.
The mitigation is the record — deferral, defect row, event, and a marker that
clears itself when the test passes — and the bound on how much may be parked.

The bound on a park is the judgment call. Too low and a real blocker spanning
several criteria terminates the run as before; too high and an application that
barely works is sealed around a wall of quarantined tests. It was first a count
of TESTS (12, from run 01a21db1, whose blockers held seven to nine). Run
01a226da showed that is the wrong unit: 23 tests failing with the same
`UNAUTHORIZED` body are one defect, and a count of tests refused them. The bound
is now the number of independent failure CAUSES (default 8), with a generous
ceiling on tests (60). It should still be revisited with data.

## Consequences

**Easier:**
- A run survives a test nobody can fix. The batch seals, later batches run.
- Every later step can be tried without a single bad test ending the trial.
- Post-mortems get a list of parked blockers instead of one termination line.

**Harder:**
- "Stories done" needs reading alongside "tests parked". The count can rise
  while quality does not.
- A quarantined unit test is not self-clearing. Only the acceptance path
  strips a marker on XPASS today.
- After the session cap is spent the harness parks on first escalation, which
  gives up on tests one more resume might have fixed.

**From the acceptance birth check:**
- A scenario broken in a way the failure itself proves is regenerated inside the
  pass instead of being dropped (`test-bug`) or deferred to a later batch.
- Cost is one generation dispatch per affected story plus one sandbox run per
  round, only on passes that contain a defect.
- It deliberately does not touch ordinary assertion mismatches. A test that
  asserts a wrong value for a reason the message cannot show still reaches
  repair.

**From Step 2:**
- The model can find out whether a fix works in about two seconds and one
  dispatch, instead of a full outer cycle and its ladder bookkeeping.
- A trial writes to the live workspace for the length of one sandbox run.
  The restore is in a `finally` and journalled, but it is a new way for the
  workspace to be wrong, and the only one that is silent if it fails.
- A weak tool caller has one more tool to misuse. The run budget and the loop
  cap bound the cost; nothing bounds a model that never calls it.
- A passing trial is accepted on the tests the *model* selected. A narrow
  selection can accept a fix that breaks something it did not name; the full
  build still runs afterwards and catches it one cycle later.

**From Step 3:**
- Repair stops receiving unit tests that were wrong when written, which
  [[ADR-0005]] measured as 77% of its calls.
- A characterization test pins what the code does, including a defect
  acceptance did not catch. When that defect is later found, the test has to
  be corrected along with the code — which Step 4 lets repair do, under
  review.
- The unit tier no longer checks the code against the specification at all.
  That job is acceptance's, and `teane test`'s. A criterion with no runnable
  acceptance scenario is now verified by nothing in-build.
- The first compile of a batch runs without that batch's unit tests, so a
  crash that only a unit test would reach is found one stage later.
- A quarantined unit test still does not clear itself (action item 5).

**From Step 4:**
- A wrong test is corrected by the agent that found it, in the round it found
  it. The distraction streak, offer, three declines, forced escape, router
  hop and regeneration are gone, and with them every decision about blame
  that was taken from failure text.
- **The reward-hack defence is weaker, on purpose.** [[ADR-0001]]'s
  prohibition was absolute. What replaces it is four mechanical checks and a
  model's opinion, and that model is the same family as the author unless
  `code_reviewer_*` is routed elsewhere. A reviewer that is lenient about a
  wrong-but-specific assertion lets a story go green over a rewritten test,
  and nothing in-build notices. `teane test` is the only backstop, so its
  result matters more than it did.
- **There is no fallback.** If the review misbehaves on the first live run,
  the old path cannot be switched back on; it has to be recovered from git
  (the last commit with it is `1e5d1f6`).
- A reviewer dispatch is added to every repair iteration that edits a test.
- The mechanical gates are strict in one way that will sometimes be wrong: a
  test with a genuinely impossible extra assertion cannot have it removed,
  only corrected. Such a test ends in Step 1's park.

**Not covered by Step 1:**
- JavaScript tests. Only pytest node ids are parked; a failing vitest suite
  still terminates the run.
- A build that does not compile or collect. There is nothing to quarantine.
- Blame attribution itself. Every mechanism that decides test-versus-code is
  untouched; Step 1 only bounds what a wrong decision can cost.

## Live result: run 01a226da (2026-11-29)

The first run with all four steps. Clean greenfield build, specs regenerated,
$12 cap, started 15:59 IST, exit 1 after 80 minutes.

**Outcome:** 3 of 16 stories `done`, 5 in progress, 8 never attempted. The three
sealed stories verified 4 of their 20 criteria. $3.86 of $12 spent; budget was
not the constraint. All four steps were live together, so the result cannot be
attributed to one.

**What each step did:**

- *Step 1 (park)* fired once in the first batch (one test parked, the batch
  sealed) and refused once in the second: 23 failing tests exceeded
  `max_parked_tests_per_blocker` (12), and the run terminated with eight stories
  untouched.
- *Step 2 (`run_tests`)* was used once in the whole run, as an observation. No
  trial.
- *Step 3 (unit tier)* deferred until after acceptance as designed. The first
  batch's unit tier then failed with a collection error at birth and went to
  repair; no birth-gate event was logged. Not investigated.
- *Step 4 (test-edit review)* produced no events. Repair never proposed a test
  edit although the defect was on the test side.

**What actually stopped it** was three defects around the steps, not in them:

1. **The generated acceptance suite had no authentication contract.** The spec
   requires a bearer token on every endpoint and the app implemented it. The
   conftest provisioned none, and each scenario invented its own credential —
   an environment lookup with a `test-token` fallback, a hard-coded
   `Bearer test-token`, or nothing. Twenty-three tests failed with
   `{"error":{"code":"UNAUTHORIZED"}}`. Repair, unable to touch the tests'
   side, bent production toward a credential that matched none of them (a
   hard-coded fallback token in `security.py`).
2. **`all_allowlist_rejected` fired on rounds with no allowlist rejection.**
   The check was `len(allowlist_rejections) == non_successes`; a round whose
   every patch was a resume-safe no-op has both at zero. Thirteen trips charged
   the wrong class and told the model its paths were outside the layout. This
   predates ADR-0010 (July).
3. **The park counted tests, not causes** (above).

**Fixed in `a7f890a` and `9bcf2d8`:**

- The acceptance conftest now owns the credential: it sets the app's token
  environment variable before the app is imported, the `client` carries the
  header on every request, and `client.anonymous()` is the same app with none
  ([[ADR-0006]] addendum). The scenario prompt says so, and validation drops a
  scenario that writes its own literal credential and expects success.
- One helper, `_round_all_rejected_by_allowlist`, requires at least one real
  allowlist rejection. No-op rounds now end as `zero_patch_loop`, the class
  that describes them. This is a relabel: the underlying loop (repair
  re-emitting an edit already on disk) is unchanged and still ends on its cap.
- The park bound is `hitl.max_parked_causes_per_blocker` (default 8) over
  normalised failure messages; `max_parked_tests_per_blocker` is a 60-test
  sanity ceiling.
- The acceptance birth check (Addendum to Step 3).

**Lesson.** Four steps were designed to change how the loop decides blame. The
run stopped on a fact about the test environment that no blame mechanism could
have known: who owns the credential. Mechanisms that bound a wrong answer are
worth having, but a deterministic fixture removed the failure class outright.

## Action Items

1. [x] **Step 1** — `harness/blocker_parking.py`, wired into `hitl_menu_loop`;
   three `hitl.*` keys registered and documented; tests in
   `tests/test_blocker_parking.py`.
2. [ ] **Validate Step 1 live** on a clean lumina build. Report stories sealed,
   blockers parked, and tests parked per blocker. The step has worked if the
   run ends on budget or completion rather than on a cap.
3. [ ] **Report parks at the end of a run** — a summary line and a field in
   the build record, so a sealed story's parked tests are one glance away.
4. [ ] **Second pass over parked tests** with whatever budget remains at the
   end of the run, with fresh context.
5. [ ] **Self-clear a quarantined unit test** on XPASS, as the acceptance path
   does.
6. [x] **Step 2** — `run_tests` in the repair tool surface. Built ahead of
   item 2 at the maintainer's direction; validate with it. From the live run,
   read per repair iteration: `test_experiment` events (how often the model
   reaches for the tool, trial vs observation), `accepted` trials (rounds the
   outer cycle did not have to spend), and whether repair dispatches per round
   fall from run 01a21db1's ~13.
   - [ ] If the model rarely calls it, the reminder is the lever, not the cap.
   - [ ] If it burns runs on malformed selectors, tighten the schema examples.
   - [ ] JavaScript test runs are not covered.
7. [x] **Step 3** — characterization unit tier; property tier off. From the
   live run, read `unit_birth_gate` events: suspects per birth, how many the
   one rewrite fixed, how many were quarantined, how many crashes went to
   repair, and whether the share of repair rounds whose blocker is a unit
   test falls.
   - [ ] If most suspects survive the rewrite, the author prompt is the lever.
   - [ ] If `stood_down` fires, look at the birth before raising the bound.
   - [ ] JavaScript birth rule (needs per-test outcomes from vitest/jest).
8. [x] **Step 4** — single-agent authority with a test-edit review, and the
   ladder machinery it replaces deleted. From the live run, read
   `test_edit_review` events: how often repair edits a test, the split of
   mechanical refusals / reviewer rejections / approvals, and — the number
   that decides whether this was right — how many approved edits `teane test`
   later contradicts.
   - [ ] Route `model_routing.code_reviewer_*` to a different model family
         if approved edits turn out wrong.
   - [ ] Report approved test edits in the end-of-run summary (with item 3).
   - [ ] Rename `repair.guarded_test_window_*`; nothing is guarded now.
9. [x] **Fix the three defects run 01a226da exposed** — acceptance credential
   contract, truthful allowlist trigger, cause-based park bound (`a7f890a`).
10. [x] **Acceptance birth check** (`9bcf2d8`).
11. [ ] **Validate the fixed build live** on a clean lumina build. Read stories
    sealed and criteria verified first; then `acceptance_birth_check` events
    (defects by kind, how many recovered), `blocker_parked` events (cause
    groups), and whether `zero_patch_loop` now names the no-op rounds.
12. [ ] **Investigate the unit tier's collection error at birth** seen in run
    01a226da's first batch (no `unit_birth_gate` event was logged).
13. [ ] **The no-op repair loop itself.** Relabelling the trigger did not change
    what repair does: re-emit an edit already on disk. If it recurs, that is the
    next defect, not the label.
