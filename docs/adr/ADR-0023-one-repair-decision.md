# ADR-0023: One Repair Decision Instead of a Guard per Incident

**Status:** Implemented 2026-12-15 on the author's instruction ("make this suggested change now"). Not proven by a build.
**Date:** 2026-12-15
**Related:** [[ADR-0005]] (reflection judge), [[ADR-0010]] (parking, `run_tests`), [[ADR-0022]] (points 2, 4 and 5 are replaced here)

## Context

Almost every run that went wrong in repair left a counter behind: no-progress rounds, distraction rounds, low-signal rounds, patcher-blocked rounds, zero-patch rounds, cheap shots, same-failure rounds, stuck files, stuck-file recoveries. Each had its own limit, its own reset sites, and its own copy in the function that names why a run stopped. Headless resumes had six more limits.

They worked against each other. On run 01a27566 the distraction gate stopped the loop after three rounds, before the fourth attempt that would have asked for thinking, and the resume then cleared the count. The label was worked out from a copy of the router's conditions and was wrong for 6 of 10 stops of one session. And what stopped a run was often the judge's opinion, from a model that had guessed.

## Decision

1. **One history, one decision.** `harness/repair_control.py` keeps a small history per failure episode (`loop_counter["repair_history"]`) and `decide()` answers: another round (ordinary, a file whole, thinking) or stop, and why. The router, the stop's label and `repair_node` all ask it. The module is pure.
2. **Progress is measured on the build.** A rebuild made progress when a failure is gone for the first time, or fewer are left than ever before. A failure that went, came back and went again is not progress. Rebuilds are counted, not rounds: the type checker can ask for rounds of its own in between, one per rebuild once the build is not moving. An error in code is the same one by file, code and message; in a test, by its line, since the assertion stays put while the value it got changes.
   One fault can hide the rest (a module that does not import shows one error in place of forty failing tests). When everything failing gives way to fewer, other failures, the tally so far is set aside, and taken up again if any of the old ones show: they were hidden, not fixed.
3. **The steps come in order.** Ordinary; a file whole, once, when edits to it miss `stuck_target_limit` times; thinking after `repair_thinking_after_rounds` rebuilds without progress, or rounds that changed nothing, or when a file keeps returning to earlier content; stop after `max_patch_repair_iterations` rebuilds without progress, `max_outside_allowlist_rounds` rounds of edits outside the layout, or, however much seemed to move, once that many rounds times `total_hard_cap_multiplier`, in all, brought no new low. That last count is not started over by a new low, or failures that keep changing could go on for ever.
4. **The judge advises.** `harness/repair_opinion.py` asks a cheap model for the cause and the fix once a rebuild made no progress, and shows the answer to repair as advice that the code overrules. It gives no verdict and stops nothing.
5. **An episode ends** with a green build, a landed review patch, a sealed or parked batch, or a resume.
6. **Headless, a stopped repair is not resumed.** It had every step, so its failing tests are parked, or the run is suspended with the work kept. Other stops are resumed up to `hitl.auto_resume_cap`, but not twice at the same failures (or, with none to compare, the same kind of stop in the same batch).

## What the old guards were for

`tests/test_repair_control.py` plays the incidents as sequences of failing builds.

| Run | What happened | Now |
|---|---|---|
| cec4d124 | edits landed, the failure stayed, 19 resumes | stops after 5 rebuilds, no resume |
| 54f4eaf2 | 21 rounds changed nothing, each judged progress | same; the judge has no say |
| 083770ac | `pip` missing, 21 installs; two packages taking turns | stops as `same_missing_dep` |
| run 24 | two tests that want opposite things | returning failures are not progress |
| lumina run 6 | one file went round while others advanced | thinks; does not stop |
| 19b28eff, 6177bcec | edits to one file kept missing | whole file once, then thinking, then a named stop |
| 523e86a7, 7c30bce2 | long repairs that were converging | a new low resets the count |
| 22471c0c | every resume stopped again in 20 seconds | a resume begins a new episode |
| 01a27566 | 22 plain attempts at one import error | the third rebuild asks for thinking |

## Found in review

An independent review of the first version (`c6a6aba`) found what these rules now cover: a dependency lock that kept failing was read as the type checker's findings and never counted, so nothing but the budget ended the loop; one build that hid the failing tests made every later fix count as none; and a test that got another wrong value each round counted as progress. Also, a file repair had moved on from kept asking for thinking.

A second pass over failure handling, speed and coverage added: failures are counted from the list of failing tests (the diagnostics keep one per file and error type, so nine could count as one); a round for the type checker is an ordinary one, without thinking or a second opinion; a thinking call that fails for any reason is answered by the ordinary model; a second opinion that breaks is left out; the opinion ends with its episode.

## Consequences

- Removed settings: `node_throttle.max_consecutive_distraction_rounds`, `max_consecutive_low_signal_rounds`, `max_consecutive_patcher_blocked_rounds`, `generic_no_progress_limit`, `same_missing_dep_limit`; `hitl.auto_resume_cap_per_trigger`, `auto_resume_cap_per_blocker`, `auto_resume_class_cap_resets_on_progress`, `auto_resume_class_charged_to_first_owner`, `auto_resume_futile_cap`. A config that still has one is refused as having an unknown key.
- `stuck_target_limit` now defaults to 2 and means "ask for the file whole", not "stop". New: `max_outside_allowlist_rounds`.
- A run gives up on a stuck failure sooner than with resumes. Replayed over past session logs, no episode that went green had stalled more than 4 times in a row. The replay was approximate, and the next failures may differ.
- Acceptance tests run after a green build, which ends the episode. A failure only they show is bounded by `acceptance.max_repair_rounds_per_batch`, and does not reach the thinking step. It did not before either.
