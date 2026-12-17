# ADR-0024: Keep the Fixes a Build Proved, Not Guesses About Why It Failed

**Status:** Implemented 2026-12-16 on the author's instruction. Not proven by a live build.
**Date:** 2026-12-16
**Related:** [[ADR-0010]] (parking), [[ADR-0023]] (the repair episode)

## Context

Teane had a "learning loop": when a run failed, a cheap model wrote one line about why, kept as a `[learned-rule]` in the workspace's memory file. Of 22 such lines for lumina, most were general ("run the full test suite before completing the task") and all were guesses, made at the moment least was known. Since the planner that read them was removed (ADR-0020), no build read them at all.

What does repeat is the errors. Of 1,896 repair prompts of 18 logged runs, 536 (28 %) held an error that an earlier run had already worked on, after leaving out errors that say too little to be recognised. Each time repair began from nothing.

## Decision

`harness/learned_fixes.py`, one SQLite file (`~/.harness/learned_fixes.db`) outside any workspace, so it outlives a fresh build.

1. **A fix is kept when a build proved it.** While a build fails, a ledger under `loop_counter["learned_fixes"]` notes for each error which edits landed since it was last seen. Once it is gone and the build goes green, those edits are its fix, stored with the rounds and cost it took. An error that comes back loses its fix. One that disappeared behind a new error that stops the build from being looked at (a broken import), or in a build that stopped before its tests ran, is not gone yet. One whose static check gave up on it (`compiler.static_finding_repair_rounds`) was not fixed and is dropped.
   Only the check that found an error can say it is gone. What acceptance found is settled when the batch is sealed, and dropped if its criterion was set aside; a security finding when the scan next passes and that scanner ran, unless the change only told the scanner to look away; a deployment failure when a deployment succeeds. The builds in between say nothing about it, so every change made until the next green build belongs to its fix.
2. **The same error is recognised by what does not vary.** The exception and its text, with ids, paths and numbers left out and the harness's own wording removed; for a failed request, the status wanted and got and the error code. One that says too little (`assert 3 == 2`, an empty list, a 500) has no name and is neither stored nor looked up: its fix would be shown for unrelated failures.
3. **Repair is shown the earlier fix** for an error on its first round, at most `max_hints` a round, this application's own first. It is offered as a hint, which the code overrules. If edits landed and the error is still there, the hint missed; after `drop_after_misses` more misses than successes it is not shown again. No hint is shown twice for one failure.
4. **Repeats are reported.** Every named error is counted per run, fixed or not. At the end of a run, those of its errors that came up in `report_after_runs` or more runs are listed; `teane learned` lists them all. A person decides what becomes a check or standard guidance, since that changes every application.
5. **The post-mortem notes are deleted**, with their model call and the `post_mortem` section.

## Consequences

- No model call is added. A hint adds at most `max_hints` x `max_change_chars` characters, at the end of the prompt, so the cached start is unchanged.
- The store holds code of every application teane builds on this machine, and shows one application's change while repairing another. Secrets are redacted before storing. Where applications must not see each other's code, give each its own `learned_fixes.path` or switch it off.
- An edit round often fixes several things, so a stored change can hold more than the fix.
- A hint is credited when the error went away after it was shown, whether or not it was followed.
- Errors without a name, over a third of those in the logs, are not learned from.
