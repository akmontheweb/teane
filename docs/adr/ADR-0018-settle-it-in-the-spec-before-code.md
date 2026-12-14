# ADR-0018: Settle in the Specification What Repair Cannot Settle Later

**Status:** Accepted 2026-12-10. Implemented the same day; not yet proven by a live build.
**Date:** 2026-12-10
**Related:** [[ADR-0013]] (app conventions), [[ADR-0014]] (the frontend must build), [[ADR-0015]] (the harness owns the build), [[ADR-0017]] (check the spec first).

## Context

Repair rounds go on disagreements that were already in the documents, or on faults no story caused:

- The code is written from the architecture and the tests from the requirements. Where they differ in a path, a status, an error code or the type of a value, the test fails and no patch satisfies both. The architecture's names were compared with the requirements' (2026-12-09); shapes, statuses and values were not.
- The requirements instructions demanded performance, security and availability requirements whatever the product notes said. Each invented one is built and tested.
- What a test needs to drive the app (the database setting, the clock, the credential) was read back from the generated code and guessed when it was not there. The architect never saw the conventions the code writer was given.
- The first batch was the first time anything was installed, imported or bundled.

## Decision

1. **One API contract block.** SPEC_ARCHITECTURE.md carries one fenced JSON block (`harness/api_contract.py`): endpoints with types, statuses, error codes and an example. The code writer gets it with the architecture; the acceptance-test writer gets it whole. The requirements' criteria are checked against it before any code; the architecture rewrite closes what is missing, and what is left is written to `docs/API_CONTRACT_CHECK.md`. An example value of the wrong type is only reported: the one way a rewrite could satisfy it is by loosening the type, which is refused.
2. **Only what was asked.** The requirements instructions add no feature, protection or non-functional requirement the product notes do not call for, and say in one line what was left out. The review's rewrite is held to the same rule.
3. **Seams declared by the architect.** For a Python backend the architecture prompt states the factory, the clock module, the one settings class with `database_url`, the credential and the time-zone carrier, and the same values go in `test_seams`.
4. **An app before any story.** For a new build of the supported shape, the harness writes an empty application, installs, starts and builds it (`harness/app_shell.py`, `build.app_shell`). `main.py` and `App.tsx` count as unwritten until changed.

## Consequences

- The check is narrow on purpose. It reads `METHOD /path` requests in When steps, the first status and quoted codes of Then steps, and path and query values. Prose it cannot read, request bodies and response fields are not compared.
- A review before commit found the first version counted sentences, so a rewrite that added the whole contract looked worse and was refused. It now counts each unmet endpoint, status, code and parameter.
- A difference left over does not stop the build; it is a warning and a report.
- The first live run (lumina 01a2682c) failed two screen tests on a difference the check could not see: STORY-001 said the upcoming endpoint returns `today`, STORY-002 `groups` with "This Week" starting today, and the architecture gave both lists without saying whether today's people are in both. The code left them out of `groups`; the tests expected them there. The check now compares the response keys the stories name with the contract's body, and requires `notes` on a body of several lists. It still does not compare field types or values inside a body.
- The block is the design of a new build. A later `teane patch` retires it for the test writer rather than keeping it up to date: nothing compares field names, so a stale block could not be detected.
- A shell that does not build is reported and the build goes on: stopping would let a fault in the shell itself block every build.
- The shell does not prevent faults in files a story writes. The four repair rounds of run 01a25661 were on a stylesheet the model wrote; an empty app would not have prevented them.
- A model that misreads the contract format produces an unreadable block, which is reported and rewritten once like any other difference.

## Not done

- A table mapping each product-specification statement to a criterion (coverage). Proposed, not requested.
- Harness discovery still reads the seams from the code; the declared `test_seams` are for the writers.

## Addendum 2026-12-13: what the review found dropped is checked after its rewrite

The review lists what the specification dropped from the product notes and its rewrite is told to restore it. Nothing read the result. On lumina run 01a26e6a the review listed 15 items and whether the rewrite restored them was found only by reading the document.

- After the rewrite the reviewer model reads the document against the list (`harness/spec_dropped.py`). What is still missing goes back once (`node_throttle.spec_dropped_restore_passes`), and what is missing after that is recorded in the review file. It never stops a build.
- **The product notes are the standard, not the review's item.** The reviewer asks for more than the notes say (a round-trip test, a mechanism, a channel they do not name). A first version that judged by the item's wording flagged 12 of 15 on a document that already stated them, and the rewrite added those extras. The check now quotes the notes' words before judging.
- **A story's own sentence, a heading and the traceability table state nothing**; what a user sees happen needs a criterion for each case the notes name.

Measured on a copy of that run's specification: nothing flagged three times out of three; with three requirements deliberately cut, the greeting template and the weekday countdown were caught three times of three and the age-group filter twice. It is a model's judgment: it can miss a drop, and the restoring rewrite can still take in some of the item's extra wording. No build has run with it.

## Addendum 2026-12-13: file paths are settled with the specifications

Lumina run 01a26f1a was stopped before any code. The requirements placed the import endpoint in `server/app/api/import.py`, which Python cannot import, and the architecture copied it into the file plan. The same run placed logging in `server/app/core/logging.py` (requirements) and `server/app/observability.py` (architecture, which the harness asks for).

- `harness/spec_paths.py` reads both documents. A planned Python file no `import` can name is renamed everywhere it is named. A story's `Module placement` then names only files of the architecture's inventory.
- **The requirements follow the architecture**, not the reverse: the inventory is what the build follows, and it holds the files the harness itself requires. A rewrite asking the architecture to take the requirements' paths could undo those.
- No model is asked, so it costs nothing and cannot be refused. Both writers are also told the rules, so there is usually nothing to do.
- A path already on disk is never renamed, and once there is source the placements are left as they are.

Not covered: other languages' naming rules, and a story whose placement is removed gets no replacement path when the plan has no file of that name (`core/logging.py` does not become `observability.py`); the architecture, which the code writer also reads, says where the job lives. Tried on copies of that run's documents and through `teane build` with the model calls stubbed; no build has run with it.
