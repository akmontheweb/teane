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
- The block is the design of a new build. A later `teane patch` retires it for the test writer rather than keeping it up to date: nothing compares field names, so a stale block could not be detected.
- A shell that does not build is reported and the build goes on: stopping would let a fault in the shell itself block every build.
- The shell does not prevent faults in files a story writes. The four repair rounds of run 01a25661 were on a stylesheet the model wrote; an empty app would not have prevented them.
- A model that misreads the contract format produces an unreadable block, which is reported and rewritten once like any other difference.

## Not done

- A table mapping each product-specification statement to a criterion (coverage). Proposed, not requested.
- Harness discovery still reads the seams from the code; the declared `test_seams` are for the writers.
