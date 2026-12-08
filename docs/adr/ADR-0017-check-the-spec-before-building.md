# ADR-0017: The Specification Is Checked Before Anything Is Built From It

**Status:** Accepted 2026-12-04. Implemented the same day; not yet proven by a live build.
**Date:** 2026-12-04
**Related:** [[ADR-0004]] (policy copies), [[ADR-0006]] (in-build acceptance), [[ADR-0007]] (quality review), [[ADR-0016]] (screen criteria).

## Context

The generated specification is what the build is held to. lumina's contained criteria no code could satisfy:

- "Days remaining sort handles year rollover" says today is 31 December and expects 1 January to sort before 31 December. 31 December is today.
- "Filter by named age bucket" expects a contact born in 2010 to be in the 18-30 group on 15 July 2026. They are 16, turning 17.
- The data model gives the timezone a default of `UTC`; a product decision says a request with no header and no saved timezone is rejected and the API never silently uses UTC.

The architecture review and the quality review read stories for craft and wording. Neither works an example through. A build that meets such a criterion spends repair rounds on it and ends partial. Some criteria also cannot be checked by any build (a usability study with five people).

## Decision

After the requirements are written (or loaded with `--reuse-specs`) and before architecture, `harness/spec_check.py`:

1. **Finds.** Every criterion is worked through against the shared rules, and one call reads the statements (shared rules and story text, without the criteria) for contradictions. A value an example does not mention is open, not empty.
2. **Confirms.** A finding must quote the specification and the quotes must be there. A second call, not told the first conclusion, must reach the same one. A correction is confirmed by the same blind question as the original. Anything in doubt is dropped.
3. **Resolves.**
   - A wrong expected result: the Then-clauses are corrected. Given and When may not change, and the criterion may not expect less (`spec_criteria.correction_refusal`).
   - A contradiction between statements: a decision is added to the assumptions (`ASM-NNN`). The statements are not edited. Precedence: product specification, project-wide rules, data model, the more conservative reading.
   - Unverifiable in a build: listed in a `Checked by hand` table in the specification, only for `human-participants`, `other-platform`, `specific-hardware`, `external-service` or `delivery-process`. A particular date or time zone is not a reason.
   - No acceptable resolution: listed in the same table as `open-contradiction`.

The product specification is never edited. `docs/SPEC_CHECK.md` records every finding, including those dropped.

A criterion in the table is still part of the requirements and is still implemented. It gets no acceptance scenario, screen test or repair, and is not counted as a gap. `acceptance_criteria.manual` mirrors the table (the specification is the source, as in FR-099). The run lists these at the end. Only an `open-contradiction` makes it partial: the other kinds can never be passed by a build.

With `--reuse-specs` wrong results are still corrected and hand-check marks still applied, since neither changes the design; contradictions between statements are reported and left.

## First run on lumina's specification

On a copy, 77 criteria, $0.45, 16 minutes. It corrected the two impossible examples above and found a contradiction not noticed before (`GET /birthdays/upcoming?days=0` returns today's cards; `days` is limited to 1-365). It did not confirm the timezone default as a contradiction: an implementation can satisfy both statements. It also showed three faults, since fixed:

- A criterion whose example did not mention a phone number or email, and expected the quick actions to show, was "corrected" to expect none, inverting what it tested.
- The rules pass listed pairs it judged consistent. They filled the 30-finding cap and left two unverifiable criteria unconfirmed.
- Only one decision was tried for the real contradiction.

A second run ($0.34) corrected the same two examples and changed nothing else, and showed two more, also fixed: the contradictions call spent its whole output budget reasoning and returned nothing (about seven minutes, then an answer in seconds without reasoning), and the second reader of "unverifiable" was not told the reasons, so the performance criterion on named hardware stayed in the build. The contradictions call is not repeatable: the `days=0` conflict was found in one run and not the other.

## Also fixed here

The test writers' "shared rules" were the text above the first epic, feature or story heading. A specification that opens with its epic gave them the document title and nothing else (230 characters on lumina). They now get everything that is not a story body, without the traceability matrix, and the assumptions survive any cut. Without this a recorded decision would not reach them.

## Trade-offs

- A model judges the specification. Two independent readings and quote checking reduce false alarms but do not remove them; `docs/SPEC_CHECK.md` and `spec_check.mode: report` are how it is audited.
- The check can miss a contradiction; nothing here proves the specification consistent.
- A correction may not change the Given. Where nothing in the example matches the rule (lumina's age filter: neither contact is 18-30), the corrected criterion expects nothing to be returned, and an implementation that returns nothing passes it.
- A wrongly accepted hand-check mark removes a criterion from the build. The reasons are a closed list and the run prints every one.
- Extra model calls once per changed specification.

## Not done

Screen tests cannot yet set the date the application sees, and the specification writer is not told these rules in advance.

## Amendment (2026-12-08): lumina 01a255c8

The first fresh-spec build with the check showed three faults, now fixed.

- **No prompt-cache discount.** Every call put the shared rules and the product specification inside its one user message, after text that differs per call, and the calls started together. All six read 0 cached tokens. Now every call starts with the same system message holding the rules and the product specification, and the first reading runs alone for up to `spec_check.cache_warmup_seconds` (default 10) before the rest start. The calls declare that only the system message is shared (`Gateway.dispatch(stable_messages=1)`), so the gateway's drift check no longer reports each new question as a cache leak.
- **The rules reading looped and lost everything.** Its row format had a `contradiction: true|false` field, so the model listed agreeing pairs too, then repeated them: 208 rows, 23 distinct pairs, 203 marked false, until the output limit cut the reply mid-string and none of it parsed. Now it asks only for contradictions, with no field for an agreeing pair, states a limit (`max_findings` rows, most certain first) and says an empty list is the expected answer. A reply that still does not parse keeps its complete rows, and the report is stamped incomplete so the next run repeats the reading. There is no streaming, so the call cannot be stopped early; the limit in the prompt is what bounds it.
- **A correction changed what two examples test.** "Missing contact returns not found" used the id `missing-999` where ids are UUIDs. The check found the example wrong and corrected the expected result to the malformed-id error, so the example now tested a malformed id and nothing tested a missing record. The fault was in the input. A finding now says where its fault is (`result` or `input`); the second reading decides. An input fault is corrected by changing only the values in the Given and When lines, keeping their wording and every Then line (`spec_criteria.input_correction_refusal`). Either correction is accepted only when a blind reading finds it follows the rules and still tests its title; a result correction that no longer tests its title is redone as an input correction.
