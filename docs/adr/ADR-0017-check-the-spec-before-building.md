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

## Amendment (2026-12-08): lumina 01a25661

The second fresh-spec build, with the amendment above, showed four more faults in the check, now fixed.

- **Bulleted steps defeated the comparison.** The specification wrote every step as a list item (`- Given …`); the model's corrections and quotations left the bullets out. The refusal compared `- Then …` with `Then …` and refused 7 right input corrections as "changing the expected result", and the quotation check dropped a genuine finding (`birth_year=1815` against a rule allowing 1900 onwards) as "not in the specification". Steps are now compared without their list markers and bold markup (`spec_criteria._step_text`), quotations are found without line markers (`_flat`), and `rewrite` writes a correction in the old steps' list style.
- **A value the expected result repeats could not be corrected.** `Given a contact exists with id=bc2` … `Then the request is sent to DELETE /api/v1/birthdays/bc2`: an input correction had to keep every Then line, so the id could not change consistently. Now the Then lines must be exactly the old ones with each changed input value substituted wherever they repeat it (`_changed_values`, `_substitute`), and the correction prompt says so.
- **The rules reading listed pairs that agree.** With no field for an agreeing pair it still returned 32 rows, 26 of them pairs its own working said agree: the call has no reasoning channel, so it reasons in its rows. Each row now states what each statement requires for one input and ends with the model's own verdict (`both_can_hold`); rows it found consistent, or whose two requirements are the same, are dropped without a confirming call. Findings over `max_findings` are now reported as `over_limit` rather than under "Found and left unchanged".
- **The warm-up did not warm the cache.** Readings started 10 seconds after the first reading, which took three minutes, and all missed: the provider caches a prefix only once a request carrying it has finished. A one-line primer with the same system message is now sent first and the readings start when it has finished, or after `spec_check.cache_warmup_seconds` (default now 30). A failed primer does not make the check incomplete.

## Amendment (2026-12-08): review of the two amendments above

A review of the fixes above, run against lumina's data, found eight more faults, now fixed.

- **The row limit cut genuine contradictions.** The limit was applied before the rows the reading itself found consistent were dropped; with 26 such rows in 32, a genuine one at row 31 was lost and the report still said complete. The limit now counts only the rows left, and the genuine ones past it are reported as over the limit.
- **Findings over the limit were never looked at again.** They did not make the check incomplete, so an unchanged specification was skipped on every later run. Now they do, with a warning to raise `spec_check.max_findings`.
- **Open contradictions could vanish.** A row in the `Checked by hand` table was deleted whenever its story was read again, so a run whose first reading did not happen to raise it again lost it. A row now stays until a check settles it (corrected, decided, or dropped by a second reading) or its criterion is gone from its story.
- **Input corrections matched values by characters.** `1.5` → `2.5` was read as `1` → `2`, which refused a right correction and accepted "Then 1 record" → "Then 2 records"; times and short numbers did the same. Values are now whole tokens: a decimal, a time, an id, each segment of a path. A changed request method, two values merged into one, and a value changed in one step and kept in another are refused; a repeat of a changed value in the expected result must change the same way, except a number of one or two digits.
- **The second reading's verdicts were ignored without a `fault`.** The first reading's fault was used instead, which could rewrite the input to fit a wrong expected result. The fault now follows the two verdicts when it is not named.
- **A quotation of just the faulty value was dropped.** `bc2` is shorter than the eight characters a quotation of the specification needs; a quotation from the criterion itself now needs three.
- **A retry that succeeded still made the check incomplete.** The readings that find candidates already record what they leave unread; their failed calls no longer count, so only a failed confirming call does.
- **A slow primer held up the check.** It was awaited after the readings; it is now cancelled once they are done, and on any failure.


## Amendment (2026-12-09): review of cf14b7b

A review of the fixes above, and of the paths into and around the check, found these faults, now fixed.

- **A failed call read as "not confirmed".** A confirming or correcting call that returned nothing was recorded as the second reading disagreeing, and the finding was dropped as if it did not hold. It is now its own outcome, `failed` ("Not finished: a call failed"), and leaves the check incomplete.
- **An unfinished check was paid for on every run.** An unchanged specification whose check cannot finish (over the limit, a reading cut off) was read again each run. After `spec_check.max_incomplete_runs` (default 2) unfinished runs in a row it is skipped, with a warning, until the text changes. The stamp now records whether decisions were made, and a check with decisions covers one without, so the first `--reuse-specs` run after a build does not read an unchanged specification again.
- **Corrections could change what is tested.** A correction could rename a field, change a route segment or a setting, carry a status code through from the Then lines, or describe a second scenario. Each is refused (`_role`, `_changed_values`, `scenarios`). A path word is a record, which may change, only when it or its new value carries a digit or the example names it outside the path. A value the example or its Then lines already hold is allowed: the correction prompt asks for the value that makes the Then line true, and the owner making a request is often one the example already names; the confirming reading judges the title. A one-line criterion had no correction path and is corrected as one line (`one_line_correction_refusal`). A title two criteria of a story share is not rewritten, and every change is read back.
- **Open contradictions outlived what they were about.** A row in the `Checked by hand` table now carries the fingerprint of the criterion as checked (`[as checked: …]`) and is dropped when the criterion changes, its title goes, or a statement it quotes is no longer in the specification, so the next check reads it afresh. Quotes are looked for in the specification without the hand table, the traceability matrix and the "This settles" tails of assumptions, which had let a finding quote the check's own notes.
- **The primer was cancelled.** It is awaited instead, so its cost is counted.
- **The check did not run everywhere it should, and ran where it should not.** A refinement or a person's edit at the requirements gate went to the architecture unchecked; the check now runs again after the gate (an unchanged text is covered by the stamp). The `--spec-discovery` flow never ran it; it now runs before the human gate. `teane test`, which verifies an application already built, ran it and could rewrite the architecture; it runs neither.
- **A skipped or failed check was silent.** It now emits the `spec_check` event like a finished one, and a build whose specification is not fully checked says so at the end (`SPEC CHECK`).
- **The review before the check could undo it.** The requirements rewrite was not told to correct an example rather than a rule, was handed the questions meant for the human author, and was written even when it lost stories, criteria, assumptions or hand-check rows. It is now told the rule, is given no questions, and a rewrite that loses any of those, or shrinks below `node_throttle.spec_revise_min_size_ratio`, is not written. The architecture review read only the first 60,000 characters of the requirements, without the assumptions or open contradictions past the cut; it reads up to `node_throttle.spec_review_requirements_chars` and always keeps both.

## Amendment (2026-12-09, later): review of all spec generation work

- **A contradiction needs one result for both statements.** The confirming reading asked only whether both statements "can hold", which let through two groups, statuses or orders for one input (lumina's "Cross-month grouping": `next_week` by one rule, `next_month_or_later` by a criterion). It now asks whether one result satisfies both for the input.
- **More reasons to leave a criterion to a person:** `load-at-scale`, `fault-injection`, `unreachable-state` (an actor or state the specification gives no way to create). The list is still closed and printed.
- **A correction may drop backticks and a closing full stop**, compared again without that markup on both sides (stricter about words). A one-line criterion's list marker or bold is removed; steps cut short by a code block are not rewritten.
- **Bookkeeping:** an incomplete check's stamp carries its limits (raising `max_findings` starts the count again); a between-rules row found again is one row; only a finding of the same kind settles an open row; a decision already in the assumptions is not added twice; the hand table's header may be restyled.
- **Not done:** the check still reads only the requirements. Requirements-against-architecture drift is found by `harness/contract_check.py`, not here.
