# ADR-0021: Trim Stories That Repeat Each Other, in the Specification

**Status:** Implemented in the working tree 2026-12-12 on the author's instruction ("go with option 1"). Run once on a copy of lumina run 01a269ec's requirements (one scenario of STORY-020 cut down, nothing else touched); not proven by a build.
**Date:** 2026-12-12
**Related:** [[ADR-0007]] (decomposition-quality review: structural findings stay advisory), [[ADR-0017]] (spec check), [[ADR-0019]] (layers)

## Context

Lumina run 01a269ec: the product notes name two dashboard zones, Upcoming Alerts and Quick Insights, and never say what Quick Insights holds. The first requirements draft left the zone out; drop-detection flagged it and the revise pass restored it as STORY-020, whose two scenarios restate what STORY-013 and STORY-014 already assert, one of them nearly word for word ("No birthdays today"). Nothing in the specification stage compares stories with each other. The decomposition review saw it (`overlap/high`, `merge`) and could not act: it applies only `rewrite_ac` findings, because a merge changes the document and the document must stay the source of the story database. Two stories asserting the same outcome are built and tested twice, and the two tests can disagree.

## Decision

1. **A step in the requirements stage, after layering and before the review gate:** `graph.settle_overlap` (`harness/spec_overlap.py`). It runs for build, whenever the budget allows, up to `node_throttle.spec_overlap_passes` times (default 2; 0 turns it off).
2. **What is asked.** One planning call is shown every story's criteria (title and steps), the product notes, and the pairs of criteria that read alike (`spec_overlap.candidates`: at least `node_throttle.spec_overlap_similarity_percent` of the shorter criterion's words are in the other, default 50, with at least four words shared; `[NFR:...]` criteria and NFR stories are left out because ADR-0004 repeats them on purpose). It returns criteria to remove or cut down, each naming the criterion that covers it.
3. **What an overlap is.** The same observable outcome for the same state and trigger. The same feature at two layers is not one: an API story asserts what the endpoint returns, a screen story what the user sees. A screen criterion that only restates the API's rules is cut down to what the user sees; a story that lays out a screen keeps a criterion that its parts exist and does not restate what they show.
4. **What is applied, mechanically, and what is refused.** A proposal is applied only if both criteria exist, they are in different stories, neither is an NFR criterion, the covering one is still there after the proposals before it and was not itself cut down by one (two stories cannot each give up for the other, by removal or by reduction), a criterion an earlier proposal relies on is not itself trimmed, and the result reads back with every other story and criterion unchanged. A removal never takes a story's last criterion. A reduction must keep a When and a Then and state no value (number, quoted text, name) the criterion did not. Anything else is left as it was and listed.
5. **A story is never removed.** Its id is in the traceability matrix, other stories' `Uses:` lines and the requirement links, and the layers are made of stories.
6. **Record.** What was done and what was left is written to `docs/SPEC_OVERLAP.md`.
7. **Fail open.** A failed call, an unreadable reply or a refused proposal leaves the document as it was; the step never stops a build.

## Consequences

- One more planning call per pass, shown the criteria of every story (about 15,000 characters for 25 stories), about $0.04.
- The decomposition review's overlap findings should now be rarer; its handling is unchanged.
- A story can end with one criterion. It still has its trigger and outcome, but the Definition-of-Ready line "at least one negative scenario" is not re-checked here.
- Not covered: overlap between stories of different documents, and overlap of the architecture's components.
