# ADR-0022: Get Repair Unstuck

**Status:** Implemented in the working tree 2026-12-14 on the author's instruction ("make those four fixes and resume the run"). One live call confirmed that thinking mode works with repair's tools over two turns; not proven by a build.
**Date:** 2026-12-14
**Superseded in part by:** [[ADR-0023]] (2026-12-15): when to think (point 2), the judge (point 4) and the resume limit (point 5). The autofix and the thinking model entry stand.
**Related:** [[ADR-0005]] (reflection judge), [[ADR-0010]] (experiment tool, test-edit review)

## Context

Lumina run 01a27566: a repository method named `list` shadowed the builtin, so a later `-> list[Birthday]` in the same class raised `TypeError: 'function' object is not subscriptable` at import. Four modules failed to import and repair never fixed it, although the whole file, with `def list`, was in its prompt.

- All 22 repair calls after the failure ran with thinking off. `repair_fallback` was the same model in the same mode, so "escalation" changed nothing. It would not have fired either: it needs four cheap attempts, the distraction gate stops the loop after three rounds, and the auto-resume clears the count.
- The judge saw messages and file names, not code. It invented a function call on the reported line and told repair to edit a router. Repair was told to obey it, and to assume its own reading was wrong where the two differed.
- The auto-resume counted a resume as useful because edits had landed, although none changed the failure.

Three samples each of the same model and file, short prompt: thinking off found the cause 1 of 3 (with or without the judge's order), thinking on 3 of 3 without the order and 1 of 3 with it. Small samples; the direction is what matters.

## Decision

1. **The known trap needs no model.** `autofix._try_shadowed_annotation` adds `from __future__ import annotations` when a diagnostic says a function or descriptor was subscripted (or joined with `|`) and a class in that file has a method named after a builtin that a later annotation in the same class uses.
2. **The same failure twice over is what calls for thinking.** `graph._failure_identity` (each error's file, code and normalised message, plus the failing tests; no line numbers) is compared between repair rounds. After `node_throttle.repair_thinking_after_rounds` rounds (default 2) that left it unchanged, repair uses `model_routing.repair_fallback` in `repair_fallback_mode`. The older cheap-shot rule stays. Progress resets the count; a headless resume does not.
3. **Thinking is a model entry of its own.** `deepseek:deepseek-v4-pro-thinking` is the same model with `supports_thinking` and `thinking_rejects_forced_tool_choice` set, routed only as `repair_fallback`. Thinking stays off on the shared entry, as set on 2026-08-14 after empty replies in patching. Naming a role's fallback model now runs it in the fallback's mode. An escalated call that returns nothing is repeated on the ordinary model. The judge's existing escalation names the same model, so it now thinks too.
4. **The judge reads the code and can be overruled by it.** It is shown the files the errors point at (`node_throttle.judge_source_chars`, default 16000; whole file, else the blocks or lines around the reported ones). Repair is told to go by the code where the verdict contradicts it, and to say which part it set aside.
5. **A resume that left the same failure ends the retries.** `hitl.auto_resume_futile_cap` now defaults to 0 and compares the failure, not the number of edits that landed.

## Consequences

- A stuck failure costs more per round: a thinking call used 5,000 to 13,000 output tokens in the probe, about $0.02 to $0.05 at off-peak rates.
- A run stops sooner when a resume changes nothing about the failure.
- Line numbers are not part of the failure's identity, so the same message reported twice in one file at different places counts once.
- The shadowing fix covers only the annotation form. A call to the shadowed name inside the class body is left to the model.
