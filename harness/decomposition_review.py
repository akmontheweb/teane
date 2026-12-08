"""Decomposition-quality review (ADR-0007).

`spec_reconciler` checks structural integrity and `semantic_review` checks
coverage/intent — neither judges *craftsmanship*. This module reviews the
decomposition artifact's quality along the axes those two miss: story
sizing/atomicity, overlap/duplication, AC testability/atomicity/ambiguity,
dependency correctness, and over-/under-decomposition.

Two tiers (the ADR-0003/0005 deterministic-plus-LLM split):

  * :func:`deterministic_findings` — provable defects computed from state.db
    (dangling / circular dependencies, zero-AC stories, duplicate stories, empty
    ACs). No LLM, zero false positives.
  * :func:`review_decomposition_quality` — an adversarial LLM pass on
    ``NodeRole.DECOMPOSITION_REVIEWER`` (independent of the decomposition model)
    scoring the subjective INVEST dimensions.

Config-gated OFF by default (``decomposition.quality_review``). Advisory unless
``decomposition.quality_enforce``. Fail-open at every step — a reviewer error or
a bad state.db never blocks the build on the review's own failure. Phase-1 scope:
findings + advisory/enforce; the Phase-2 bounded auto-remediation is separate.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Sequence
from typing import Any

from harness import spec_criteria

logger = logging.getLogger("harness.decomposition_review")


# ---------------------------------------------------------------------------
# Data gathering
# ---------------------------------------------------------------------------


def _gather_stories(conn: Any, workspace: str) -> list[dict[str, Any]]:
    """All stories for ``workspace`` with the fields the review needs.

    Reuses ``story_state.list_stories`` so ``depends_on`` / ``scope_files`` come
    parsed and ``acceptance_criteria`` is the ordered list of titles.
    ``criteria`` is the same list in full (title and steps), which is what a
    judgement of quality has to be made on.
    """
    from harness import story_state

    stories = story_state.list_stories(conn, workspace)
    return [
        {
            "story_key": s.get("story_key"),
            "title": s.get("title") or "",
            "description": s.get("description") or "",
            "feature_key": s.get("feature_key"),
            "depends_on": list(s.get("depends_on") or []),
            "scope_files": list(s.get("scope_files") or []),
            "acceptance_criteria": list(s.get("acceptance_criteria") or []),
            "criteria": [
                spec_criteria.statement(a.get("text") or "", a.get("detail") or "")
                for a in story_state.list_acceptance_criteria(conn, workspace, s["id"])
            ],
        }
        for s in stories
        if s.get("story_key")
    ]


# ---------------------------------------------------------------------------
# Tier 1 — deterministic quality gate (no LLM)
# ---------------------------------------------------------------------------


def _finding(story_key: str, dimension: str, severity: str, problem: str,
             suggested_action: str, *, source: str,
             remediable: bool = True,
             criteria: Sequence[str] = ()) -> dict[str, Any]:
    """``remediable=False`` marks a finding the Phase-2 pass must not act
    on even though its ``suggested_action`` says otherwise.

    ``_VALID_ACTIONS`` has no "create" member, so the zero-AC check has to
    report ``rewrite_ac`` while its actual remedy is to WRITE criteria that
    do not exist. Remediation then selects it and finds nothing to rewrite,
    dispatching an LLM call that can only no-op. The outcome is correct but
    accidental; this makes the exclusion explicit.

    ``criteria`` are the titles of the criteria the problem is in, as the
    reviewer names them; remediation rewrites only those.
    """
    return {
        "story_key": story_key,
        "dimension": dimension,
        "severity": severity,
        "problem": problem,
        "suggested_action": suggested_action,
        "source": source,
        "remediable": remediable,
        "criteria": [str(c) for c in criteria if str(c).strip()],
    }


def _normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def _detect_cycle(deps: dict[str, list[str]]) -> list[str]:
    """Return one dependency cycle (list of story_keys) if any, else []."""
    WHITE, GRAY, BLACK = 0, 1, 2
    color: dict[str, int] = {k: WHITE for k in deps}
    stack: list[str] = []

    def visit(node: str) -> list[str]:
        color[node] = GRAY
        stack.append(node)
        for nxt in deps.get(node, []):
            if nxt not in color:
                continue  # dangling — handled separately
            if color[nxt] == GRAY:
                # cycle: from nxt's position in stack to the end
                idx = stack.index(nxt)
                return stack[idx:] + [nxt]
            if color[nxt] == WHITE:
                found = visit(nxt)
                if found:
                    return found
        color[node] = BLACK
        stack.pop()
        return []

    for k in deps:
        if color[k] == WHITE:
            found = visit(k)
            if found:
                return found
    return []


def deterministic_findings(stories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Provable decomposition defects. Pure — no DB, no LLM, no false positives."""
    findings: list[dict[str, Any]] = []
    keys = {s["story_key"] for s in stories}
    deps = {s["story_key"]: [d for d in s["depends_on"]] for s in stories}

    # Dangling dependencies.
    for s in stories:
        for dep in s["depends_on"]:
            if dep not in keys:
                findings.append(_finding(
                    s["story_key"], "dependency", "high",
                    f"depends_on references {dep!r}, which is not a defined story",
                    "add_dependency", source="deterministic"))

    # Circular dependency (report once, naming the cycle).
    cycle = _detect_cycle(deps)
    if cycle:
        findings.append(_finding(
            cycle[0], "dependency", "high",
            f"circular dependency: {' -> '.join(cycle)}",
            "resize", source="deterministic"))

    # Zero-AC stories + empty ACs.
    for s in stories:
        acs = [a for a in s["acceptance_criteria"]]
        if not acs:
            findings.append(_finding(
                s["story_key"], "ac_quality", "high",
                "story has no acceptance criteria — nothing to test or verify",
                "rewrite_ac", source="deterministic", remediable=False))
        elif any(not str(a).strip() for a in acs):
            findings.append(_finding(
                s["story_key"], "ac_quality", "medium",
                "story has an empty/blank acceptance criterion",
                "rewrite_ac", source="deterministic"))

    # Duplicate stories: same normalized title AND overlapping scope_files.
    by_title: dict[str, list[dict[str, Any]]] = {}
    for s in stories:
        by_title.setdefault(_normalize_title(s["title"]), []).append(s)
    for norm, group in by_title.items():
        if norm and len(group) > 1:
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    a, b = group[i], group[j]
                    # Require an ACTUAL scope overlap — same title alone is not
                    # proof (two stories may share a title but touch different
                    # files, or have no scope yet). Keeps this tier false-positive
                    # free; the LLM tier catches same-title/no-scope overlaps.
                    if set(a["scope_files"]) & set(b["scope_files"]):
                        findings.append(_finding(
                            a["story_key"], "overlap", "medium",
                            f"duplicate of {b['story_key']} — same title "
                            f"({a['title']!r}) and overlapping scope",
                            "merge", source="deterministic"))
    return findings


# ---------------------------------------------------------------------------
# Tier 2 — adversarial LLM quality review
# ---------------------------------------------------------------------------

_QUALITY_RUBRIC = """\
You are auditing a software DECOMPOSITION for QUALITY (craftsmanship), not for \
coverage. You are given the user stories (with descriptions, acceptance criteria, \
and declared dependencies). Judge them against INVEST and report only real \
problems.

Each acceptance criterion is shown as its title with its Given/When/Then steps \
under it. Judge the two TOGETHER. The title is only a name: a short or vague \
title whose steps state a concrete outcome is not a finding.

Check each story and each pair of stories for:
- right-sizing: a story too LARGE (bundles several behaviours — should be split; \
  name the seams) or trivially SMALL (should be merged).
- overlap: two stories covering the SAME behaviour (should be merged/disambiguated).
  EXCEPTION — an acceptance criterion prefixed ``[NFR:<policy>]`` is a
  non-functional policy deliberately attached to every story it constrains
  (ADR-0004). Seeing the SAME ``[NFR:...]`` criterion in several stories is
  correct and expected; it is single-ownership fan-out, not duplication.
  NEVER report overlap on the basis of shared ``[NFR:...]`` criteria, and
  never suggest merging stories because they share one. Judge overlap on
  the UNTAGGED criteria only.
- ac_quality: an acceptance criterion that is NOT testable (an implementation \
  detail, or no observable outcome), ambiguous ("works well", "handles \
  errors", "fast"), or NOT atomic.
  ATOMIC means one scenario: one setup and one action. Checking several \
  outcomes of that one action (the status code, the response body, the stored \
  record, a timestamp, a log line, what the screen shows) is ONE behaviour and \
  NOT a finding, however many Then/And lines it has. A criterion is non-atomic \
  only when it covers two or more scenarios with different inputs or actions \
  ("Call, Message and Email each open their app"; "with access the fields \
  show, without access they are hidden"). Its remedy is "split_ac": one \
  criterion per scenario.
- dependency: a story that clearly USES what only another story builds but does \
  not declare it in depends_on (a MISSING dependency).
- balance: a feature over-decomposed (fragmented) or under-decomposed (one story \
  hiding several behaviours).

Return ONLY a JSON array (no prose, no code fence). One element per problem found \
(empty array if the decomposition is clean):
{"story_key": "<STORY-key or the first of a pair>", "dimension": \
"right_sizing"|"overlap"|"ac_quality"|"dependency"|"balance", \
"severity": "high"|"medium"|"low", "problem": "<one sentence>", \
"suggested_action": "split"|"merge"|"rewrite_ac"|"split_ac"|"add_dependency"|"resize", \
"criteria": ["<title of each criterion the problem is in, copied exactly>"]}
For an ac_quality finding, "criteria" names the criteria of that story the \
problem is in, and only those: they are what will be rewritten. "rewrite_ac" \
is for a criterion whose wording can be made testable or exact in place; a \
non-atomic criterion is "split_ac". When a \
criterion disagrees with a criterion of another story, say so in "problem" \
and name that story's key.

SEVERITY — judge IMPACT, never the dimension. Any dimension can be any \
severity; an ac_quality finding is high when the criterion cannot be \
implemented or tested as written, and a right_sizing finding is low when a \
large story is merely inelegant. Without this rule models reserve "high" for \
the structural dimensions and rate every wording problem "medium", which \
silently excludes the one class the harness can fix automatically.
- high:   a reader cannot act on this without guessing. The criterion has no \
          observable outcome or contradicts another; a story depends on work \
          no story builds; two stories both claim ownership of one behaviour.
- medium: actionable but will cost rework. Ambiguous wording with an obvious \
          intent, a non-atomic criterion, a story that should be split.
- low:    cosmetic. Phrasing, ordering, naming.

Be specific and strict, but do not invent problems — a clean, well-formed story \
produces no finding. Do not report "low" unless asked for it; a finding must be \
worth an engineer's attention.
"""

# Matches either the embedded-AC tag ``[NFR:NFR-002]`` or a bare policy
# key like ``NFR-002`` in a reviewer's prose, since the model paraphrases.
_NFR_TAG_RE = re.compile(r"\[NFR:[^\]]+\]|\bNFR[-_ ]?\d+\b", re.IGNORECASE)

_VALID_DIMENSIONS = frozenset({
    "right_sizing", "overlap", "ac_quality", "dependency", "balance",
})
_VALID_ACTIONS = frozenset({
    "split", "merge", "rewrite_ac", "split_ac", "add_dependency", "resize",
})


def _build_quality_prompt(stories: list[dict[str, Any]], *, max_stories: int) -> str:
    lines = [_QUALITY_RUBRIC, "", "## Stories"]
    for s in stories[:max_stories]:
        feat = f" (feature {s['feature_key']})" if s.get("feature_key") else ""
        lines.append(f"\n{s['story_key']}: {s['title']}{feat}")
        desc = (s.get("description") or "").strip()
        if desc:
            lines.append(f"  Description: {desc[:400]}")
        if s["depends_on"]:
            lines.append(f"  depends_on: {', '.join(s['depends_on'])}")
        for ac in s.get("criteria") or s["acceptance_criteria"]:
            head, *steps = str(ac).split("\n")
            lines.append(f"  - AC: {head}")
            lines.extend(f"      {step}" for step in steps)
    if len(stories) > max_stories:
        lines.append(f"\n(+{len(stories) - max_stories} more stories not shown)")
    return "\n".join(lines)


async def review_decomposition_quality(
    gateway: Any, stories: list[dict[str, Any]], budget: float, *, max_stories: int = 60,
) -> tuple[list[dict[str, Any]], float]:
    """Ask DECOMPOSITION_REVIEWER to score decomposition craft. Returns
    ``(findings, budget)``. Fail-open: empty on no reviewer / dispatch error /
    non-JSON — never blocks on its own failure.
    """
    from harness.gateway import NodeRole
    from harness.decomposition import strip_json_fence

    if not stories:
        return [], budget
    if not gateway.select_model(NodeRole.DECOMPOSITION_REVIEWER):
        logger.info("[decomposition_review] no decomposition_reviewer model "
                    "configured; skipping quality review.")
        return [], budget

    try:
        response, budget = await gateway.dispatch(
            messages=[{"role": "user",
                       "content": _build_quality_prompt(stories, max_stories=max_stories)}],
            role=NodeRole.DECOMPOSITION_REVIEWER,
            budget_remaining_usd=budget,
            cache_family="decomposition_reviewer:quality",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("[decomposition_review] dispatch failed: %s; skipping.", exc)
        return [], budget

    raw = strip_json_fence(getattr(response, "content", "") or "")
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        logger.warning("[decomposition_review] reviewer returned non-JSON; skipping.")
        return [], budget
    if isinstance(data, dict):
        for v in data.values():
            if isinstance(v, list):
                data = v
                break
    if not isinstance(data, list):
        return [], budget

    valid_keys = {s["story_key"] for s in stories}
    findings: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        sk = str(item.get("story_key") or "").strip()
        dim = str(item.get("dimension") or "").strip().lower()
        sev = str(item.get("severity") or "").strip().lower()
        if sk not in valid_keys or dim not in _VALID_DIMENSIONS:
            continue
        if sev not in ("high", "medium", "low"):
            sev = "medium"
        action = str(item.get("suggested_action") or "").strip().lower()
        if action not in _VALID_ACTIONS:
            action = "resize"
        # Belt-and-braces behind the prompt's NFR exception. ADR-0004
        # deliberately fans one non-functional policy out across every
        # story it constrains, tagging each copy ``[NFR:<policy>]``. A
        # reviewer that has not internalised that reads the repeated
        # criteria as duplication and recommends merging stories that
        # ADR-0004 requires to stay separate — two harness features
        # contradicting each other, with the operator left to arbitrate.
        # lumina-fresh-20260911-1107 produced four of these
        # (overlap/high -> merge, STORY-001..005, all citing the shared
        # NFR-002 security criteria).
        if dim == "overlap" and _NFR_TAG_RE.search(
            str(item.get("problem") or "")
        ):
            logger.info(
                "[decomposition_review] Dropping overlap finding on %s — "
                "cites shared [NFR:...] criteria, which ADR-0004 fans out "
                "across stories on purpose.", sk,
            )
            continue
        named = item.get("criteria")
        findings.append(_finding(
            sk, dim, sev, str(item.get("problem") or "").strip(), action,
            source="llm",
            criteria=[str(c) for c in named] if isinstance(named, list) else ()))
    return findings, budget


# ---------------------------------------------------------------------------
# Phase 2 — bounded AC remediation (ADR-0007)
# ---------------------------------------------------------------------------
#
# ``quality_enforce`` is binary: findings are either discarded entirely or
# they kill the build with exit_code=1 and a "revise the spec by hand"
# message. lumina-fresh-20260911-1107 produced 14 high-severity findings on
# an ordinary spec, so enforcing would have bricked the run at
# decomposition — strictly worse than ignoring them. The findings were
# discarded instead, and the vague ACs they named went on to feed test
# generation and acceptance-scenario generation.
#
# This is the middle path: one bounded LLM pass that rewrites ONLY the
# criteria of the stories the reviewer flagged. The rewrite is made in the
# specification (the source) and synced to the database from there
# (harness/spec_criteria.py). A title is a criterion's identity and is never
# changed; its Given/When/Then steps are. Only a one-line criterion, which has
# no steps, has its line rewritten.
#
# Safety contract — every clause here exists to avoid breaking something
# that currently works:
#
#   * Row ids survive (steps are updated on the row; a one-line title is
#     UPSERTed on (story_id, ac_key)), so every ``test_verifies_ac`` edge
#     stays and the traceability audit (`teane audit`, which gates CI) sees
#     no change.
#   * Each finding goes to the model with only the criteria it names, and the
#     model says which finding each rewrite fixes. Sent every criterion of a
#     flagged story without the finding, it could only tidy criteria nobody
#     flagged (lumina 01a255c8: 9 rewrites, all of them quote marks around
#     text already there, none of the 11 flagged problems touched).
#   * A rewrite that drops a stated value (quoted string, number, path, field
#     name), expects less than before, or would change how the specification
#     reads back is refused and logged. The one exception is a finding that a
#     criterion disagrees with another story's criterion: that story's
#     criteria are shown read-only, and the rewrite may correct the expected
#     result, or a value in the input, the way the specification check does
#     (spec_criteria.example_correction_refusal).
#   * The AC COUNT per story never changes, and ordinals are preserved.
#     Adding or dropping an AC would silently change coverage denominators.
#   * ``[NFR:...]``-tagged criteria are never touched. ADR-0004 owns that
#     text and fans identical copies across stories; rewriting one copy
#     would break single-ownership and desynchronise the rest.
#   * Only ``ac_quality`` findings with ``suggested_action == "rewrite_ac"``
#     qualify. split / split_ac / merge / resize / add_dependency are
#     structural and are NOT auto-applied — those stay advisory. A
#     non-atomic criterion is ``split_ac``: fixing it means more criteria,
#     and the count never changes here (lumina 01a25661: 13 "bundles X with
#     Y" findings sent to the rewrite, which rightly changed none of them).
#   * Fail-open at every step. A malformed response, a budget refusal, a DB
#     error, an unknown ac_key, an empty rewrite — all leave the original
#     text exactly as it was.

_REMEDIATION_PROMPT = """\
You are fixing acceptance criteria that a quality review found a problem with.

Each finding gives a story, the problem the review found, and the criteria of \
that story the problem concerns. Each criterion has an `ac_key`, a `title` (a \
fixed name you cannot change) and a `text`: its Given/When/Then steps, one per \
line, or, for a one-line criterion, the criterion itself. A finding may also \
show criteria of other stories it cites. Those, and the shared rules, are \
read-only.

Fix the problem the finding names, and nothing else. Return a row only for a \
criterion you changed to fix it. Return no row for a finding you cannot fix \
without inventing a requirement. Putting quote marks around text, or other \
tidying, does not fix anything.

Rules:
- Steps stay steps: every line starts with Given, When, Then, And or But. A \
one-line criterion stays one line. No markdown, no commentary.
- Keep every value the original states (quoted strings, numbers, dates, paths, \
field names) and every expected result. You may add precision, never remove it.
- One exception: when the problem is that this criterion disagrees with a \
criterion of another story shown to you, you may make it agree. Correct \
either its expected result (the Then lines), keeping every Given and When \
line, or, when a value in its input breaks a rule, only that value, keeping \
the wording of every line and the expected result. The shared rules decide \
which result is right; where they say nothing, agree with the other story.
- Never invent a threshold, timeout, or numeric limit that the criterion does \
not already imply. "Fast" becomes an observable outcome, not "under 200ms" \
unless 200ms was already stated.

Return ONLY a JSON array (no prose, no code fence):
[{"finding": "<finding id>", "ac_key": "<unchanged>", \
"text": "<rewritten text, newlines as \\n>"}]
"""

_STORY_KEY_RE = re.compile(r"\bSTORY-(?:NFR-)?\d+\b", re.IGNORECASE)


# Severities that qualify an ``ac_quality`` finding for rewriting, widest
# first. The reviewer prompt lets the model pick a severity freely and gives
# it no rubric tying ``high`` to any dimension; in practice it reserves
# ``high`` for the STRUCTURAL dimensions (right_sizing / overlap /
# dependency) and rates AC-wording problems ``medium``. The enforce gate
# agrees with that reading — it blocks only on HIGH, "the provable/structural
# ones". So requiring ``high`` AND ``ac_quality`` asked for an intersection
# the design's own severity semantics make empty: on lumina 01a15308
# (2026-10-19) the reviewer emitted 9 ac_quality/medium rewrite_ac findings
# and 8 high findings that were all structural, so Phase-2 remediation was
# enabled, entered, and silently rewrote nothing.
_REMEDIABLE_SEVERITIES_DEFAULT: tuple[str, ...] = ("high", "medium")


def _remediable_findings(
    findings: list[dict[str, Any]],
    severities: Sequence[str] = _REMEDIABLE_SEVERITIES_DEFAULT,
) -> list[dict[str, Any]]:
    """The subset this pass will act on: AC-quality findings whose recommended
    action is a rewrite, at any severity in ``severities``.

    Structural recommendations (split / merge / resize / add_dependency)
    are deliberately excluded — acting on those would reshape the
    decomposition, which is the operator's call and would invalidate the
    story keys downstream nodes have already committed to. That exclusion is
    why the severity filter cannot also demand ``high``: the two together
    admit nothing (see :data:`_REMEDIABLE_SEVERITIES_DEFAULT`).

    ``low`` is excluded by default: rewriting a criterion the reviewer itself
    called cosmetic spends a dispatch to churn text. Operators who want it can
    widen ``decomposition.remediable_severities``.
    """
    allowed = {str(sev).strip().lower() for sev in severities if str(sev).strip()}
    return [
        f for f in findings
        if f.get("dimension") == "ac_quality"
        and str(f.get("severity", "")).strip().lower() in allowed
        and f.get("suggested_action") == "rewrite_ac"
        and f.get("remediable", True)
    ]


def _ac_is_remediable(text: str) -> bool:
    """``[NFR:...]``-tagged criteria are owned by the ADR-0004 embedder,
    which fans identical copies across every story a policy constrains.
    Rewriting one copy desynchronises the rest and breaks the
    single-ownership the tag exists to express."""
    return not _NFR_TAG_RE.match(text.strip())


def _named_criteria(
    finding: dict[str, Any], editable: list[dict[str, Any]],
    every: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    """``(the criteria finding is about, why none)``.

    Those the reviewer named, else those whose title its problem quotes, else
    (nothing to go on) every one remediation may rewrite. A finding that names
    or quotes criteria is about those only: when they are not ones
    remediation may rewrite, nothing is rewritten for it (review of
    2026-12-08: a finding about an ``[NFR:]`` copy fell back to all of the
    story's other criteria, and the model rewrote criteria it was not about).
    """
    named = {_normalize_title(t) for t in finding.get("criteria") or [] if str(t).strip()}
    problem = f" {_normalize_title(str(finding.get('problem') or ''))} "

    def about(c: dict[str, Any]) -> bool:
        title = _normalize_title(c["text"])
        if named:
            return title in named
        return len(title) >= 8 and f" {title} " in problem

    picked = [c for c in editable if about(c)]
    if picked:
        return picked, ""
    if any(about(c) for c in every):
        return [], "the criteria it names are not ones remediation may rewrite"
    if named:
        # The reviewer named criteria the story does not have (a paraphrased
        # title); its problem may still quote one.
        picked = [c for c in editable
                  if len(_normalize_title(c["text"])) >= 8
                  and f" {_normalize_title(c['text'])} " in problem]
        if picked:
            return picked, ""
        return [], "the criteria it names are not among the story's criteria"
    return list(editable), ""


def _brief(text: Any, limit: int = 80) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _cited_stories(finding: dict[str, Any], known: set[str]) -> list[str]:
    """Other stories the finding's problem names, in the order it names them."""
    from harness import story_state

    own = story_state._canon(str(finding.get("story_key") or ""))
    out: list[str] = []
    for raw in _STORY_KEY_RE.findall(str(finding.get("problem") or "")):
        key = story_state._canon(raw.upper())
        if key != own and key in known and key not in out:
            out.append(key)
    return out


def _cross_story_refusal(old: spec_criteria.Criterion, new: str) -> str:
    """For a finding that a criterion disagrees with another story's: a
    rewording that keeps every value, or a correction of the expected result
    or of the input's values."""
    as_rewording = spec_criteria.rewrite_refusal(old, new)
    if not as_rewording:
        return ""
    as_correction = spec_criteria.example_correction_refusal(old, new)
    if not as_correction:
        return ""
    return f"as a rewording, {as_rewording}; {as_correction}"


def _remediation_payload(work: list[dict[str, Any]], rules: str) -> str:
    findings = []
    for w in work:
        row: dict[str, Any] = {
            "id": w["id"],
            "story": f"{w['story_key']} — {w['story_title']}",
            "problem": w["finding"].get("problem") or "",
            "criteria": [{"ac_key": i["ac_key"], "title": i["text"],
                          "text": i["detail"] or i["text"]} for i in w["items"]],
        }
        if w["related"]:
            row["other_stories"] = [
                {"story": f"{key} — {title}",
                 "criteria": [{"title": c["text"], "text": c["detail"] or c["text"]}
                              for c in crits]}
                for key, title, crits in w["related"]]
        findings.append(row)
    return (
        (f"# Shared rules (read-only)\n{rules}\n\n" if rules else "")
        + "# Findings\n" + json.dumps(findings, indent=1, ensure_ascii=False)
    )


async def remediate_acceptance_criteria(
    gateway: Any,
    conn: Any,
    workspace: str,
    stories: list[dict[str, Any]],
    findings: list[dict[str, Any]],
    budget: float,
    severities: Sequence[str] = _REMEDIABLE_SEVERITIES_DEFAULT,
    *,
    workspace_path: str,
) -> tuple[int, float]:
    """Fix flagged acceptance criteria. Returns (criteria rewritten, budget).

    Each finding goes to the model with the criteria it names, the criteria
    of any other story it cites (read-only) and the shared rules; the model
    says which finding each rewrite fixes. A rewrite is made in the
    specification and reaches the database from there, so the two cannot
    differ and the next run starts from the rewritten text.

    A finding is marked ``remediated`` only when a rewrite made for it was
    written and none was refused; every finding's outcome is logged and kept
    in ``finding["remediation"]``.

    Fail-open: returns ``(0, budget)`` unchanged on any problem.
    """
    from harness import spec_check, story_state

    targets = _remediable_findings(findings, severities)
    if not targets:
        return 0, budget
    spec_path = os.path.join(workspace_path, spec_criteria.SPEC_RELPATH)
    if not os.path.isfile(spec_path):
        logger.warning(
            "[decomposition_review] remediation skipped — no %s to write the "
            "rewrite to.", spec_criteria.SPEC_RELPATH,
        )
        return 0, budget
    # The steps being rewritten must be the specification's current ones.
    spec_criteria.sync_from_spec(conn, workspace, spec_path)

    # Build the work list from the DB, not from the finding text — the
    # finding says WHICH story is weak and what is wrong, the DB says what
    # its criteria actually are and which row each one is.
    try:
        db_stories = story_state.list_stories(conn, workspace)
        story_by_key = {s.get("story_key"): s for s in db_stories if s.get("story_key")}
        criteria_of: dict[str, list[dict[str, Any]]] = {}
        for key, story in story_by_key.items():
            criteria_of[key] = [
                {"ac_key": ac.get("ac_key"), "text": str(ac.get("text") or ""),
                 "detail": str(ac.get("detail") or ""), "story_id": int(story["id"]),
                 "ordinal": ac.get("ordinal"), "story_key": key}
                for ac in story_state.list_acceptance_criteria(conn, workspace, int(story["id"]))
                if str(ac.get("text") or "")
            ]
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[decomposition_review] remediation skipped — story read "
            "failed: %s", exc,
        )
        return 0, budget

    work: list[dict[str, Any]] = []
    for finding in targets:
        key = story_state._canon(str(finding.get("story_key") or ""))
        every = criteria_of.get(key, [])
        own = [c for c in every if _ac_is_remediable(c["text"])]
        if not own:
            finding["remediation"] = "not addressed: no criterion it may rewrite"
            continue
        items, why_none = _named_criteria(finding, own, every)
        if not items:
            finding["remediation"] = f"not addressed: {why_none}"
            continue
        related = [
            (other, story_by_key[other].get("title") or "", criteria_of.get(other, []))
            for other in _cited_stories(finding, set(story_by_key))
        ]
        work.append({
            "id": f"F{len(work) + 1}", "finding": finding, "story_key": key,
            "story_title": story_by_key[key].get("title") or "",
            "items": items, "related": related,
        })
    if not work:
        return 0, budget

    with open(spec_path, "r", encoding="utf-8", newline="") as fh:
        spec_text = fh.read()
    from harness.decomposition import strip_json_fence
    from harness.gateway import NodeRole
    try:
        response, budget = await gateway.dispatch(
            messages=[
                {"role": "system", "content": _REMEDIATION_PROMPT},
                {"role": "user", "content": _remediation_payload(
                    work, spec_check.shared_rules(spec_text))},
            ],
            role=NodeRole.DECOMPOSITION_REVIEWER,
            budget_remaining_usd=budget,
            cache_family="decomposition_reviewer:ac_remediation",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[decomposition_review] remediation dispatch failed: %s; "
            "criteria left unchanged.", exc,
        )
        return 0, budget

    raw = strip_json_fence(str(getattr(response, "content", "") or ""))
    try:
        data = json.loads(raw)
    except Exception:  # noqa: BLE001
        logger.warning(
            "[decomposition_review] remediation response was not JSON; "
            "criteria left unchanged.",
        )
        return 0, budget
    if not isinstance(data, list):
        return 0, budget

    by_id = {w["id"]: w for w in work}
    # change -> (new text, the work entry it was made for, the criterion)
    proposed: dict[tuple[str, str], tuple[str, dict[str, Any], dict[str, Any]]] = {}
    # id(work entry) -> [(ac_key, the work entry whose rewrite was used)]
    superseded: dict[int, list[tuple[str, dict[str, Any]]]] = {id(w): [] for w in work}
    for entry in data:
        if not isinstance(entry, dict):
            continue
        ac_key = str(entry.get("ac_key") or "").strip()
        new_text = str(entry.get("text") or "").strip()
        owner = by_id.get(str(entry.get("finding") or "").strip())
        if owner is None:
            # A reply without a finding id: the finding whose criteria hold it.
            owner = next((w for w in work
                          if any(i["ac_key"] == ac_key for i in w["items"])), None)
        item = next((i for i in owner["items"] if i["ac_key"] == ac_key), None) if owner else None
        if item is None or not new_text:
            continue
        current = item["detail"] or item["text"]
        if [ln.strip() for ln in new_text.split("\n")] == [
                ln.strip() for ln in current.split("\n")]:
            continue  # model judged it already fine
        if not _ac_is_remediable(new_text):
            # Never let a rewrite introduce an NFR tag — that would forge
            # ADR-0004 ownership onto a criterion the embedder did not
            # place.
            continue
        change = (item["story_key"], item["text"])
        kept = proposed.get(change)
        if kept is None or kept[1] is owner:
            proposed.setdefault(change, (new_text, owner, item))
            continue
        # Two findings rewrote the same criterion; one rewrite is used. A
        # finding that cites another story is judged by the wider rule (a
        # rewording or a correction), so its rewrite is preferred: kept
        # under the first finding, a correction it needed would be refused
        # by the narrower rule (review of 2026-12-08).
        if owner["related"] and not kept[1]["related"]:
            superseded[id(kept[1])].append((item["ac_key"], owner))
            proposed[change] = (new_text, owner, item)
        else:
            superseded[id(owner)].append((item["ac_key"], kept[1]))

    # A finding that cites another story may correct an expected result; any
    # other finding may only add precision. Applied in two passes so each
    # change is judged by its own finding's rule.
    plain = {c: t for c, (t, w, _) in proposed.items() if not w["related"]}
    cross = {c: t for c, (t, w, _) in proposed.items() if w["related"]}
    new_spec, applied, refused = spec_criteria.rewrite(spec_text, plain)
    if cross:
        new_spec, applied_x, refused_x = spec_criteria.rewrite(
            new_spec, cross, refusal=_cross_story_refusal)
        applied.update(applied_x)
        refused.update(refused_x)
    for change, why in refused.items():
        logger.warning(
            "[decomposition_review] AC %s left unchanged — %s.",
            proposed[change][2]["ac_key"], why,
        )
    if applied:
        tmp = spec_path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            fh.write(new_spec)
        os.replace(tmp, spec_path)
        renamed = False
        for change, title in applied.items():
            new_text, _owner, item = proposed[change]
            if title != item["text"]:
                # A one-line criterion is its own title. Same ac_key, same
                # ordinal → UPSERT preserves the row id, so every
                # test_verifies_ac edge pointing at it survives.
                story_state.create_acceptance_criteria(
                    conn, workspace, item["story_id"],
                    [{"ac_key": item["ac_key"], "text": title,
                      "ordinal": item["ordinal"]}],
                )
                renamed = True
            logger.info(
                "[decomposition_review] AC %s rewritten in the specification:\n"
                "    was: %s\n    now: %s", item["ac_key"],
                item["detail"] or item["text"], new_text,
            )
        spec_criteria.sync_from_spec(conn, workspace, spec_path)
        if renamed:
            story_state.regenerate_markdown_views(conn, workspace_path)

    addressed = 0
    for w in work:
        mine = [c for c, (_, owner, _) in proposed.items() if owner is w]
        written = [proposed[c][2]["ac_key"] for c in mine if c in applied]
        refusals = [f"{proposed[c][2]['ac_key']}: {refused[c]}" for c in mine if c in refused]
        finding = w["finding"]
        if written and not refusals:
            finding["remediated"] = True
            finding["remediation"] = "rewrote " + ", ".join(written)
            addressed += 1
        elif refusals:
            finding["remediation"] = "not addressed: rewrite refused (" + "; ".join(refusals) + ")"
        elif mine:
            finding["remediation"] = "not addressed: the rewrite could not be written"
        elif superseded[id(w)]:
            finding["remediation"] = "not addressed: " + "; ".join(
                f"{ac_key} was rewritten for the finding "
                f"\"{_brief(other['finding'].get('problem'))}\" instead"
                + ("" if any(proposed[c][2]["ac_key"] == ac_key for c in applied)
                   else ", and that rewrite was not written")
                for ac_key, other in superseded[id(w)])
        else:
            finding["remediation"] = "not addressed: the model proposed no change for it"
        log = logger.info if finding.get("remediated") else logger.warning
        log("[decomposition_review] %s finding on %s %s: %s",
            finding.get("severity"), w["story_key"], finding["remediation"],
            finding.get("problem"))
    logger.warning(
        "[decomposition_review] Remediation addressed %d of %d finding(s); %d "
        "acceptance criterion(s) rewritten in %s and the story database. Row "
        "ids and ordinals preserved — traceability edges are intact.",
        addressed, len(targets), len(applied), spec_criteria.SPEC_RELPATH,
    )
    return len(applied), budget


# ---------------------------------------------------------------------------
# Report + node
# ---------------------------------------------------------------------------


def _explain_unremediated(
    findings: list[dict[str, Any]], ran: bool, severities: Sequence[str],
) -> None:
    """Say, in ``finding["remediation"]``, why a rewrite_ac finding the
    remediation pass did not take up was left: the review doc showed a blank
    for it, which reads as "not tried" (review of 2026-12-08)."""
    allowed = {str(sev).strip().lower() for sev in severities if str(sev).strip()}
    for f in findings:
        if f.get("suggested_action") != "rewrite_ac" or f.get("remediation"):
            continue
        severity = str(f.get("severity", "")).strip().lower()
        if f.get("dimension") != "ac_quality":
            why = "not addressed: only acceptance-criteria findings are rewritten"
        elif not f.get("remediable", True):
            why = ("not addressed: no rewrite can fix it; the specification "
                   "must be changed")
        elif not ran:
            why = ("not addressed: remediation did not run "
                   "(decomposition.quality_remediate)")
        elif severity not in allowed:
            why = (f"not addressed: severity {severity or 'unset'} is outside "
                   "decomposition.remediable_severities")
        else:
            why = "not addressed: remediation stopped before it reached this finding"
        f["remediation"] = why


def render_review_doc(
    findings: list[dict[str, Any]],
    story_count: int,
    remediated: int = 0,
) -> str:
    """Render the review doc.

    ``findings`` is the PRE-remediation list, which is what an operator needs
    to see — it is the reviewer's verdict on the decomposition as authored.
    ``remediated`` is stated alongside it so the doc does not read as though
    criteria the harness already rewrote are still outstanding: on lumina
    01a15406 the doc listed 10 ac_quality findings whose criteria had in fact
    been rewritten in place before any test was generated.
    """
    lines = [
        "# Decomposition Quality Review (ADR-0007)",
        "",
        f"Reviewed {story_count} stor{'y' if story_count == 1 else 'ies'}; "
        f"{len(findings)} finding(s).",
        "",
    ]
    if remediated:
        lines += [
            f"**{remediated} acceptance criterion/criteria were rewritten in "
            "place by Phase-2 auto-remediation after this review ran "
            "(`decomposition.quality_remediate`).** The findings below are the "
            "reviewer's verdict on the decomposition *as authored*; the "
            "Remediation column says which of them the rewrite fixed. Test "
            "generation reads the rewritten criteria.",
            "",
        ]
    if not findings:
        lines.append("No quality findings — decomposition is well-formed.")
        return "\n".join(lines) + "\n"
    outcomes = any(f.get("remediation") for f in findings)
    lines.append("| Story | Dimension | Severity | Source | Problem | Action |"
                 + (" Remediation |" if outcomes else ""))
    lines.append("|---|---|---|---|---|---|" + ("---|" if outcomes else ""))
    for f in sorted(findings, key=lambda x: (x["severity"] != "high", x["story_key"])):
        prob = f["problem"].replace("|", "\\|")
        # A structural recommendation is never applied automatically; say so
        # rather than leave a blank that reads as "not tried".
        outcome = str(f.get("remediation") or (
            "" if f.get("suggested_action") == "rewrite_ac"
            else "advisory: not applied automatically")).replace("|", "\\|")
        lines.append(
            f"| {f['story_key']} | {f['dimension']} | {f['severity']} | "
            f"{f['source']} | {prob} | {f['suggested_action']} |"
            + (f" {outcome} |" if outcomes else ""))
    return "\n".join(lines) + "\n"


async def decomposition_quality_review_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph node — ADR-0007 decomposition-quality review. Runs after
    reconciliation (and semantic-coverage review) when
    ``decomposition.quality_review`` is on; pass-through no-op otherwise. Advisory
    by default (logs + emits ``decomposition_quality_findings`` + writes
    ``docs/DECOMPOSITION_REVIEW.md``); sets ``decomposition_quality_gap`` +
    ``exit_code=1`` when ``decomposition.quality_enforce`` is also on. Fail-open.
    """
    from harness.graph import get_gateway
    from harness import story_state

    cfg = (state.get("decomposition_config") or {})
    node_state: dict[str, Any] = {"current_node": "decomposition_quality_review"}
    budget = state.get("budget_remaining_usd", 0.0)
    out: dict[str, Any] = {"node_state": node_state, "budget_remaining_usd": budget}

    if not bool(cfg.get("quality_review", False)):
        node_state["skipped"] = True
        return out

    enforce = bool(cfg.get("quality_enforce", False))
    # Phase-2 auto-remediation (ADR-0007). Independent of ``quality_enforce``
    # — that flag is binary (discard everything, or fail the build), and on
    # an ordinary spec the reviewer emits enough high-severity findings that
    # enforcing is unusable. Remediation is the middle path and is safe to
    # leave on: it rewrites flagged criterion TEXT in place, preserving row
    # ids, ordinals and AC counts, so traceability is untouched.
    remediate = bool(cfg.get("quality_remediate", True))
    # Which ac_quality severities remediation will rewrite. Config-driven so
    # an operator can narrow it to ("high",) or widen it to include "low"
    # without a code change; the default admits high+medium because demanding
    # ``high`` alone matches nothing (see _REMEDIABLE_SEVERITIES_DEFAULT).
    _sev_raw = cfg.get("remediable_severities")
    remediable_severities: Sequence[str] = (
        tuple(str(x) for x in _sev_raw)
        if isinstance(_sev_raw, (list, tuple)) and _sev_raw
        else _REMEDIABLE_SEVERITIES_DEFAULT
    )
    max_stories = int(cfg.get("max_stories_per_review", 60))
    workspace_path = state.get("workspace_path") or os.getcwd()

    try:
        app = story_state.app_name_for_workspace(workspace_path)
        conn = story_state.open_story_db(workspace_path=workspace_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[decomposition_review] DB unavailable: %s; skipping.", exc)
        return out
    try:
        stories = _gather_stories(conn, app)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[decomposition_review] gather failed: %s; skipping.", exc)
        return out
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass

    if not stories:
        return out

    findings = deterministic_findings(stories)
    gateway = get_gateway()
    if gateway is not None:
        llm_findings, budget = await review_decomposition_quality(
            gateway, stories, budget, max_stories=max_stories)
        findings.extend(llm_findings)
    out["budget_remaining_usd"] = budget
    node_state["decomposition_quality_findings"] = findings

    # Phase 2 — bounded AC remediation. Runs BEFORE the enforce gate so a
    # finding the harness just fixed cannot also fail the build; ``high``
    # is recomputed from ``remaining`` below for exactly that reason.
    remediated = 0
    if remediate and gateway is not None:
        try:
            conn = story_state.open_story_db(workspace_path=workspace_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[decomposition_review] remediation skipped — DB "
                "unavailable: %s", exc,
            )
        else:
            try:
                remediated, budget = await remediate_acceptance_criteria(
                    gateway, conn, app, stories, findings, budget,
                    remediable_severities, workspace_path=workspace_path,
                )
                out["budget_remaining_usd"] = budget
            except Exception as exc:  # noqa: BLE001 — never break the build
                logger.warning(
                    "[decomposition_review] remediation raised (%s); "
                    "criteria left unchanged.", exc,
                )
            finally:
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass
    node_state["decomposition_acs_remediated"] = remediated
    # Log the outcome EITHER WAY. The count previously went only onto
    # node_state, so a remediation pass that rewrote nothing was
    # indistinguishable in the logs from one that rewrote ten criteria — and
    # that opacity is why the empty-intersection filter bug survived a live
    # validation (lumina 01a15308: enabled, entered, rewrote nothing, logged
    # nothing). A pass with eligible targets that rewrites none of them is a
    # defect worth seeing, so it warns.
    if remediate:
        _eligible = len(_remediable_findings(findings, remediable_severities))
        if remediated:
            logger.info(
                "[decomposition_review] remediation rewrote %d acceptance "
                "criterion/criteria (%d finding(s) were eligible).",
                remediated, _eligible,
            )
        elif _eligible:
            logger.warning(
                "[decomposition_review] remediation had %d eligible "
                "finding(s) but rewrote nothing — the criteria reached code "
                "generation unchanged. Check the severity filter "
                "(decomposition.remediable_severities = %s) and the "
                "[NFR:...] ownership guard.",
                _eligible, list(remediable_severities),
            )

    _explain_unremediated(findings, remediate and gateway is not None,
                          remediable_severities)

    try:
        doc_path = os.path.join(workspace_path, "docs", "DECOMPOSITION_REVIEW.md")
        os.makedirs(os.path.dirname(doc_path), exist_ok=True)
        with open(doc_path, "w", encoding="utf-8") as fh:
            fh.write(render_review_doc(findings, len(stories), remediated))
    except OSError as exc:
        logger.debug("[decomposition_review] could not write review doc: %s", exc)

    try:
        from harness.observability import emit_event
        emit_event(
            "decomposition_quality_findings",
            reviewed=len(stories), findings=len(findings),
            high=sum(1 for f in findings if f["severity"] == "high"),
            enforce=enforce,
        )
    except Exception:  # noqa: BLE001
        pass

    if not findings:
        logger.info("[decomposition_review] %d stories reviewed — no quality "
                    "findings.", len(stories))
        return out

    # A finding whose criterion the harness just rewrote is no longer a
    # reason to stop the build. Without this, remediation and enforcement
    # would contradict each other: the harness fixes the AC and then fails
    # the run for the AC it fixed.
    remaining = [f for f in findings if not f.get("remediated")]
    high = [f for f in remaining if f["severity"] == "high"]
    logger.warning("[decomposition_review] %d quality finding(s) across %d stories "
                   "(%d high, enforce=%s):", len(findings), len(stories),
                   len(high), enforce)
    for f in findings:
        logger.warning("  - %s [%s/%s]: %s -> %s", f["story_key"], f["dimension"],
                       f["severity"], f["problem"], f["suggested_action"])

    # Enforce blocks only on HIGH-severity findings — the provable/structural ones
    # and the model's most confident calls — so a subjective low/medium never
    # stalls a headless run.
    if enforce and high:
        print()
        print("===== DECOMPOSITION QUALITY GAP (post-decomposition) =====")
        print(f"{len(high)} high-severity decomposition quality issue(s):")
        for f in high:
            print(f"  - {f['story_key']} [{f['dimension']}]: {f['problem']} "
                  f"-> {f['suggested_action']}")
        print()
        print("Revise the spec / stories (see docs/DECOMPOSITION_REVIEW.md), then "
              "re-run. Set decomposition.quality_enforce=false to downgrade this "
              "to an advisory warning.")
        print("=========================================================")
        node_state["decomposition_quality_gap"] = True
        out["exit_code"] = 1

    return out


def route_after_decomposition_quality(state: dict[str, Any]) -> str:
    """Enforced high-severity gap -> END (bounded, one shot); else the STORIES
    gate (human_gatekeeper_node)."""
    from langgraph.graph import END

    ns = state.get("node_state", {}) or {}
    if ns.get("decomposition_quality_gap"):
        return END
    return "human_gatekeeper_node"


__all__ = [
    "deterministic_findings", "review_decomposition_quality",
    "render_review_doc", "decomposition_quality_review_node",
    "route_after_decomposition_quality",
]
