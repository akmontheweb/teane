"""Deterministic reconciler: SPEC_REQUIREMENTS.md is the source of truth.

Runs after ``decomposition_node`` in agile mode. Parses
``docs/SPEC_REQUIREMENTS.md`` directly, then rewrites the workspace's
``features`` and ``stories`` rows using spec-authored IDs
(``FEAT-NNN``, ``STORY-NNN``, ``STORY-NFR-NNN``).  LLM-produced
``scope_files`` are preserved by matching LLM story rows to spec
stories on ``story_key`` first, then by title similarity.

Motivation — the decomposition LLM has three observed failure modes
that this reconciler contains:

1. Silently renumbering ``STORY-NNN`` → ``STORY-N``. The old prompt
   at ``_build_decomposition_prompt`` even instructed this
   explicitly, and ``story_state.create_stories`` overwrites
   whatever key the LLM sent. Result: downstream ``depends_on``
   refs inherited from the spec become dangling.
2. Dropping stories when the spec exceeds ``MAX_STORIES_PER_PASS``.
   The prompt tells the LLM to "merge the closest-coupled ones and
   put the leftovers in a final polish story". Real specs with 40+
   stories collapse to 16 silently.
3. Fabricating features that don't exist in the spec (e.g. bundling
   enabler stories into a synthesised "Platform" bucket instead of
   parking each ``STORY-NFR-NNN`` under the parent feature the spec
   nominates).

The reconciler eliminates all three by making the spec authoritative
for structure. The planner's output is retained for what the spec does not
say: each matched story's ``scope_files``, its ``depends_on`` (renamed to
spec keys) and the requirements it cited (its ``story_satisfies_req``
links).
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Optional

from harness import spec_criteria
from harness import story_state
from harness.architecture_inventory import parse_inventory
from harness.req_ids import canonicalize_req_key

# Unicode HYPHEN variants (U+2010/2011/2012/2043/2212/FE63/FF0D) the synthesis
# LLM emits in identifier keys instead of ASCII `-`. Folded to `-` before the
# key regexes below run. Deliberately EXCLUDES em/en-dash (U+2013/2014/2015)
# because those serve as the key/title SEPARATOR in the heading patterns —
# folding them would break parsing rather than fix it (lumina 019fce5c).
_KEY_HYPHEN_TO_ASCII = str.maketrans({
    "‐": "-", "‑": "-", "‒": "-", "⁃": "-",
    "−": "-", "﹣": "-", "－": "-",
})

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Structural regexes — SPEC_REQUIREMENTS.md Agile format (Path A)
# ---------------------------------------------------------------------------

# ``### Feature: FEAT-001 — Company Search & Filing Discovery``
#
# 2026-08-05 fix (lumina 019fd333) — the synthesis LLM emitted feature
# headings at level-2 (``## Feature: FEAT-001 — …``) while this pattern
# floored at 3 hashes. Result: ZERO features parsed, every story orphaned
# onto the synthesised PLATFORM feature, and FEAT-001..003 + their parent
# EPIC flagged as having no satisfying story — a spurious coverage gap that
# gap-fill can't close (its appended stories are orphaned too), forcing a
# needless HITL. A ``FEAT-\d+`` key with a dash + title is unambiguously a
# feature heading, so accepting level-2 carries no false-promotion risk
# (unlike the bare ``## Story:`` page-title case guarded above).
_FEAT_RE = re.compile(
    # Same format-variance tolerance as the story pattern above: optional
    # section number, optional ``Feature:`` label, any dash separator.
    r"^#{2,6}\s+(?:[\d.]+\s+)?(?:Feature:\s+)?(FEAT-\d+)\s*[–—\-]\s*(.+?)\s*$",
    re.M,
)

# Story headings — accepts both level-4 (regular stories under a
# feature) and level-3 (enabler stories often live at feature depth
# in SAFe specs).
#
#   ``#### Story: STORY-001 — Ticker & Name Search``     (level 4)
#   ``#### Enabler Story: STORY-NFR-006 — Doc Caching``  (level 4)
#   ``### Enabler Story: STORY-NFR-001 — Perf``          (level 3)
#
# 2026-07-04 fix — the ciod spec used ``### Enabler Story`` (level 3)
# and the strict ``^####`` prefix silently skipped every enabler
# story. All six of ciod's ``STORY-NFR-*`` requirements ended up in
# the ``requirements`` table (parsed by ``req_ids`` with a looser
# heading regex) but never landed in ``stories`` → the identity-link
# fix from earlier in the day had nothing to link. Loosening the
# heading level closes the gap without breaking existing
# ``#### Story`` layouts.
#
# Level range: at LEAST 3 hashes (SAFe convention floor) and up to
# 6 (Markdown's max h6). Uses a bounded quantifier so a stray
# ``## Story:`` at page-title level doesn't get promoted.
_STORY_RE = re.compile(
    # Tolerant of the synthesis LLM's heading-format variance — each run rolls
    # a different shape (lumina 019fce5c / 019fd299):
    #   ``### Story: STORY-001 — Title``        (labelled, em-dash)
    #   ``### STORY-NFR-001 — Title``           (bare NFR, no label)
    #   ``### 5.1 STORY-001 – Title``           (section number, en-dash)
    # So: an optional section number (``5.1 ``), an optional ``(Enabler )Story:``
    # label, and ANY dash variant (en/em/ASCII) as the key/title separator are
    # all accepted. The ``STORY-`` key is still required (folded to ASCII
    # upstream), so this can't false-match non-story headings; without it the
    # reconciler can't rebuild the story from the spec, its requirement gets no
    # satisfying story, and the coverage gate trips.
    r"^#{3,6}\s+(?:[\d.]+\s+)?(?:(?:Enabler\s+)?Story:\s+)?"
    r"(STORY-[\w-]+)\s*[–—\-:]\s*(.+?)\s*$",
    re.M,
)

_ANY_HEADING_RE = re.compile(r"^(#{1,6})[ \t]", re.M)

# ``**Parent feature:** FEAT-001``
# Case-insensitive: a spec that capitalizes "Feature" must still link its
# stories to the parent feature. When this silently returned None the
# story→feature edge was never written and the feature read as untraced
# (the audit now also rolls coverage up structurally — see
# story_state.requirements_without_satisfying_story — but the direct edge
# should still be populated).
_PARENT_FEAT_RE = re.compile(r"\*\*Parent feature:\*\*\s+(FEAT-\d+)", re.IGNORECASE)

# ADR-0004: a constraint NFR embedded into a functional story tags each folded
# acceptance criterion ``[NFR:<policy>] …`` (policy = decomposition._norm_nfr_key,
# e.g. ``NFR-002``). Used to detect which NFRs were actually embedded and to
# carry their requirement coverage onto the absorbing functional stories.
_NFR_AC_TAG_RE = re.compile(r"\[NFR:([^\]]+)\]")

# ``**Parent epic:** EPIC-001`` — declared inside a feature body.
# Used by the reconciler to write ``story_satisfies_req`` edges from
# each story up through its feature to the enclosing epic, so
# structural parent requirements (EPIC / FEAT rows) are traced by
# their descendants and don't linger in the "untraced" report.
_PARENT_EPIC_RE = re.compile(r"\*\*Parent epic:\*\*\s+(EPIC-\d+)")

# ` ```gherkin ... ``` ` blocks inside a story body
_GHERKIN_BLOCK_RE = re.compile(r"```gherkin\s*\n(.+?)\n```", re.S)

# ``Scenario: <title>`` inside a Gherkin block
_SCENARIO_RE = re.compile(r"^\s*Scenario:\s*(.+?)\s*$", re.M)

def _strip_blockquotes(body: str) -> str:
    return spec_criteria.strip_blockquotes(body)


def _extract_acceptance_criteria(body: str) -> list[str]:
    """Acceptance-criteria titles from a story body ([] when it records none)."""
    return [c.title for c in spec_criteria.parse_criteria(body)]

# Story intent lines — reconstructed into ``description``
_AS_A_RE = re.compile(r"\*\*As a\*\*\s+(.+?)\s*\n", re.M)
_I_WANT_RE = re.compile(r"\*\*I want\*\*\s+(.+?)\s*\n", re.M)
_SO_THAT_RE = re.compile(r"\*\*So that\*\*\s+(.+?)\s*\n", re.M)


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def story_spans(text: str) -> list[tuple[str, str, int, int]]:
    """``(story_key, title, start, end)`` of each story's text.

    Offsets also hold for ``text`` before hyphen folding, which preserves
    length; the titles are read from ``text`` as given, so they keep the
    characters the model wrote (a folded title never matched the criteria
    parsed from the unfolded spec). A heading inside a code fence is not a
    story, and ``STORY-1`` and ``STORY-001`` are one story.
    """
    original = text
    text = text.translate(_KEY_HYPHEN_TO_ASCII)
    fences = spec_criteria.fenced_blocks(text)
    starts = [
        (m.start(), m.group(1), original[m.start(2):m.end(2)].strip())
        for m in _STORY_RE.finditer(text)
        if not spec_criteria.in_fence(fences, m.start())
    ]
    out: list[tuple[str, str, int, int]] = []
    seen: set[str] = set()
    for i, (start, key, title) in enumerate(starts):
        # Some specs list an enabler story once under its parent feature
        # AND again in a standalone NFR appendix. First occurrence wins:
        # it's the one that carries the explicit ``**Parent feature:**``
        # marker (the appendix copy usually doesn't).
        if story_state._canon(key) in seen:
            logger.info(
                "[spec_reconciler] spec has duplicate %s heading — keeping "
                "first occurrence, ignoring subsequent",
                key,
            )
            continue
        seen.add(story_state._canon(key))
        # A story body ends at the next story heading OR the next feature
        # heading — whichever comes first.
        candidates: list[int] = []
        if i + 1 < len(starts):
            candidates.append(starts[i + 1][0])
        next_feat = next(
            (m for m in _FEAT_RE.finditer(text, start + 1)
             if not spec_criteria.in_fence(fences, m.start())), None)
        if next_feat is not None:
            candidates.append(next_feat.start())
        # A heading above the story's own level opens another part of the
        # document. Without this the last story ran to the end of the file
        # and took the traceability matrix, the assumptions and the
        # ``Checked by hand`` table with it (lumina 01a25661 review: a
        # numbered ``## 8. Traceability Matrix`` went into every prompt
        # about STORY-NFR-004).
        level = len(text[start:].split(None, 1)[0])
        for heading in _ANY_HEADING_RE.finditer(text, start + 1):
            if len(heading.group(1)) < level and not spec_criteria.in_fence(fences, heading.start()):
                candidates.append(heading.start())
                break
        out.append((key, title, start, min(candidates) if candidates else len(text)))
    return out


def parse_spec_requirements(text: str) -> dict[str, Any]:
    """Extract features and stories from a SPEC_REQUIREMENTS.md agile-format text.

    Returns::

        {
            "features": [
                {"feature_key": "FEAT-001", "name": "...", "description": ""},
                ...,
            ],
            "stories": [
                {
                    "story_key": "STORY-001",
                    "title": "...",
                    "feature": "FEAT-001",
                    "description": "As a ..., I want ..., so that ...",
                    "acceptance_criteria": ["Scenario title", ...],
                },
                ...,
            ],
        }
    """
    # Fold Unicode HYPHEN variants (but NOT em/en-dash) to ASCII `-` before the
    # identifier regexes run. The synthesis LLM sometimes writes keys with
    # U+2011 non-breaking hyphens (``STORY‑001``); the ASCII-`-` key patterns
    # then miss every heading, parse_spec_requirements returns nothing, and the
    # reconciler fail-fasts the whole build on a phantom requirement-coverage gap
    # (lumina 019fce5c). A hyphen-ONLY fold is required — the regexes use the
    # em-dash ``—`` as the key/title separator, so a blanket normalize_dashes
    # (which folds em/en-dash too) would destroy the separator instead. Length-
    # preserving, so any offsets stay valid.
    original = text
    text = text.translate(_KEY_HYPHEN_TO_ASCII)
    features: list[dict[str, Any]] = []
    feat_matches = list(_FEAT_RE.finditer(text))
    for i, m in enumerate(feat_matches):
        # Body spans from THIS feature heading to the next feature
        # heading (or EOF for the last feature). Used to locate the
        # ``**Parent epic:** EPIC-N`` line for structural
        # traceability. 2026-07-04 extension — closes the ciod v12
        # 15/26 epic/feature gap.
        body_start = m.start()
        body_end = (
            feat_matches[i + 1].start()
            if i + 1 < len(feat_matches) else len(text)
        )
        body = text[body_start:body_end]
        pe = _PARENT_EPIC_RE.search(body)
        features.append({
            "feature_key": m.group(1),
            "name": m.group(2).strip(),
            "description": "",
            "parent_epic": pe.group(1) if pe else None,
        })

    stories: list[dict[str, Any]] = []
    for key, title, start, end in story_spans(original):
        body = text[start:end]

        pf = _PARENT_FEAT_RE.search(body)
        parent_feature = pf.group(1) if pf else None

        # From the text as written, not the key-folded copy: a criterion
        # title with a non-breaking hyphen is stored and looked up as it is.
        criteria = spec_criteria.parse_criteria(original[start:end])

        description = _reconstruct_intent(body)

        stories.append({
            "story_key": key,
            "title": title,
            "feature": parent_feature,
            "description": description,
            "acceptance_criteria": [c.title for c in criteria],
            "criteria": criteria,
        })
    return {"features": features, "stories": stories}


def _reconstruct_intent(body: str) -> str:
    a = _AS_A_RE.search(body)
    iw = _I_WANT_RE.search(body)
    st = _SO_THAT_RE.search(body)
    if a and iw and st:
        return (
            f"As a {a.group(1).strip()}, "
            f"I want {iw.group(1).strip()}, "
            f"so that {st.group(1).strip()}."
        )
    return ""


# ---------------------------------------------------------------------------
# Fuzzy match — LLM story → spec story
# ---------------------------------------------------------------------------

_MATCH_THRESHOLD = 0.55


def _normalize(s: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s or "")).strip().lower()


def _title_similarity(a: str, b: str) -> float:
    """Symmetric similarity: 50% word-set Jaccard + 50% sequence ratio."""
    na, nb = _normalize(a), _normalize(b)
    if not na or not nb:
        return 0.0
    words_a, words_b = set(na.split()), set(nb.split())
    jacc = len(words_a & words_b) / max(len(words_a | words_b), 1)
    seq = SequenceMatcher(None, na, nb).ratio()
    return 0.5 * jacc + 0.5 * seq


#: What a stored story under a spec story's own key gains over a match by
#: title alone. The planner keeps the keys it was given (create_stories keeps
#: planner keys), so a reworded title under its own key is still that story;
#: a story stored under another story's key (lumina 01a255c8, numbered in the
#: planner's order) still goes to the story whose title it has, because the
#: two title matches together outweigh two key matches with unrelated titles.
_KEY_MATCH_BONUS = 0.5

#: A stored story under a spec story's key is that story only when something
#: besides the key says so (the key can be reused by a story that replaced
#: it): a criterion they share (titles at least this alike), or a share of the
#: words that carry meaning in the shorter of the two, read from the title and
#: what the user wants — less of them within the same feature, since a
#: reworded story often keeps only a third. Neither the feature alone nor
#: character similarity says it (review of b52d2fa: 41 of 110 unrelated
#: lumina pairs still matched; with these floors 4 of 210 do, pairs such as
#: import and export whose titles match them anyway).
_KEY_CRITERION_FLOOR = 0.8
_KEY_WORD_FLOOR = 0.5
_KEY_SAME_FEATURE_WORD_FLOOR = 0.3

_COMMON_WORDS = frozenset(
    "a an and are as at be by can for from has have i in into is it its my need new "
    "of on only or so than that the their them then there this to up via want when "
    "where which will with without all any each not".split())

#: What the user wants ends at "so that" or the end of its line, not at the
#: first full stop (".ics", "e.g.", "v2.0").
_WANT_RE = re.compile(
    r"\bI\s+(?:want|need)\s+(?:to\s+)?(.+?)(?:,?\s+so\s+that\b|\.?[ \t]*(?:\n|$))",
    re.I | re.S)


def _want(description: Any) -> str:
    """What a story's ``As a …, I want …, so that …`` description says the
    user wants; the description itself when it is not in that form."""
    text = str(description or "").strip()
    found = _WANT_RE.search(text)
    return found.group(1).strip() if found else text


def _content_words(text: str) -> set[str]:
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in _normalize(text).split()
            if len(w) > 1 and w not in _COMMON_WORDS}


def _key_match_supported(spec: dict[str, Any], stored: dict[str, Any]) -> bool:
    """Whether a stored story under a spec story's key is that story.

    A stored story that records neither a description nor criteria has only
    its key to go by, so the key stands."""
    described = all(str(s.get("description") or "").strip() for s in (spec, stored))
    mine = spec.get("acceptance_criteria") or []
    theirs = stored.get("acceptance_criteria") or []
    if not described and not (mine and theirs):
        return True
    if any(_title_similarity(a, b) >= _KEY_CRITERION_FLOOR for a in mine for b in theirs):
        return True
    words = [
        _content_words(f"{s['title']} {_want(s.get('description')) if described else ''}")
        for s in (spec, stored)]
    smaller = min(len(w) for w in words)
    feature = str(spec.get("feature") or "").strip().upper()
    same_feature = bool(feature) and feature == str(
        stored.get("feature_key") or "").strip().upper()
    floor = _KEY_SAME_FEATURE_WORD_FLOOR if same_feature else _KEY_WORD_FLOOR
    return bool(smaller) and len(words[0] & words[1]) / smaller >= floor


def _max_weight_assignment(weights: list[list[float]]) -> list[tuple[int, int]]:
    """The ``(row, column)`` pairs of a maximum-weight assignment of the rows
    of ``weights`` to its columns (Kuhn–Munkres). Every weight is ≥ 0; a pair
    of weight 0 is no better than none and is left out."""
    rows = len(weights)
    cols = len(weights[0]) if rows else 0
    n = max(rows, cols)
    if not n:
        return []
    top = max((w for row in weights for w in row), default=0.0)
    # Square cost matrix to minimise; padding rows and columns cost ``top``
    # (weight 0).
    cost = [[top - (weights[i][j] if i < rows and j < cols else 0.0)
             for j in range(n)] for i in range(n)]
    inf = float("inf")
    u, v = [0.0] * (n + 1), [0.0] * (n + 1)
    owner = [0] * (n + 1)          # owner[j]: the row assigned to column j (1-based)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        owner[0] = i
        j0 = 0
        least = [inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = owner[j0], inf, 0
            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < least[j]:
                    least[j], way[j] = cur, j0
                if least[j] < delta:
                    delta, j1 = least[j], j
            for j in range(n + 1):
                if used[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    least[j] -= delta
            j0 = j1
            if owner[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            owner[j0] = owner[j1]
            j0 = j1
    return [(owner[j] - 1, j - 1) for j in range(1, n + 1)
            if owner[j] and owner[j] - 1 < rows and j - 1 < cols
            and weights[owner[j] - 1][j - 1] > 0]


def _match_llm_to_spec(
    spec_stories: list[dict[str, Any]],
    llm_stories: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Return ``spec_story_key → LLM story dict``.

    One assignment of stored stories to spec stories, the one whose matches
    are best taken together. A pair may match when the stored story is under
    the spec story's key, or when their titles are at least
    ``_MATCH_THRESHOLD`` alike; it scores its title similarity, plus
    ``_KEY_MATCH_BONUS`` under the same key. A spec story with no match keeps
    empty ``scope_files``.

    Deciding story by story went wrong both ways. Trusting the key alone
    handed each spec story its neighbour's files, criteria and requirement
    links when the planner numbered stories in its own order (lumina
    01a255c8). Un-matching a key whenever another spec story's title was
    closer stripped a reworded story of its match even when that other spec
    story kept its own (lumina 01a25661 review: spec STORY-006 "Update an
    existing birthday record" lost stored STORY-006 "Edit a birthday record"
    to spec STORY-008 "View a birthday record", which then matched its own
    stored story anyway, and STORY-006 was logged as drift).
    """
    def canon(key: Any) -> str:
        return story_state._canon(str(key or ""))

    weights = []
    for spec in spec_stories:
        row = []
        for ll in llm_stories:
            score = _title_similarity(spec["title"], ll["title"])
            same_key = (canon(spec["story_key"]) == canon(ll["story_key"])
                        and _key_match_supported(spec, ll))
            row.append(score + _KEY_MATCH_BONUS if same_key
                       else score if score >= _MATCH_THRESHOLD else 0.0)
        weights.append(row)
    by_key: dict[str, dict[str, Any]] = {}
    for i, j in sorted(_max_weight_assignment(weights)):
        spec, ll = spec_stories[i], llm_stories[j]
        by_key[spec["story_key"]] = ll
        if canon(spec["story_key"]) == canon(ll["story_key"]):
            continue
        if any(canon(s["story_key"]) == canon(ll["story_key"]) for s in spec_stories):
            logger.warning(
                "[spec_reconciler] stored %s %r is matched to spec %s %r by "
                "title (%.2f), not to the spec story of its own key — not "
                "matched by key.", ll["story_key"], ll["title"],
                spec["story_key"], spec["title"],
                _title_similarity(spec["title"], ll["title"]))
        else:
            logger.debug(
                "[spec_reconciler] fuzzy match %.2f: spec %s (%r) ← LLM %s (%r)",
                weights[i][j], spec["story_key"], spec["title"],
                ll["story_key"], ll["title"])
    matched = {id(ll) for ll in by_key.values()}
    llm_unused = [ll for ll in llm_stories if id(ll) not in matched]

    if llm_unused:
        # Finsearch session 44c5e194 root cause B1: this was an INFO
        # log and got ignored. Bump to WARNING and be explicit about
        # what the operator should check — either SPEC_REQUIREMENTS.md
        # is missing rows the planner invented, or the planner
        # hallucinated stories that shouldn't have been created.
        # Either way, the run will produce features that no story
        # attribution can point at.
        first5 = ", ".join(
            f"{s['story_key']}={s['title']!r}" for s in llm_unused[:5]
        )
        logger.warning(
            "[spec_reconciler] SPEC DRIFT: %d LLM-invented story(s) "
            "have no counterpart in SPEC_REQUIREMENTS.md — the planner "
            "hallucinated them, or the spec is missing rows. Either "
            "add them to docs/SPEC_REQUIREMENTS.md (with feature + "
            "acceptance criteria) or fix the planner prompt before "
            "the next run. First 5: %s",
            len(llm_unused), first5,
        )
        # Full list at DEBUG for the operator digging in later.
        if len(llm_unused) > 5:
            logger.debug(
                "[spec_reconciler] full drift list: %s",
                ", ".join(
                    f"{s['story_key']}={s['title']!r}" for s in llm_unused
                ),
            )
    return by_key


# ---------------------------------------------------------------------------
# DB rewrite
# ---------------------------------------------------------------------------


def _wipe_workspace(conn: sqlite3.Connection, workspace: str) -> None:
    """Delete stories/features rows for ``workspace``.

    FK cascade wipes ``acceptance_criteria``, ``batch_stories``,
    ``defects``, ``file_links``, ``commits``, ``story_satisfies_req``,
    and ``test_verifies_ac`` transitively via ``story_id``. The
    ``foreign_keys=ON`` pragma is set by ``story_state.open_story_db``.
    """
    conn.execute("DELETE FROM stories WHERE workspace=?", (workspace,))
    conn.execute("DELETE FROM features WHERE workspace=?", (workspace,))


def _insert_features(
    conn: sqlite3.Connection,
    workspace: str,
    features: list[dict[str, Any]],
    now: str,
) -> dict[str, int]:
    """Insert features. Returns ``feature_key → feature_id``.

    Deduplicates by ``feature_key`` (first wins). A spec parse can emit two
    features sharing a key (duplicate or merged headings); the table carries a
    ``UNIQUE(workspace, feature_key)`` constraint, so a raw re-insert raises
    ``IntegrityError``, aborts reconcile, and leaves the build with zero
    stories → no code generated at all (lumina 019ff55f crashed here at
    decomposition). Skipping the duplicate self-heals, mirroring the story_key
    dedup in ``reconcile_workspace_from_spec``.
    """
    ids: dict[str, int] = {}
    for f in features:
        fk = f["feature_key"]
        if fk in ids:
            logger.warning(
                "[spec_reconciler] duplicate feature_key %r in parsed spec — "
                "keeping first, skipping duplicate.", fk,
            )
            continue
        cur = conn.execute(
            "INSERT INTO features(workspace, feature_key, name, description, created_at)"
            " VALUES(?, ?, ?, ?, ?)",
            (workspace, fk, f["name"], f.get("description", ""), now),
        )
        ids[fk] = int(cur.lastrowid)
    return ids


def _insert_story(
    conn: sqlite3.Connection,
    workspace: str,
    story_key: str,
    feature_id: int,
    title: str,
    description: str,
    scope_files: list[str],
    now: str,
    depends_on: Optional[list[str]] = None,
) -> int:
    cur = conn.execute(
        "INSERT INTO stories("
        " workspace, story_key, feature_id, title, description,"
        " depends_on, scope_files, status, external_ref, build_kind, cr_ids,"
        " created_at"
        ") VALUES(?, ?, ?, ?, ?, ?, ?, 'planned', NULL, 'greenfield', NULL, ?)",
        (
            workspace, story_key, feature_id, title, description,
            json.dumps(list(depends_on or [])),
            json.dumps(list(scope_files or [])), now,
        ),
    )
    return int(cur.lastrowid)


def _carried_dependencies(
    parsed_stories: list[dict[str, Any]],
    matches: dict[str, dict[str, Any]],
) -> tuple[dict[str, list[str]], list[str]]:
    """``({spec story key: its dependencies in spec keys}, [dropped])``.

    The planner's ``depends_on`` names stored stories; each stored story the
    reconciler matched is now its spec story, so each dependency is renamed
    to that spec key. A dependency on a stored story no spec story matched,
    or on a spec story not being written, cannot be kept and is reported.
    Before, every story was rewritten with ``depends_on = []`` and the
    planner's ordering was lost on every build.
    """
    canon = story_state._canon
    written = {canon(s["story_key"]) for s in parsed_stories}
    spec_of_stored = {
        canon(hit["story_key"]): canon(spec_key)
        for spec_key, hit in matches.items()
        if canon(spec_key) in written
    }
    out: dict[str, list[str]] = {}
    dropped: list[str] = []
    for spec_key, hit in matches.items():
        own = canon(spec_key)
        if own not in written:
            continue
        deps: list[str] = []
        for dep in hit.get("depends_on") or []:
            target = spec_of_stored.get(canon(str(dep)))
            if target is None:
                dropped.append(f"{own} → {dep}")
            elif target != own and target not in deps:
                deps.append(target)
        out[own] = deps
    return out, dropped


@dataclass
class _Layered:
    """What :func:`_apply_layers` decided: files given to stories, dependency
    edges added and dropped."""
    scope: dict[str, list[str]] = field(default_factory=dict)
    added: int = 0
    dropped: int = 0


def _apply_layers(
    parsed: dict[str, Any], spec_text: str, spec_path: str,
    carried_deps: dict[str, list[str]], matches: dict[str, dict[str, Any]],
) -> _Layered:
    """Layer a parsed specification in place (ADR-0019); a no-op when the
    specification declares no layers.

    Features are sorted by layer (``parsed["features"]``, so their ids ascend
    in layer order and the planner meets the foundation first). ``carried_deps``
    gets the dependencies :func:`harness.layering.dependencies` gives, and loses
    the planner's that point from a lower layer to a higher one: those are the
    planner's reading of an order the layers have already settled. Files of the
    architecture no story names go to the story that owns their layer."""
    from harness import layering

    out = _Layered()
    structure = layering.parse(spec_text)
    if not structure.layered:
        return out
    layers = layering.story_layers(spec_text)
    parsed["features"] = layering.sort_features(
        parsed["features"], layering.feature_layers(spec_text))
    written = {story_state._canon(s["story_key"]) for s in parsed["stories"]}
    for key, deps in layering.dependencies(spec_text).items():
        if key not in written:
            continue
        mine = carried_deps.setdefault(key, [])
        for dep in deps:
            if dep in written and dep not in mine:
                mine.append(dep)
                out.added += 1
    for key, deps in carried_deps.items():
        kept = [d for d in deps if not layering.points_up(d, key, layers)]
        if len(kept) != len(deps):
            out.dropped += len(deps) - len(kept)
            logger.warning(
                "[spec_reconciler] ADR-0019: %s does not wait for %s: a story "
                "waits only for the layers below its own.", key,
                ", ".join(d for d in deps if d not in kept))
            carried_deps[key] = kept
    arch_path = os.path.join(os.path.dirname(os.path.abspath(spec_path)), "SPEC_ARCHITECTURE.md")
    try:
        with open(arch_path, "r", encoding="utf-8") as fh:
            inventory = [f.path for f in parse_inventory(fh.read()).files]
    except OSError:
        inventory = []
    if inventory:
        rows = [
            {"story_key": s["story_key"], "title": s["title"],
             "description": s.get("description", ""),
             "acceptance_criteria": s.get("acceptance_criteria") or [],
             "scope_files": list((matches.get(s["story_key"]) or {}).get("scope_files") or [])}
            for s in parsed["stories"]]
        # The files the planner gave each story count as owned too.
        out.scope = layering.scope_additions(rows, layers, inventory)
    logger.info(
        "[spec_reconciler] ADR-0019: stored in layers: %d dependency(ies) from "
        "the layers, %d upward one(s) dropped, %d file(s) given an owner.",
        out.added, out.dropped, sum(len(v) for v in out.scope.values()))
    return out


def _insert_acs(
    conn: sqlite3.Connection,
    workspace: str,
    story_id: int,
    story_key: str,
    acs: list[str],
) -> None:
    for i, text in enumerate(acs):
        conn.execute(
            "INSERT INTO acceptance_criteria("
            " workspace, story_id, ac_key, text, ordinal"
            ") VALUES(?, ?, ?, ?, ?)",
            (workspace, story_id, f"{story_key}.AC-{i + 1}", text, i),
        )


def _from_spec(folded: list[str], policy_titles: dict[str, list[str]]) -> list[str]:
    """The copies a story carries, restated from the specification.

    Decomposition decides which policies a story absorbs; the policy's block in
    the spec decides what its criteria say. Wording is carried over only for a
    policy the spec gives no criteria.
    """
    from harness.decomposition import _norm_nfr_key

    out: list[str] = []
    restated: set[str] = set()
    for text in folded:
        match = _NFR_AC_TAG_RE.match(text.lstrip())
        policy = _norm_nfr_key(match.group(1)) if match else ""
        titles = policy_titles.get(policy)
        if not titles:
            out.append(text)
        elif policy not in restated:
            restated.add(policy)
            out.extend(f"[NFR:{policy}] {title}" for title in titles)
    return out


def reconcile_workspace_from_spec(
    conn: sqlite3.Connection,
    workspace: str,
    spec_path: str,
    *,
    embed_constraint_nfrs: bool = False,
) -> dict[str, Any]:
    """Overwrite the workspace's stories/features rows with spec-authored data.

    LLM's ``scope_files`` are carried over by ``story_key`` (exact) or
    fuzzy title match. Everything else in ``stories`` / ``features`` /
    ``acceptance_criteria`` comes from the spec — EXCEPT that a story whose
    spec body yields zero acceptance criteria keeps the ACs decomposition
    persisted, rather than having them overwritten with an empty list.

    ``embed_constraint_nfrs`` (ADR-0004): when true, honor decomposition's
    constraint-NFR embed across the wipe. Decomposition folds a constraint NFR's
    ACs into the functional stories it constrains and DROPS the standalone NFR
    story from the DB — but this function re-parses the raw spec (which still
    lists that NFR), so without carry-forward it resurrects the NFR as a
    standalone PLATFORM story and loses the fold (the NFR-002 double-handling on
    session 01a007f3). We detect NFR stories decomposition dropped (in the spec
    but absent from the DB) and skip re-inserting them, and carry the folded
    ``[NFR:...]`` ACs from the DB functional stories onto their spec
    counterparts so coverage is preserved.
    """
    with open(spec_path, "r", encoding="utf-8") as fh:
        spec_text = fh.read()
    parsed = parse_spec_requirements(spec_text)

    llm_stories = story_state.list_stories(conn, workspace)
    llm_summary = {
        "story_count": len(llm_stories),
        "feature_count": len(story_state.list_features(conn, workspace)),
    }
    matches = _match_llm_to_spec(parsed["stories"], llm_stories)

    # ADR-0004 carry-forward — honor decomposition's constraint-NFR embed so
    # this reconcile doesn't resurrect an embedded NFR as a standalone story,
    # while KEEPING capability NFRs and preserving requirement coverage.
    folded_nfr_acs_by_llm_key: dict[str, list[str]] = {}
    embedded_nfr_policies: set[str] = set()
    if embed_constraint_nfrs:
        from harness.decomposition import (
            _is_nfr_story_key, _norm_nfr_key, nfr_policy_titles,
        )
        policy_titles = nfr_policy_titles(spec_text)
        # Snapshot the folded ``[NFR:<policy>]`` ACs decomposition wrote onto the
        # functional stories (BEFORE the wipe below cascades them away). Their
        # presence is the AUTHORITATIVE signal of which NFRs were ACTUALLY
        # embedded — NOT "absent from the DB": decomposition writes only
        # functional stories, so EVERY spec NFR story is absent (capability ones
        # included). Keying off absence wrongly dropped capability NFRs too and
        # left their requirements uncovered → fail-fast (regression 01a00dfb).
        # Only a story that matches a spec story is written, so only its fold
        # survives: a fold on an unmatched one counted as embedded dropped the
        # standalone NFR story and left its requirement uncovered.
        carried = {
            m["story_key"] for key, m in matches.items()
            if not _is_nfr_story_key(key)
        }
        for ll in llm_stories:
            if ll["story_key"] not in carried:
                continue
            try:
                acs = story_state.list_acceptance_criteria(
                    conn, workspace, ll["id"],
                )
            except Exception:  # noqa: BLE001 — never fail reconcile on a snapshot
                continue
            folded = [
                a["text"] for a in acs
                if isinstance(a.get("text"), str)
                and a["text"].lstrip().startswith("[NFR")
            ]
            if folded:
                folded_nfr_acs_by_llm_key[ll["story_key"]] = _from_spec(
                    folded, policy_titles)
        # The NFR policies that were actually embedded = those tagged onto a
        # functional story's ACs.
        for _acs in folded_nfr_acs_by_llm_key.values():
            for _ac in _acs:
                _m = _NFR_AC_TAG_RE.match(_ac.lstrip())
                if _m:
                    embedded_nfr_policies.add(_norm_nfr_key(_m.group(1)))
        # Drop ONLY spec NFR stories that were embedded; capability NFRs stay and
        # reconcile normally (their standalone story self-satisfies its req).
        embedded_nfr_keys = {
            story_state._canon(s["story_key"])
            for s in parsed["stories"]
            if _is_nfr_story_key(s["story_key"])
            and _norm_nfr_key(s["story_key"]) in embedded_nfr_policies
        }
        if embedded_nfr_keys:
            parsed["stories"] = [
                s for s in parsed["stories"]
                if story_state._canon(s["story_key"]) not in embedded_nfr_keys
            ]
            logger.info(
                "[spec_reconciler] ADR-0004: honoring decomposition's embed — "
                "not resurrecting %d embedded constraint-NFR story(ies) "
                "(folded into functional stories; requirement coverage carried "
                "onto them): %s",
                len(embedded_nfr_keys), ", ".join(sorted(embedded_nfr_keys)),
            )

    feature_keys = {f["feature_key"] for f in parsed["features"]}
    orphan_stories = [
        s for s in parsed["stories"]
        if not s["feature"] or s["feature"] not in feature_keys
    ]
    # Enabler stories often live under a standalone "### Enabler Stories —
    # Non-Functional Requirements" section without a per-story
    # ``**Parent feature:**`` line — they're cross-cutting concerns. Bundle
    # them into a synthesised ``PLATFORM`` feature so we don't silently
    # drop 10+ stories of NFR coverage.
    if orphan_stories:
        synth_key = "PLATFORM"
        if synth_key not in feature_keys:
            parsed["features"].append({
                "feature_key": synth_key,
                "name": "Platform (Non-Functional & Enabler Stories)",
                "description": (
                    "Synthesised bucket for spec-authored enabler stories "
                    "(NFRs, cross-cutting infra) that carry no explicit "
                    "**Parent feature:** marker."
                ),
            })
            feature_keys.add(synth_key)
        for s in orphan_stories:
            s["feature"] = synth_key
        logger.info(
            "[spec_reconciler] %d spec stories had no explicit parent "
            "feature — attached to synthesised %s: %s",
            len(orphan_stories), synth_key,
            ", ".join(s["story_key"] for s in orphan_stories),
        )
    orphan_stories_after = [
        s["story_key"] for s in parsed["stories"]
        if not s["feature"] or s["feature"] not in feature_keys
    ]

    # The planner's requirement links and dependencies, read before the wipe
    # below cascades them away, and carried onto the spec stories they match.
    llm_req_keys = story_state.requirement_keys_by_story(conn, workspace)
    carried_deps, dropped_deps = _carried_dependencies(parsed["stories"], matches)
    if dropped_deps:
        logger.warning(
            "[spec_reconciler] %d planner dependency(ies) name a story no spec "
            "story matched and are not kept: %s",
            len(dropped_deps), ", ".join(dropped_deps[:10]),
        )

    if llm_stories and not parsed["stories"]:
        # A specification whose story headings nothing parses is not one that
        # has no stories: wiping the decomposition for it would leave nothing
        # for the build, and a coverage failure later that hides the cause.
        raise ValueError(
            f"{spec_path} has no story headings the reconciler can read, but "
            f"{len(llm_stories)} stories are stored; the stored stories are kept. "
            "A heading is `### Story: STORY-001 — Title` (a dash or a colon after the key).")

    # ADR-0019: a specification written in layers is stored foundation first,
    # then interface, then experience, and each story waits for the layers
    # beneath it, whatever order the text and the planner gave.
    layered = _apply_layers(parsed, spec_text, spec_path, carried_deps, matches)

    now = story_state._utcnow_iso()
    with conn:
        _wipe_workspace(conn, workspace)
        feature_id_by_key = _insert_features(
            conn, workspace, parsed["features"], now,
        )
        # Snapshot the requirement universe AFTER wipe (which does NOT
        # touch ``requirements`` — cascades hit stories/features/ACs
        # only). Used below to write ``story_satisfies_req`` edges for
        # each spec-authored story.
        req_id_by_key: dict[str, int] = {
            r["req_key"]: r["id"]
            for r in story_state.list_requirements(conn, workspace)
        }
        # ADR-0004: map each embedded-NFR policy (e.g. ``NFR-002``) back to its
        # requirement key (e.g. ``STORY-NFR-002``) so a functional story that
        # absorbed the NFR can be linked as SATISFYING that requirement — the
        # standalone NFR story we dropped no longer provides the self-identity
        # link, so without this the requirement is left uncovered (01a00dfb).
        nfr_req_by_policy: dict[str, str] = {}
        if embed_constraint_nfrs and embedded_nfr_policies:
            from harness.decomposition import _is_nfr_story_key, _norm_nfr_key
            for _rk in req_id_by_key:
                if _is_nfr_story_key(_rk):
                    nfr_req_by_policy[_norm_nfr_key(_rk)] = _rk
        stories_written = 0
        links_written = 0
        seen_story_keys: set[str] = set()
        for spec in parsed["stories"]:
            fk = spec["feature"]
            if fk not in feature_id_by_key:
                continue
            # Fold the spec key to the DB storage form (canonical
            # zero-padded). The parser already produces canonical
            # form; ``_canon`` is idempotent so this is defence-in-
            # depth against a future spec parser change.
            spec_key = story_state._canon(spec["story_key"])
            # Dedupe by canonical story_key (first wins). ``stories`` carries a
            # ``UNIQUE(workspace, story_key)`` constraint, so a duplicate spec
            # story would raise ``IntegrityError`` and abort reconcile exactly
            # like the feature_key case above. Skipping self-heals instead.
            if spec_key in seen_story_keys:
                logger.warning(
                    "[spec_reconciler] duplicate story_key %r in parsed spec — "
                    "keeping first, skipping duplicate.", spec_key,
                )
                continue
            seen_story_keys.add(spec_key)
            llm_hit = matches.get(spec["story_key"])
            scope_files = list((llm_hit or {}).get("scope_files", []) or [])
            scope_files += [p for p in layered.scope.get(spec_key, []) if p not in scope_files]
            story_id = _insert_story(
                conn, workspace,
                story_key=spec_key,
                feature_id=feature_id_by_key[fk],
                title=spec["title"],
                description=spec["description"],
                scope_files=scope_files,
                now=now,
                depends_on=carried_deps.get(spec_key, []),
            )
            # ADR-0004: re-attach the folded [NFR:...] ACs decomposition wrote
            # onto this functional story so the embedded constraint survives the
            # wipe (dedup against the spec's own ACs).
            acs_to_insert = list(spec["acceptance_criteria"])
            # Defence in depth: this reconciler is authoritative over the AC
            # side table, so a spec the parser cannot read ACs out of does not
            # merely contribute nothing — it DELETES whatever decomposition
            # persisted a moment earlier. ``scope_files`` above is already
            # carried over from the LLM row for exactly this reason; ACs were
            # not, so one unrecognised markup shape (lumina 01a21c72's
            # blockquoted Gherkin) silently zeroed all 52 of them. Falling back
            # keeps the next unknown format a degradation instead of a wipe.
            if not acs_to_insert and llm_hit:
                carried = [
                    str(a).strip()
                    for a in (llm_hit.get("acceptance_criteria") or [])
                    if str(a).strip()
                ]
                if carried:
                    logger.warning(
                        "[spec_reconciler] %s: spec parsed 0 acceptance "
                        "criteria — carrying forward %d from decomposition "
                        "rather than overwriting them with nothing. The spec's "
                        "AC markup is likely a shape the parser does not "
                        "recognise; check docs/SPEC_REQUIREMENTS.md.",
                        spec_key, len(carried),
                    )
                    acs_to_insert = carried
            if embed_constraint_nfrs and llm_hit:
                _existing = set(acs_to_insert)
                for _ac in folded_nfr_acs_by_llm_key.get(llm_hit["story_key"], []):
                    if _ac not in _existing:
                        acs_to_insert.append(_ac)
                        _existing.add(_ac)
            _insert_acs(
                conn, workspace, story_id, spec_key,
                acs_to_insert,
            )
            stories_written += 1
            # Root-cause fix (2026-07-04) — ``_wipe_workspace`` above
            # cascades-deletes ``story_satisfies_req`` (FK on
            # story_id). Without re-populating the link table here, the
            # end-of-session traceability audit ALWAYS reports 0%
            # requirement coverage even when every spec story is
            # written to disk. Ciod session 523e86a7 hit this and
            # spun ~376 iterations in the traceability_block HITL loop
            # (see graph.route_after_installation_doc) before external
            # kill. The identity link (``story STORY-N`` satisfies
            # ``requirement STORY-N``) mirrors the SAFe spec convention
            # where every story heading is itself a requirement; when
            # the LLM's story cites additional ``requirement_keys``
            # (FEAT-*, FR-*, NFR-*), they are added on top: decomposition
            # wrote them as links, read above before the wipe (they were
            # once read from a ``requirement_keys`` field the stored story
            # never had, so none survived). Missing
            # requirement rows (rare — happens when the spec was
            # revised between ingest and reconcile) are logged but
            # do not abort — a broken spec must never poison the run.
            candidate_req_keys: set[str] = set()
            self_ref = spec["story_key"]
            if self_ref in req_id_by_key:
                candidate_req_keys.add(self_ref)
            for llm_key in (llm_req_keys.get(llm_hit["id"], []) if llm_hit else []):
                canonical = canonicalize_req_key(str(llm_key))
                if canonical in req_id_by_key:
                    candidate_req_keys.add(canonical)
            # ADR-0004: this functional story absorbed one or more embedded
            # constraint NFRs (each folded AC is tagged ``[NFR:<policy>]``); it
            # therefore SATISFIES those NFR requirements. Restores the coverage
            # the dropped standalone NFR stories used to provide via self-links.
            if nfr_req_by_policy and llm_hit:
                for _ac in folded_nfr_acs_by_llm_key.get(llm_hit["story_key"], []):
                    _m = _NFR_AC_TAG_RE.match(_ac.lstrip())
                    if _m:
                        _rk = nfr_req_by_policy.get(_norm_nfr_key(_m.group(1)))
                        if _rk:
                            candidate_req_keys.add(_rk)
            # Structural parent inference (2026-07-04) — the ciod v12
            # 15/26 traceability report showed 5 requirement rows
            # (1 EPIC + 4 FEATs) untraced because coverage was only
            # counted via story identity links. Every story implicitly
            # satisfies its parent feature (via ``spec['feature']``)
            # and, transitively, that feature's parent epic. Write
            # both edges here so structural requirements get traced by
            # their descendants — no dedicated feature/epic story is
            # required.
            if fk in req_id_by_key:
                candidate_req_keys.add(fk)
            for feat in parsed["features"]:
                if feat.get("feature_key") == fk:
                    parent_epic = feat.get("parent_epic")
                    if parent_epic and parent_epic in req_id_by_key:
                        candidate_req_keys.add(parent_epic)
                    break
            for rk in candidate_req_keys:
                cur = conn.execute(
                    "INSERT OR IGNORE INTO story_satisfies_req"
                    "(story_id, requirement_id) VALUES(?, ?)",
                    (story_id, req_id_by_key[rk]),
                )
                links_written += cur.rowcount or 0

    spec_criteria.log_report(
        spec_criteria.sync_from_spec(conn, workspace, spec_path))

    summary = {
        "features_written": len(feature_id_by_key),
        "stories_written": stories_written,
        "story_satisfies_req_written": links_written,
        "depends_on_carried": sum(len(d) for d in carried_deps.values()),
        "depends_on_dropped": len(dropped_deps),
        "spec_features_seen": len(parsed["features"]),
        "spec_stories_seen": len(parsed["stories"]),
        "orphan_stories": len(orphan_stories_after),
        "synth_platform_absorbed": len(orphan_stories),
        "llm_before": llm_summary,
        "fuzzy_matched": len(matches),
        "key_matched": sum(
            1 for spec_key, hit in matches.items()
            if story_state._canon(hit["story_key"]) == story_state._canon(spec_key)
        ),
        "unmatched_spec_stories": sum(
            1 for s in parsed["stories"] if s["story_key"] not in matches
        ),
    }
    logger.info(
        "[spec_reconciler] wrote %d features, %d stories, %d "
        "story_satisfies_req edges from spec; LLM had %d stories "
        "(%d matched by key, %d by title, %d spec stories unmatched); "
        "%d dependencies carried, %d dropped; orphaned %d",
        summary["features_written"], summary["stories_written"],
        summary["story_satisfies_req_written"],
        summary["llm_before"]["story_count"], summary["key_matched"],
        summary["fuzzy_matched"] - summary["key_matched"],
        summary["unmatched_spec_stories"], summary["depends_on_carried"],
        summary["depends_on_dropped"], summary["orphan_stories"],
    )
    return summary


# ---------------------------------------------------------------------------
# LangGraph node
# ---------------------------------------------------------------------------


SPEC_REQUIREMENTS_RELPATH = os.path.join("docs", "SPEC_REQUIREMENTS.md")


def spec_reconciler_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph node — reconcile workspace stories against SPEC_REQUIREMENTS.md.

    Runs after ``decomposition_node`` in agile mode. Makes the spec
    authoritative for feature/story IDs, titles, parent-feature links,
    and acceptance criteria. LLM ``scope_files`` are preserved via
    key/title match.

    On any failure sets ``reconcile_failed`` in ``node_state`` so the
    router can divert to HITL rather than presenting the LLM's
    renumbered STORIES.md to the operator.
    """
    workspace_path = state.get("workspace_path", "")
    workspace = story_state.app_name_for_workspace(workspace_path)
    spec_path = os.path.join(workspace_path, SPEC_REQUIREMENTS_RELPATH)

    # CR mode adds a slice of new stories on top of previously-done rows —
    # a blind wipe would destroy that history. Skip until we add a
    # scoped-to-planned reconcile mode.
    if state.get("change_request_mode"):
        logger.info(
            "[spec_reconciler] change_request_mode=True — skipping reconcile "
            "so historical done rows are preserved."
        )
        # No wipe, but the criteria must still say what the spec says.
        spec_criteria.sync_workspace(workspace_path)
        return {
            "node_state": {
                "current_node": "spec_reconciler",
                "reconciled": False,
                "skipped_reason": "change_request_mode",
            },
        }

    if not os.path.isfile(spec_path):
        logger.warning(
            "[spec_reconciler] %s not found — skipping reconcile "
            "(non-agile flow?)",
            spec_path,
        )
        return {
            "node_state": {
                "current_node": "spec_reconciler",
                "reconciled": False,
                "skipped_reason": "spec_missing",
            },
        }

    embed_nfrs = bool(
        ((state.get("harness_config") or {}).get("planning") or {}).get(
            "embed_constraint_nfrs", False)
    )
    conn = story_state.open_story_db()
    try:
        summary = reconcile_workspace_from_spec(
            conn, workspace, spec_path, embed_constraint_nfrs=embed_nfrs,
        )
        story_state.regenerate_markdown_views(conn, workspace_path)
    except Exception as e:
        conn.close()
        logger.exception("[spec_reconciler] failed: %s", e)
        return {
            "node_state": {
                "current_node": "spec_reconciler",
                "reconcile_failed": True,
                "error": str(e),
            },
        }

    # P1 fail-fast requirement-coverage check. This is the SAME audit the
    # end-of-run traceability gate (installation_doc_node) runs — but a full
    # build and token budget later. Catching an untraced requirement HERE,
    # right after decomposition+reconcile, lets the operator fix the spec /
    # decomposition and re-run before spending any of it. Coverage rolls up
    # the parent hierarchy (story→feature→epic), so only a genuinely
    # uncovered requirement trips this. Fail-open: a coverage-check error must
    # never block the run on its own — the end gate stays as the backstop.
    untraced: list[dict[str, Any]] = []
    try:
        untraced = story_state.requirements_without_satisfying_story(
            conn, workspace,
        )
    except Exception as e:  # noqa: BLE001
        logger.debug(
            "[spec_reconciler] early coverage check failed (%s); deferring "
            "to the end-of-run gate.", e,
        )
    finally:
        conn.close()

    node_state: dict[str, Any] = {
        "current_node": "spec_reconciler",
        "reconciled": True,
        **summary,
    }
    out: dict[str, Any] = {"node_state": node_state}

    if not untraced:
        logger.info(
            "[spec_reconciler] requirement coverage complete — every "
            "requirement has a satisfying story (hierarchy rollup applied)."
        )
        return out

    keys = [str(u.get("req_key")) for u in untraced]
    tr_cfg = (state.get("harness_config") or {}).get("traceability", {})
    enforce = bool(tr_cfg.get("enforce", True))
    enforce_reqs = bool(tr_cfg.get("enforce_reqs", enforce))
    logger.warning(
        "[spec_reconciler] %d requirement(s) have no satisfying story after "
        "decomposition: %s (enforce_reqs=%s)",
        len(untraced), ", ".join(keys), enforce_reqs,
    )
    if enforce_reqs:
        print()
        print("========= REQUIREMENT COVERAGE GAP (post-decomposition) =========")
        print(f"{len(untraced)} requirement(s) have no story that satisfies them:")
        for u in untraced:
            print(f"  - {u.get('req_key')} [{u.get('kind')}] {u.get('title')}")
        print()
        print("Decomposition produced no story covering these. Revise the spec")
        print("(docs/SPEC_REQUIREMENTS.md) or the decomposition and re-run.")
        print("Failing fast now saves the full build budget the end-of-run")
        print("traceability gate would spend before reporting the same gap.")
        print("Set traceability.enforce_reqs=false in config/config.json to")
        print("downgrade this to a warning (NOT RECOMMENDED).")
        print("=================================================================")
        node_state["early_req_coverage_gap"] = True
        out["exit_code"] = 1

    return out
