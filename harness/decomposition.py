"""LangGraph node that decomposes the approved requirements spec into stories.

This is the entry point of the Agile / per-story TDD path:

    human_gatekeeper(ARCHITECTURE) → decomposition_node
                                       → human_gatekeeper(STORIES)
                                       → batch_planner_node …

The node:

1. Reads ``<workspace>/docs/SPEC_REQUIREMENTS.md`` (and, when present,
   ``SPEC_ARCHITECTURE.md``) as the source material.
2. Calls the planning LLM with a structured prompt that asks for a
   list of vertical-slice stories, each with acceptance criteria,
   dependencies, and a scope_files hint.
3. Persists the stories into ``<workspace>/.teane/state.db`` via
   ``harness.story_state.create_stories``.
4. Regenerates ``docs/STORIES.md`` from the DB so the STORIES
   gatekeeper has a fresh view to show the operator.

Since v6 the LLM's output is enrichment only: ``harness.spec_reconciler``
runs immediately after this node and rewrites the workspace's story
rows using spec-authored IDs (``STORY-NNN``, ``STORY-NFR-NNN``) parsed
directly from ``SPEC_REQUIREMENTS.md``. The LLM's ``scope_files`` hints
are preserved by story-key or fuzzy-title match. This node therefore
no longer caps its output — a spec with 50 stories yields 50 stories in
the DB regardless of the LLM's compression tendencies.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)


MAX_STORIES_PER_AUGMENT_PASS = 50
"""Soft cap for the change-request augment path only.

Initial decomposition is uncapped because ``harness.spec_reconciler`` runs
downstream and enforces spec-authored coverage. The reconciler explicitly
skips ``change_request_mode`` to preserve historical ``done`` rows, so
the CR augment path has no downstream safety net — this cap catches an
LLM that fans out into a large synthetic story set from a small CR file.
A single CR that materially exceeds this bound should be split.
"""


_FRONTEND_PATH_ROOTS = (
    "client/", "frontend/", "web/", "ui/", "webapp/", "app/src/",
)
"""Path prefixes that indicate a file lives in the web frontend.

Used by :func:`_enforce_stack_on_scope_files` to decide whether a `.js`/
`.jsx` entry in ``scope_files`` should be rewritten to `.tsx` — the
supported web stack is React + TypeScript + Tailwind, so plain JS/JSX
under these roots is always a stack violation, but the same extensions
elsewhere (``webpack.config.js``, ``.eslintrc.js``, ``jest.config.js``)
are legitimate config and left untouched.
"""

_FRONTEND_PATH_MARKERS = (
    "/src/components/", "/src/pages/", "/src/hooks/", "/src/routes/",
    "/src/features/", "/src/lib/",
)
"""Substrings that mark a path as living inside a frontend source tree
even when the top-level root isn't one of the ``_FRONTEND_PATH_ROOTS``
(e.g. a monorepo layout that puts the web app at ``packages/web/src/…``).
"""


def _looks_like_frontend_source(path: str) -> bool:
    p = path.lstrip("./").replace("\\", "/")
    if any(p.startswith(root) for root in _FRONTEND_PATH_ROOTS):
        return True
    return any(marker in ("/" + p) for marker in _FRONTEND_PATH_MARKERS)


def _rewrite_js_to_tsx(path: str) -> Optional[str]:
    """If ``path`` is a plain-JS component/test under a frontend source
    tree, return the TypeScript equivalent (``.tsx``). Otherwise None.

    The rewrite is deliberately narrow — it only touches ``.js``/``.jsx``
    under paths that clearly belong to the frontend, so backend Python
    trees and root-level config files (``jest.config.js``,
    ``webpack.config.js``) pass through untouched.
    """
    lower = path.lower()
    if not (lower.endswith(".js") or lower.endswith(".jsx")):
        return None
    if not _looks_like_frontend_source(path):
        return None
    stem_end = -3 if lower.endswith(".js") else -4
    return path[:stem_end] + ".tsx"


def _enforce_stack_on_scope_files(
    story_key: str,
    scope: list[str],
) -> list[str]:
    """Normalise LLM-emitted scope_files so the locked web stack (React
    + TypeScript + Tailwind, enforced elsewhere via the system prompt)
    can't be silently violated by a `.js`/`.jsx` entry.

    Why: the system prompt tells the LLM plain JavaScript is forbidden,
    but the constraint is soft — repeated real-world runs have shown the
    planner still emitting ``client/src/components/SearchBar.js`` and
    ``tests/test_searchbar.js`` in scope_files, which the patcher then
    happily writes as JSX-in-JS. Downstream ``jest``/``pyright`` gates
    reject them and the run burns budget in the repair loop instead of
    catching the drift at decomposition time.

    Only frontend-source paths are rewritten; root-level ``*.js`` config
    (webpack, jest, eslint, prettier) is passed through unchanged. When
    a rewrite fires we log the story key + before/after so post-mortems
    can trace which story tried to violate the stack.
    """
    rewritten: list[str] = []
    for entry in scope:
        target = _rewrite_js_to_tsx(entry)
        if target is None:
            rewritten.append(entry)
            continue
        logger.warning(
            "[decomposition] stack-enforce: %s scope_files entry %r "
            "rewritten to %r — plain JS/JSX is forbidden in the "
            "React + TypeScript + Tailwind stack.",
            story_key, entry, target,
        )
        rewritten.append(target)
    return rewritten


# Finsearch session 44c5e194 root cause B2: cross-domain hallucination
# in scope_files. Planner assigned STORY-032 "Source Traceability"
# (under feature "PDF & CSV Export") to
# ``server/services/forecast.py`` — a file that neither exists nor
# shares any domain word with the story or its feature. The result
# was patching against a nonsense scope, then A6 downgrade at end of
# session. Filtering cross-domain entries at planning time saves the
# whole downstream cascade.

# Very short/generic path components that don't count as "domain words"
# for cross-domain checking. Adding ``tests`` here means
# ``tests/test_foo.py`` doesn't get credit for the shared token
# "tests" — the actual domain word must be in the ``foo`` part.
_SCOPE_GENERIC_TOKENS = frozenset({
    # File-type / structural
    "src", "lib", "test", "tests", "spec", "specs", "unit",
    "integration", "e2e", "fixtures", "conftest",
    # Stack roots (already stack-checked separately)
    "server", "client", "backend", "frontend", "web", "webapp",
    "app", "api", "ui", "www", "public", "static", "assets",
    # Layer roles
    "service", "services", "route", "routes", "router", "routers",
    "repository", "repositories", "repo", "use", "used", "using",
    "controller", "controllers", "model", "models", "schema",
    "schemas", "util", "utils", "helper", "helpers", "core",
    "common", "shared", "component", "components", "page", "pages",
    "hook", "hooks", "feature", "features",
    # Tooling / infra
    "config", "settings", "env", "dockerfile", "docker", "compose",
    "makefile", "readme", "index", "main", "setup", "init",
    # Trivially-short
    "a", "b", "c", "d",
    # File extensions (never carry domain meaning)
    "js", "ts", "py", "md", "json", "yaml", "yml", "tsx", "jsx",
    "css", "scss", "html", "toml", "ini", "cfg", "sh", "sql", "svg",
    "png", "jpg", "gif",
})


_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _split_camel(word: str) -> list[str]:
    """Split a CamelCase / mixedCase identifier into its constituent
    words. ``SearchBar`` → ``["Search", "Bar"]``, ``XMLParser`` →
    ``["XML", "Parser"]``, ``foo`` → ``["foo"]``.
    """
    return _CAMEL_SPLIT_RE.split(word)


def _scope_path_tokens(path: str) -> set[str]:
    """Return the set of lowercased domain tokens extracted from a
    workspace-relative path, skipping generic structural words.

    A token is a hyphen/underscore/dot/CamelCase-separated word from
    any path component. ``server/services/forecast.py`` yields
    ``{"forecast"}`` (server, services, py all filtered as generic).
    ``client/src/components/SearchBar.tsx`` yields
    ``{"search", "bar"}`` (camelCase split). ``tests/test_source_traceability.py``
    yields ``{"source", "traceability"}``.
    """
    normalized = path.replace("\\", "/")
    # Strip the leading ./
    if normalized.startswith("./"):
        normalized = normalized[2:]
    tokens: set[str] = set()
    for component in normalized.split("/"):
        # Split on non-alphanumeric so `test_foo-bar.py` → test, foo, bar, py
        for raw in re.split(r"[^A-Za-z0-9]+", component):
            if not raw:
                continue
            # Then split each fragment on camelCase boundaries so
            # `SearchBar` becomes `search` + `bar`. Without this the
            # cross-domain check misses common component naming
            # conventions.
            for piece in _split_camel(raw):
                lo = piece.lower()
                if not lo or lo in _SCOPE_GENERIC_TOKENS:
                    continue
                if len(lo) < 3:
                    # `db`, `id`, `js` etc. — too weak a signal.
                    continue
                tokens.add(lo)
    return tokens


def _context_tokens(*text_sources: Any) -> set[str]:
    """Extract lowercased domain tokens from arbitrary text (story
    title, feature name, acceptance criteria). Applies the same
    generic-word filter and camelCase split as
    :func:`_scope_path_tokens` so a title "SearchBar in TypeScript"
    tokenizes to ``{search, bar, typescript}`` — symmetric with the
    path tokens for ``client/src/components/SearchBar.tsx``. Without
    symmetric splitting, a valid domain-consistent scope_files entry
    gets falsely dropped."""
    tokens: set[str] = set()
    for src in text_sources:
        if src is None:
            continue
        if isinstance(src, (list, tuple, set)):
            for item in src:
                tokens.update(_context_tokens(item))
            continue
        text = str(src)
        for raw in re.split(r"[^A-Za-z0-9]+", text):
            if not raw:
                continue
            for piece in _split_camel(raw):
                lo = piece.lower()
                if not lo or lo in _SCOPE_GENERIC_TOKENS:
                    continue
                if len(lo) < 3:
                    continue
                tokens.add(lo)
    return tokens


# Finsearch session 156032347 root cause: LLM emitted
# ``server/app/services/tests/test_filing_service.py`` in one story
# while ``server/app/tests/test_filing_service.py`` was already in
# another story's scope_files. Two mirrored test trees for the same
# module → the patcher's DUPLICATE_TEST_ROOT guard fires at land time
# (2 rejections in the finsearch run), but by then the LLM has already
# spent a codegen round and the harness has to re-plan. Catching the
# collision at decomposition time — before any code is emitted — saves
# the round.
_TEST_ROOT_SEGMENTS: frozenset[str] = frozenset({
    "tests", "test", "__tests__",
})
_TEST_BASENAME_PATTERNS = (
    re.compile(r"^test_[^/\\]+\.py$"),
    re.compile(r"^[^/\\]+_test\.py$"),
    re.compile(r"^[^/\\]+\.test\.[tj]sx?$"),
    re.compile(r"^[^/\\]+\.spec\.[tj]sx?$"),
)


def _is_test_scope_basename(basename: str) -> bool:
    """True when basename matches one of the test-file naming patterns."""
    return any(p.match(basename) for p in _TEST_BASENAME_PATTERNS)


def _extract_test_scope_suffix(rel_path: str) -> Optional[str]:
    """Return the substring of ``rel_path`` starting at the leftmost
    ``tests`` / ``test`` / ``__tests__`` segment. When no such segment
    is present, returns ``None`` — the path isn't under a tests root."""
    parts = re.split(r"[/\\]", rel_path)
    for i, seg in enumerate(parts):
        if seg in _TEST_ROOT_SEGMENTS:
            return "/".join(parts[i:])
    return None


def _tests_root_is_repo_root(rel_path: str) -> bool:
    """True when the leftmost tests-root segment sits at the repo root
    (``tests/test_x.py``) rather than nested under a package
    (``server/tests/test_x.py``).

    Full-stack layouts (``client/`` + ``server/``) put the backend's
    canonical tests under the package — ``server/tests/`` — because that
    is where ``test_generation`` writes them and where the importlib
    pytest.ini resolves them. A repo-root ``tests/`` mirror of the same
    module is the non-canonical copy that the patcher's
    DUPLICATE_TEST_ROOT guard rejects, trapping the repair loop
    (lumina 019fd344). Used to disprefer the repo-root copy when choosing
    the canonical among a cross-root collision.
    """
    parts = re.split(r"[/\\]", rel_path)
    for i, seg in enumerate(parts):
        if seg in _TEST_ROOT_SEGMENTS:
            return i == 0
    return False


def _drop_cross_test_root_scope_files_in_decomposition(
    stories: list[dict[str, Any]],
) -> None:
    """In-place: when two stories name the same test-scoped suffix under
    different tests roots (e.g. ``server/app/tests/test_x.py`` and
    ``server/app/services/tests/test_x.py``), drop the deeper/nested
    copy and keep the shallower canonical. Same failure shape as the
    patcher's DUPLICATE_TEST_ROOT guard, caught pre-emission so the LLM
    doesn't burn a codegen round on the collision.

    Canonical selection: the shortest path (least-nested tests root)
    wins. Ties broken by lexical order for determinism.
    """
    # For each test-scoped suffix seen in any story's scope_files,
    # gather (story_index, story_key, full_path) tuples.
    by_suffix: dict[str, list[tuple[int, str, str]]] = {}
    for idx, story in enumerate(stories):
        scope = story.get("scope_files") or []
        for path in scope:
            basename = os.path.basename(path)
            if not _is_test_scope_basename(basename):
                continue
            suffix = _extract_test_scope_suffix(path)
            if suffix is None:
                continue
            # Colocated ``__tests__`` tests live next to their source, so their
            # identity is the FULL path — ``src/__tests__/x.test.ts`` and
            # ``src/hooks/__tests__/x.test.ts`` share the ``__tests__/x.test.ts``
            # suffix but test DIFFERENT modules and must NOT be collapsed.
            # Centralized ``tests/`` keeps the root-independent suffix identity.
            norm = path.replace("\\", "/")
            group_key = norm if suffix.split("/", 1)[0] == "__tests__" else suffix
            by_suffix.setdefault(group_key, []).append(
                (idx, str(story.get("story_key") or f"idx{idx}"), path)
            )

    for suffix, entries in by_suffix.items():
        if len(entries) < 2:
            continue
        # Canonical selection, in priority order:
        #   1. Prefer a package-nested tests root over a repo-root ``tests/``
        #      mirror (full-stack backends test under ``server/tests/``; the
        #      repo-root copy is what DUPLICATE_TEST_ROOT rejects — lumina
        #      019fd344).
        #   2. Among equally-rooted candidates, the shortest (least-nested)
        #      path wins — e.g. ``server/app/tests/`` beats
        #      ``server/app/services/tests/``.
        #   3. Ties broken lexically for determinism.
        canonical_path = min(
            (path for _, _, path in entries),
            key=lambda p: (_tests_root_is_repo_root(p), len(p), p),
        )
        for idx, story_key, path in entries:
            if path == canonical_path:
                continue
            # Drop this cross-root entry from the story's scope_files.
            scope = stories[idx].get("scope_files") or []
            stories[idx]["scope_files"] = [
                s for s in scope if s != path
            ]
            logger.warning(
                "[decomposition] cross-test-root drop: %s scope_files "
                "entry %r duplicates the canonical %r under a different "
                "tests root (shared test-scoped suffix %r). Only one "
                "test file per test-scoped path is safe; keeping the "
                "shallower root, dropping the deeper.",
                story_key, path, canonical_path, suffix,
            )


def _drop_repo_root_test_mirror_when_package_nested_exists(
    stories: list[dict[str, Any]],
) -> None:
    """In-place: when the same test BASENAME is scoped both under a
    package-nested tests root (``server/tests/test_x.py``) AND a generic
    repo-root tests tree (``tests/test_x.py``, ``tests/unit/test_x.py``,
    ``test/test_x.py``), drop the repo-root copies and keep the
    package-nested canonical.

    Complements :func:`_drop_cross_test_root_scope_files_in_decomposition`,
    which groups by the FULL test-scoped suffix and therefore misses
    same-basename / different-suffix mirrors like ``server/tests/test_x.py``
    vs ``tests/unit/test_x.py``. Those slip past the patcher's
    DUPLICATE_TEST_ROOT guard (different suffixes) but collide on pytest
    COLLECTION by basename — pytest silently drops one tier, the gate goes
    green on partial coverage, and the silent-drop guard later fails the
    build with no test file the repair loop is allowed to touch
    (lumina 019fd344). Operating on ``scope_files`` assignments BEFORE any
    test is authored means no coverage is lost: the module is simply
    assigned one canonical test location. The paired test-generation prompt
    rule keeps the LLM from re-scattering after this normalisation.
    """
    # basename -> {(idx, story_key, path)}
    by_base: dict[str, list[tuple[int, str, str]]] = {}
    for idx, story in enumerate(stories):
        for path in (story.get("scope_files") or []):
            base = os.path.basename(path)
            if not _is_test_scope_basename(base):
                continue
            if _extract_test_scope_suffix(path) is None:
                continue
            by_base.setdefault(base, []).append(
                (idx, str(story.get("story_key") or f"idx{idx}"), path)
            )

    for base, entries in by_base.items():
        distinct_paths = {p for _, _, p in entries}
        if len(distinct_paths) < 2:
            continue
        # Only act when a package-nested canonical exists for this basename;
        # if every copy is repo-root, the suffix-based guard (or nothing)
        # owns it — there is no package-nested target to consolidate onto.
        if not any(not _tests_root_is_repo_root(p) for p in distinct_paths):
            continue
        for idx, story_key, path in entries:
            if _tests_root_is_repo_root(path):
                scope = stories[idx].get("scope_files") or []
                stories[idx]["scope_files"] = [s for s in scope if s != path]
                logger.warning(
                    "[decomposition] repo-root test mirror drop: %s scope_files "
                    "entry %r shares basename %r with a package-nested canonical "
                    "test; dropping the repo-root copy so pytest doesn't collide "
                    "the two on collection (same basename, different trees).",
                    story_key, path, base,
                )


# Lumina session 019f7caa: STORY-NFR-001 was planned with
# ``scope_files=['tests/performance/test_contacts_perf.py']`` — a single
# test path and nothing else. That deadlocks the patcher: phase 1 is
# production-only (``_PHASE1_PRODUCTION_ONLY_NOTE`` in graph.py drops any
# CREATE_FILE under a tests root), but graph.py's scope-coverage guard
# demotes every round to zero-patch until at least one scope file lands
# on disk. The only file that would satisfy the guard is the one phase 1
# refuses to write, so the story burns two rounds and trips the
# ``zero_patch_loop:2`` HITL having produced correct prod code that got
# thrown away. A test-only scope hint carries no production signal
# anyway — the test-generation node writes those files against the
# finalised prod API — so the right value is the documented default of
# ``[]``. Mixed prod+test scope is left alone: the prod entry satisfies
# the guard and the hint is genuinely useful.
def _is_test_scope_path(rel_path: str) -> bool:
    """True when ``rel_path`` is a test file the production phase won't
    write — under a tests root, a ``test_x.py`` / ``x.spec.ts`` style
    basename, or a pytest config file the phase-1 note also forbids."""
    basename = os.path.basename(rel_path)
    if basename in ("conftest.py", "pytest.ini"):
        return True
    if _is_test_scope_basename(basename):
        return True
    return _extract_test_scope_suffix(rel_path) is not None


def _drop_test_only_scope_files_in_decomposition(
    stories: list[dict[str, Any]],
) -> None:
    """In-place: blank ``scope_files`` for any story whose scope is
    *entirely* test paths, so the production phase isn't handed a scope
    it is forbidden from satisfying.

    Runs after the cross-domain and cross-test-root drops — those can
    strip a story's only production entry and leave a test-only scope
    behind, so this has to see the final list.
    """
    for idx, story in enumerate(stories):
        scope = story.get("scope_files") or []
        if not scope:
            continue
        if not all(_is_test_scope_path(p) for p in scope):
            continue
        story["scope_files"] = []
        logger.warning(
            "[decomposition] test-only scope drop: %s scope_files "
            "%s are all test paths — the production phase cannot "
            "create them and the scope-coverage guard would stall the "
            "story. Clearing to [] (the default); the test-generation "
            "node writes these against the finalised prod API.",
            str(story.get("story_key") or f"idx{idx}"), scope,
        )


# Agile ``STORY-NFR-NNN`` / waterfall ``NFR-NNN`` — a non-functional,
# cross-cutting story. Bounded so a domain story like ``STORY-001`` never
# matches; the hyphen/underscore/edge anchors handle both key schemes.
_NFR_STORY_KEY_RE = re.compile(r"(?:^|[-_])NFR(?:[-_]|$)", re.IGNORECASE)


def _is_nfr_story_key(story_key: str) -> bool:
    """True when the story key marks a non-functional / cross-cutting story
    (agile ``STORY-NFR-NNN`` or waterfall ``NFR-NNN``). Folds Unicode hyphens
    to ASCII first so ``STORY‑NFR‑001`` (U+2011) is recognised (lumina
    019fce5c)."""
    from harness.req_ids import normalize_dashes
    key = normalize_dashes(story_key or "")
    return bool(key and _NFR_STORY_KEY_RE.search(key))


# ADR-0004 — NFR embedding. A "constraint" NFR is a property of a specific
# behaviour (sanitisation, validation, error-shaping, encoding) and belongs as
# an acceptance criterion on the functional story it constrains. A "capability"
# NFR is architectural work with no single functional home (offline mode, load
# budget, durability, observability, rate-limiting) and stays a separate enabler
# story. Strong, low-ambiguity signals only; scoring + the fail-safe below
# handle the middle.
_NFR_CONSTRAINT_SIGNALS: tuple[str, ...] = (
    "sanitiz", "escap", "validat", "injection", "xss", "csrf", "forbidden",
    "reject", "literal text", "not execute", "not executed", "error response",
    "error handling", "status code", "422", "400", "401", "403", "required field",
    "input validation", "encoding", "malicious",
)
_NFR_CAPABILITY_SIGNALS: tuple[str, ...] = (
    "offline", "latency", "performance", "throughput", "concurrent", "scalab",
    "durab", "survive", "shutdown", "backup", "restore", "observ", "logging",
    "monitor", "metric", "rate limit", "availab", "uptime", "caching",
    "startup", "load time", "response time", "millisecond", "boot", "benchmark",
    "within 2 second", "seconds", "p95", "p99",
)


def _classify_nfr(
    story_title: str, acceptance_criteria: Optional[list[str]] = None,
) -> str:
    """Classify an NFR as ``"constraint"`` or ``"capability"`` (ADR-0004).

    Deterministic keyword scoring over the title + ACs. ``constraint`` wins only
    when it strictly out-scores ``capability``; every ambiguous case (a tie, or
    no signal either way) resolves to ``capability`` — the documented fail-safe,
    because an explicit tracked enabler story is a recoverable outcome whereas a
    constraint embedded into a functional AC and then dropped is not.
    """
    text = " ".join(
        [story_title or ""] + [str(a) for a in (acceptance_criteria or [])]
    ).lower()
    constraint = sum(1 for s in _NFR_CONSTRAINT_SIGNALS if s in text)
    capability = sum(1 for s in _NFR_CAPABILITY_SIGNALS if s in text)
    return "constraint" if constraint > capability else "capability"


def _classify_nfr_banded(
    story_title: str, acceptance_criteria: Optional[list[str]] = None,
) -> tuple[str, bool]:
    """Like :func:`_classify_nfr` but also reports whether the deterministic
    call is *ambiguous* — the signal on which the requirements-refinement
    cascade decides whether to escalate to the LLM (ADR-0004 follow-up #1).

    Returns ``(label, ambiguous)``. A call is UNAMBIGUOUS only when the signals
    point one way and not at all the other (constraint hits with zero capability
    hits, or vice-versa). Mixed signals (both sides) or no signal at all (a bare
    "the system should be robust") are ambiguous — exactly the band a keyword
    classifier cannot resolve and the LLM should. ``label`` is the deterministic
    best guess (same rule as ``_classify_nfr``), used as-is for unambiguous
    calls and as the fail-safe when the LLM is absent or declines to answer.
    """
    text = " ".join(
        [story_title or ""] + [str(a) for a in (acceptance_criteria or [])]
    ).lower()
    constraint = sum(1 for s in _NFR_CONSTRAINT_SIGNALS if s in text)
    capability = sum(1 for s in _NFR_CAPABILITY_SIGNALS if s in text)
    label = "constraint" if constraint > capability else "capability"
    ambiguous = not ((constraint > 0) ^ (capability > 0))
    return label, ambiguous


def classify_nfrs_cascade(
    items: list[dict[str, Any]],
    llm_fn: Optional[Any] = None,
) -> dict[str, str]:
    """Two-layer NFR classification (ADR-0004 follow-up #1): deterministic
    keyword scoring first, LLM only for the ambiguous minority.

    ``items`` — ``[{"id": str, "title": str, "acceptance_criteria": [str]}]``.
    Every item is classified deterministically via :func:`_classify_nfr_banded`;
    the label is taken as final for unambiguous items. The ambiguous ones (and
    ONLY those) are handed as a batch to ``llm_fn`` — a callable
    ``list[item] -> {id: "constraint"|"capability"}`` — so clear NFRs never cost
    a model call. Fail-safe: no ``llm_fn``, an ``llm_fn`` that raises, or an
    item the LLM omits/returns garbage for → keep the deterministic label. The
    LLM can only refine the ambiguous band, never break the pipeline.

    Returns ``{id: label}`` for every input id.
    """
    result: dict[str, str] = {}
    ambiguous: list[dict[str, Any]] = []
    for it in items:
        _id = str(it.get("id", "")).strip()
        if not _id:
            continue
        label, amb = _classify_nfr_banded(
            it.get("title", ""), it.get("acceptance_criteria"),
        )
        result[_id] = label
        if amb:
            ambiguous.append(it)
    if ambiguous and llm_fn is not None:
        try:
            llm_labels = llm_fn(ambiguous) or {}
        except Exception:  # noqa: BLE001 — LLM must never break classification
            llm_labels = {}
        if isinstance(llm_labels, dict):
            for it in ambiguous:
                lab = str(llm_labels.get(str(it.get("id", "")), "")).strip().lower()
                if lab in ("constraint", "capability"):
                    result[str(it["id"])] = lab  # override the fail-safe guess
    return result


# ADR-0004 follow-up #1 — the class is recorded inline in SPEC_REQUIREMENTS.md
# as a ``**Class:** constraint|capability`` field on each NFR enabler block, so
# refinement's output is self-describing and decomposition can read it back
# deterministically (mirrors the existing parent-feature / @verifies markers).
# Hyphen/dash family the spec-synthesis LLM reaches for instead of ASCII `-`
# (e.g. ``STORY‑NFR‑001`` with U+2011) — left un-tolerated, the NFR key regexes
# silently miss and the whole classify/embed/policy pipeline no-ops (lumina
# 019fce5c). Mirrors harness.req_ids._DASH_TRANSLATE; keys are folded to ASCII
# via ``normalize_dashes`` before any comparison downstream.
_NFR_HYPHENS = "\\-\u2010\u2011\u2012\u2013\u2014\u2015\u2043\u2212\uFE58\uFE63\uFF0D"
_SPEC_NFR_HEADING_RE = re.compile(
    rf"^(?P<hashes>#{{2,6}})\s+.*?(?P<key>(?:STORY[{_NFR_HYPHENS}])?NFR[{_NFR_HYPHENS}]\d+)\b[^\n]*$",
    re.MULTILINE,
)
_SPEC_CLASS_MARKER_RE = re.compile(
    r"^\*\*Class:\*\*\s*(?P<label>constraint|capability)\b",
    re.IGNORECASE | re.MULTILINE,
)


def _parse_spec_nfr_blocks(spec_text: str) -> list[dict[str, Any]]:
    """Parse the NFR enabler blocks out of ``SPEC_REQUIREMENTS.md``.

    Returns ``[{"key", "title", "text", "start", "heading_end", "existing_class"}]``
    — one per ``#### … NFR-NNN …`` heading. ``text`` is the block body up to the
    next heading of the same-or-shallower depth (or EOF), used as the
    classification input; ``existing_class`` is the block's current
    ``**Class:**`` label if already tagged, else ``None``.
    """
    if not spec_text:
        return []
    matches = list(_SPEC_NFR_HEADING_RE.finditer(spec_text))
    blocks: list[dict[str, Any]] = []
    for i, m in enumerate(matches):
        start = m.start()
        heading_end = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(spec_text)
        # Also stop at the next heading of same/shallower depth between NFRs.
        depth = len(m.group("hashes"))
        boundary = re.compile(rf"^#{{1,{depth}}}\s", re.MULTILINE)
        nxt = boundary.search(spec_text, heading_end, body_end)
        if nxt:
            body_end = nxt.start()
        block_text = spec_text[heading_end:body_end]
        cls_m = _SPEC_CLASS_MARKER_RE.search(block_text)
        heading_line = spec_text[start:heading_end]
        title = heading_line.split("—", 1)[-1].split(":", 1)[-1].strip() \
            if ("—" in heading_line or ":" in heading_line) else heading_line.strip()
        blocks.append({
            "key": m.group("key"),
            "title": title,
            "text": block_text,
            "start": start,
            "heading_end": heading_end,
            "existing_class": cls_m.group("label").lower() if cls_m else None,
        })
    return blocks


def _parse_nfr_class_markers(spec_text: str) -> dict[str, str]:
    """Map ``NFR-key -> "constraint"|"capability"`` for every NFR block in the
    spec that carries a ``**Class:**`` marker. Keys are normalised to bare
    ``NFR-NNN`` (the ``STORY-`` prefix, if present, is stripped) so both the
    spec's ``STORY-NFR-004`` heading and a decomposition ``STORY-NFR-004`` key
    resolve to the same entry."""
    out: dict[str, str] = {}
    for b in _parse_spec_nfr_blocks(spec_text):
        if b["existing_class"]:
            out[_norm_nfr_key(b["key"])] = b["existing_class"]
    return out


def _norm_nfr_key(key: str) -> str:
    """``STORY-NFR-004`` / ``NFR-004`` / ``STORY‑NFR‑004`` → ``NFR-004`` (upper,
    prefix-stripped, Unicode hyphens folded to ASCII — lumina 019fce5c)."""
    from harness.req_ids import normalize_dashes
    norm = normalize_dashes(key or "").upper()
    m = re.search(r"NFR-\d+", norm)
    return m.group(0) if m else norm


def _inject_nfr_class_markers(
    spec_text: str, class_by_key: dict[str, str],
) -> str:
    """Return ``spec_text`` with a ``**Class:** <label>`` line inserted right
    after each NFR heading (replacing an existing marker in the block if
    present). Idempotent. Blocks whose key isn't in ``class_by_key`` are left
    untouched. Rebuilds back-to-front so earlier offsets stay valid."""
    if not class_by_key:
        return spec_text
    class_by_key = {_norm_nfr_key(k): v for k, v in class_by_key.items()}
    blocks = _parse_spec_nfr_blocks(spec_text)
    result = spec_text
    for b in reversed(blocks):
        label = class_by_key.get(_norm_nfr_key(b["key"]))
        if label not in ("constraint", "capability"):
            continue
        block_text = b["text"]
        if b["existing_class"]:
            new_block = _SPEC_CLASS_MARKER_RE.sub(
                f"**Class:** {label}", block_text, count=1,
            )
        else:
            # Insert as the first field line after the heading's trailing newline.
            new_block = f"\n**Class:** {label}" + block_text
        result = result[: b["heading_end"]] + new_block + result[b["heading_end"] + len(block_text):]
    return result


# ADR-0004 #2 — shared NFR-policy primitive. A constraint NFR is a *policy*
# with one authoritative definition (its NFR block in the spec / its NFR story),
# identified by the normalised NFR key (``NFR-002``). When embedded into N
# functional stories, every folded-in AC is attributed to that policy via an
# ``[NFR:<policy-id>]`` tag, so the single-ownership is explicit and
# machine-checkable: all ``[NFR:NFR-002]`` ACs across the plan derive from the
# one NFR-002 definition, in one deterministic embed pass, so they cannot drift.
# The tag also carries provenance for the AC-coverage gate + traceability (#4).
_NFR_AC_TAG_RE = re.compile(r"^\[NFR(?::(?P<pid>[A-Za-z0-9_-]+))?\]\s*")


def _nfr_policy_id_of(ac: str) -> Optional[str]:
    """Policy id an embedded AC is attributed to (``NFR-002`` from
    ``[NFR:NFR-002] …``), or None when the AC isn't an embedded NFR constraint
    (or carries only the legacy untagged ``[NFR] `` prefix)."""
    m = _NFR_AC_TAG_RE.match(ac or "")
    return m.group("pid") if (m and m.group("pid")) else None


def _strip_nfr_ac_tag(ac: str) -> str:
    """Remove a leading ``[NFR]`` / ``[NFR:<id>]`` tag so re-embedding is
    idempotent (never double-tags)."""
    return _NFR_AC_TAG_RE.sub("", ac or "", count=1)


def _nfr_policy_registry(spec_text: str) -> dict[str, dict[str, str]]:
    """The constraint-class NFR *policies* declared in the spec — the single
    authoritative source each ``[NFR:<id>]`` AC derives from.

    Returns ``{policy_id: {"key", "title", "text"}}`` for every NFR block whose
    ``**Class:**`` marker is ``constraint``. Capability NFRs are NOT policies
    (they stay standalone enabler stories). Used to attribute embedded ACs to
    one owner and, downstream, to link them in traceability (#4) and inject the
    authoritative definitions into the build context.
    """
    reg: dict[str, dict[str, str]] = {}
    for b in _parse_spec_nfr_blocks(spec_text):
        if b.get("existing_class") == "constraint":
            reg[_norm_nfr_key(b["key"])] = {
                "key": b["key"],
                "title": b["title"],
                "text": (b["text"] or "").strip(),
            }
    return reg


def nfr_policy_titles(spec_text: str) -> dict[str, list[str]]:
    """``policy id -> its criterion titles``, as the specification states them.
    These are what an embedded copy carries."""
    from harness.spec_reconciler import parse_spec_requirements

    return {
        _norm_nfr_key(story["story_key"]): story["acceptance_criteria"]
        for story in parse_spec_requirements(spec_text or "")["stories"]
        if _is_nfr_story_key(story["story_key"]) and story["acceptance_criteria"]
    }


def _embed_constraint_nfrs(
    story_keys: list[str],
    cleaned: list[dict[str, Any]],
    *,
    enabled: bool,
    nfr_class_by_key: Optional[dict[str, str]] = None,
    policy_titles: Optional[dict[str, list[str]]] = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """ADR-0004 — fold constraint-class NFR stories into the functional stories
    they constrain, dropping the separate NFR story.

    ``story_keys`` and ``cleaned`` are parallel lists (same order); the cleaned
    dicts don't carry the key, so it's threaded alongside. For each NFR story
    (``_is_nfr_story_key``) classified ``constraint``, every functional
    (non-NFR) story whose ``scope_files`` overlap the NFR's gets the NFR's
    acceptance criteria appended (prefixed ``[NFR] ``, de-duplicated) and its
    ``requirement_keys`` merged, so the constraint is built and verified inside
    the functional pass and stays linked to the AC-coverage gate. The NFR story
    is then removed.

    Fail-safe: an NFR that matches NO functional story (empty or non-overlapping
    scope) is KEPT as-is — never silently drop coverage (the lumina 019fa046
    failure this whole change prevents). ``capability`` NFRs are always kept.
    ``enabled=False`` is a pure no-op, so the default-off flag changes nothing.
    """
    if not enabled or len(story_keys) != len(cleaned):
        return story_keys, cleaned
    nfr_class_by_key = nfr_class_by_key or {}

    # Index functional (non-NFR) stories by position for scope-overlap matching.
    functional_idx = [
        i for i, k in enumerate(story_keys) if not _is_nfr_story_key(k)
    ]
    drop_positions: set[int] = set()
    for i, key in enumerate(story_keys):
        if not _is_nfr_story_key(key):
            continue
        story = cleaned[i]
        # Prefer the class the requirements-refinement cascade recorded in the
        # spec (deterministic + LLM for the ambiguous band); fall back to the
        # standalone deterministic classifier for untagged NFRs and the
        # augment/CR path that doesn't re-run refinement (ADR-0004 #1).
        cls = nfr_class_by_key.get(_norm_nfr_key(key))
        if cls not in ("constraint", "capability"):
            cls = _classify_nfr(
                story.get("title", ""), story.get("acceptance_criteria"),
            )
        if cls != "constraint":
            continue  # capability NFR — keep as an enabler story
        nfr_scope = {str(p) for p in (story.get("scope_files") or [])}
        if not nfr_scope:
            continue  # fail-safe: no scope to match on → keep the NFR story
        matched = [
            j for j in functional_idx
            if nfr_scope & {str(p) for p in (cleaned[j].get("scope_files") or [])}
        ]
        if not matched:
            continue  # fail-safe: nothing to attach to → keep the NFR story
        policy_id = _norm_nfr_key(key)  # ADR-0004 #2 — the single owner
        # The specification's own criteria; the planner's wording only when the
        # specification states none for this policy.
        nfr_acs = (policy_titles or {}).get(policy_id) or [
            str(a) for a in (story.get("acceptance_criteria") or [])]
        nfr_reqs = list(story.get("requirement_keys") or [])
        for j in matched:
            target = cleaned[j]
            existing_ac = set(target.get("acceptance_criteria") or [])
            for ac in nfr_acs:
                # Attribute every copy to its policy so the single-ownership is
                # explicit; strip any prior tag first for idempotent re-embeds.
                tagged = f"[NFR:{policy_id}] {_strip_nfr_ac_tag(ac)}"
                if tagged not in existing_ac:
                    target.setdefault("acceptance_criteria", []).append(tagged)
                    existing_ac.add(tagged)
            if nfr_reqs:
                merged = list(target.get("requirement_keys") or [])
                for rk in nfr_reqs:
                    if rk not in merged:
                        merged.append(rk)
                target["requirement_keys"] = merged
        drop_positions.add(i)
        logger.info(
            "[decomposition] embedded constraint NFR %s into %d functional "
            "story(ies) %s (ADR-0004) — %d AC(s) folded in; NFR story dropped.",
            key, len(matched), [story_keys[j] for j in matched], len(nfr_acs),
        )

    if not drop_positions:
        return story_keys, cleaned
    new_keys = [k for i, k in enumerate(story_keys) if i not in drop_positions]
    new_cleaned = [s for i, s in enumerate(cleaned) if i not in drop_positions]
    return new_keys, new_cleaned


# Shortest token that may act as a prefix. Three is the floor because the
# shortest real stem we need is ``nav`` (from ``NavBar.tsx``, matching a
# story whose ACs say "navigation"), and two-character tokens are already
# discarded by both tokenizers.
#
# Three is safe here only because ``_SCOPE_GENERIC_TOKENS`` has already
# removed the short structural words that would collide — ``api``, ``web``,
# ``app``, ``src``, ``lib`` and 80-odd others never reach this function. If
# that filter is ever narrowed, revisit this constant: ``api`` prefixing
# ``apiary`` is exactly the kind of false match it currently prevents.
_MIN_PREFIX_MATCH_LEN = 3


def _domain_tokens_match(path_tokens: set[str], ctx: set[str]) -> bool:
    """True when a scope-file path shares a domain word with the story.

    Exact intersection first — that is the common case and is free.

    Failing that, prefix matching in either direction. The tokenizers on
    both sides already split camelCase symmetrically, so what is left is
    pure morphology: the same word in a different form. Real drops from
    lumina-fresh-20260911-1107, both of them files that genuinely belonged
    to the story they were stripped from:

        ConfirmDialog.tsx  ->  {confirm, dialog}
        …dropped from the DELETE-CONFIRMATION story, whose ACs say
        "confirmation". ``confirm`` is a prefix of ``confirmation``.

        NavBar.tsx         ->  {nav, bar}
        …dropped from a story whose ACs say "navigation". ``nav`` is a
        prefix of ``navigation``.

    The SHORTER token must clear ``_MIN_PREFIX_MATCH_LEN``, so a stem like
    ``nav`` still matches while shorter noise cannot sneak back in.

    Deliberately NOT a stemmer. A real stemmer (Porter, snowball) would
    also collapse unrelated pairs and would put a dependency behind a
    guard whose whole purpose is to be conservative. Prefix matching
    catches the observed failures and nothing else.
    """
    if path_tokens & ctx:
        return True
    for p_tok in path_tokens:
        for c_tok in ctx:
            shorter, longer = (
                (p_tok, c_tok) if len(p_tok) <= len(c_tok) else (c_tok, p_tok)
            )
            if len(shorter) < _MIN_PREFIX_MATCH_LEN:
                continue
            if longer.startswith(shorter):
                return True
    return False


def _drop_cross_domain_scope_files(
    story_key: str,
    scope: list[str],
    *,
    story_title: str,
    feature_name: str,
    feature_key: str,
    acceptance_criteria: Optional[list[str]] = None,
) -> list[str]:
    """Drop ``scope_files`` entries that share no domain token with the
    story title, feature name / key, or acceptance-criteria text.

    An entry is kept when its path tokens intersect the context tokens.
    A wrong hint is worse than an empty list — see B2 in
    ``docs/finsearch_run_issues.md``. Every drop logs the story key +
    dropped entry + tokens on each side so post-mortems can trace
    which planner call hallucinated the scope.

    Empty ``story_title`` (validated non-empty by the caller) or
    genuinely no context tokens → fall through unchanged rather than
    silently drop everything (we want signal, not paranoia).
    """
    if not scope:
        return []
    # NFR / cross-cutting stories are exempt. A non-functional concern
    # (security, performance, a11y, reliability) legitimately touches files
    # across every domain, and its title/ACs speak in concern vocabulary
    # (xss, injection, sanitize, latency, throughput) that shares no token
    # with the domain-named modules it must change. Applying the domain-word
    # drop here strips the story's real scope wholesale and silently
    # under-implements the requirement (lumina 019fa046: STORY-NFR-004's
    # input-sanitization scope — schemas/contact.py, contacts_service.py,
    # ContactCard.tsx — was dropped and no sanitization landed). The
    # finsearch-B2 hallucination guard the drop provides is category-
    # inappropriate for a cross-cutting story, so trust the planner's scope
    # here, exactly as the no-context-tokens branch below already does. The
    # B2 case (STORY-032) was a FUNCTIONAL story, so it stays guarded.
    if _is_nfr_story_key(story_key):
        return scope
    ctx = _context_tokens(
        story_title, feature_name, feature_key, acceptance_criteria,
    )
    if not ctx:
        # No context words to compare against — planner is on its own,
        # trust the LLM. This happens on very short story titles like
        # "Login" where every token is either generic or under 3 chars.
        return scope
    kept: list[str] = []
    for entry in scope:
        path_tokens = _scope_path_tokens(entry)
        if not path_tokens or _domain_tokens_match(path_tokens, ctx):
            kept.append(entry)
            continue
        logger.warning(
            "[decomposition] cross-domain drop: %s scope_files entry "
            "%r shares no domain word with story title/feature/ACs "
            "(path tokens=%s, context tokens=%s) — dropping. Re-add "
            "at implement time if this was intentional.",
            story_key, entry,
            sorted(path_tokens), sorted(ctx),
        )
    return kept


def _build_workspace_file_tree_hint(
    workspace_path: str,
    *,
    max_files: int = 200,
) -> str:
    """Return a compact bullet-list of workspace files for insertion into
    the planner prompt, or empty string when there's nothing useful to
    show (greenfield / missing directory).

    Used by the augment planner path so brownfield / CR runs stop
    hallucinating file paths (finsearch B2 pattern: STORY-032 was
    assigned ``server/services/forecast.py`` — a file that never
    existed on disk). Greenfield runs skip this — the tree is empty
    and the planner needs to invent the layout.

    Excludes common noise (node_modules, __pycache__, .git, .venv,
    dist, build, coverage). Caps at ``max_files`` alphabetical entries
    with a "(N more)" tail so long trees don't blow the prompt budget.
    """
    if not workspace_path or not os.path.isdir(workspace_path):
        return ""
    noise = {
        "node_modules", "__pycache__", ".git", ".venv", "venv",
        "dist", "build", "coverage", ".pytest_cache", ".mypy_cache",
        ".ruff_cache", "target", "out", ".next", ".nuxt", ".turbo",
        "htmlcov", ".idea", ".vscode",
    }
    workspace_abs = os.path.abspath(workspace_path)
    collected: list[str] = []
    for dirpath, dirnames, filenames in os.walk(workspace_abs):
        # Prune noise dirs in-place so os.walk skips them.
        dirnames[:] = [d for d in dirnames if d not in noise and not d.startswith(".")]
        for fn in filenames:
            if fn.startswith(".") and fn not in ("Dockerfile", "Makefile"):
                continue
            full = os.path.join(dirpath, fn)
            try:
                rel = os.path.relpath(full, workspace_abs).replace("\\", "/")
            except ValueError:
                continue
            collected.append(rel)
    if not collected:
        return ""
    collected.sort()
    shown = collected[:max_files]
    extra = max(0, len(collected) - max_files)
    lines = ["## Current workspace file tree (real paths — use these, don't invent)"]
    lines.extend(f"- {p}" for p in shown)
    if extra:
        lines.append(f"- (+ {extra} more not shown)")
    return "\n".join(lines) + "\n"

MAX_FEATURES_PER_PASS = 8
"""Soft-ish cap on features per decomposition pass. The decomposition
LLM is asked to keep features at sprint-scale (one or more vertical
slices that share a coherent user-facing capability), not epic-scale.
More than ~8 features per pass usually means the model is treating
features as line-items rather than capabilities — the planner is
instructed to merge or defer."""


def _read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return ""


SPEC_REQUIREMENTS_RELPATH = os.path.join("docs", "SPEC_REQUIREMENTS.md")


def requirement_items(spec_text: str) -> list[dict[str, Any]]:
    """The specification's requirements as ``create_requirements`` rows."""
    from harness.req_ids import parse_spec_requirements

    # A requirement listed twice (a story under its feature and again in an
    # appendix) is its first heading: the one story_spans and the
    # reconciler read, which carries the parent marker. The database upserts,
    # so the last would have won.
    first: dict[str, Any] = {}
    for p in parse_spec_requirements(spec_text):
        first.setdefault(p.req_key, p)
    return [
        {
            "req_key": p.req_key,
            "kind": p.kind,
            "title": p.title,
            "body": p.body or None,
            "source_path": SPEC_REQUIREMENTS_RELPATH,
            "source_line": p.source_line,
        }
        for p in first.values()
    ]


def _ingest_requirements(
    workspace: str,
    app_name: str,
    spec_text: str,
) -> tuple[int, int]:
    """Parse ``docs/SPEC_REQUIREMENTS.md`` and UPSERT rows into the
    ``requirements`` table.

    Runs once per ``decomposition_node`` invocation (greenfield AND
    augment) so the requirements table reflects the latest spec
    before the decomposition LLM is asked to cite ``requirement_keys``.
    Soft-fails on errors — the validator below will surface "unknown
    requirement key" if the table is empty when it shouldn't be.

    Returns ``(parsed, inserted_or_updated)`` so the caller can log
    a one-line summary.
    """
    from harness import story_state

    items = requirement_items(spec_text)
    if not items:
        return (0, 0)
    try:
        conn = story_state.open_story_db()
        try:
            story_state.create_requirements(conn, app_name, items)
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 — soft-fail; validator will catch
        logger.warning(
            "[decomposition] requirements_ingest skipped: %s", exc,
        )
        return (len(items), 0)
    return (len(items), len(items))


_REQ_KEY_LIST_CAP = 80
"""Max number of valid identifiers embedded in a planner prompt. The full
universe is always available to the validator (which echoes it back in
its rejection message), so capping here is purely a token-budget guard
for very large specs — 80 keys covers every workspace we've seen and
keeps the prompt deterministic instead of unbounded."""


def _format_requirement_keys_guidance(
    known_req_keys: Optional[set[str]],
) -> tuple[str, str]:
    """Render the example-token + constraint-paragraph pair the decomposition
    prompts splice into their JSON shape and Constraints sections.

    Returns ``(example_json, constraint_block)`` — the first is the inner
    payload for the ``requirement_keys`` example field (already quoted,
    comma-separated, no enclosing brackets), the second is the markdown
    bullet that goes under "## Constraints".

    When ``known_req_keys`` is non-empty, both halves reference the
    workspace's actual identifier list — agile workspaces get
    ``EPIC/FEAT/STORY/STORY-NFR`` keys, waterfall workspaces get
    ``FR/NFR/US`` keys, and the LLM doesn't have to second-guess the
    family from spec text. When empty (requirements ingest produced no
    headings), falls back to generic guidance that points the LLM at
    the spec without dictating either vocabulary.
    """
    if not known_req_keys:
        return (
            '"<one valid req_key>", "<another>"',
            (
                "- Every story MUST cite at least one ``requirement_keys`` "
                "entry declared as a heading in ``docs/SPEC_REQUIREMENTS.md``. "
                "Stories citing unknown identifiers are rejected with the "
                "full list of valid keys, so prefer to map every story back "
                "to the spec it implements. A story that implements pure "
                "scaffolding without a spec requirement is itself a sign "
                "the decomposition is wrong."
            ),
        )

    sorted_keys = sorted(known_req_keys)
    sample = sorted_keys[:2] if len(sorted_keys) >= 2 else sorted_keys
    example_json = ", ".join(f'"{k}"' for k in sample)
    embedded = sorted_keys[:_REQ_KEY_LIST_CAP]
    embedded_str = ", ".join(f"``{k}``" for k in embedded)
    truncated_note = (
        f" (showing first {_REQ_KEY_LIST_CAP} of {len(sorted_keys)} — "
        "the validator knows all of them)"
        if len(sorted_keys) > _REQ_KEY_LIST_CAP else ""
    )
    constraint_block = (
        "- Every story MUST cite at least one ``requirement_keys`` entry "
        "drawn from this workspace's actual spec identifiers"
        f"{truncated_note}: {embedded_str}. Do NOT invent identifiers in "
        "any other namespace — stories citing unknown keys are rejected. "
        "Do NOT append suffixes (``STORY-011A``, ``STORY-011B``), decimals "
        "(``STORY-011.1``), or otherwise extend a listed key — use the "
        "exact string as shown above. "
        "A story that implements pure scaffolding without a matching spec "
        "requirement is itself a sign the decomposition is wrong."
    )
    return (example_json, constraint_block)


def _build_decomposition_prompt(
    spec_requirements: str,
    spec_architecture: str,
    workspace_path: str,
    known_req_keys: Optional[set[str]] = None,
) -> str:
    """Compose the planner prompt. The LLM returns JSON; the body of
    this function is the contract every decomposition LLM must follow.

    ``known_req_keys`` is the set of valid requirement identifiers
    harvested from ``docs/SPEC_REQUIREMENTS.md`` in this workspace.
    When non-empty, the prompt embeds the list verbatim and the
    example block samples from it — so an agile workspace
    (``EPIC/FEAT/STORY/STORY-NFR``) and a waterfall workspace
    (``FR/NFR/US``) get the right vocabulary without hardcoding either
    family. Empty means the requirements ingest didn't produce any
    headings; we fall back to generic guidance pointing at the spec."""
    spec_block = "## SPEC_REQUIREMENTS.md\n\n" + (spec_requirements or "_(empty)_")
    if spec_architecture:
        spec_block += "\n\n## SPEC_ARCHITECTURE.md\n\n" + spec_architecture

    req_example, req_constraint = _format_requirement_keys_guidance(known_req_keys)

    return f"""You are an Agile delivery planner. Decompose the approved
specification below into a list of **features**, and within each feature
a list of **vertical-slice stories** that the teane code-generation
agent will implement using a test-first loop (acceptance tests → code
→ run → repair → commit).

Workspace: {workspace_path}

## Features vs stories

A **feature** is a user-facing capability that ships as a unit (e.g.
"user authentication", "payment checkout", "admin reporting"). It is
the organising boundary the harness uses to plan work: each batch the
patcher runs contains stories from exactly ONE feature, so a small
feature lands in a single batch while a larger feature spans several.

A **story** is one thin end-to-end slice of value INSIDE a feature
(e.g. "user can register with email + password and receive a
confirmation"). Stories are NOT horizontal layers — "set up the
database schema" by itself is not a story — EXCEPT in a specification that
declares layers (``**Layer:**`` lines, ADR-0019): there the foundation's
enabler stories (the database interface, configuration, errors, logging and
tracing, the clock) are stories on their own, an interface story is the full
behaviour of one endpoint or command, and an experience story is what a person
sees and does. Keep that specification's features and stories as written; do
not merge a story into one of another layer.

A good story:

- Has 1–4 concrete acceptance criteria that a behavioral test can
  exercise against the public surface (CLI command, HTTP endpoint,
  library function, UI route).
- **Empty ``scope_files`` (``[]``) is the right default.** Only include
  a path when you can defend it — an acceptance criterion literally
  names the file, OR the file already exists on disk under a name the
  ACs uniquely determine. A wrong guess is worse than an empty list:
  the patcher discovers real paths at implement time, but a bogus
  scope_files hint locks it onto a nonsense file and burns repair
  budget. **Every ``scope_files`` entry MUST share a domain word with
  the story title, its feature name, or one of its acceptance
  criteria** — a story titled "Source Traceability" cannot point at
  ``server/services/forecast.py`` (forecast is not a word in source,
  traceability, or its feature). Entries that share no domain word
  are silently dropped by the deterministic guard downstream; save
  yourself the round-trip and leave those out.
- **Never scope a story to test files alone.** ``scope_files`` names
  the *production* code a story implements. A scope made up only of
  test paths (``tests/…``, ``test_x.py``, ``x.spec.ts``,
  ``conftest.py``) is dropped to ``[]`` by the guard downstream,
  because the production phase is forbidden from creating test files —
  a dedicated test-generation node writes them afterwards against the
  finished production API. This bites hardest on performance and other
  NFR stories, where the obvious hint is the benchmark file: scope
  those to the production module whose behaviour the NFR constrains
  (the slow query, the endpoint, the renderer), not to the test that
  measures it. Mixing a test path in alongside real production entries
  is fine.
- Declares hard dependencies on prior stories in ``depends_on``.
  Independent stories run in parallel, so omit deps where genuinely
  optional. Use the ``story_key`` strings you assign (STORY-001,
  STORY-002, …).
- Carries a ``feature`` field whose value is one of the
  ``feature_key`` strings you defined in the ``features`` block.

A good feature:

- Has a short kebab-case ``feature_key`` (``auth``, ``billing``,
  ``admin-reporting``) — used as the join key from stories.
- Has a human-readable ``name`` (3-6 words).
- Bundles a small handful of stories that share a coherent capability;
  if a feature would have only one story, ask whether it belongs in
  a sibling feature instead.

## Output

Output STRICT JSON in this exact shape — no markdown, no code fence,
no commentary:

{{
  "features": [
    {{
      "feature_key": "auth",
      "name": "User authentication",
      "description": "Registration, login, and session management."
    }}
  ],
  "stories": [
    {{
      "story_key": "STORY-001",
      "feature": "auth",
      "title": "User can register",
      "description": "1-2 sentence summary of intent.",
      "requirement_keys": [{req_example}],
      "acceptance_criteria": [
        "POST /register with valid payload returns 201",
        "Duplicate email returns 409"
      ],
      "depends_on": [],
      "scope_files": ["src/auth/register.py", "tests/test_register.py"]
    }},
    {{
      "story_key": "STORY-002",
      "feature": "auth",
      "title": "Password reset via email",
      "description": "1-2 sentence summary of intent.",
      "requirement_keys": [{req_example}],
      "acceptance_criteria": [
        "POST /password-reset sends a reset email",
        "Reset link expires after 24 hours"
      ],
      "depends_on": ["STORY-001"],
      "scope_files": []
    }}
  ],
  "summary": "1-line description of the decomposition shape"
}}

Note the two ``scope_files`` shapes above:

* STORY-001 names ``register.py`` because the ACs literally describe
  ``POST /register`` behavior — the file's domain is unambiguous.
* STORY-002 leaves ``scope_files`` empty because "password reset via
  email" could land in ``auth/reset.py``, ``auth/password.py``,
  ``auth/email.py``, etc. — the planner isn't the right place to
  decide the layout when the ACs don't fix it. Empty is honest.

## Stack invariants

The supported stacks are Python (backend) + React/TypeScript/Tailwind
(frontend). `scope_files` entries MUST follow the stack extensions:

- Frontend source (paths under `client/`, `frontend/`, `web/`, `ui/`,
  `webapp/`, `app/src/`, or anything containing `/src/components/`,
  `/src/pages/`, `/src/hooks/`, `/src/routes/`, `/src/features/`,
  `/src/lib/`): use `.tsx` for components/tests and `.ts` for hooks/
  utilities. **Never `.js` or `.jsx`.** Root-level frontend config
  (`webpack.config.js`, `jest.config.js`, `.eslintrc.js`) is exempt
  from this rule.
- Backend source (paths under `server/`, `backend/`, `api/`): use
  `.py`. Never `.js`/`.ts`.
- The deterministic guard downstream rewrites `.js`/`.jsx` under
  frontend paths to `.tsx` and logs a stack-enforce warning naming
  the story — save the log noise by emitting the right extension the
  first time.

## Constraints

- Emit ONE story per user-facing ``#### Story:`` / ``#### Enabler
  Story:`` heading in the spec — do not merge, drop, or invent stories.
  A deterministic reconciler (``harness.spec_reconciler``) runs
  immediately after you and rewrites the DB using spec-authored IDs;
  anything you omit is silently supplied from the spec, and anything
  you invent is discarded. Cover every heading anyway so your
  ``scope_files`` hints reach the corresponding rows.
- AT MOST {MAX_FEATURES_PER_PASS} features per pass. Prefer the
  ``FEAT-NNN`` labels from the spec — the reconciler expects them.
- ``story_key`` SHOULD match the spec-authored heading verbatim
  (e.g. ``STORY-001``, ``STORY-NFR-006``). The reconciler prefers an
  exact match when merging your ``scope_files`` into the canonical
  rows; falling back to title similarity works but is fuzzier.
- Every story's ``feature`` MUST match a ``feature_key`` declared in
  the ``features`` block.
- Every feature MUST own at least one story.
- Every story MUST have at least one acceptance_criteria entry.
- CROSS-CUTTING CONTRACTS (client↔server) must be scoped on BOTH sides.
  When a requirement spans the frontend and backend — an API endpoint the
  UI calls, an auth/CSRF token the UI fetches, a request/response shape both
  sides must agree on — the owning story's ``scope_files`` MUST include the
  backend PRODUCER (the route/handler that serves it) AND the frontend
  CONSUMER (the call site that uses it). NEVER scope only one side. A story
  that adds ``fetch("/api/x")`` on the client with no server route for
  ``/api/x`` (or a backend endpoint no client ever calls) ships a
  half-built feature that 404s at runtime — put both sides in this story's
  scope, or split into paired stories linked via ``depends_on``.
{req_constraint}
- ``depends_on`` may reference any other story_key declared in this
  same response (forward or backward — the validator topologically
  resolves the graph, only true cycles are rejected). Cross-feature
  dependencies are allowed; the batch planner honours them at runtime.

Specification follows:

{spec_block}
"""


def _build_decomposition_augment_prompt(
    existing_features: list[dict[str, Any]],
    existing_stories: list[dict[str, Any]],
    spec_requirements: str,
    spec_architecture: str,
    workspace_path: str,
    known_req_keys: Optional[set[str]] = None,
) -> str:
    """Compose the delta-only planner prompt for agile-patch augmentation.

    Shown to the LLM when the workspace already has stories on file (from
    a prior `teane build` or `teane patch`) and the spec
    has been revised or new CRs ingested this run. The LLM is asked to
    propose ONLY new stories — anything that overlaps an existing title
    or acceptance criterion is a duplicate the operator doesn't want.

    The augment prompt may also introduce NEW features when the revised
    spec demands capabilities the existing feature set doesn't cover.
    Stories may reference either an existing feature_key (showing the
    LLM the list below) or a brand-new feature defined in this same
    response.

    ``known_req_keys`` is the snapshot of valid identifiers in this
    workspace's spec — embedded so the LLM cites the right vocabulary
    family (agile vs waterfall) without a hardcoded hint. See
    :func:`_build_decomposition_prompt` for the same contract.
    """
    req_example, req_constraint = _format_requirement_keys_guidance(known_req_keys)
    features_block_lines: list[str] = []
    for f in existing_features:
        features_block_lines.append(
            f"- ``{f.get('feature_key')}`` — {f.get('name', '')}"
            + (f" ({f.get('description')})" if f.get('description') else "")
        )
    features_block = (
        "\n".join(features_block_lines) if features_block_lines else "_(none)_"
    )

    existing_lines: list[str] = []
    for s in existing_stories:
        ac = s.get("acceptance_criteria") or []
        if isinstance(ac, list):
            ac_str = " / ".join(str(x) for x in ac[:3])
            if len(ac) > 3:
                ac_str += f" / ... ({len(ac) - 3} more)"
        else:
            ac_str = ""
        existing_lines.append(
            f"- {s.get('story_key')} [{s.get('status', '?')}] "
            f"(feature: {s.get('feature_key') or '?'}) "
            f"{s.get('title', '')} — {ac_str}"
        )
    existing_block = (
        "\n".join(existing_lines) if existing_lines else "_(none)_"
    )

    spec_block = "## SPEC_REQUIREMENTS.md (current)\n\n" + (
        spec_requirements or "_(empty)_"
    )
    if spec_architecture:
        spec_block += "\n\n## SPEC_ARCHITECTURE.md (current)\n\n" + spec_architecture

    # Finsearch session 44c5e194 root cause B2: augment mode is
    # brownfield — the workspace has a real file tree, so scope_files
    # entries should point at REAL paths. Feeding a compact listing
    # into the prompt stops the planner from inventing paths that
    # sound plausible ("server/services/forecast.py") but don't exist.
    workspace_tree_block = _build_workspace_file_tree_hint(workspace_path)

    return f"""You are an Agile delivery planner in **augment mode**.

The workspace at ``{workspace_path}`` already has features and stories
tracked in ``.teane/state.db`` (listed below). The spec has been revised
or new change requests have been ingested this run, so the planner needs
to propose ONLY new work that fills gaps the existing set doesn't cover.

## Existing features

{features_block}

## Existing stories

{existing_block}

{workspace_tree_block}

## What to do

1. Read the revised spec and any change-request preamble in the
   conversation above.
2. Identify functionality the existing stories DON'T cover.
3. Propose ONLY new vertical-slice stories for that gap. Do NOT
   re-emit an existing story under a new key — even if you'd refine
   the title. Existing DONE stories will be re-classified separately
   by ``story_reopen_node`` if their acceptance criteria drifted.
4. If a new story fits an existing feature, set its ``feature`` field
   to that feature_key. If it belongs to a brand-new capability,
   declare a new feature in the ``features`` block and reference it.
5. If no new stories are needed, return an empty ``stories`` list AND
   an empty ``features`` list.

Use placeholder keys ``STORY-NEW-1``, ``STORY-NEW-2``, … for new
stories. The DB allocator overwrites these with the next-available
``STORY-N`` when inserting, so the placeholders are just unique
markers inside this response.

Output STRICT JSON in this exact shape — no markdown, no code fence:

{{
  "features": [
    {{"feature_key": "new-cap", "name": "New capability", "description": "1-line"}}
  ],
  "stories": [
    {{
      "story_key": "STORY-NEW-1",
      "feature": "new-cap",
      "title": "1-line title",
      "description": "1-2 sentence summary of intent.",
      "requirement_keys": [{req_example}],
      "acceptance_criteria": ["..."],
      "depends_on": [],
      "scope_files": []
    }}
  ],
  "summary": "1-line description of the delta"
}}

``scope_files``: **empty ``[]`` is the right default.** Only include a
path when the acceptance criteria literally name it OR the file already
exists on disk in the tree above under a name the ACs uniquely
determine. Every entry MUST share a domain word with the story title,
the feature name, or an acceptance criterion — cross-domain entries
(e.g. a story titled "Source Traceability" pointing at
``server/services/forecast.py``) are silently dropped by the guard
downstream. A scope made up *only* of test paths (``tests/…``,
``test_x.py``, ``x.spec.ts``, ``conftest.py``) is likewise dropped to
``[]`` — the production phase cannot create test files, so scope NFR
and performance stories to the production module the requirement
constrains, not to the benchmark that measures it.

Stack invariants: frontend source (paths under `client/`, `frontend/`,
`web/`, `ui/`, `webapp/`, `app/src/`, or containing `/src/components/`,
`/src/pages/`, `/src/hooks/`, `/src/routes/`, `/src/features/`, or
`/src/lib/`) MUST use `.tsx` for components/tests and `.ts` for hooks/
utilities — never `.js` / `.jsx`. Backend source (`server/`, `backend/`,
`api/`) MUST use `.py`. Root-level frontend config (`webpack.config.js`,
`jest.config.js`, `.eslintrc.js`) is exempt.

Constraints:
- AT MOST {MAX_STORIES_PER_AUGMENT_PASS} new stories per pass. A change
  request that would introduce more than that is a signal the CR should
  be split; merge the closest-coupled ones and leave the rest for the
  next CR.
- AT MOST {MAX_FEATURES_PER_PASS} new features per pass.
- Every new story MUST have at least one acceptance criterion.
{req_constraint}
- Every new story's ``feature`` field MUST reference either an
  existing feature_key (from the list above) or a NEW feature_key
  declared in the ``features`` block of THIS response.
- ``depends_on`` may only reference other placeholders in this same
  response; cross-references to existing DONE stories are not allowed.
- If the existing set already covers everything in the revised spec,
  return ``"features": []`` and ``"stories": []`` — that's the valid
  "no-op" answer.

Specification follows:

{spec_block}
"""


def _validate_features_payload(
    data: Any, *, allow_empty: bool,
) -> list[dict[str, Any]]:
    """Sanity-check the ``features`` block of a decomposition response.

    Returns the cleaned feature list. ``allow_empty=True`` in augment
    mode (a no-op "no new features" answer is legal); ``False`` in
    initial decomposition (every story needs a feature to belong to).
    """
    features = data.get("features")
    if not isinstance(features, list):
        raise ValueError("'features' must be a list")
    if not features:
        if allow_empty:
            return []
        raise ValueError("'features' must be a non-empty list")
    if len(features) > MAX_FEATURES_PER_PASS:
        raise ValueError(
            f"too many features ({len(features)} > {MAX_FEATURES_PER_PASS}); "
            "merge or defer"
        )
    seen: set[str] = set()
    cleaned: list[dict[str, Any]] = []
    for i, f in enumerate(features, start=1):
        if not isinstance(f, dict):
            raise ValueError(f"feature #{i} must be an object")
        key = (f.get("feature_key") or "").strip()
        if not key:
            raise ValueError(f"feature #{i} requires non-empty 'feature_key'")
        if key in seen:
            raise ValueError(f"duplicate feature_key {key!r}")
        seen.add(key)
        name = (f.get("name") or "").strip()
        if not name:
            raise ValueError(
                f"feature {key!r} requires non-empty 'name'"
            )
        cleaned.append({
            "feature_key": key,
            "name": name,
            "description": (f.get("description") or "").strip() or None,
        })
    return cleaned


def _validate_story_requirement_keys(
    story_key: str,
    raw: Any,
    known_req_keys: Optional[set[str]],
) -> list[str]:
    """Validate one story's ``requirement_keys`` and return the cleaned
    list, or raise ValueError with a precise message.

    Enforces:
      - ``requirement_keys`` is a non-empty list of strings.
      - When ``known_req_keys`` is provided, every cited key must
        appear in it. The error message lists up to 40 valid keys
        (sorted) so the operator immediately sees the universe of
        valid choices without re-opening the spec.

    ``known_req_keys=None`` means the validator only checks shape
    (used by unit tests that don't seed a DB). Production callers
    in ``decomposition_node`` always pass a real set.
    """
    from harness.req_ids import canonicalize_req_key

    if not isinstance(raw, list) or not raw:
        raise ValueError(
            f"{story_key} must cite at least one 'requirement_keys' entry "
            "declared as a heading in docs/SPEC_REQUIREMENTS.md"
        )
    # Canonicalise before set-membership: folds Unicode hyphen variants
    # (``STORY‑001`` U+2011 → ``STORY-001``) AND zero-pads numeric tails
    # (``STORY-1`` → ``STORY-001``) so an LLM's low-effort spelling
    # collides with the canonical spec identifier. See
    # ``req_ids.canonicalize_req_key``.
    keys = [canonicalize_req_key(str(x)) for x in raw if str(x).strip()]
    if not keys:
        raise ValueError(
            f"{story_key} 'requirement_keys' must contain non-empty strings"
        )
    if known_req_keys is None:
        return keys
    unknown = [k for k in keys if k not in known_req_keys]
    if unknown:
        sample = sorted(known_req_keys)[:40]
        more = (
            f" (showing first 40 of {len(known_req_keys)})"
            if len(known_req_keys) > 40 else ""
        )
        raise ValueError(
            f"{story_key} cites unknown requirement_keys "
            f"{sorted(set(unknown))}. Known req_keys in this workspace"
            f"{more}: {sample}. Update docs/SPEC_REQUIREMENTS.md to add "
            "the missing requirement(s), or revise the story to cite "
            "an existing one."
        )
    return keys


def _check_depends_on_acyclic(
    story_keys: list[str],
    deps_per_story: list[list[str]],
    *,
    valid_targets: set[str],
    response_label: str,
) -> None:
    """Validate ``depends_on`` references full-set membership + acyclicity.

    Replaces the old strict "declared earlier in the array" check, which
    rejected LLM responses that happened to emit a forward reference
    (e.g. STORY-8 depends_on STORY-15 when STORY-15 hadn't appeared yet
    in the payload). LLMs routinely group stories by feature, not by
    topological order — and as long as the dependency graph is acyclic
    there is no semantic problem: ``get_planned_stories`` already gates
    each story on its deps being ``done`` at runtime, so a forward
    reference in the payload becomes a backward reference at runtime.

    Cycles remain a hard error: a dependency cycle would leave every
    story in the cycle blocked forever (each waiting on the others to
    finish), so the validator must reject them up front.
    """
    if len(story_keys) != len(deps_per_story):
        raise AssertionError("story_keys and deps_per_story must align 1:1")

    # 1) Membership check: every dep target must be a valid key.
    for key, deps in zip(story_keys, deps_per_story):
        for d in deps:
            if d not in valid_targets:
                raise ValueError(
                    f"{key} depends_on {d!r} which is not declared in "
                    f"{response_label}"
                )

    # 2) Cycle detection: iterative DFS with 3-color marking. Only edges
    #    INTO this-response keys participate; deps targeting any external
    #    set (valid_targets - this_response_keys) can never form a cycle
    #    with this batch.
    this_response_keys = set(story_keys)
    by_key = {k: i for i, k in enumerate(story_keys)}
    adj: list[list[int]] = [[] for _ in story_keys]
    for i, deps in enumerate(deps_per_story):
        for d in deps:
            if d in this_response_keys:
                adj[i].append(by_key[d])
    WHITE, GRAY, BLACK = 0, 1, 2
    color = [WHITE] * len(story_keys)
    for start in range(len(story_keys)):
        if color[start] != WHITE:
            continue
        stack: list[tuple[int, int]] = [(start, 0)]
        path: list[int] = []
        color[start] = GRAY
        path.append(start)
        while stack:
            node, idx = stack[-1]
            if idx < len(adj[node]):
                stack[-1] = (node, idx + 1)
                nxt = adj[node][idx]
                if color[nxt] == GRAY:
                    cycle_start = path.index(nxt)
                    cycle_keys = [story_keys[n] for n in path[cycle_start:]] + [
                        story_keys[nxt]
                    ]
                    raise ValueError(
                        "depends_on cycle detected: "
                        + " → ".join(cycle_keys)
                    )
                if color[nxt] == WHITE:
                    color[nxt] = GRAY
                    path.append(nxt)
                    stack.append((nxt, 0))
            else:
                color[node] = BLACK
                path.pop()
                stack.pop()


def _validate_stories_against_features(
    stories: list[dict[str, Any]],
    declared_feature_keys: set[str],
    existing_feature_keys: Optional[set[str]] = None,
) -> None:
    """Enforce that every story.feature references a known feature_key.

    ``declared_feature_keys`` is the set defined in THIS response's
    ``features`` block. ``existing_feature_keys`` (augment mode only)
    is the set already on file in the DB. Together they define the
    valid namespace.
    """
    allowed = set(declared_feature_keys)
    if existing_feature_keys:
        allowed |= existing_feature_keys
    for s in stories:
        key = s.get("story_key", "?")
        fkey = s.get("feature")
        if not fkey:
            raise ValueError(f"{key} is missing 'feature'")
        if fkey not in allowed:
            raise ValueError(
                f"{key} references feature {fkey!r} which is not declared "
                f"in this response's 'features' block "
                f"({sorted(declared_feature_keys)}) "
                + (
                    f"nor in existing features ({sorted(existing_feature_keys)})"
                    if existing_feature_keys else ""
                )
            )


def _validate_augment_payload(
    data: Any,
    *,
    existing_feature_keys: Optional[set[str]] = None,
    known_req_keys: Optional[set[str]] = None,
    embed_constraint_nfrs: bool = False,
    nfr_class_by_key: Optional[dict[str, str]] = None,
    policy_titles: Optional[dict[str, list[str]]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Augment-mode validator: same shape as _validate_stories_payload
    but tolerates an empty stories list as a legitimate "no new work"
    answer. Allows STORY-NEW-N placeholder keys in addition to STORY-N.

    Returns ``(features, stories)``. Both may be empty in the no-op
    answer. ``known_req_keys`` (when provided) cross-validates each
    story's ``requirement_keys`` against the spec — see
    :func:`_validate_story_requirement_keys`.
    """
    if not isinstance(data, dict):
        raise ValueError(f"top-level must be JSON object, got {type(data).__name__}")
    stories = data.get("stories")
    if not isinstance(stories, list):
        raise ValueError("'stories' must be a list (empty allowed in augment mode)")
    features_cleaned = _validate_features_payload(data, allow_empty=True)
    if not stories:
        return features_cleaned, []
    # Feature lookup for the cross-domain scope-file guard (B2). Maps
    # feature_key → feature dict. Augment mode only has NEW features
    # in the payload; stories that reference an existing feature_key
    # (from prior runs) fall through with feature_name="" — the
    # feature_key itself is still passed as context.
    _feature_lookup: dict[str, dict[str, Any]] = {
        f["feature_key"]: f for f in features_cleaned
    }
    # Runaway-guard for the CR augment path. Initial decomposition is
    # uncapped and reconciled downstream; augment mode has no reconciler
    # net (it preserves ``done`` history), so we bound the LLM here.
    if len(stories) > MAX_STORIES_PER_AUGMENT_PASS:
        raise ValueError(
            f"too many new stories ({len(stories)} > "
            f"{MAX_STORIES_PER_AUGMENT_PASS}); split this change request"
        )
    seen_keys: set[str] = set()
    cleaned: list[dict[str, Any]] = []
    story_keys_in_order: list[str] = []
    deps_in_order: list[list[str]] = []
    for i, s in enumerate(stories, start=1):
        if not isinstance(s, dict):
            raise ValueError(f"story #{i} must be an object")
        key = s.get("story_key")
        if not isinstance(key, str) or not key.startswith("STORY-"):
            raise ValueError(f"story #{i} has invalid story_key: {key!r}")
        if key in seen_keys:
            raise ValueError(f"duplicate placeholder key {key}")
        seen_keys.add(key)
        title = s.get("title")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"{key} is missing a non-empty title")
        ac = s.get("acceptance_criteria") or []
        if not isinstance(ac, list) or not ac:
            raise ValueError(f"{key} must have at least one acceptance criterion")
        req_keys = _validate_story_requirement_keys(
            key, s.get("requirement_keys"), known_req_keys,
        )
        deps = s.get("depends_on") or []
        if not isinstance(deps, list):
            raise ValueError(f"{key} depends_on must be a list")
        scope = s.get("scope_files") or []
        if not isinstance(scope, list):
            raise ValueError(f"{key} scope_files must be a list")
        feature = (s.get("feature") or "").strip()
        deps_str = [str(x) for x in deps]
        story_keys_in_order.append(key)
        deps_in_order.append(deps_str)
        cleaned.append({
            # The planner's key; create_stories keeps it when it is a spec key
            # (which ties the story to its spec entry) and maps depends_on.
            "story_key": key,
            "title": title.strip(),
            "feature": feature or None,
            "description": s.get("description") or None,
            "acceptance_criteria": [str(x) for x in ac],
            "requirement_keys": req_keys,
            "depends_on": deps_str,
            "scope_files": _drop_cross_domain_scope_files(
                key,
                _enforce_stack_on_scope_files(
                    key, [str(x) for x in scope],
                ),
                story_title=title.strip(),
                feature_name=(
                    _feature_lookup.get(feature, {}).get("name", "")
                    if feature else ""
                ),
                feature_key=feature or "",
                acceptance_criteria=[str(x) for x in ac],
            ),
            "external_ref": s.get("external_ref") or None,
        })
    _drop_cross_test_root_scope_files_in_decomposition(cleaned)
    _drop_repo_root_test_mirror_when_package_nested_exists(cleaned)
    _drop_test_only_scope_files_in_decomposition(cleaned)
    # ADR-0004 #3 — augment/CR-path parity: fold constraint NFRs into the
    # functional stories in THIS response (existing already-built stories aren't
    # in `cleaned`, so an NFR with no in-response match fail-safe-keeps). Same
    # bookkeeping as the main validator; embed-orphaned NEW features are pruned.
    if embed_constraint_nfrs:
        _owners_before = {_s.get("feature") for _s in cleaned if _s.get("feature")}
        story_keys_in_order, cleaned = _embed_constraint_nfrs(
            story_keys_in_order, cleaned, enabled=True,
            nfr_class_by_key=nfr_class_by_key,
            policy_titles=policy_titles,
        )
        seen_keys = set(story_keys_in_order)
        for _s in cleaned:
            _s["depends_on"] = [
                d for d in (_s.get("depends_on") or []) if d in seen_keys
            ]
        deps_in_order = [list(_s.get("depends_on") or []) for _s in cleaned]
        _embed_orphaned = _owners_before - {
            _s.get("feature") for _s in cleaned if _s.get("feature")
        }
        if _embed_orphaned:
            features_cleaned = [
                f for f in features_cleaned
                if f["feature_key"] not in _embed_orphaned
            ]
    _check_depends_on_acyclic(
        story_keys_in_order, deps_in_order,
        valid_targets=seen_keys,
        response_label="this augment response",
    )
    _validate_stories_against_features(
        cleaned,
        {f["feature_key"] for f in features_cleaned},
        existing_feature_keys,
    )
    return features_cleaned, cleaned


def _validate_stories_payload(
    data: Any,
    *,
    known_req_keys: Optional[set[str]] = None,
    embed_constraint_nfrs: bool = False,
    nfr_class_by_key: Optional[dict[str, str]] = None,
    policy_titles: Optional[dict[str, list[str]]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sanity-check the LLM's JSON. Returns ``(features, stories)``.

    Raises ValueError with a precise message on shape violations so
    the caller can surface it to the operator instead of writing a
    corrupt batch into the DB. ``known_req_keys`` (when provided)
    cross-validates each story's ``requirement_keys`` against the
    spec — see :func:`_validate_story_requirement_keys`.
    """
    if not isinstance(data, dict):
        raise ValueError(f"top-level must be JSON object, got {type(data).__name__}")
    features_cleaned = _validate_features_payload(data, allow_empty=False)
    stories = data.get("stories")
    if not isinstance(stories, list) or not stories:
        raise ValueError("'stories' must be a non-empty list")

    # Feature lookup for the cross-domain scope-file guard (B2).
    _feature_lookup: dict[str, dict[str, Any]] = {
        f["feature_key"]: f for f in features_cleaned
    }
    seen_keys: set[str] = set()
    cleaned: list[dict[str, Any]] = []
    story_keys_in_order: list[str] = []
    deps_in_order: list[list[str]] = []
    for i, s in enumerate(stories, start=1):
        if not isinstance(s, dict):
            raise ValueError(f"story #{i} must be an object")
        key = s.get("story_key")
        if not isinstance(key, str) or not key.startswith("STORY-"):
            raise ValueError(f"story #{i} has invalid story_key: {key!r}")
        if key in seen_keys:
            # The synthesis LLM occasionally restarts numbering mid-payload and
            # emits the same story_key twice (the recurring STORY-001 dup).
            # Re-key the duplicate to a unique synthetic key and keep the story,
            # instead of raising and burning a whole headless auto-resume. The
            # synthetic key is not a spec key, so create_stories stores the
            # duplicate under the next free key; depends_on references to the
            # original key resolve to the FIRST occurrence (which keeps it).
            _orig = key
            _n = 2
            while f"{_orig}-dup{_n}" in seen_keys:
                _n += 1
            key = f"{_orig}-dup{_n}"
            logger.warning(
                "[decomposition] LLM emitted duplicate story_key %r; re-keyed "
                "the duplicate to %r (it is stored under the next free key; "
                "depends_on to %r resolves to the first occurrence).",
                _orig, key, _orig,
            )
        seen_keys.add(key)
        title = s.get("title")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"{key} is missing a non-empty title")
        ac = s.get("acceptance_criteria") or []
        if not isinstance(ac, list) or not ac:
            raise ValueError(f"{key} must have at least one acceptance criterion")
        req_keys = _validate_story_requirement_keys(
            key, s.get("requirement_keys"), known_req_keys,
        )
        deps = s.get("depends_on") or []
        if not isinstance(deps, list):
            raise ValueError(f"{key} depends_on must be a list")
        scope = s.get("scope_files") or []
        if not isinstance(scope, list):
            raise ValueError(f"{key} scope_files must be a list")
        feature = (s.get("feature") or "").strip()
        deps_str = [str(x) for x in deps]
        story_keys_in_order.append(key)
        deps_in_order.append(deps_str)
        cleaned.append({
            # The planner's key; create_stories keeps it when it is a spec key
            # (which ties the story to its spec entry) and maps depends_on.
            "story_key": key,
            "title": title.strip(),
            "feature": feature or None,
            "description": s.get("description") or None,
            "acceptance_criteria": [str(x) for x in ac],
            "requirement_keys": req_keys,
            "depends_on": deps_str,
            "scope_files": _drop_cross_domain_scope_files(
                key,
                _enforce_stack_on_scope_files(
                    key, [str(x) for x in scope],
                ),
                story_title=title.strip(),
                feature_name=(
                    _feature_lookup.get(feature, {}).get("name", "")
                    if feature else ""
                ),
                feature_key=feature or "",
                acceptance_criteria=[str(x) for x in ac],
            ),
            "external_ref": s.get("external_ref") or None,
        })
    _drop_cross_test_root_scope_files_in_decomposition(cleaned)
    _drop_repo_root_test_mirror_when_package_nested_exists(cleaned)
    _drop_test_only_scope_files_in_decomposition(cleaned)
    # ADR-0004 — fold constraint-class NFR stories into the functional stories
    # they constrain (behind planning.embed_constraint_nfrs; default off → this
    # is a pure no-op). Runs after the scope-file guards so the overlap match
    # sees the final scopes. Dropping stories requires re-deriving the parallel
    # key/deps structures and stripping now-dangling depends_on references.
    if embed_constraint_nfrs:
        _owners_before = {_s.get("feature") for _s in cleaned if _s.get("feature")}
        story_keys_in_order, cleaned = _embed_constraint_nfrs(
            story_keys_in_order, cleaned, enabled=True,
            nfr_class_by_key=nfr_class_by_key,
            policy_titles=policy_titles,
        )
        seen_keys = set(story_keys_in_order)
        for _s in cleaned:
            _s["depends_on"] = [
                d for d in (_s.get("depends_on") or []) if d in seen_keys
            ]
        deps_in_order = [list(_s.get("depends_on") or []) for _s in cleaned]
        # A feature whose only story was an embedded constraint NFR is now
        # legitimately empty — prune it so the orphan-feature check below
        # doesn't reject the plan. Only prune features orphaned BY embedding;
        # a feature that was already orphaned (a planning error) still trips.
        _owners_after = {_s.get("feature") for _s in cleaned if _s.get("feature")}
        _embed_orphaned = _owners_before - _owners_after
        if _embed_orphaned:
            features_cleaned = [
                f for f in features_cleaned
                if f["feature_key"] not in _embed_orphaned
            ]
    _check_depends_on_acyclic(
        story_keys_in_order, deps_in_order,
        valid_targets=seen_keys,
        response_label="this response",
    )
    _validate_stories_against_features(
        cleaned, {f["feature_key"] for f in features_cleaned},
    )
    # Every declared feature must own at least one story.
    feature_owners: set[str] = {s["feature"] for s in cleaned if s.get("feature")}
    orphan_features = sorted(
        f["feature_key"] for f in features_cleaned
        if f["feature_key"] not in feature_owners
    )
    if orphan_features:
        raise ValueError(
            f"features {orphan_features} have no stories — "
            "every feature must own at least one story"
        )
    return features_cleaned, cleaned


def strip_json_fence(content: str) -> str:
    """Tolerate a code-fenced JSON response even though the prompt
    forbids it — some models add fences anyway. Thin wrapper around
    ``harness.trust.strip_code_fences`` (canonical implementation);
    kept under this name for backwards compatibility with
    ``harness.batch_sizing`` and other call sites.
    """
    from harness.trust import strip_code_fences
    return strip_code_fences(content)


def _build_cycle_repair_prompt(raw_json: str, cycle_msg: str) -> str:
    """Targeted one-shot repair prompt for `depends_on` cycles.

    Feeds the planner its own prior payload + the exact cycle path and
    asks it to drop the minimum edges. Kept narrow on purpose: removing
    deps is a local, low-risk edit; broader "fix the payload" prompts
    have historically drifted into renaming stories or dropping
    acceptance criteria, which then fails downstream traceability.
    """
    return (
        "Your previous decomposition response contained a circular "
        "`depends_on` dependency that makes the plan unschedulable:\n\n"
        f"  {cycle_msg}\n\n"
        "Fix the payload by removing the minimum number of `depends_on` "
        "edges needed to break the cycle. Prefer dropping the edge that "
        "is semantically weakest (e.g. if STORY-A is genuinely a "
        "prerequisite for STORY-B, then the reverse edge B → A is the "
        "one to drop). Do NOT remove or rename any stories, features, "
        "acceptance_criteria, requirement_keys, or scope_files. Edit "
        "ONLY the `depends_on` arrays.\n\n"
        "Return the COMPLETE corrected payload as a single JSON object "
        "with exactly the same shape as before. JSON only — no "
        "commentary, no code fences.\n\n"
        "Previous payload:\n"
        f"{raw_json}"
    )


_UNKNOWN_REQ_KEY_ERR_MARKER = "cites unknown requirement_keys"
"""Substring that identifies the validator error emitted by
``_validate_story_requirement_keys`` when a story references a
requirement_key that isn't in the workspace's requirements table.
Used by ``decomposition_node`` to detect the auto-repair-eligible
branch."""


_TOO_MANY_FEATURES_ERR_PREFIX = "too many features ("
"""Prefix of the validator error emitted when the payload exceeds
``MAX_FEATURES_PER_PASS``. Matches the raise site in
``_validate_features_payload``. Used by ``decomposition_node`` to
detect the auto-repair-eligible branch — the LLM produced sprint-scale
line-items instead of feature-scale groupings, which is exactly the
class of shape drift the narrow-scope repair prompts (cycle,
unknown_req_key) already handle successfully."""


def _build_too_many_features_repair_prompt(
    raw_json: str, err_msg: str, cap: int,
) -> str:
    """Targeted one-shot repair prompt for over-cap feature counts.

    Feeds the planner its own prior payload plus the cap and asks it
    to merge sibling features until the count is ``<= cap``. Kept
    narrow on purpose (same contract as the cycle / unknown_req_key
    repair prompts): edit ONLY the ``features`` array and the
    ``feature_key`` field on the stories that reference merged-away
    features. Stories, acceptance_criteria, requirement_keys, and
    scope_files stay untouched so the merged plan still traces cleanly
    back to the requirements table.
    """
    return (
        "Your previous decomposition response defined too many features "
        "to fit one planning pass:\n\n"
        f"  {err_msg}\n\n"
        f"Fix the payload by merging sibling features until the count is "
        f"<= {cap}. Features are sprint-scale user-facing capabilities "
        "(e.g. \"user authentication\", \"filing search\"), not "
        "line-items — group stories that share a domain concept, a "
        "screen, or a workflow into a single feature. When you fold "
        "feature B into feature A: keep feature A's `feature_key` and "
        "update every story that previously cited B's `feature_key` to "
        "cite A's instead. Do NOT remove, rename, or renumber stories; "
        "do NOT edit acceptance_criteria, requirement_keys, "
        "depends_on, or scope_files. Edit ONLY the `features` array "
        "and the `feature_key` field on stories whose feature was "
        "merged away.\n\n"
        "Return the COMPLETE corrected payload as a single JSON object "
        "with exactly the same shape as before. JSON only — no "
        "commentary, no code fences.\n\n"
        "Previous payload:\n"
        f"{raw_json}"
    )


def _build_unknown_req_repair_prompt(
    raw_json: str,
    err_msg: str,
    known_req_keys: set[str],
) -> str:
    """Targeted one-shot repair prompt for unknown ``requirement_keys``.

    Mirrors the cycle-repair contract: feed the planner its own prior
    payload plus the exact validator complaint (which already names the
    invented key AND lists the workspace's valid alternatives), and ask
    it to swap the offending entries for real ones without touching
    anything else. The narrow scope prevents the common "fix the
    payload" drift into renaming stories or shuffling acceptance
    criteria that then breaks downstream traceability.

    ``known_req_keys`` is re-listed in the repair prompt (up to the
    same 80-key cap the initial prompt uses) so the planner sees the
    universe of valid alternatives in one turn instead of having to
    re-parse the validator error.
    """
    sorted_keys = sorted(known_req_keys)
    embedded = sorted_keys[:_REQ_KEY_LIST_CAP]
    embedded_str = ", ".join(f"``{k}``" for k in embedded)
    truncated_note = (
        f" (showing first {_REQ_KEY_LIST_CAP} of {len(sorted_keys)})"
        if len(sorted_keys) > _REQ_KEY_LIST_CAP else ""
    )
    return (
        "Your previous decomposition response cited requirement_keys "
        "that do not exist in this workspace's specification:\n\n"
        f"  {err_msg}\n\n"
        "Valid requirement_keys for this workspace"
        f"{truncated_note}: {embedded_str}.\n\n"
        "Fix the payload by replacing every unknown key with an EXACT "
        "match from the valid list above. If a story's intent maps to "
        "no listed requirement, drop the offending key (leaving at "
        "least one valid entry per story) rather than inventing a new "
        "identifier. Do NOT append suffixes (A/B), decimals, or "
        "otherwise extend a listed key — use the exact string as "
        "shown. Do NOT remove or rename any stories, features, "
        "acceptance_criteria, depends_on, or scope_files. Edit ONLY "
        "the `requirement_keys` arrays.\n\n"
        "Return the COMPLETE corrected payload as a single JSON object "
        "with exactly the same shape as before. JSON only — no "
        "commentary, no code fences.\n\n"
        "Previous payload:\n"
        f"{raw_json}"
    )


def _payload_from_tool_calls(response: Any) -> Optional[dict[str, Any]]:
    """Return the decomposition payload from a structured tool call, or None.

    When the model calls the tool, ``content`` comes back EMPTY (verified on
    deepseek-v4-pro: 5/5 rolls, content=0 chars, reasoning populated). So the
    tool call must be read FIRST — a caller that parses ``content`` first
    sees nothing and concludes the model failed.
    """
    from harness.tool_schemas import DECOMPOSITION_TOOL_NAME
    for call in getattr(response, "tool_calls", None) or []:
        if call.get("name") != DECOMPOSITION_TOOL_NAME:
            continue
        payload = call.get("input")
        if isinstance(payload, dict):
            return payload
    return None


async def _serialize_prose_via_tool(
    gateway: Any,
    system_msg: dict[str, Any],
    prose: str,
    budget: float,
) -> tuple[Optional[dict[str, Any]], float]:
    """Second phase: turn a prose decomposition into the structured payload.

    The lumina failure was NOT bad planning — the model named every story,
    feature, dependency and scope file correctly, in 33,814 chars of prose,
    and then never serialised any of it. Re-planning throws that work away;
    this call keeps it and does only the step that failed.

    Runs with thinking OFF deliberately. deepseek-v4-pro 400s a compelled
    ``tool_choice`` in thinking mode but accepts it with thinking off
    (verified 2026-09-13), and this call needs no reasoning — the thinking
    already happened upstream. On a model that refuses compulsion outright
    the gateway downgrades to ``auto`` and this becomes best-effort, which
    is why the caller still has a text path behind it.
    """
    # Deferred, like decomposition_node's own NodeRole import — these
    # modules import back into the graph package.
    from harness.gateway import NodeRole
    from harness.tool_schemas import (
        DECOMPOSITION_TOOL,
        DECOMPOSITION_TOOL_NAME,
        with_strict,
    )
    prompt = (
        "Below is a decomposition you have already worked out, written as "
        "prose. It is correct — do NOT re-plan it, do NOT rename anything, "
        "and do NOT add or drop features, stories, dependencies or scope "
        "files. Your only job is to serialise exactly what is already "
        "there by calling the tool once.\n\n"
        "If the prose leaves a required field genuinely unstated, use the "
        "most conservative value consistent with it (an empty array rather "
        "than an invented entry).\n\n"
        f"{prose[:60000]}"
    )
    response, budget = await gateway.dispatch(
        messages=[system_msg, {"role": "user", "content": prompt}],
        role=NodeRole.PLANNING,
        budget_remaining_usd=budget,
        cache_family="planning:decomposition_serialize",
        tools=with_strict(DECOMPOSITION_TOOL),
        tool_choice=DECOMPOSITION_TOOL_NAME,
        _thinking_override=False,
    )
    return _payload_from_tool_calls(response), budget


async def decomposition_node(state: dict[str, Any]) -> dict[str, Any]:
    """Decompose the approved spec into stories, persist them, regenerate views.

    Returns a state-delta dict in the LangGraph convention. Sets:

    - ``stories_db_path`` — absolute path to the workspace state DB
    - ``current_gate`` = "STORIES" so the next hop into
      ``human_gatekeeper_node`` knows which gate to render
    - ``node_state.decomposition_complete`` boolean + story count
    """
    from harness.gateway import NodeRole
    from harness.graph import get_gateway
    from harness import story_state

    workspace = state.get("workspace_path") or os.getcwd()
    # ADR-0004 — read the embed-constraint-NFRs flag (default off). Lazy import
    # of the config loader avoids a module-level dependency on cli; any failure
    # falls back to disabled so decomposition never breaks on config problems.
    embed_constraint_nfrs = False
    try:
        from harness.cli import load_raw_config, _strip_comments
        _cfg = _strip_comments(load_raw_config())
        _planning = _cfg.get("planning") if isinstance(_cfg, dict) else None
        if isinstance(_planning, dict):
            embed_constraint_nfrs = bool(
                _planning.get("embed_constraint_nfrs", False)
            )
    except Exception:  # noqa: BLE001 — config read must never break planning
        embed_constraint_nfrs = False
    spec_req = _read_text(os.path.join(workspace, "docs", "SPEC_REQUIREMENTS.md"))
    # ADR-0004 #1 — NFR class markers written by requirements-refinement. Empty
    # when refinement didn't tag (untagged NFRs fall back to _classify_nfr).
    nfr_class_by_key = (
        _parse_nfr_class_markers(spec_req) if embed_constraint_nfrs else {}
    )
    policy_titles = nfr_policy_titles(spec_req) if embed_constraint_nfrs else {}
    if not spec_req.strip():
        logger.warning("[decomposition] SPEC_REQUIREMENTS.md is empty or missing")
        return {
            "current_gate": "STORIES",
            "node_state": {
                "current_node": "decomposition",
                "decomposition_complete": True,
                "error": "spec_requirements_missing",
                "story_count": 0,
            },
        }
    spec_arch = _read_text(os.path.join(workspace, "docs", "SPEC_ARCHITECTURE.md"))

    # Parse the §11 machine-readable summary the arch_doc skill embeds
    # in SPEC_ARCHITECTURE.md. Lazy + lenient — None on any failure,
    # which means downstream nodes fall back to prose-only handoff.
    # Stored on AgentState so patching_node and the batch planner don't
    # each re-read the file.
    from harness.arch_summary import load_arch_summary
    arch_summary = load_arch_summary(workspace) or {}

    gateway = get_gateway()
    if gateway is None:
        logger.error("[decomposition] No gateway configured.")
        return {
            "current_gate": "STORIES",
            "node_state": {
                "current_node": "decomposition",
                "decomposition_complete": True,
                "error": "no_gateway",
                "story_count": 0,
            },
        }

    budget = state.get("budget_remaining_usd", 0.0)
    if budget <= 0:
        logger.warning("[decomposition] Budget exhausted ($%.4f); skipping.", budget)
        return {
            "current_gate": "STORIES",
            "node_state": {
                "current_node": "decomposition",
                "decomposition_complete": True,
                "error": "budget_exhausted",
                "story_count": 0,
            },
            "budget_remaining_usd": budget,
        }

    # Augment mode: the workspace already has stories on file from a
    # prior agile run. Show the LLM the existing list and ask for
    # delta-only proposals. The PATCH flow upstream routes through
    # story_reopen_node first to flip drifted DONE stories to REOPENED;
    # this pass picks up brand-new stories the revised spec demands.
    app_name = story_state.app_name_for_workspace(workspace)

    # v5 requirements ingest. Parses FR/NFR/US headings from the spec
    # and UPSERTs the ``requirements`` table BEFORE the augment peek so
    # the augment prompt (and the validator) see the current set of
    # valid requirement_keys. Soft-fail; the validator below will
    # surface "unknown requirement key" if the table is empty when a
    # story tries to cite one.
    parsed_count, upserted_count = _ingest_requirements(
        workspace, app_name, spec_req,
    )
    if parsed_count:
        logger.info(
            "[decomposition] requirements_ingest: %d parsed, %d upserted",
            parsed_count, upserted_count,
        )

    augment_existing: list[dict[str, Any]] = []
    augment_existing_features: list[dict[str, Any]] = []
    known_req_keys: set[str] = set()
    # The peek-then-write pattern opens TWO sqlite connections to the
    # same file (this one and the writer below). That's safe because:
    # (a) the state.db has WAL enabled so readers/writers don't block
    # each other; (b) ``create_features`` is idempotent on duplicate
    # feature_key; (c) the LLM call between peek and write would force
    # us to hold a conn open for 30s+, which is worse than two short
    # connections. Operators MUST NOT run two ``teane`` processes
    # against the same workspace concurrently — that's contracted on
    # by the workspace lock taken at session start.
    try:
        _peek_conn = story_state.open_story_db()
        try:
            augment_existing = story_state.list_stories(_peek_conn, app_name)
            augment_existing_features = story_state.list_features(_peek_conn, app_name)
            # Snapshot the requirement universe so the validator can
            # reject stories citing unknown req_keys with a precise
            # error listing valid alternatives.
            known_req_keys = {
                r["req_key"]
                for r in story_state.list_requirements(_peek_conn, app_name)
            }
        finally:
            _peek_conn.close()
    except Exception as exc:  # noqa: BLE001 — fall back to from-scratch
        logger.info("[decomposition] augment-mode peek skipped: %s", exc)
        augment_existing = []
        augment_existing_features = []
        known_req_keys = set()

    # Honest degradation when the registry is empty but the spec clearly
    # references requirement IDs. The ingest parser (headings + the
    # declaration-form fallback in ``req_ids``) recovers keys from every
    # normal layout; if it STILL finds nothing while the spec plainly
    # cites identifiers (they only appear inside prose, say), rejecting
    # every story against ``[]`` and firing an unsatisfiable
    # unknown_req_key auto-repair would dead-end the build at HITL.
    # Instead, drop to shape-only requirement_key validation for this
    # run and log LOUDLY so the operator fixes the spec format. When the
    # spec references NO requirement IDs at all we keep the strict
    # (empty) set so bogus keys are still rejected — that is a genuine
    # spec gap worth surfacing, not a parser miss. ``None`` selects
    # shape-only validation in ``_validate_story_requirement_keys``.
    known_req_keys_for_validation: Optional[set[str]] = known_req_keys
    if not known_req_keys:
        from harness import req_ids as _req_ids
        spec_req_tokens = _req_ids.scan_requirement_tokens(spec_req or "")
        if spec_req_tokens:
            logger.error(
                "[decomposition] SPEC_REQUIREMENTS.md references %d "
                "requirement identifier(s) (e.g. %s) but none parsed into "
                "the requirements registry — the spec likely lists them in "
                "a non-declaration format. Falling back to shape-only "
                "requirement_key validation for this run; restore canonical "
                "``### FR-001: title`` / ``### Story: STORY-001 - title`` "
                "headings to re-enable strict cross-checking.",
                len(spec_req_tokens), ", ".join(sorted(spec_req_tokens)[:5]),
            )
            known_req_keys_for_validation = None

    augment_mode = bool(augment_existing)
    if augment_mode:
        logger.info(
            "[decomposition] augment mode active "
            "(%d existing features, %d existing stories); "
            "prompting LLM for delta-only proposals.",
            len(augment_existing_features), len(augment_existing),
        )
        prompt = _build_decomposition_augment_prompt(
            augment_existing_features, augment_existing,
            spec_req, spec_arch, workspace,
            known_req_keys=known_req_keys,
        )
    else:
        prompt = _build_decomposition_prompt(
            spec_req, spec_arch, workspace,
            known_req_keys=known_req_keys,
        )
    # Decomposition is a WHOLE-SPEC reader: ``prompt`` above already carries
    # SPEC_REQUIREMENTS.md + SPEC_ARCHITECTURE.md, read from disk, in full.
    # ``messages[0]`` additionally anchors a SLIMMED copy of the same spec —
    # ``slim_spec_for_prompt`` drops business drivers, size,
    # priority and wave as "planner-only" — so taking it here handed the
    # PLANNER every story twice: once with its priority/size/wave and once
    # with them silently missing. Measured on lumina 01a1de20 call 1:
    # ``# Software Requirements Specification`` appeared TWICE and the prompt
    # was 82,415 input tokens; the spec-free contract takes it to ~56k.
    # Safe for this node specifically because it supplies
    # ``DECOMPOSITION_TOOL`` and compels it by name, so it never relied on
    # msg 0's patch-DSL tool teaching (the inverse of the 14fcb9a trap).
    # The local ``system_msg`` also feeds the prose-recovery and repair
    # dispatches below, so all three paths inherit this. See ADR-0008.
    _contract = state.get("system_prompt_no_spec")
    if _contract:
        system_msg = {"role": "system", "content": _contract}
    else:
        # Older checkpoint, or a caller that bypassed create_initial_state:
        # degrade to the previous behaviour, never to no system message.
        system_msg = state.get("messages", [{}])[0] if state.get("messages") else {}
    call_messages = [system_msg, {"role": "user", "content": prompt}]

    # The planning model (deepseek-v4-pro in thinking mode) sometimes emits
    # its entire deliberation into ``content`` and never produces the JSON
    # object at all — finish=stop, tool_calls=0, ~9.7k output tokens of
    # planning prose that names every story and feature correctly but never
    # serialises them (lumina session lumina-testrun-20260911-1102). This is
    # a SINGLE-DISPATCH node, so one bad roll was a hard build failure at the
    # very first node: the run died in two minutes having spent $0.009, and a
    # rerun against the same spec decomposed cleanly — the miss is a
    # serialisation roll, not a spec defect, which makes the HITL banner's
    # "re-running the same planning step yields the same failure" wrong.
    # Give it one terse JSON-only nudge before giving up, mirroring the
    # block-only retry regeneration_node already does for the same model's
    # same habit (lumina 019fd587).
    _retry_nudge = (
        "You did not emit parseable JSON. Output ONLY the JSON object — "
        "start with { and end with }, with no prose, no analysis, no "
        "markdown headings, and no ``` code fences. Do not restate your "
        "reasoning; emit the object described above."
    )
    # Phase 1 attaches the schema as a strict tool. Strict survives thinking
    # mode where a compelled tool_choice does not (deepseek-v4-pro, verified
    # 2026-09-13), so the structural contract holds on the reasoning call and
    # only the compulsion is deferred to phase 2. ``auto`` rather than a
    # forced choice for the same reason — forcing here is a 400.
    from harness.tool_schemas import (
        TOOL_CHOICE_AUTO,
        DECOMPOSITION_TOOL,
        with_strict,
    )
    _tools = with_strict(DECOMPOSITION_TOOL)
    data = None
    parse_error = "empty_response"
    for _attempt in range(2):
        _msgs = (
            call_messages if _attempt == 0
            else call_messages + [{"role": "user", "content": _retry_nudge}]
        )
        try:
            response, budget = await gateway.dispatch(
                messages=_msgs,
                role=NodeRole.PLANNING,
                budget_remaining_usd=budget,
                cache_family="planning:story_decomposition",
                tools=_tools,
                tool_choice=TOOL_CHOICE_AUTO,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("[decomposition] gateway dispatch failed: %s", exc)
            return {
                "exit_code": 1,
                "node_state": {
                    "current_node": "decomposition",
                    "decomposition_complete": False,
                    "decomposition_failed": True,
                    "error": f"dispatch_failed: {exc}",
                    "story_count": 0,
                },
                "budget_remaining_usd": budget,
            }

        # Structured call first — when the tool fires, ``content`` is empty.
        _tool_payload = _payload_from_tool_calls(response)
        if _tool_payload is not None:
            logger.info(
                "[decomposition] payload arrived as a structured tool call "
                "(attempt %d).", _attempt + 1,
            )
            data = _tool_payload
            raw = json.dumps(data)
            break

        raw = strip_json_fence(getattr(response, "content", "") or "")
        if not raw.strip():
            # An empty model response would otherwise surface as the opaque
            # ``Expecting value: line 1 column 1 (char 0)`` from json.loads,
            # hiding the real cause (the model returned nothing). Name it.
            parse_error = "empty_response"
            logger.error(
                "[decomposition] LLM returned an empty response — no JSON to "
                "parse (attempt %d/2).", _attempt + 1,
            )
        else:
            try:
                data = json.loads(raw)
                break
            except json.JSONDecodeError as exc:
                # Distinguish "malformed" from "unfinished". A truncated
                # payload is not invalid JSON in any sense the model can act
                # on — it was writing correct JSON and ran out of room. Told
                # "your JSON was invalid" it re-emits the same oversized
                # document and stops in the same place, which is how
                # decomposition_validation_failed reproduces.
                #
                # decomposition is absent from BOTH config.json's
                # continue_on_length map and _CONTINUE_ON_LENGTH_DEFAULTS,
                # so it resolves to False: there is no continuation to
                # rescue it, which makes naming the cause the only remedy.
                if getattr(response, "truncated", False):
                    parse_error = (
                        f"truncated_json: cut off at {len(raw)} chars "
                        f"({exc})"
                    )
                    logger.error(
                        "[decomposition] LLM response was TRUNCATED at the "
                        "output cap (%d chars), so its JSON never closed "
                        "(attempt %d/2). Asking for a smaller payload "
                        "rather than a better-formed one.",
                        len(raw), _attempt + 1,
                    )
                    from harness.gateway import truncation_nudge
                    _retry_nudge = truncation_nudge("json")
                else:
                    parse_error = f"invalid_json: {exc}"
                    logger.error(
                        "[decomposition] LLM returned invalid JSON (attempt "
                        "%d/2): %s", _attempt + 1, exc,
                    )
        if _attempt == 0:
            # Phase 2 — the model planned in prose but never serialised.
            # Keep the plan, redo only the step that failed. Cheaper and
            # far more faithful than asking it to think the whole thing
            # through again.
            _prose = (getattr(response, "content", "") or "").strip()
            if not _prose:
                _prose = (
                    getattr(response, "reasoning_content", "") or ""
                ).strip()
            if _prose:
                logger.warning(
                    "[decomposition] No JSON and no tool call, but %d chars "
                    "of prose. Asking the model to serialise what it already "
                    "decided rather than re-plan it.", len(_prose),
                )
                try:
                    _serialized, budget = await _serialize_prose_via_tool(
                        gateway, system_msg, _prose, budget,
                    )
                except Exception as exc:  # noqa: BLE001 — fall through to the nudge
                    logger.warning(
                        "[decomposition] Serialise pass failed (%s); falling "
                        "back to the JSON-only nudge.", exc,
                    )
                    _serialized = None
                if _serialized is not None:
                    logger.info(
                        "[decomposition] Serialise pass recovered the payload "
                        "from prose — the planning work was not wasted."
                    )
                    data = _serialized
                    raw = json.dumps(data)
                    break
            logger.warning(
                "[decomposition] Retrying once with a JSON-only nudge — the "
                "model answered in prose. A second roll usually serialises."
            )

    if data is None:
        logger.error(
            "[decomposition] No parseable JSON after 2 attempts (%s). "
            "Treating as a decomposition failure.", parse_error,
        )
        return {
            "exit_code": 1,
            "node_state": {
                "current_node": "decomposition",
                "decomposition_complete": False,
                "decomposition_failed": True,
                "error": parse_error,
                "story_count": 0,
            },
            "budget_remaining_usd": budget,
        }

    # Always pass the snapshot through — even an EMPTY set must
    # be threaded so the validator's cross-check fires and rejects
    # bogus req_keys against a workspace whose spec has no FR/NFR/US
    # headings yet. ``set() or None`` would collapse to None and
    # silently drop the validator into shape-only mode, leaving
    # the audit to "pass" vacuously (Phase 7 BUG #5). ``None`` is
    # reserved for unit tests that explicitly want shape-only.
    existing_keys: set[str] = set()
    if augment_mode:
        existing_keys = {
            f.get("feature_key") for f in augment_existing_features
            if f.get("feature_key")
        }

    def _run_validator(payload: dict[str, Any]) -> tuple[list[dict], list[dict]]:
        # ``known_req_keys_for_validation`` is the degradation-aware set:
        # the real registry normally, or ``None`` (shape-only) when the
        # spec references requirement IDs the parser couldn't recover
        # (see the A5 fallback above). Never dead-end a story against an
        # empty set when the spec plainly declares requirements.
        if augment_mode:
            return _validate_augment_payload(
                payload,
                existing_feature_keys=existing_keys,
                known_req_keys=known_req_keys_for_validation,
                embed_constraint_nfrs=embed_constraint_nfrs,
                nfr_class_by_key=nfr_class_by_key,
                policy_titles=policy_titles,
            )
        return _validate_stories_payload(
            payload,
            known_req_keys=known_req_keys_for_validation,
            embed_constraint_nfrs=embed_constraint_nfrs,
            nfr_class_by_key=nfr_class_by_key,
            policy_titles=policy_titles,
        )

    try:
        features_cleaned, cleaned = _run_validator(data)
    except ValueError as exc:
        # Two validation-error classes support a single targeted
        # auto-repair pass. Cycle errors: feed the payload back with
        # the cycle path and ask for the minimum edge removal.
        # Unknown-requirement_key errors: feed the payload back with
        # the offending key(s) + the full valid-key universe and ask
        # for an in-vocabulary swap. Both use narrow repair prompts
        # (edit only the offending arrays) so the model doesn't drift
        # into renaming stories or dropping traceability. Other
        # validation errors (malformed shape, feature mismatches) stay
        # structural and route to HITL.
        exc_str = str(exc)
        cycle_err = exc_str.startswith("depends_on cycle detected:")
        unknown_req_err = _UNKNOWN_REQ_KEY_ERR_MARKER in exc_str
        too_many_features_err = exc_str.startswith(_TOO_MANY_FEATURES_ERR_PREFIX)
        # An unknown-req-key repair is only satisfiable when there IS a
        # non-empty valid-key universe to remap the offending keys onto.
        # Against an empty registry the repair prompt would embed an empty
        # valid list and demand an impossible swap — the model returns
        # nothing and we'd surface an opaque ``Expecting value…`` instead
        # of the real cause. Skip straight to the honest failure below.
        # (The A5 fallback means we only land here with an empty registry
        # when the spec declares NO requirement IDs at all.)
        unknown_req_repairable = unknown_req_err and bool(
            known_req_keys_for_validation
        )
        if (cycle_err or unknown_req_repairable or too_many_features_err) and budget > 0:
            if cycle_err:
                repair_kind = "cycle"
            elif unknown_req_err:
                repair_kind = "unknown_req_key"
            else:
                repair_kind = "too_many_features"
            logger.warning(
                "[decomposition] %s — attempting 1-shot %s auto-repair "
                "(budget=$%.4f).",
                exc, repair_kind, budget,
            )
            if cycle_err:
                repair_prompt = _build_cycle_repair_prompt(raw, exc_str)
            elif unknown_req_err:
                repair_prompt = _build_unknown_req_repair_prompt(
                    raw, exc_str, known_req_keys_for_validation or set(),
                )
            else:
                repair_prompt = _build_too_many_features_repair_prompt(
                    raw, exc_str, MAX_FEATURES_PER_PASS,
                )
            repair_messages = [
                system_msg, {"role": "user", "content": repair_prompt},
            ]
            try:
                response, budget = await gateway.dispatch(
                    messages=repair_messages,
                    role=NodeRole.PLANNING,
                    budget_remaining_usd=budget,
                    cache_family="planning:decomposition_repair",
                )
                repaired_raw = strip_json_fence(
                    getattr(response, "content", "") or ""
                )
                if not repaired_raw.strip():
                    # Convert an empty repair response into a clear
                    # message rather than the opaque JSON-decode error.
                    raise ValueError(
                        "auto-repair returned an empty response (no JSON)"
                    )
                data = json.loads(repaired_raw)
                features_cleaned, cleaned = _run_validator(data)
                raw = repaired_raw
                logger.info(
                    "[decomposition] %s auto-repair succeeded; "
                    "budget_remaining=$%.4f.", repair_kind, budget,
                )
            except Exception as repair_exc:  # noqa: BLE001
                logger.error(
                    "[decomposition] %s auto-repair failed: %s",
                    repair_kind, repair_exc,
                )
                return {
                    "exit_code": 1,
                    "node_state": {
                        "current_node": "decomposition",
                        "decomposition_complete": False,
                        "decomposition_failed": True,
                        "error": (
                            f"validation: {exc}; "
                            f"repair_failed: {repair_exc}"
                        ),
                        "story_count": 0,
                    },
                    "budget_remaining_usd": budget,
                }
        else:
            logger.error(
                "[decomposition] payload validation failed: %s", exc,
            )
            # Failure must NOT advertise itself as a successful
            # completion — the prior shape ({decomposition_complete:
            # True, current_gate: "STORIES"}) caused the gatekeeper to
            # show an empty STORIES gate, the developer to approve it,
            # the planner to find no stories and report
            # ``all_complete=True``, and the rest of the pipeline to
            # generate code with zero traceability to the spec. Route
            # to HITL with a clear error instead.
            return {
                "exit_code": 1,
                "node_state": {
                    "current_node": "decomposition",
                    "decomposition_complete": False,
                    "decomposition_failed": True,
                    "error": f"validation: {exc}",
                    "story_count": 0,
                },
                "budget_remaining_usd": budget,
            }

    db_path = story_state.state_db_path()
    # app_name was already resolved during the augment-mode peek above.
    # CR-mode decompositions tag every story as a CR layer so the
    # traceability matrix can split greenfield work from incremental
    # change-request work. cr_ids is the integer set ingested in this
    # run; greenfield runs leave it None.
    if state.get("change_request_mode"):
        build_kind = story_state.BUILD_KIND_CR
        cr_ids = sorted({
            int(r.get("cr_id"))
            for r in (state.get("change_request_files") or [])
            if r.get("cr_id") is not None
        })
    else:
        build_kind = story_state.BUILD_KIND_CR if augment_mode else story_state.BUILD_KIND_GREENFIELD
        cr_ids = None
    # Augment mode + empty cleaned list = "no new stories needed". Skip
    # the DB insert entirely; the existing rows + any story_reopen
    # verdicts upstream are the full work set for this run.
    if augment_mode and not cleaned and not features_cleaned:
        conn = story_state.open_story_db()
        try:
            stories_md, _ = story_state.regenerate_markdown_views(conn, workspace)
        finally:
            conn.close()
        logger.info(
            "[decomposition] augment mode: no new stories needed. "
            "Existing %d stories carry forward.", len(augment_existing),
        )
        return {
            "stories_db_path": db_path,
            "arch_summary": arch_summary,
            "current_gate": "STORIES",
            "budget_remaining_usd": budget,
            "node_state": {
                "current_node": "decomposition",
                "decomposition_complete": True,
                "story_count": 0,
                "story_keys": [],
                "feature_count": 0,
                "feature_keys": [],
                "augment_mode": True,
                "augment_existing_count": len(augment_existing),
                "stories_md_path": stories_md,
                "summary": data.get("summary") or "no new stories needed",
            },
        }
    conn = story_state.open_story_db()
    try:
        # Features first — create_stories below resolves each story's
        # ``feature`` field to a feature_id by lookup, so the rows must
        # exist before stories reference them. ``create_features`` is
        # idempotent on duplicate feature_key (augment mode may declare
        # a feature_key that already exists on file).
        created_feature_keys = story_state.create_features(
            conn, app_name, features_cleaned,
        )
        created_keys = story_state.create_stories(
            conn, app_name, cleaned,
            build_kind=build_kind, cr_ids=cr_ids,
        )
        # v5: each cleaned story carries a validated ``requirement_keys``
        # list (Phase 2 contract). Write the story_satisfies_req edges
        # now that both sides exist in the DB. create_stories returns
        # keys in the same order as the input list, so a zip stays
        # aligned even though create_stories' public signature returns
        # list[str] (keeping it that way avoided churn across ~15 call
        # sites — see the plan's Phase 1 notes).
        for story_key, story_item in zip(created_keys, cleaned):
            req_keys = story_item.get("requirement_keys") or []
            if not req_keys:
                continue
            row = story_state.get_story(conn, app_name, story_key)
            if row is None:
                logger.warning(
                    "[decomposition] story %s vanished before req-link write",
                    story_key,
                )
                continue
            try:
                story_state.link_story_to_requirements(
                    conn, app_name, row["id"], req_keys,
                )
            except ValueError as exc:
                # Validator should have caught this; defensive log only.
                logger.error(
                    "[decomposition] req-link skipped for %s: %s",
                    story_key, exc,
                )
        stories_md, _ = story_state.regenerate_markdown_views(conn, workspace)
    finally:
        conn.close()

    logger.info(
        "[decomposition] created %d feature(s) [%s] and %d story(ies) [%s]; "
        "STORIES.md regenerated at %s",
        len(created_feature_keys), ", ".join(created_feature_keys),
        len(created_keys), ", ".join(created_keys),
        stories_md,
    )

    return {
        "stories_db_path": db_path,
        "arch_summary": arch_summary,
        "current_gate": "STORIES",
        "budget_remaining_usd": budget,
        "node_state": {
            "current_node": "decomposition",
            "decomposition_complete": True,
            "story_count": len(created_keys),
            "story_keys": created_keys,
            "feature_count": len(created_feature_keys),
            "feature_keys": created_feature_keys,
            "stories_md_path": stories_md,
            "summary": data.get("summary") or "",
            "augment_mode": augment_mode,
            "augment_existing_count": len(augment_existing),
        },
    }
