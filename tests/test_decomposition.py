"""Unit tests for harness/decomposition.py — the spec → stories node."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pytest

from harness import decomposition, story_state


# ---------------------------------------------------------------------------
# Test gateway double
# ---------------------------------------------------------------------------

@dataclass
class _FakeResponse:
    content: str
    # B6 structured tool-use. When the model calls the tool, real providers
    # return EMPTY content and put the payload here — the double must be
    # able to express that, or the tool path can't be tested.
    tool_calls: list = field(default_factory=list)
    reasoning_content: str = ""


class _FakeGateway:
    """Replaces ``harness.gateway.Gateway`` for tests.

    Behavior:
      - ``responses`` queue: pop one per ``dispatch`` call.
      - If the queue is empty, raises so tests don't hang on a missing
        stub.
      - ``raise_on_call``: when set, raise the given exception instead
        of returning a response (covers the gateway-error branch).
    """

    def __init__(
        self,
        responses: list[str],
        *,
        raise_on_call: Optional[Exception] = None,
        budget_after: float = 1.50,
    ):
        self._responses = list(responses)
        self._raise = raise_on_call
        self._budget = budget_after
        self.calls: list[dict[str, Any]] = []

    async def dispatch(
        self, *, messages, role, budget_remaining_usd, **_kw
    ) -> tuple[_FakeResponse, float]:
        self.calls.append({
            "messages": list(messages),
            "role": role,
            "budget_in": budget_remaining_usd,
            "tools": _kw.get("tools"),
            "tool_choice": _kw.get("tool_choice"),
            "thinking_override": _kw.get("_thinking_override"),
        })
        if self._raise is not None:
            raise self._raise
        if not self._responses:
            raise AssertionError("fake gateway out of responses")
        item = self._responses.pop(0)
        if isinstance(item, dict):
            # {"tool": {...}} → a structured submit_decomposition call.
            if "tool" in item:
                return (
                    _FakeResponse(
                        content="",
                        tool_calls=[{
                            "name": "submit_decomposition",
                            "input": item["tool"],
                            "id": "call_1",
                        }],
                    ),
                    self._budget,
                )
            return _FakeResponse(**item), self._budget
        return _FakeResponse(content=item), self._budget


@pytest.fixture
def workspace(tmp_path: Path) -> str:
    ws = tmp_path / "decomp-ws"
    ws.mkdir()
    return str(ws)


@pytest.fixture(autouse=True)
def _clear_gateway():
    """Each test starts with no gateway registered."""
    from harness.graph import set_gateway
    prior_g = set_gateway.__globals__.get("_gateway")
    prior_c = set_gateway.__globals__.get("_gateway_config")
    set_gateway.__globals__["_gateway"] = None
    set_gateway.__globals__["_gateway_config"] = None
    yield
    set_gateway.__globals__["_gateway"] = prior_g
    set_gateway.__globals__["_gateway_config"] = prior_c


_DEFAULT_SPEC_BODY = (
    "# Build a TODO API\n\n"
    "### FR-001: Create a TODO\n"
    "POST /todos creates an item.\n\n"
    "### FR-002: List TODOs\n"
    "GET /todos returns the list.\n"
)


def _write_spec(workspace: str, body: str = _DEFAULT_SPEC_BODY) -> None:
    """Write a SPEC_REQUIREMENTS.md whose FR-NNN headings match the
    requirement_keys used in the canonical ``_valid_payload`` /
    augment fixtures. Without these headings the v5 requirements
    ingest leaves the table empty and the validator rejects the
    fixtures' bogus keys (post-BUG #5 — pre-fix it silently passed)."""
    docs = os.path.join(workspace, "docs")
    os.makedirs(docs, exist_ok=True)
    Path(os.path.join(docs, "SPEC_REQUIREMENTS.md")).write_text(body)


def _build_state(workspace: str, budget: float = 2.00) -> dict[str, Any]:
    return {
        "workspace_path": workspace,
        "messages": [{"role": "system", "content": "system"}],
        "budget_remaining_usd": budget,
    }


def _valid_payload() -> str:
    return json.dumps({
        "features": [
            {"feature_key": "core", "name": "Core TODOs",
             "description": "MVP create/list."}
        ],
        "stories": [
            {
                "story_key": "STORY-001",
                "feature": "core",
                "title": "Create a TODO",
                "description": "POST /todos creates an item.",
                "requirement_keys": ["FR-001"],
                "acceptance_criteria": [
                    "POST /todos with title returns 201",
                    "Created item appears in GET /todos",
                ],
                "depends_on": [],
                "scope_files": ["src/todos/create.py"],
            },
            {
                "story_key": "STORY-002",
                "feature": "core",
                "title": "List TODOs",
                "description": "GET /todos returns the list.",
                "requirement_keys": ["FR-002"],
                "acceptance_criteria": ["GET /todos returns JSON array"],
                "depends_on": ["STORY-001"],
                "scope_files": ["src/todos/list.py"],
            },
        ],
        "summary": "Two stories: create and list.",
    })


def _seed_story(workspace_app: str, title: str, **extra) -> str:
    """Test helper: create the ``test`` feature if missing, then insert
    a single story under it. Returns the assigned story_key."""
    conn = story_state.open_story_db()
    try:
        story_state.ensure_feature(
            conn, workspace_app, "test", name="Test feature",
            description="Seed for tests.",
        )
        keys = story_state.create_stories(
            conn, workspace_app,
            [{
                "title": title,
                "feature": extra.pop("feature", "test"),
                "acceptance_criteria": extra.pop(
                    "acceptance_criteria", ["x"],
                ),
                "depends_on": extra.pop("depends_on", []),
                "scope_files": extra.pop("scope_files", []),
                **extra,
            }],
        )
    finally:
        conn.close()
    return keys[0]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _payload_with_one_feature(stories: list[dict[str, Any]]) -> dict[str, Any]:
    """Wrap a story list in the minimal valid features+stories envelope.

    Every story gets ``feature: "core"`` if it doesn't already specify
    one, plus a default ``requirement_keys: ["FR-001"]`` if it doesn't
    already specify one (v5 contract: every story must cite ≥1 req
    key). Validator tests that exercise the req_keys rule itself
    override the field. Used by validator tests that focus on
    story-level rules rather than the feature-validation logic.
    """
    for s in stories:
        s.setdefault("feature", "core")
        s.setdefault("requirement_keys", ["FR-001"])
    return {
        "features": [{"feature_key": "core", "name": "Core"}],
        "stories": stories,
    }


def test_validate_accepts_minimal_valid_payload():
    payload = json.loads(_valid_payload())
    features, stories = decomposition._validate_stories_payload(payload)
    assert len(features) == 1
    assert features[0]["feature_key"] == "core"
    assert len(stories) == 2
    assert stories[0]["title"] == "Create a TODO"
    assert stories[0]["feature"] == "core"
    assert stories[1]["depends_on"] == ["STORY-001"]


def test_validate_rejects_non_dict():
    with pytest.raises(ValueError, match="top-level"):
        decomposition._validate_stories_payload(["not", "an", "object"])


def test_validate_rejects_empty_stories():
    payload = {
        "features": [{"feature_key": "core", "name": "Core"}],
        "stories": [],
    }
    with pytest.raises(ValueError, match="non-empty"):
        decomposition._validate_stories_payload(payload)


def test_validate_rejects_missing_features():
    """v4 schema makes features mandatory in initial decomposition."""
    payload = {"stories": [{
        "story_key": "STORY-001", "feature": "core",
        "title": "t", "acceptance_criteria": ["x"],
    }]}
    with pytest.raises(ValueError, match="features"):
        decomposition._validate_stories_payload(payload)


def test_validate_rejects_story_referencing_undeclared_feature():
    payload = {
        "features": [{"feature_key": "core", "name": "Core"}],
        "stories": [{
            "story_key": "STORY-001", "feature": "ghost",
            "title": "t", "acceptance_criteria": ["x"],
            "requirement_keys": ["FR-001"],
        }],
    }
    with pytest.raises(ValueError, match="ghost"):
        decomposition._validate_stories_payload(payload)


def test_validate_rejects_orphan_feature():
    """Every declared feature must own at least one story."""
    payload = {
        "features": [
            {"feature_key": "core", "name": "Core"},
            {"feature_key": "orphan", "name": "Nobody"},
        ],
        "stories": [{
            "story_key": "STORY-001", "feature": "core",
            "title": "t", "acceptance_criteria": ["x"],
            "requirement_keys": ["FR-001"],
        }],
    }
    with pytest.raises(ValueError, match="orphan"):
        decomposition._validate_stories_payload(payload)


def test_validate_rejects_bad_story_key():
    payload = _payload_with_one_feature([{
        "story_key": "ABC-1", "title": "t", "acceptance_criteria": ["x"]
    }])
    with pytest.raises(ValueError, match="invalid story_key"):
        decomposition._validate_stories_payload(payload)


def test_validate_rejects_missing_acceptance():
    payload = _payload_with_one_feature([{
        "story_key": "STORY-001", "title": "t", "acceptance_criteria": []
    }])
    with pytest.raises(ValueError, match="acceptance"):
        decomposition._validate_stories_payload(payload)


def test_validate_accepts_forward_dependency():
    """LLMs commonly emit stories in feature-grouping order, not topological
    order. A forward depends_on is acyclic and therefore safe; the validator
    must accept it (the runtime planner gates on deps being 'done')."""
    payload = _payload_with_one_feature([
        {"story_key": "STORY-001", "title": "a", "requirement_keys": ["FR-001"],
         "acceptance_criteria": ["x"], "depends_on": ["STORY-002"]},
        {"story_key": "STORY-002", "title": "b", "requirement_keys": ["FR-001"],
         "acceptance_criteria": ["y"]},
    ])
    _, stories = decomposition._validate_stories_payload(
        payload, known_req_keys={"FR-001"},
    )
    assert stories[0]["depends_on"] == ["STORY-002"]


def test_validate_rejects_unknown_dependency_target():
    payload = _payload_with_one_feature([
        {"story_key": "STORY-001", "title": "a", "requirement_keys": ["FR-001"],
         "acceptance_criteria": ["x"], "depends_on": ["STORY-099"]},
    ])
    with pytest.raises(ValueError, match="STORY-099"):
        decomposition._validate_stories_payload(
            payload, known_req_keys={"FR-001"},
        )


def test_validate_rejects_dependency_cycle():
    payload = _payload_with_one_feature([
        {"story_key": "STORY-001", "title": "a", "requirement_keys": ["FR-001"],
         "acceptance_criteria": ["x"], "depends_on": ["STORY-002"]},
        {"story_key": "STORY-002", "title": "b", "requirement_keys": ["FR-001"],
         "acceptance_criteria": ["y"], "depends_on": ["STORY-001"]},
    ])
    with pytest.raises(ValueError, match="cycle"):
        decomposition._validate_stories_payload(
            payload, known_req_keys={"FR-001"},
        )


def test_validate_repairs_duplicate_keys_instead_of_raising():
    # The LLM occasionally restarts numbering and emits the same story_key
    # twice. The payload key is advisory (create_stories reassigns canonical DB
    # keys), so decomposition re-keys the duplicate and KEEPS both stories
    # rather than failing the whole pass (which burned a headless auto-resume
    # every run). Both titles must survive.
    payload = _payload_with_one_feature([
        {"story_key": "STORY-001", "title": "a", "acceptance_criteria": ["x"]},
        {"story_key": "STORY-001", "title": "b", "acceptance_criteria": ["y"]},
    ])
    _features, cleaned = decomposition._validate_stories_payload(payload)
    assert len(cleaned) == 2, "both stories must survive the duplicate repair"
    assert {s["title"] for s in cleaned} == {"a", "b"}


# ---------------------------------------------------------------------------
# Fence stripping
# ---------------------------------------------------------------------------

def test_scope_files_js_under_frontend_root_rewritten_to_tsx(caplog):
    payload = _payload_with_one_feature([
        {
            "story_key": "STORY-001",
            # Title / ACs cover every scope_files entry's domain word so
            # the B2 cross-domain guard keeps them all — this test is
            # about the JS→TSX rewrite, not the domain check.
            "title": "Add SearchBar and Home page",
            "acceptance_criteria": [
                "SearchBar renders", "Home page renders",
                "search API returns results",
                "jest and webpack config compile",
            ],
            "scope_files": [
                "client/src/components/SearchBar.js",
                "frontend/src/pages/Home.jsx",
                "server/api/search.py",
                "jest.config.js",
                "webpack.config.js",
            ],
        },
    ])
    caplog.set_level("WARNING", logger="harness.decomposition")
    _, stories = decomposition._validate_stories_payload(payload)
    assert stories[0]["scope_files"] == [
        "client/src/components/SearchBar.tsx",
        "frontend/src/pages/Home.tsx",
        "server/api/search.py",
        "jest.config.js",
        "webpack.config.js",
    ]
    warned = [r for r in caplog.records if "stack-enforce" in r.getMessage()]
    assert len(warned) == 2, warned


def test_scope_files_tsx_untouched():
    payload = _payload_with_one_feature([
        {
            "story_key": "STORY-001",
            "title": "SearchBar in TypeScript",
            "acceptance_criteria": ["SearchBar renders"],
            "scope_files": ["client/src/components/SearchBar.tsx"],
        },
    ])
    _, stories = decomposition._validate_stories_payload(payload)
    assert stories[0]["scope_files"] == ["client/src/components/SearchBar.tsx"]


def test_scope_files_monorepo_marker_rewritten():
    payload = _payload_with_one_feature([
        {
            "story_key": "STORY-001",
            "title": "Foo component in monorepo",
            "acceptance_criteria": ["Foo renders"],
            "scope_files": ["packages/web/src/components/Foo.js"],
        },
    ])
    _, stories = decomposition._validate_stories_payload(payload)
    assert stories[0]["scope_files"] == ["packages/web/src/components/Foo.tsx"]


# ---------------------------------------------------------------------------
# B2 — cross-domain scope_files guard (finsearch session 44c5e194)
# ---------------------------------------------------------------------------

class TestCrossDomainScopeGuard:
    """Finsearch session 44c5e194 root cause B2: planner assigned
    STORY-032 "Source Traceability" (feature "PDF & CSV Export") to
    ``server/services/forecast.py`` — a file that neither exists nor
    shares any domain word with the story or feature. The deterministic
    guard filters cross-domain entries at planning time so the patcher
    never operates on hallucinated scope."""

    def test_drops_cross_domain_entry(self, caplog):
        # The finsearch pattern, exactly: story about traceability,
        # scope pointing at forecast.
        payload = _payload_with_one_feature([{
            "story_key": "STORY-001",
            "title": "Source Traceability",
            "acceptance_criteria": [
                "Chart footnotes cite the source filing",
                "CSV export includes source_url column",
            ],
            "scope_files": [
                "server/services/forecast.py",
                "server/exporters/csv.py",
            ],
        }])
        caplog.set_level("WARNING", logger="harness.decomposition")
        _, stories = decomposition._validate_stories_payload(payload)
        # forecast.py dropped (no shared domain word); csv.py kept
        # (shares "csv" with the acceptance criterion).
        assert stories[0]["scope_files"] == ["server/exporters/csv.py"]
        warned = [
            r for r in caplog.records if "cross-domain drop" in r.getMessage()
        ]
        assert any("forecast.py" in r.getMessage() for r in warned)

    def test_morphological_variant_is_kept(self, caplog):
        """lumina-fresh-20260911-1107: ConfirmDialog.tsx was dropped from
        the DELETE-CONFIRMATION story because the path tokenizes to
        ``confirm`` while the ACs say ``confirmation``. Same word, and the
        file genuinely belongs to the story the guard stripped it from."""
        payload = _payload_with_one_feature([{
            "story_key": "STORY-005",
            "title": "Delete a birthday record",
            "acceptance_criteria": [
                "Clicking delete opens a confirmation modal",
                "Confirming permanently removes the record",
            ],
            "scope_files": ["client/src/components/ConfirmDialog.tsx"],
        }])
        caplog.set_level("WARNING", logger="harness.decomposition")
        _, stories = decomposition._validate_stories_payload(payload)
        assert stories[0]["scope_files"] == [
            "client/src/components/ConfirmDialog.tsx",
        ]
        assert not [
            r for r in caplog.records if "cross-domain drop" in r.getMessage()
        ]

    def test_nav_matches_navigation(self, caplog):
        """The other live drop from the same session: NavBar.tsx -> ``nav``
        against ACs saying ``navigation``. Three characters is the floor,
        and this is the case that sets it."""
        payload = _payload_with_one_feature([{
            "story_key": "STORY-003",
            "title": "Directory listing",
            "acceptance_criteria": [
                "Top navigation links to the directory",
            ],
            "scope_files": ["client/src/components/NavBar.tsx"],
        }])
        caplog.set_level("WARNING", logger="harness.decomposition")
        _, stories = decomposition._validate_stories_payload(payload)
        assert stories[0]["scope_files"] == ["client/src/components/NavBar.tsx"]

    def test_prefix_matching_does_not_rescue_unrelated_files(self, caplog):
        """The finsearch B2 guard must still bite — prefix matching widens
        the keep set, it does not disable it."""
        payload = _payload_with_one_feature([{
            "story_key": "STORY-001",
            "title": "Source Traceability",
            "acceptance_criteria": [
                "Chart footnotes cite the source filing",
            ],
            "scope_files": ["server/services/forecast.py"],
        }])
        caplog.set_level("WARNING", logger="harness.decomposition")
        _, stories = decomposition._validate_stories_payload(payload)
        assert stories[0]["scope_files"] == []

    def test_nfr_story_scope_is_exempt(self, caplog):
        # lumina 019fa046: STORY-NFR-004 (input sanitization) legitimately
        # scopes domain-named modules whose paths share no token with the
        # security concern vocabulary. Those must NOT be dropped, or the NFR
        # silently goes unimplemented.
        payload = _payload_with_one_feature([{
            "story_key": "STORY-NFR-004",
            "title": "Input sanitization against XSS and SQL injection",
            "acceptance_criteria": [
                "Stored text is not executed as SQL",
                "Rendered text does not execute as script",
            ],
            "scope_files": [
                "server/app/schemas/contact.py",
                "server/app/services/contacts_service.py",
                "client/src/components/ContactCard.tsx",
            ],
        }])
        caplog.set_level("WARNING", logger="harness.decomposition")
        _, stories = decomposition._validate_stories_payload(payload)
        # All three domain files survive despite sharing no token with the
        # NFR's security vocabulary.
        assert stories[0]["scope_files"] == [
            "server/app/schemas/contact.py",
            "server/app/services/contacts_service.py",
            "client/src/components/ContactCard.tsx",
        ]
        assert not [
            r for r in caplog.records
            if "cross-domain drop" in r.getMessage()
            and "STORY-NFR-004" in r.getMessage()
        ]

    def test_is_nfr_story_key(self):
        assert decomposition._is_nfr_story_key("STORY-NFR-004")
        assert decomposition._is_nfr_story_key("NFR-001")
        assert not decomposition._is_nfr_story_key("STORY-001")
        assert not decomposition._is_nfr_story_key("STORY-042")


class TestNfrClassifier:
    """ADR-0004 _classify_nfr: constraint (property of a behaviour) vs
    capability (architectural work item); ambiguous → capability."""

    def test_constraint_signals(self):
        assert decomposition._classify_nfr(
            "Input sanitization",
            ["stored text is not executed as SQL; escape on render"],
        ) == "constraint"
        assert decomposition._classify_nfr(
            "Field validation", ["reject invalid input with a 422 error response"],
        ) == "constraint"

    def test_capability_signals(self):
        assert decomposition._classify_nfr(
            "Offline operation", ["no network calls are made"],
        ) == "capability"
        assert decomposition._classify_nfr(
            "Performance", ["dashboard interactive within 2 seconds; p95 latency low"],
        ) == "capability"
        assert decomposition._classify_nfr(
            "Durability", ["SQLite survives unexpected shutdown"],
        ) == "capability"

    def test_ambiguous_defaults_to_capability(self):
        assert decomposition._classify_nfr("Some quality", ["it should be nice"]) == "capability"
        assert decomposition._classify_nfr("", []) == "capability"

    def test_constraint_wins_only_when_strictly_higher(self):
        assert decomposition._classify_nfr(
            "Sanitize and validate all input; escape output; reject injection",
            ["logging is acceptable"],  # one capability signal, many constraint
        ) == "constraint"


class TestNfrClassifierBanded:
    """ADR-0004 #1 — the deterministic step now reports ambiguity so the
    cascade knows when to escalate to the LLM."""

    def test_confident_constraint(self):
        assert decomposition._classify_nfr_banded(
            "Input sanitization", ["escape and reject injection"]
        ) == ("constraint", False)

    def test_confident_capability(self):
        assert decomposition._classify_nfr_banded(
            "Offline mode", ["no network; low latency budget"]
        ) == ("capability", False)

    def test_mixed_signals_are_ambiguous(self):
        _, amb = decomposition._classify_nfr_banded(
            "Sanitize with low latency", ["escape input; p95 within budget"]
        )
        assert amb is True

    def test_no_signal_is_ambiguous_and_capability(self):
        label, amb = decomposition._classify_nfr_banded(
            "Leap day handling", ["handle Feb 29 correctly"]
        )
        assert amb is True and label == "capability"


class TestClassifyNfrsCascade:
    """ADR-0004 #1 — deterministic-first, LLM only for the ambiguous band."""

    def _items(self):
        return [
            {"id": "NFR-001", "title": "Performance",
             "acceptance_criteria": ["p95 latency under budget"]},
            {"id": "NFR-002", "title": "Input sanitization",
             "acceptance_criteria": ["escape injection; reject with 422"]},
            {"id": "NFR-004", "title": "Leap day handling",
             "acceptance_criteria": ["handle Feb 29"]},
        ]

    def test_deterministic_only_no_llm(self):
        out = decomposition.classify_nfrs_cascade(self._items())
        assert out == {"NFR-001": "capability", "NFR-002": "constraint",
                       "NFR-004": "capability"}

    def test_llm_called_only_for_ambiguous(self):
        seen = {}

        def llm(amb):
            seen["ids"] = [i["id"] for i in amb]
            return {i["id"]: "constraint" for i in amb}

        out = decomposition.classify_nfrs_cascade(self._items(), llm)
        assert seen["ids"] == ["NFR-004"]           # only the ambiguous one
        assert out["NFR-004"] == "constraint"        # LLM override applied
        assert out["NFR-002"] == "constraint"        # confident, untouched

    def test_llm_failure_keeps_fail_safe(self):
        def llm(amb):
            raise RuntimeError("provider down")

        out = decomposition.classify_nfrs_cascade(self._items(), llm)
        assert out["NFR-004"] == "capability"        # deterministic fail-safe

    def test_llm_garbage_ignored(self):
        out = decomposition.classify_nfrs_cascade(
            self._items(), lambda amb: {"NFR-004": "banana"},
        )
        assert out["NFR-004"] == "capability"


class TestSpecNfrMarkers:
    """ADR-0004 #1 — inline **Class:** markers in SPEC_REQUIREMENTS.md."""

    SPEC = (
        "## Requirements\n\n"
        "#### Enabler Story: STORY-NFR-001 — Dashboard Performance\n"
        "**Type:** Architecture\n"
        "**Description:** respond within 200 ms at p95.\n"
        "**Linked features:** FEAT-002\n\n"
        "---\n\n"
        "#### Enabler Story: STORY-NFR-002 — Input Validation\n"
        "**Type:** Architecture\n"
        "**Description:** sanitize input; reject SQL injection with 422.\n"
        "**Linked features:** FEAT-001\n"
    )

    def test_parse_blocks(self):
        blocks = decomposition._parse_spec_nfr_blocks(self.SPEC)
        assert [b["key"] for b in blocks] == ["STORY-NFR-001", "STORY-NFR-002"]
        assert blocks[0]["existing_class"] is None

    def test_inject_and_parse_roundtrip(self):
        tagged = decomposition._inject_nfr_class_markers(
            self.SPEC, {"NFR-001": "capability", "NFR-002": "constraint"},
        )
        assert decomposition._parse_nfr_class_markers(tagged) == {
            "NFR-001": "capability", "NFR-002": "constraint",
        }

    def test_inject_is_idempotent(self):
        t1 = decomposition._inject_nfr_class_markers(self.SPEC, {"NFR-001": "capability"})
        t2 = decomposition._inject_nfr_class_markers(t1, {"NFR-001": "constraint"})
        assert t2.count("**Class:**") == 1                  # replaced, not dup'd
        assert decomposition._parse_nfr_class_markers(t2) == {"NFR-001": "constraint"}

    def test_norm_key(self):
        assert decomposition._norm_nfr_key("STORY-NFR-004") == "NFR-004"
        assert decomposition._norm_nfr_key("NFR-004") == "NFR-004"

    def test_unicode_hyphen_keys_are_parsed_and_normalised(self):
        # The synthesis LLM sometimes renders keys with U+2011 (non-breaking
        # hyphen): "STORY‑NFR‑002". The parser/normaliser/recogniser must
        # tolerate it or the whole classify/embed/policy pipeline no-ops
        # silently (lumina 019fce5c).
        spec = (
            "## R\n\n"
            "### STORY‑NFR‑002 — Input Validation\n"
            "**Description:** sanitize input; reject SQL injection with 422.\n"
        )
        blocks = decomposition._parse_spec_nfr_blocks(spec)
        assert len(blocks) == 1
        assert decomposition._norm_nfr_key(blocks[0]["key"]) == "NFR-002"
        assert decomposition._is_nfr_story_key("STORY‑NFR‑002")


class TestNfrPolicyPrimitive:
    """ADR-0004 #2 — shared NFR-policy primitive: every embedded AC is
    attributed to one policy owner, and the same policy across N stories
    derives from a single definition (no drift)."""

    def _story(self, title, acs, scope, reqs=None):
        return {
            "title": title, "feature": "core", "description": None,
            "acceptance_criteria": list(acs), "requirement_keys": list(reqs or []),
            "depends_on": [], "scope_files": list(scope), "external_ref": None,
        }

    def test_policy_id_parse(self):
        assert decomposition._nfr_policy_id_of("[NFR:NFR-002] escape input") == "NFR-002"
        assert decomposition._nfr_policy_id_of("[NFR] legacy untagged") is None
        assert decomposition._nfr_policy_id_of("plain AC") is None

    def test_strip_tag_idempotent_reembed(self):
        # An AC that already carries a tag is re-tagged to its owner, not
        # double-prefixed.
        fs = self._story("Create contact", ["contact created"], ["server/contact.py"])
        nfr = self._story("Sanitize xss injection",
                          ["[NFR:OLD] escape all input"], ["server/contact.py"],
                          reqs=["NFR-002"])
        _, cleaned = decomposition._embed_constraint_nfrs(
            ["STORY-001", "STORY-NFR-002"], [fs, nfr], enabled=True,
        )
        tagged = [a for a in cleaned[0]["acceptance_criteria"]
                  if decomposition._nfr_policy_id_of(a)]
        assert tagged == ["[NFR:NFR-002] escape all input"]  # re-owned, single tag

    def test_one_policy_spans_stories_without_drift(self):
        # One constraint NFR overlapping two functional stories: both get the
        # SAME policy-tagged AC, attributed to the SAME owner.
        a = self._story("Create contact", ["created"], ["server/contact.py"])
        b = self._story("Import contacts", ["imported"], ["server/contact.py", "server/import.py"])
        nfr = self._story("Sanitize input against xss injection",
                          ["User input is stored literally and rendered escaped"],
                          ["server/contact.py"], reqs=["NFR-002"])
        _, cleaned = decomposition._embed_constraint_nfrs(
            ["STORY-001", "STORY-002", "STORY-NFR-002"], [a, b, nfr], enabled=True,
        )
        embedded = [
            [ac for ac in s["acceptance_criteria"]
             if decomposition._nfr_policy_id_of(ac) == "NFR-002"]
            for s in cleaned
        ]
        # Both functional stories carry exactly the same single-owner AC.
        assert embedded[0] == embedded[1] == [
            "[NFR:NFR-002] User input is stored literally and rendered escaped"
        ]

    def test_policy_registry_lists_only_constraints(self):
        spec = (
            "## R\n\n"
            "#### Enabler Story: STORY-NFR-002 — Input Validation\n"
            "**Class:** constraint\n**Description:** sanitize input.\n\n---\n\n"
            "#### Enabler Story: STORY-NFR-001 — Performance\n"
            "**Class:** capability\n**Description:** respond fast.\n"
        )
        reg = decomposition._nfr_policy_registry(spec)
        assert set(reg) == {"NFR-002"}                 # capability excluded
        assert reg["NFR-002"]["title"] == "Input Validation"


class TestEmbedUsesClassMarker:
    """ADR-0004 #1 — the spec marker overrides the standalone classifier."""

    def _pair(self):
        fs = {"title": "Create contact", "feature": "core",
              "acceptance_criteria": ["contact is created"], "requirement_keys": [],
              "depends_on": [], "scope_files": ["server/contact.py"], "external_ref": None}
        nfr = {"title": "Leap day handling", "feature": "core",
               "acceptance_criteria": ["handle Feb 29 for birthday math"],
               "requirement_keys": ["NFR-004"], "depends_on": [],
               "scope_files": ["server/contact.py"], "external_ref": None}
        return fs, nfr

    def test_marker_constraint_embeds_a_deterministically_ambiguous_nfr(self):
        fs, nfr = self._pair()
        # "Leap day handling" is deterministically capability/ambiguous, but the
        # refinement marker says constraint → it must embed + drop.
        keys, _ = decomposition._embed_constraint_nfrs(
            ["STORY-001", "STORY-NFR-004"], [fs, nfr], enabled=True,
            nfr_class_by_key={"NFR-004": "constraint"},
        )
        assert keys == ["STORY-001"]

    def test_marker_capability_keeps_a_constraint_looking_nfr(self):
        fs, nfr = self._pair()
        nfr["title"] = "Sanitize input against xss injection"  # constraint-looking
        keys, _ = decomposition._embed_constraint_nfrs(
            ["STORY-001", "STORY-NFR-004"], [fs, nfr], enabled=True,
            nfr_class_by_key={"NFR-004": "capability"},
        )
        assert "STORY-NFR-004" in keys  # marker wins over the keyword signal


class TestEmbedConstraintNfrs:
    """ADR-0004 _embed_constraint_nfrs transform (pure)."""

    def _story(self, title, acs, scope, feature="core", reqs=None):
        return {
            "title": title, "feature": feature, "description": None,
            "acceptance_criteria": list(acs), "requirement_keys": list(reqs or []),
            "depends_on": [], "scope_files": list(scope), "external_ref": None,
        }

    def test_disabled_is_noop(self):
        s = self._story("Create contact", ["can create"], ["server/contacts.py"])
        keys, cleaned = decomposition._embed_constraint_nfrs(
            ["STORY-001"], [s], enabled=False,
        )
        assert keys == ["STORY-001"] and cleaned == [s]

    def test_constraint_folds_into_overlapping_functional_story(self):
        fs = self._story("Create contact", ["Given valid data, contact is created"],
                         ["server/contacts.py"], reqs=["FR-001"])
        nfr = self._story("Input sanitization against XSS injection",
                          ["Submitting <script> is stored as literal text and rendered escaped"],
                          ["server/contacts.py"], reqs=["NFR-004"])
        keys, cleaned = decomposition._embed_constraint_nfrs(
            ["STORY-001", "STORY-NFR-004"], [fs, nfr], enabled=True,
        )
        assert keys == ["STORY-001"]  # NFR story dropped
        assert len(cleaned) == 1
        acs = cleaned[0]["acceptance_criteria"]
        # Embedded AC is attributed to its policy owner (ADR-0004 #2).
        assert any(
            decomposition._nfr_policy_id_of(a) == "NFR-004" and "literal text" in a
            for a in acs
        )
        assert "NFR-004" in cleaned[0]["requirement_keys"]  # traceability merged

    def test_no_overlap_keeps_nfr(self):
        fs = self._story("Create contact", ["ok"], ["server/contacts.py"])
        nfr = self._story("Sanitize input injection xss escape", ["escape"],
                          ["client/unrelated.tsx"])
        keys, _ = decomposition._embed_constraint_nfrs(
            ["STORY-001", "STORY-NFR-004"], [fs, nfr], enabled=True,
        )
        assert keys == ["STORY-001", "STORY-NFR-004"]  # fail-safe: kept

    def test_capability_nfr_kept(self):
        fs = self._story("Create contact", ["ok"], ["server/contacts.py"])
        nfr = self._story("Runs offline with low latency",
                          ["no network; p95 latency under budget"], ["server/contacts.py"])
        keys, _ = decomposition._embed_constraint_nfrs(
            ["STORY-001", "STORY-NFR-005"], [fs, nfr], enabled=True,
        )
        assert keys == ["STORY-001", "STORY-NFR-005"]  # capability → enabler kept

    def test_empty_scope_nfr_kept(self):
        fs = self._story("Create contact", ["ok"], ["server/contacts.py"])
        nfr = self._story("Sanitize injection xss escape", ["reject"], [])
        keys, _ = decomposition._embed_constraint_nfrs(
            ["STORY-001", "STORY-NFR-004"], [fs, nfr], enabled=True,
        )
        assert "STORY-NFR-004" in keys  # no scope to match → fail-safe keep

    def test_no_duplicate_ac_on_repeat(self):
        fs = self._story("Create contact",
                         ["[NFR:NFR-004] Submitting <script> is stored literally"],
                         ["server/contacts.py"])
        nfr = self._story("Sanitize input xss injection",
                          ["Submitting <script> is stored literally"],
                          ["server/contacts.py"])
        _, cleaned = decomposition._embed_constraint_nfrs(
            ["STORY-001", "STORY-NFR-004"], [fs, nfr], enabled=True,
        )
        # The already-present policy-tagged AC must not be duplicated.
        acs = cleaned[0]["acceptance_criteria"]
        assert acs.count("[NFR:NFR-004] Submitting <script> is stored literally") == 1


class TestEmbedConstraintNfrsEndToEnd:
    """The flag threaded through _validate_stories_payload."""

    def _payload(self, features):
        return {
            "features": features,
            "stories": [
                {"story_key": "STORY-001", "title": "Create contact", "feature": "core",
                 "acceptance_criteria": ["Given valid data, a contact is created"],
                 "requirement_keys": ["FR-001"], "scope_files": ["server/contact.py"]},
                {"story_key": "STORY-NFR-004",
                 "title": "Input sanitization against XSS injection",
                 "feature": "core",
                 "acceptance_criteria": ["Submitting a script tag is stored as literal text and rendered escaped"],
                 "requirement_keys": ["NFR-004"], "scope_files": ["server/contact.py"]},
            ],
        }

    def test_flag_on_embeds_and_drops(self):
        payload = self._payload([{"feature_key": "core", "name": "Core"}])
        _, stories = decomposition._validate_stories_payload(
            payload, embed_constraint_nfrs=True,
        )
        assert len(stories) == 1
        assert any(
            a.startswith("[NFR:") for a in stories[0]["acceptance_criteria"]
        )

    def test_flag_off_preserves_nfr_story(self):
        payload = self._payload([{"feature_key": "core", "name": "Core"}])
        _, stories = decomposition._validate_stories_payload(payload)  # default off
        assert len(stories) == 2

    def test_orphan_feature_pruned_after_embed(self):
        # NFR under its own 'security' feature, overlapping the core functional
        # story. After embedding, 'security' owns no story and must be pruned
        # (not raise the orphan-feature error).
        payload = self._payload([
            {"feature_key": "core", "name": "Core"},
            {"feature_key": "security", "name": "Security"},
        ])
        payload["stories"][1]["feature"] = "security"
        features, stories = decomposition._validate_stories_payload(
            payload, embed_constraint_nfrs=True,
        )
        assert {f["feature_key"] for f in features} == {"core"}
        assert len(stories) == 1


class TestAugmentEmbedParity:
    """ADR-0004 #3 — the augment/CR validator embeds constraint NFRs too."""

    def _payload(self):
        return {
            "features": [{"feature_key": "core", "name": "Core"}],
            "stories": [
                {"story_key": "STORY-001", "title": "Create contact", "feature": "core",
                 "acceptance_criteria": ["a contact is created"],
                 "requirement_keys": ["FR-001"], "scope_files": ["server/contact.py"]},
                {"story_key": "STORY-NFR-002",
                 "title": "Input sanitization against xss injection", "feature": "core",
                 "acceptance_criteria": ["input is stored literally and rendered escaped"],
                 "requirement_keys": ["NFR-002"], "scope_files": ["server/contact.py"]},
            ],
        }

    def test_augment_embeds_constraint_nfr(self):
        _, stories = decomposition._validate_augment_payload(
            self._payload(), embed_constraint_nfrs=True,
        )
        assert len(stories) == 1  # NFR embedded + dropped
        assert any(
            decomposition._nfr_policy_id_of(a) == "NFR-002"
            for a in stories[0]["acceptance_criteria"]
        )

    def test_augment_flag_off_keeps_nfr(self):
        _, stories = decomposition._validate_augment_payload(self._payload())
        assert len(stories) == 2


class TestCrossTestRootScopeGuard:
    """Finsearch session 156032347 root cause: LLM emitted
    ``server/app/services/tests/test_filing_service.py`` on one story
    while ``server/app/tests/test_filing_service.py`` was already in
    another story's scope_files. Two mirrored test trees for the same
    module trap the repair loop in a REPLACE_BLOCK oscillation on the
    shared implementation file. The patcher's DUPLICATE_TEST_ROOT guard
    catches this at land time — but by then a codegen round is spent.
    The decomposition guard pre-filters, saving the round."""

    def test_drops_deeper_test_root_when_shallower_exists(self, caplog):
        # Both stories name a test file with the same test-scoped
        # suffix (`tests/test_filing_service.py`) under DIFFERENT test
        # roots. The deeper (services/tests/) one is dropped; the
        # shallower (tests/) one is kept.
        payload = _payload_with_one_feature([
            {
                "story_key": "STORY-001",
                "title": "Filing service canonical",
                "acceptance_criteria": [
                    "Filing service parses EDGAR filings",
                ],
                "scope_files": [
                    "server/app/services/filing_service.py",
                    "server/app/tests/test_filing_service.py",
                ],
            },
            {
                "story_key": "STORY-002",
                "title": "Filing edge cases",
                "acceptance_criteria": [
                    "Filing service handles restatements",
                ],
                "scope_files": [
                    "server/app/services/tests/test_filing_service.py",
                ],
            },
        ])
        caplog.set_level("WARNING", logger="harness.decomposition")
        _, stories = decomposition._validate_stories_payload(payload)
        by_key = {s["title"]: s for s in stories}
        # STORY-001 (shallower root) keeps its test file.
        assert (
            "server/app/tests/test_filing_service.py"
            in by_key["Filing service canonical"]["scope_files"]
        )
        # STORY-002 (deeper root) lost its cross-root duplicate.
        assert (
            "server/app/services/tests/test_filing_service.py"
            not in by_key["Filing edge cases"]["scope_files"]
        )
        warned = [
            r for r in caplog.records
            if "cross-test-root drop" in r.getMessage()
        ]
        assert any(
            "server/app/services/tests/test_filing_service.py" in
            r.getMessage() for r in warned
        )

    def test_prefers_package_nested_root_over_repo_root_mirror(self, caplog):
        # lumina 019fd344: one story scopes the repo-root mirror
        # (`tests/test_database.py`) while another scopes the canonical
        # package-nested test (`server/tests/test_database.py`). The
        # repo-root copy is what DUPLICATE_TEST_ROOT rejects, so it must be
        # the one dropped — even though it is the SHORTER path (which the
        # old "shortest wins" rule would have kept).
        payload = _payload_with_one_feature([
            {
                "story_key": "STORY-001",
                "title": "Database canonical",
                "acceptance_criteria": ["DB initialises"],
                "scope_files": [
                    "server/database.py",
                    "server/tests/test_database.py",
                ],
            },
            {
                "story_key": "STORY-002",
                "title": "Database mirror",
                "acceptance_criteria": ["DB idempotent"],
                "scope_files": [
                    "tests/test_database.py",
                ],
            },
        ])
        caplog.set_level("WARNING", logger="harness.decomposition")
        _, stories = decomposition._validate_stories_payload(payload)
        by_key = {s["title"]: s for s in stories}
        # Package-nested canonical is kept.
        assert (
            "server/tests/test_database.py"
            in by_key["Database canonical"]["scope_files"]
        )
        # Repo-root mirror is dropped despite being the shorter path.
        assert (
            "tests/test_database.py"
            not in by_key["Database mirror"]["scope_files"]
        )
        assert any(
            "cross-test-root drop" in r.getMessage()
            and "tests/test_database.py" in r.getMessage()
            for r in caplog.records
        )

    def test_drops_repo_root_mirror_sharing_basename_with_package_nested(
        self, caplog,
    ):
        # lumina 019fd344 silent-drop: the SAME basename is scoped under a
        # package-nested root (server/tests/) and a generic repo-root tree
        # (tests/unit/). Different suffixes, so the suffix guard misses it,
        # but pytest collides them on collection. The repo-root copy must be
        # dropped in favour of the package-nested canonical.
        payload = _payload_with_one_feature([
            {
                "story_key": "STORY-001",
                "title": "Database canonical",
                "acceptance_criteria": ["DB initialises"],
                "scope_files": [
                    "server/database.py",
                    "server/tests/test_database.py",
                ],
            },
            {
                "story_key": "STORY-002",
                "title": "Database extra",
                "acceptance_criteria": ["DB idempotent"],
                "scope_files": [
                    "server/database.py",
                    "tests/unit/test_database.py",
                ],
            },
        ])
        caplog.set_level("WARNING", logger="harness.decomposition")
        _, stories = decomposition._validate_stories_payload(payload)
        by_key = {s["title"]: s for s in stories}
        assert (
            "server/tests/test_database.py"
            in by_key["Database canonical"]["scope_files"]
        )
        assert (
            "tests/unit/test_database.py"
            not in by_key["Database extra"]["scope_files"]
        )
        assert any(
            "repo-root test mirror drop" in r.getMessage()
            for r in caplog.records
        )

    def test_keeps_repo_root_test_when_no_package_nested_counterpart(self):
        # Only a repo-root tests tree in play (no package-nested copy of the
        # same basename) — nothing to canonicalize onto, so the entry stays.
        payload = _payload_with_one_feature([
            {
                "story_key": "STORY-001",
                "title": "Utils tests",
                "acceptance_criteria": ["Utils work"],
                "scope_files": [
                    "utils.py",
                    "tests/test_utils.py",
                ],
            },
        ])
        _, stories = decomposition._validate_stories_payload(payload)
        assert "tests/test_utils.py" in stories[0]["scope_files"]

    def test_does_not_touch_stories_with_different_test_suffixes(self):
        # Two stories, both with test files, but DIFFERENT basenames.
        # Neither collides — both scope_files entries survive. Each
        # story also carries its production module so the scope isn't
        # test-only (which _drop_test_only_scope_files_in_decomposition
        # would clear for unrelated reasons); this test is about the
        # cross-root guard staying silent, nothing else.
        payload = _payload_with_one_feature([
            {
                "story_key": "STORY-001",
                "title": "Filing service tests",
                "acceptance_criteria": ["Filings parsed"],
                "scope_files": [
                    "server/app/services/filing_service.py",
                    "server/app/tests/test_filing_service.py",
                ],
            },
            {
                "story_key": "STORY-002",
                "title": "Company service tests",
                "acceptance_criteria": ["Companies searched"],
                "scope_files": [
                    "server/app/services/company_service.py",
                    "server/app/tests/test_company_service.py",
                ],
            },
        ])
        _, stories = decomposition._validate_stories_payload(payload)
        assert stories[0]["scope_files"] == [
            "server/app/services/filing_service.py",
            "server/app/tests/test_filing_service.py",
        ]
        assert stories[1]["scope_files"] == [
            "server/app/services/company_service.py",
            "server/app/tests/test_company_service.py",
        ]

    def test_non_test_basenames_are_ignored(self):
        # Two stories, same non-test basename under different roots.
        # Guard MUST NOT fire — this is legitimate (e.g. two __init__.py
        # files across sibling packages).
        payload = _payload_with_one_feature([
            {
                "story_key": "STORY-001",
                "title": "Auth package init",
                "acceptance_criteria": ["Auth exports registered"],
                "scope_files": ["server/app/auth/__init__.py"],
            },
            {
                "story_key": "STORY-002",
                "title": "Billing package init",
                "acceptance_criteria": ["Billing exports registered"],
                "scope_files": ["server/app/billing/__init__.py"],
            },
        ])
        _, stories = decomposition._validate_stories_payload(payload)
        assert stories[0]["scope_files"] == [
            "server/app/auth/__init__.py",
        ]
        assert stories[1]["scope_files"] == [
            "server/app/billing/__init__.py",
        ]

    def test_keeps_entry_matching_story_title(self):
        payload = _payload_with_one_feature([{
            "story_key": "STORY-001",
            "title": "User can register with email",
            "acceptance_criteria": ["POST /register returns 201"],
            "scope_files": [
                "src/auth/register.py",
                "tests/test_register.py",
            ],
        }])
        _, stories = decomposition._validate_stories_payload(payload)
        # Both entries share "register" with title/ACs.
        assert stories[0]["scope_files"] == [
            "src/auth/register.py", "tests/test_register.py",
        ]

    def test_keeps_entry_matching_feature_name(self):
        # Story title / ACs don't mention "billing" but the feature
        # name does — that's enough context.
        payload = {
            "features": [{
                "feature_key": "billing",
                "name": "Subscription billing",
                "description": "Stripe integration",
            }],
            "stories": [{
                "story_key": "STORY-001",
                "feature": "billing",
                "title": "Charge card",
                "requirement_keys": ["FR-001"],
                "acceptance_criteria": ["stripe.Charge.create returns id"],
                "scope_files": ["src/billing/charge.py"],
            }],
        }
        _, stories = decomposition._validate_stories_payload(payload)
        assert stories[0]["scope_files"] == ["src/billing/charge.py"]

    def test_keeps_entry_matching_camelcase_component(self):
        # Path has `SearchBar.tsx` (camelCase); title says
        # "SearchBar" — both should tokenize to {search, bar}.
        payload = _payload_with_one_feature([{
            "story_key": "STORY-001",
            "title": "Add SearchBar component",
            "acceptance_criteria": ["SearchBar renders"],
            "scope_files": ["client/src/components/SearchBar.tsx"],
        }])
        _, stories = decomposition._validate_stories_payload(payload)
        assert stories[0]["scope_files"] == [
            "client/src/components/SearchBar.tsx",
        ]

    def test_short_title_falls_through(self):
        # A very short story title with no non-generic words
        # (e.g. "Login") means we can't build a context — trust the
        # planner rather than nuke every entry.
        payload = _payload_with_one_feature([{
            "story_key": "STORY-001",
            "title": "GO",  # 2-char, filtered as too short
            "acceptance_criteria": ["ok"],
            "scope_files": ["src/anything/at_all.py"],
        }])
        _, stories = decomposition._validate_stories_payload(payload)
        # Fall-through — nothing to compare against, keep everything.
        assert stories[0]["scope_files"] == ["src/anything/at_all.py"]


class TestTestOnlyScopeGuard:
    """Lumina session 019f7caa: STORY-NFR-001 "Performance: Fast
    Dashboard Rendering" was planned with a single scope file —
    ``tests/performance/test_contacts_perf.py``. Phase 1 is
    production-only and drops CREATE_FILE under a tests root, while
    graph.py's scope-coverage guard demotes every round to zero-patch
    until a scope file lands. Unsatisfiable either way: the story burned
    two rounds (throwing away correct production code) and tripped the
    ``zero_patch_loop:2`` HITL. Clearing a test-only scope to ``[]`` at
    decomposition time keeps the deadlock from being constructed."""

    def test_clears_scope_that_is_only_test_paths(self, caplog):
        payload = _payload_with_one_feature([{
            "story_key": "STORY-NFR-001",
            "title": "Performance: fast contacts rendering",
            "acceptance_criteria": [
                "Contacts dashboard renders 500 contacts under 200ms",
            ],
            "scope_files": ["tests/performance/test_contacts_perf.py"],
        }])
        caplog.set_level("WARNING", logger="harness.decomposition")
        _, stories = decomposition._validate_stories_payload(payload)
        assert stories[0]["scope_files"] == []
        assert any(
            "test-only scope drop" in r.getMessage()
            for r in caplog.records
        )

    def test_keeps_scope_mixing_production_and_test_paths(self):
        # One production entry is enough to satisfy the downstream
        # scope-coverage guard, so the hint stays useful — leave it be.
        payload = _payload_with_one_feature([{
            "story_key": "STORY-001",
            "title": "Contacts list endpoint",
            "acceptance_criteria": ["GET /contacts returns the list"],
            "scope_files": [
                "server/app/services/contacts_service.py",
                "tests/test_contacts_service.py",
            ],
        }])
        _, stories = decomposition._validate_stories_payload(payload)
        assert stories[0]["scope_files"] == [
            "server/app/services/contacts_service.py",
            "tests/test_contacts_service.py",
        ]

    def test_clears_spec_and_conftest_only_scopes(self):
        # Non-pytest naming and the pytest config files the phase-1
        # note also forbids — same deadlock, same treatment.
        payload = _payload_with_one_feature([
            {
                "story_key": "STORY-001",
                "title": "Dashboard renders alerts",
                "acceptance_criteria": ["Dashboard shows alert banner"],
                "scope_files": [
                    "client/src/components/Dashboard.spec.tsx",
                ],
            },
            {
                "story_key": "STORY-002",
                "title": "Contacts fixtures available",
                "acceptance_criteria": ["Contacts fixtures load"],
                "scope_files": ["conftest.py"],
            },
        ])
        _, stories = decomposition._validate_stories_payload(payload)
        assert stories[0]["scope_files"] == []
        assert stories[1]["scope_files"] == []

    def test_leaves_production_only_scope_untouched(self):
        payload = _payload_with_one_feature([{
            "story_key": "STORY-001",
            "title": "Contacts repository query",
            "acceptance_criteria": ["Contacts query filters by owner"],
            "scope_files": [
                "server/app/repositories/contacts_repository.py",
            ],
        }])
        _, stories = decomposition._validate_stories_payload(payload)
        assert stories[0]["scope_files"] == [
            "server/app/repositories/contacts_repository.py",
        ]

    def test_clears_scope_left_test_only_by_an_earlier_guard(self):
        # The cross-domain guard strips the one production entry
        # (forecast shares no domain word with a traceability story),
        # leaving a test-only scope behind. This pass runs last
        # precisely so it sees that post-drop state.
        payload = _payload_with_one_feature([{
            "story_key": "STORY-001",
            "title": "Source traceability",
            "acceptance_criteria": ["Sources link back to filings"],
            "scope_files": [
                "server/services/forecast.py",
                "tests/test_traceability.py",
            ],
        }])
        _, stories = decomposition._validate_stories_payload(payload)
        assert stories[0]["scope_files"] == []


class TestScopePathTokens:
    def test_extracts_domain_word_and_filters_generic(self):
        # server/services/*/py: all generic; "forecast" is the domain word.
        assert decomposition._scope_path_tokens(
            "server/services/forecast.py"
        ) == {"forecast"}

    def test_a_word_every_story_uses_is_no_shared_domain(self):
        assert decomposition._scope_path_tokens(
            "server/repositories/pet_repository.py") == {"pet"}

    def test_splits_camel_case(self):
        assert decomposition._scope_path_tokens(
            "client/src/components/SearchBar.tsx"
        ) == {"search", "bar"}

    def test_splits_snake_and_hyphen(self):
        assert decomposition._scope_path_tokens(
            "tests/test_source_traceability.py"
        ) == {"source", "traceability"}

    def test_drops_short_tokens(self):
        # "db", "id", "js" are all < 3 chars → dropped.
        assert decomposition._scope_path_tokens(
            "src/db/id.js"
        ) == set()


class TestContextTokens:
    def test_extracts_from_title_and_camel(self):
        assert decomposition._context_tokens(
            "Add SearchBar",
        ) == {"add", "search", "bar"}

    def test_flattens_acceptance_criteria_list(self):
        assert decomposition._context_tokens(
            "T", ["metric returns 200", "metric is TTM"],
        ) == {"metric", "returns", "200", "ttm"}


class TestWorkspaceFileTreeHint:
    def test_returns_empty_for_missing_dir(self, tmp_path):
        assert decomposition._build_workspace_file_tree_hint(
            str(tmp_path / "does-not-exist"),
        ) == ""

    def test_returns_empty_for_empty_workspace(self, tmp_path):
        assert decomposition._build_workspace_file_tree_hint(str(tmp_path)) == ""

    def test_lists_real_files_alphabetically(self, tmp_path):
        (tmp_path / "server").mkdir()
        (tmp_path / "server" / "main.py").write_text("x\n")
        (tmp_path / "client").mkdir()
        (tmp_path / "client" / "App.tsx").write_text("x\n")
        out = decomposition._build_workspace_file_tree_hint(str(tmp_path))
        assert "## Current workspace file tree" in out
        assert "- client/App.tsx" in out
        assert "- server/main.py" in out
        # Sort order: client < server
        assert out.index("client/App.tsx") < out.index("server/main.py")

    def test_prunes_noise_directories(self, tmp_path):
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "keep.py").write_text("x\n")
        for noise in ("node_modules", "__pycache__", ".git", "dist"):
            (tmp_path / noise).mkdir()
            (tmp_path / noise / "junk.py").write_text("y\n")
        out = decomposition._build_workspace_file_tree_hint(str(tmp_path))
        assert "keep.py" in out
        assert "node_modules" not in out
        assert "__pycache__" not in out
        assert ".git" not in out
        assert "dist" not in out

    def test_caps_at_max_files_with_footer(self, tmp_path):
        for i in range(15):
            (tmp_path / f"f{i:02}.py").write_text("x\n")
        out = decomposition._build_workspace_file_tree_hint(
            str(tmp_path), max_files=5,
        )
        # 10 hidden → footer says (+10 more not shown)
        assert "10 more not shown" in out
        # Only the first 5 alphabetical entries appear.
        assert "- f00.py" in out
        assert "- f04.py" in out
        assert "- f05.py" not in out


class TestB2PromptEdits:
    """The prompt edits themselves (#1, #2, #3): verify the shipped
    prompt strings carry the new language, so a doc-review or prompt
    regression would catch a re-introduction of the old wording."""

    def test_initial_prompt_says_empty_is_default(self):
        p = decomposition._build_decomposition_prompt(
            "# spec", "", "/tmp/ws", known_req_keys={"FR-001"},
        )
        assert "Empty ``scope_files`` (``[]``) is the right default" in p

    def test_initial_prompt_names_domain_consistency_rule(self):
        p = decomposition._build_decomposition_prompt(
            "# spec", "", "/tmp/ws", known_req_keys={"FR-001"},
        )
        assert "MUST share a domain word" in p
        # The finsearch example is called out by name so future edits
        # to the prompt keep the concrete illustration.
        assert "Source Traceability" in p
        assert "forecast.py" in p

    def test_initial_prompt_includes_empty_example(self):
        p = decomposition._build_decomposition_prompt(
            "# spec", "", "/tmp/ws", known_req_keys={"FR-001"},
        )
        assert '"scope_files": []' in p

    def test_augment_prompt_says_empty_is_default(self):
        p = decomposition._build_decomposition_augment_prompt(
            existing_features=[], existing_stories=[],
            spec_requirements="# spec", spec_architecture="",
            workspace_path="/tmp/ws-empty",
            known_req_keys={"FR-001"},
        )
        assert "empty ``[]`` is the right default" in p

    def test_augment_prompt_includes_workspace_tree_when_present(
        self, tmp_path,
    ):
        (tmp_path / "server").mkdir()
        (tmp_path / "server" / "auth.py").write_text("x\n")
        p = decomposition._build_decomposition_augment_prompt(
            existing_features=[], existing_stories=[],
            spec_requirements="# spec", spec_architecture="",
            workspace_path=str(tmp_path),
            known_req_keys={"FR-001"},
        )
        assert "## Current workspace file tree" in p
        assert "server/auth.py" in p


def test_strip_json_fence_handles_fenced():
    raw = "```json\n{\"a\": 1}\n```"
    assert decomposition.strip_json_fence(raw) == '{"a": 1}'


def test_strip_json_fence_passes_through_clean():
    assert decomposition.strip_json_fence('{"a": 1}') == '{"a": 1}'


# ---------------------------------------------------------------------------
# Node — happy path
# ---------------------------------------------------------------------------

def test_decomposition_node_happy_path(workspace: str, monkeypatch):
    from harness.graph import set_gateway
    _write_spec(workspace)
    gw = _FakeGateway([_valid_payload()])
    set_gateway(gw)

    state = _build_state(workspace)
    out = asyncio.run(decomposition.decomposition_node(state))

    assert out["current_gate"] == "STORIES"
    assert out["node_state"]["decomposition_complete"] is True
    assert out["node_state"]["story_count"] == 2
    assert out["node_state"]["story_keys"] == ["STORY-001", "STORY-002"]
    assert out["stories_db_path"].endswith("state.db")
    assert out["budget_remaining_usd"] == 1.50

    # DB has the stories
    app = story_state.app_name_for_workspace(workspace)
    conn = story_state.open_story_db()
    try:
        stories = story_state.list_stories(conn, app)
    finally:
        conn.close()
    assert [s["story_key"] for s in stories] == ["STORY-001", "STORY-002"]
    assert stories[1]["depends_on"] == ["STORY-001"]

    # Markdown view regenerated
    assert os.path.exists(os.path.join(workspace, "docs", "STORIES.md"))


def test_decomposition_node_uses_planning_role(workspace: str):
    from harness.graph import set_gateway
    from harness.gateway import NodeRole
    _write_spec(workspace)
    gw = _FakeGateway([_valid_payload()])
    set_gateway(gw)

    asyncio.run(decomposition.decomposition_node(_build_state(workspace)))
    assert gw.calls[0]["role"] == NodeRole.PLANNING


# ---------------------------------------------------------------------------
# Node — error paths
# ---------------------------------------------------------------------------

def test_decomposition_node_no_spec(workspace: str):
    """Spec missing → graceful error, no DB write for this app."""
    from harness.graph import set_gateway
    set_gateway(_FakeGateway([]))  # should not be called
    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))
    assert out["node_state"]["error"] == "spec_requirements_missing"
    assert out["node_state"]["story_count"] == 0
    # Global state.db may or may not exist depending on test ordering;
    # the important guarantee is that no rows landed for this app.
    app = story_state.app_name_for_workspace(workspace)
    if os.path.isfile(story_state.state_db_path()):
        conn = story_state.open_story_db()
        try:
            assert story_state.list_stories(conn, app) == []
        finally:
            conn.close()


def test_decomposition_node_no_gateway(workspace: str):
    _write_spec(workspace)
    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))
    assert out["node_state"]["error"] == "no_gateway"


def test_decomposition_node_budget_exhausted(workspace: str):
    from harness.graph import set_gateway
    _write_spec(workspace)
    set_gateway(_FakeGateway([]))
    out = asyncio.run(
        decomposition.decomposition_node(_build_state(workspace, budget=0.0))
    )
    assert out["node_state"]["error"] == "budget_exhausted"


def test_decomposition_node_invalid_json(workspace: str):
    from harness.graph import set_gateway
    _write_spec(workspace)
    # Two bad rolls: the node retries once with a JSON-only nudge before
    # giving up, so both attempts must be stubbed to reach the failure.
    # Three dispatches now: attempt 1, the phase-2 serialise pass, attempt 2.
    gw = _FakeGateway(["not actually json", "still prose", "still not json"])
    set_gateway(gw)
    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))
    assert out["node_state"]["error"].startswith("invalid_json")
    assert len(gw.calls) == 3
    # DB should not have been populated for this app
    app = story_state.app_name_for_workspace(workspace)
    conn = story_state.open_story_db()
    try:
        assert story_state.list_stories(conn, app) == []
    finally:
        conn.close()


def test_decomposition_node_validation_failure(workspace: str):
    from harness.graph import set_gateway
    _write_spec(workspace)
    bad = json.dumps({"stories": [{
        "story_key": "BAD-1", "title": "x", "acceptance_criteria": ["y"]
    }]})
    set_gateway(_FakeGateway([bad]))
    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))
    assert out["node_state"]["error"].startswith("validation")


def _cyclic_payload() -> str:
    """Same shape as _valid_payload but with a STORY-001 ↔ STORY-002 cycle."""
    p = json.loads(_valid_payload())
    p["stories"][0]["depends_on"] = ["STORY-002"]
    p["stories"][1]["depends_on"] = ["STORY-001"]
    return json.dumps(p)


def test_decomposition_node_cycle_auto_repairs(workspace: str):
    """Cycle in the first response → 1-shot repair → commit succeeds."""
    from harness.graph import set_gateway
    _write_spec(workspace)
    gw = _FakeGateway([_cyclic_payload(), _valid_payload()])
    set_gateway(gw)

    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))

    assert out["current_gate"] == "STORIES"
    assert out["node_state"]["decomposition_complete"] is True
    assert out["node_state"]["story_count"] == 2
    # Two LLM calls: original + one repair attempt
    assert len(gw.calls) == 2
    # Repair prompt must reference the cycle path
    repair_msg = gw.calls[1]["messages"][-1]["content"]
    assert "depends_on cycle detected" in repair_msg
    assert "STORY-001" in repair_msg and "STORY-002" in repair_msg


def test_decomposition_node_cycle_repair_failure_routes_to_hitl(workspace: str):
    """Repair attempt still cyclic → HITL with both errors in message."""
    from harness.graph import set_gateway
    _write_spec(workspace)
    gw = _FakeGateway([_cyclic_payload(), _cyclic_payload()])
    set_gateway(gw)

    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))

    assert out["node_state"]["decomposition_failed"] is True
    err = out["node_state"]["error"]
    assert err.startswith("validation:")
    assert "repair_failed" in err
    assert len(gw.calls) == 2


def test_decomposition_node_cycle_repair_skipped_when_budget_zero(workspace: str):
    """Budget exhausted after the first call → no repair attempted."""
    from harness.graph import set_gateway
    _write_spec(workspace)
    # First call drains budget to 0.0 — repair branch must skip.
    gw = _FakeGateway([_cyclic_payload()], budget_after=0.0)
    set_gateway(gw)

    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))

    assert out["node_state"]["decomposition_failed"] is True
    assert out["node_state"]["error"].startswith("validation:")
    assert "repair_failed" not in out["node_state"]["error"]
    assert len(gw.calls) == 1


def test_decomposition_node_dispatch_exception(workspace: str):
    from harness.graph import set_gateway
    _write_spec(workspace)
    set_gateway(_FakeGateway([], raise_on_call=RuntimeError("upstream 503")))
    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))
    assert out["node_state"]["error"].startswith("dispatch_failed")
    assert "upstream 503" in out["node_state"]["error"]


# ---------------------------------------------------------------------------
# Unknown-requirement_key auto-repair — same 1-shot contract as cycles
# ---------------------------------------------------------------------------

def _payload_with_bogus_req_key() -> str:
    """A payload whose STORY-001 cites a suffix-extrapolated key (``FR-001B``)
    that the workspace spec does not declare. Matches the failure mode
    observed in session 5e0552bc where the LLM emitted ``STORY-011B``.
    """
    p = json.loads(_valid_payload())
    p["stories"][0]["requirement_keys"] = ["FR-001B"]
    return json.dumps(p)


def test_decomposition_node_unknown_req_key_auto_repairs(workspace: str):
    """Bogus req_key in the first response → 1-shot repair → commit."""
    from harness.graph import set_gateway
    _write_spec(workspace)
    gw = _FakeGateway([_payload_with_bogus_req_key(), _valid_payload()])
    set_gateway(gw)

    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))

    assert out["current_gate"] == "STORIES"
    assert out["node_state"]["decomposition_complete"] is True
    assert out["node_state"]["story_count"] == 2
    assert len(gw.calls) == 2
    repair_msg = gw.calls[1]["messages"][-1]["content"]
    assert "cites unknown requirement_keys" in repair_msg
    assert "FR-001B" in repair_msg
    # Repair prompt must list the workspace's valid alternatives so the
    # planner can swap in-vocabulary in one turn.
    assert "FR-001" in repair_msg and "FR-002" in repair_msg


def test_decomposition_node_unknown_req_key_repair_failure_routes_to_hitl(
    workspace: str,
):
    """Repair attempt still cites unknown key → HITL with both errors."""
    from harness.graph import set_gateway
    _write_spec(workspace)
    gw = _FakeGateway([
        _payload_with_bogus_req_key(),
        _payload_with_bogus_req_key(),
    ])
    set_gateway(gw)

    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))

    assert out["node_state"]["decomposition_failed"] is True
    err = out["node_state"]["error"]
    assert err.startswith("validation:")
    assert "repair_failed" in err
    assert len(gw.calls) == 2


def test_decomposition_node_unknown_req_key_repair_skipped_when_budget_zero(
    workspace: str,
):
    """Budget exhausted after first call → no repair attempted."""
    from harness.graph import set_gateway
    _write_spec(workspace)
    gw = _FakeGateway([_payload_with_bogus_req_key()], budget_after=0.0)
    set_gateway(gw)

    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))

    assert out["node_state"]["decomposition_failed"] is True
    assert out["node_state"]["error"].startswith("validation:")
    assert "repair_failed" not in out["node_state"]["error"]
    assert len(gw.calls) == 1


# ---------------------------------------------------------------------------
# Fix A — two-format registry robustness + honest degradation + guards
# ---------------------------------------------------------------------------

# A spec that lists its FR requirements as bold labels / bullets rather
# than canonical ``### FR-001: title`` headings. Before Fix A1 the ingest
# parser recovered ZERO keys from this layout, the validator rejected
# every story against an empty registry, and the build dead-ended at HITL
# (the exact reuse-specs failure seen on lumina). The declaration-form
# fallback must now populate the registry so ``_valid_payload`` validates.
_NONHEADING_FR_SPEC = (
    "# Reused TODO API spec\n\n"
    "## Functional requirements\n\n"
    "- **FR-001** — Create a TODO\n"
    "- **FR-002** — List TODOs\n"
)


def test_decomposition_node_recovers_nonheading_fr_spec(workspace: str):
    """A1: a reused FR spec that uses bullets/bold (not headings) still
    populates the registry, so a valid payload commits instead of
    dead-ending on an empty known-key set."""
    from harness.graph import set_gateway
    _write_spec(workspace, body=_NONHEADING_FR_SPEC)
    gw = _FakeGateway([_valid_payload()])
    set_gateway(gw)

    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))

    assert out["current_gate"] == "STORIES"
    assert out["node_state"]["decomposition_complete"] is True
    assert out["node_state"]["story_count"] == 2
    # Registry really was populated from the non-heading layout.
    app = story_state.app_name_for_workspace(workspace)
    conn = story_state.open_story_db()
    try:
        keys = {r["req_key"] for r in story_state.list_requirements(conn, app)}
    finally:
        conn.close()
    assert {"FR-001", "FR-002"} <= keys
    # Single call — no auto-repair round was needed.
    assert len(gw.calls) == 1


# A spec that only *mentions* its requirement IDs inside prose — neither
# the heading parser nor the declaration fallback can recover a row, so
# the registry stays empty. Fix A5: rather than reject every story and
# fire an unsatisfiable repair, the node drops to shape-only validation
# for the run (and logs LOUDLY) so a legitimate payload still commits.
_PROSE_ONLY_FR_SPEC = (
    "# TODO API\n\n"
    "The FR-001 create-a-todo behaviour and the FR-002 list-todos "
    "behaviour are implemented inline by the service layer.\n"
)


def test_decomposition_node_shape_only_fallback_when_tokens_unparsed(
    workspace: str, caplog,
):
    """A5: spec references FR ids only in prose → empty registry, but the
    node degrades to shape-only validation and commits rather than
    dead-ending."""
    import logging
    from harness.graph import set_gateway
    _write_spec(workspace, body=_PROSE_ONLY_FR_SPEC)
    gw = _FakeGateway([_valid_payload()])
    set_gateway(gw)

    with caplog.at_level(logging.ERROR):
        out = asyncio.run(
            decomposition.decomposition_node(_build_state(workspace))
        )

    assert out["current_gate"] == "STORIES"
    assert out["node_state"]["decomposition_complete"] is True
    assert out["node_state"]["story_count"] == 2
    # One call — shape-only means no unknown-key rejection, no repair.
    assert len(gw.calls) == 1
    # The degradation is surfaced, not silent.
    assert any(
        "non-declaration format" in r.message or
        "shape-only requirement_key validation" in r.message
        for r in caplog.records
    )


def test_decomposition_node_empty_response_is_named(workspace: str):
    """A3: an empty model response yields a clear ``empty_response`` error
    instead of the opaque ``Expecting value: line 1 column 1``."""
    from harness.graph import set_gateway
    _write_spec(workspace)
    # Empty content and empty reasoning → nothing to serialise, so phase 2
    # is skipped entirely and only the two attempts run.
    gw = _FakeGateway(["", ""])
    set_gateway(gw)
    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))
    assert out["node_state"]["decomposition_failed"] is True
    assert out["node_state"]["error"] == "empty_response"
    assert len(gw.calls) == 2
    app = story_state.app_name_for_workspace(workspace)
    conn = story_state.open_story_db()
    try:
        assert story_state.list_stories(conn, app) == []
    finally:
        conn.close()


def test_decomposition_node_unknown_req_key_repair_skipped_when_registry_empty(
    workspace: str,
):
    """A3: when the registry is genuinely empty (spec declares AND
    references no requirement ids), an unknown-key rejection must NOT
    trigger the unsatisfiable auto-repair — it would embed an empty valid
    list and the model would return nothing, surfacing an opaque JSON
    error. Fail honestly in one call instead."""
    from harness.graph import set_gateway
    # Spec with no requirement identifiers at all.
    _write_spec(workspace, body="# TODO API\n\nJust prose, no ids here.\n")
    gw = _FakeGateway([_valid_payload()])  # cites FR-001/FR-002
    set_gateway(gw)

    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))

    assert out["node_state"]["decomposition_failed"] is True
    err = out["node_state"]["error"]
    assert err.startswith("validation:")
    # No repair was attempted (unsatisfiable against an empty registry).
    assert "repair_failed" not in err
    assert len(gw.calls) == 1


def test_decomposition_node_empty_repair_response_reported_clearly(
    workspace: str,
):
    """A3: when a satisfiable unknown-key repair is attempted but the
    model returns an empty response, the failure names the empty response
    rather than surfacing an opaque JSON-decode error."""
    from harness.graph import set_gateway
    _write_spec(workspace)  # declares FR-001/FR-002 → repair IS satisfiable
    gw = _FakeGateway([_payload_with_bogus_req_key(), ""])
    set_gateway(gw)

    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))

    assert out["node_state"]["decomposition_failed"] is True
    err = out["node_state"]["error"]
    assert err.startswith("validation:")
    assert "repair_failed" in err
    assert "empty response" in err.lower()
    # Original + one repair attempt.
    assert len(gw.calls) == 2


# ---------------------------------------------------------------------------
# Too-many-features auto-repair — same 1-shot contract as cycles/unknown-keys
# ---------------------------------------------------------------------------

def _payload_with_too_many_features() -> str:
    """A payload that trips MAX_FEATURES_PER_PASS with one-line-item
    features (finsearch session finsearch-agile-1783819612 hit exactly
    this: 23 features against the 8-cap)."""
    p = json.loads(_valid_payload())
    # Emit MAX_FEATURES_PER_PASS + 1 features so we're strictly over cap.
    overflow_count = decomposition.MAX_FEATURES_PER_PASS + 1
    p["features"] = [
        {"feature_key": f"feat-{i:02d}", "name": f"Feature {i:02d}",
         "description": "line item"}
        for i in range(overflow_count)
    ]
    return json.dumps(p)


def test_decomposition_node_too_many_features_auto_repairs(workspace: str):
    """Too many features in the first response → 1-shot repair → commit."""
    from harness.graph import set_gateway
    _write_spec(workspace)
    gw = _FakeGateway([_payload_with_too_many_features(), _valid_payload()])
    set_gateway(gw)

    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))

    assert out["current_gate"] == "STORIES"
    assert out["node_state"]["decomposition_complete"] is True
    assert out["node_state"]["story_count"] == 2
    assert len(gw.calls) == 2
    repair_msg = gw.calls[1]["messages"][-1]["content"]
    assert "too many features" in repair_msg
    # The repair prompt must name the cap so the LLM knows the target.
    assert str(decomposition.MAX_FEATURES_PER_PASS) in repair_msg
    # And it must instruct feature-level merging (not story dropping).
    assert "merging" in repair_msg or "merge" in repair_msg


def test_decomposition_node_too_many_features_repair_failure_routes_to_hitl(
    workspace: str,
):
    """Repair attempt still over-cap → HITL with both errors in message."""
    from harness.graph import set_gateway
    _write_spec(workspace)
    gw = _FakeGateway([
        _payload_with_too_many_features(),
        _payload_with_too_many_features(),
    ])
    set_gateway(gw)

    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))

    assert out["node_state"]["decomposition_failed"] is True
    err = out["node_state"]["error"]
    assert err.startswith("validation:")
    assert "repair_failed" in err
    assert len(gw.calls) == 2


def test_decomposition_node_too_many_features_repair_skipped_when_budget_zero(
    workspace: str,
):
    """Budget exhausted after first call → no repair attempted."""
    from harness.graph import set_gateway
    _write_spec(workspace)
    gw = _FakeGateway([_payload_with_too_many_features()], budget_after=0.0)
    set_gateway(gw)

    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))

    assert out["node_state"]["decomposition_failed"] is True
    assert out["node_state"]["error"].startswith("validation:")
    assert "repair_failed" not in out["node_state"]["error"]
    assert len(gw.calls) == 1


def test_prompt_constraint_forbids_suffix_extrapolation():
    """Part 2 defense-in-depth: the planner prompt's Constraints block
    must explicitly warn against extrapolating listed keys with
    suffixes/decimals. Cheap prompt-level guard that complements the
    validator's after-the-fact rejection."""
    prompt = decomposition._build_decomposition_prompt(
        spec_requirements="body", spec_architecture="",
        workspace_path="/tmp/ws",
        known_req_keys={"FR-001", "FR-002"},
    )
    assert "Do NOT append suffixes" in prompt
    # Sanity: both the sample keys embedded in the constraint block.
    assert "FR-001" in prompt and "FR-002" in prompt


# ---------------------------------------------------------------------------
# Augment mode — delta-only decomposition on workspaces with existing stories
# ---------------------------------------------------------------------------

def test_augment_prompt_includes_existing_stories():
    p = decomposition._build_decomposition_augment_prompt(
        existing_features=[
            {"feature_key": "auth", "name": "Auth"},
        ],
        existing_stories=[
            {"story_key": "STORY-001", "status": "done",
             "feature_key": "auth",
             "title": "Login", "acceptance_criteria": ["POST /login returns 200"]},
            {"story_key": "STORY-002", "status": "in_progress",
             "feature_key": "auth",
             "title": "Logout", "acceptance_criteria": ["POST /logout returns 204"]},
        ],
        spec_requirements="req", spec_architecture="arch",
        workspace_path="/tmp/ws",
    )
    assert "STORY-001" in p and "STORY-002" in p
    assert "[done]" in p and "[in_progress]" in p
    assert "Login" in p
    assert "augment mode" in p.lower()
    assert "auth" in p


def test_augment_prompt_handles_empty_existing():
    p = decomposition._build_decomposition_augment_prompt(
        existing_features=[], existing_stories=[],
        spec_requirements="req",
        spec_architecture="arch", workspace_path="/tmp/ws",
    )
    assert "_(none)_" in p


def test_augment_validator_accepts_empty_stories():
    """No new stories AND no new features = valid no-op answer."""
    features, stories = decomposition._validate_augment_payload(
        {"features": [], "stories": []},
    )
    assert features == [] and stories == []
    features, stories = decomposition._validate_augment_payload(
        {"features": [], "stories": [], "summary": "no-op"},
    )
    assert features == [] and stories == []


def test_augment_validator_accepts_story_new_placeholders():
    features, stories = decomposition._validate_augment_payload({
        "features": [{"feature_key": "metrics", "name": "Metrics"}],
        "stories": [{
            "story_key": "STORY-NEW-1", "feature": "metrics",
            "title": "Add metrics endpoint",
            "requirement_keys": ["FR-010"],
            "acceptance_criteria": ["GET /metrics returns 200"],
            "depends_on": [], "scope_files": ["src/metrics.py"],
        }],
    })
    assert len(stories) == 1
    assert stories[0]["title"] == "Add metrics endpoint"
    assert stories[0]["feature"] == "metrics"
    assert features[0]["feature_key"] == "metrics"


def test_augment_validator_accepts_story_referencing_existing_feature():
    """Augment mode lets stories reference features already on file."""
    features, stories = decomposition._validate_augment_payload(
        {
            "features": [],
            "stories": [{
                "story_key": "STORY-NEW-1", "feature": "auth",
                "title": "Add MFA",
                "requirement_keys": ["FR-010"],
                "acceptance_criteria": ["MFA enrolment works"],
                "depends_on": [], "scope_files": [],
            }],
        },
        existing_feature_keys={"auth"},
    )
    assert features == []
    assert stories[0]["feature"] == "auth"


def test_augment_validator_rejects_cross_response_forward_dep():
    """Depends-on can only reference placeholders earlier in the same response."""
    with pytest.raises(ValueError, match="depends_on"):
        decomposition._validate_augment_payload({
            "features": [{"feature_key": "x", "name": "X"}],
            "stories": [{
                "story_key": "STORY-NEW-1", "feature": "x", "title": "x",
                "requirement_keys": ["FR-001"],
                "acceptance_criteria": ["x"],
                "depends_on": ["STORY-NEW-2"],  # forward reference
                "scope_files": [],
            }],
        })


def test_decomposition_node_augment_mode_appends_new_story(workspace: str):
    """Workspace already has STORY-001 from a prior agile run. New
    decomposition pass detects the existing row and runs in augment
    mode, appending only the genuinely new story (STORY-002)."""
    from harness.graph import set_gateway

    # Seed an existing feature + story in the DB for this workspace.
    app = story_state.app_name_for_workspace(workspace)
    _seed_story(app, "Original feature",
                acceptance_criteria=["GET /orig returns 200"])

    # Spec must declare FR-001 so the v5 ingest seeds the requirements
    # table; otherwise the validator rejects the augment-stories'
    # requirement_keys cite as "unknown" (BUG #5 contract).
    _write_spec(
        workspace,
        "# Spec\n\n### FR-001: New endpoint\nGET /new returns 200.\n",
    )
    augment_response = json.dumps({
        "features": [],
        "stories": [{
            "story_key": "STORY-NEW-1",
            "feature": "test",
            "title": "Add /new endpoint",
            "requirement_keys": ["FR-001"],
            "acceptance_criteria": ["GET /new returns 200"],
            "depends_on": [],
            "scope_files": ["src/new.py"],
        }],
        "summary": "one new story",
    })
    gw = _FakeGateway([augment_response])
    set_gateway(gw)

    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))

    # Augment mode marker surfaced in node_state
    assert out["node_state"]["augment_mode"] is True
    assert out["node_state"]["augment_existing_count"] == 1
    assert out["node_state"]["story_count"] == 1

    # DB now has both the original AND the new story; the DB allocator
    # assigned the placeholder key to the next-available STORY-N.
    conn = story_state.open_story_db()
    try:
        rows = story_state.list_stories(conn, app)
    finally:
        conn.close()
    assert len(rows) == 2
    titles = sorted(r["title"] for r in rows)
    assert titles == ["Add /new endpoint", "Original feature"]

    # Augment prompt actually went to the LLM
    sent_prompt = gw.calls[0]["messages"][1]["content"]
    assert "augment mode" in sent_prompt.lower()
    assert "Original feature" in sent_prompt


def test_decomposition_node_augment_mode_handles_no_new_stories(workspace: str):
    """LLM returns an empty stories+features list = 'existing set
    already covers everything'. Node skips the DB insert and returns
    cleanly."""
    from harness.graph import set_gateway

    app = story_state.app_name_for_workspace(workspace)
    _seed_story(app, "Already covers it")

    _write_spec(workspace)
    gw = _FakeGateway([json.dumps({
        "features": [], "stories": [], "summary": "no-op",
    })])
    set_gateway(gw)

    out = asyncio.run(decomposition.decomposition_node(_build_state(workspace)))

    assert out["node_state"]["augment_mode"] is True
    assert out["node_state"]["story_count"] == 0
    assert out["node_state"]["story_keys"] == []
    assert out["node_state"]["augment_existing_count"] == 1

    # DB still has just the one pre-existing story.
    conn = story_state.open_story_db()
    try:
        rows = story_state.list_stories(conn, app)
    finally:
        conn.close()
    assert len(rows) == 1


# ---------------------------------------------------------------------------
# Routing — story_reopen_node insertion in route_after_gatekeeper
# ---------------------------------------------------------------------------

def test_route_after_gatekeeper_patch_agile_with_done_stories_goes_to_reopen(workspace: str):
    """ARCHITECTURE gate approval in PATCH flow with an existing DONE
    story routes through story_reopen_node BEFORE decomposition."""
    from harness.graph import (
        route_after_gatekeeper, AgentState, FLOW_PATCH,
    )

    # Seed a DONE story in the DB
    app = story_state.app_name_for_workspace(workspace)
    key = _seed_story(
        app, "Login",
        acceptance_criteria=["POST /login returns 200"],
    )
    conn = story_state.open_story_db()
    try:
        story_state.mark_done(conn, app, key)
    finally:
        conn.close()

    state = AgentState(
        flow=FLOW_PATCH,
        workspace_path=workspace,
        current_gate="ARCHITECTURE",
        node_state={"gatekeeper_action": "approve"},
    )
    assert route_after_gatekeeper(state) == "story_reopen_node"


def test_route_after_gatekeeper_build_agile_skips_reopen(workspace: str):
    """BUILD flow never routes through story_reopen_node even when
    DONE stories exist (build always starts fresh-ish)."""
    from harness.graph import (
        route_after_gatekeeper, AgentState, FLOW_BUILD,
    )

    app = story_state.app_name_for_workspace(workspace)
    key = _seed_story(app, "Whatever")
    conn = story_state.open_story_db()
    try:
        story_state.mark_done(conn, app, key)
    finally:
        conn.close()

    state = AgentState(
        flow=FLOW_BUILD,
        workspace_path=workspace,
        current_gate="ARCHITECTURE",
        node_state={"gatekeeper_action": "approve"},
    )
    assert route_after_gatekeeper(state) == "decomposition_node"


def test_no_node_is_left_without_a_way_out():
    """Every registered node but the terminal ones has an outgoing edge, so
    no run ends silently inside a node (planning_node used to)."""
    from harness.graph import build_graph

    g = build_graph()
    has_out = {s for s, _ in g.edges} | set(g.branches)
    terminal = {"test_node", "installation_doc_node"}
    stuck = sorted(n for n in g.nodes if n not in has_out and n not in terminal)
    assert stuck == [], stuck


def test_route_after_gatekeeper_patch_agile_no_done_skips_reopen(workspace: str):
    """PATCH flow with planned-but-not-DONE stories does NOT trigger reopen."""
    from harness.graph import (
        route_after_gatekeeper, AgentState, FLOW_PATCH,
    )

    app = story_state.app_name_for_workspace(workspace)
    _seed_story(
        app, "Planned-only", acceptance_criteria=["x"],
    )
    # No mark_done — story stays in 'planned' state.

    state = AgentState(
        flow=FLOW_PATCH,
        workspace_path=workspace,
        current_gate="ARCHITECTURE",
        node_state={"gatekeeper_action": "approve"},
    )
    assert route_after_gatekeeper(state) == "decomposition_node"


# ---------------------------------------------------------------------------
# v5 requirement_keys validation
# ---------------------------------------------------------------------------

class TestRequirementKeysValidation:
    """Phase 2 contract: every story must cite >=1 valid req_key.

    Shape checks (missing / non-list / empty) fire regardless of
    whether ``known_req_keys`` is passed; cross-validation (key
    exists in the spec) only fires when the caller threads the
    known-set in. decomposition_node always does — these tests
    exercise both modes.
    """

    def test_empty_known_set_still_rejects_bogus_key(self):
        """Phase 7 BUG #5 regression: an empty set of known req_keys
        must STILL cause unknown-key validation to fire. Pre-fix,
        ``known_req_keys or None`` collapsed an empty set to None,
        dropping the validator into shape-only mode and accepting any
        string — so a workspace whose spec had no FR/NFR/US headings
        silently let bogus keys through and the end-of-session audit
        passed vacuously."""
        payload = _payload_with_one_feature([{
            "story_key": "STORY-001", "title": "t",
            "acceptance_criteria": ["x"],
            "requirement_keys": ["FR-001"],  # bogus — empty known set
        }])
        with pytest.raises(ValueError, match="unknown requirement_keys"):
            decomposition._validate_stories_payload(
                payload, known_req_keys=set(),
            )

    def test_missing_requirement_keys_rejected(self):
        payload = _payload_with_one_feature([{
            "story_key": "STORY-001", "title": "t",
            "acceptance_criteria": ["x"],
        }])
        del payload["stories"][0]["requirement_keys"]
        with pytest.raises(ValueError, match="requirement_keys"):
            decomposition._validate_stories_payload(payload)

    def test_empty_requirement_keys_rejected(self):
        payload = _payload_with_one_feature([{
            "story_key": "STORY-001", "title": "t",
            "acceptance_criteria": ["x"],
        }])
        payload["stories"][0]["requirement_keys"] = []
        with pytest.raises(ValueError, match="at least one"):
            decomposition._validate_stories_payload(payload)

    def test_non_list_requirement_keys_rejected(self):
        payload = _payload_with_one_feature([{
            "story_key": "STORY-001", "title": "t",
            "acceptance_criteria": ["x"],
        }])
        payload["stories"][0]["requirement_keys"] = "FR-001"  # str not list
        with pytest.raises(ValueError, match="requirement_keys"):
            decomposition._validate_stories_payload(payload)

    def test_unknown_key_rejected_with_alternative_listing(self):
        """When known_req_keys is provided, an unknown key fails with
        a message that lists valid alternatives so the operator sees
        the universe of choices without re-opening the spec."""
        payload = _payload_with_one_feature([{
            "story_key": "STORY-001", "title": "t",
            "acceptance_criteria": ["x"],
            "requirement_keys": ["FR-099"],
        }])
        with pytest.raises(ValueError) as excinfo:
            decomposition._validate_stories_payload(
                payload, known_req_keys={"FR-001", "FR-002", "FR-003"},
            )
        msg = str(excinfo.value)
        assert "FR-099" in msg
        assert "FR-001" in msg
        assert "FR-003" in msg

    def test_known_key_accepted(self):
        payload = _payload_with_one_feature([{
            "story_key": "STORY-001", "title": "t",
            "acceptance_criteria": ["x"],
            "requirement_keys": ["FR-001"],
        }])
        features, stories = decomposition._validate_stories_payload(
            payload, known_req_keys={"FR-001"},
        )
        assert stories[0]["requirement_keys"] == ["FR-001"]

    def test_known_keys_capped_at_40_in_error_message(self):
        payload = _payload_with_one_feature([{
            "story_key": "STORY-001", "title": "t",
            "acceptance_criteria": ["x"],
            "requirement_keys": ["FR-9999"],
        }])
        known = {f"FR-{i:04d}" for i in range(100)}
        with pytest.raises(ValueError) as excinfo:
            decomposition._validate_stories_payload(
                payload, known_req_keys=known,
            )
        msg = str(excinfo.value)
        assert "first 40" in msg
        # Sort puts FR-000 first; FR-099 lives past index 39 so is excluded.
        assert "FR-000" in msg
        assert "FR-099" not in msg

    def test_augment_validator_enforces_requirement_keys(self):
        with pytest.raises(ValueError, match="requirement_keys"):
            decomposition._validate_augment_payload({
                "features": [{"feature_key": "x", "name": "X"}],
                "stories": [{
                    "story_key": "STORY-NEW-1", "feature": "x", "title": "t",
                    "acceptance_criteria": ["x"],
                    "depends_on": [], "scope_files": [],
                }],
            })

    def test_unicode_hyphen_in_llm_emitted_key_matches_ascii_known_set(self):
        # LLM sometimes echoes back the spec's non-breaking hyphen in
        # its requirement_keys payload. Validator normalises before
        # set-membership comparison so ``STORY‑001`` (U+2011) matches
        # the canonical ``STORY-001`` sitting in ``known_req_keys``.
        known = {"STORY-001", "STORY-002"}
        keys = decomposition._validate_story_requirement_keys(
            "STORY-007", ["STORY‑001"], known_req_keys=known,
        )
        assert keys == ["STORY-001"]

    def test_short_digit_llm_key_canonicalises_to_padded_known_key(self):
        # LLM emits ``STORY-001`` when the spec (and DB) hold the padded
        # ``STORY-001``. Validator canonicalises both sides so the
        # citation matches without a repair round-trip.
        known = {"STORY-001", "FR-007", "EPIC-002"}
        assert decomposition._validate_story_requirement_keys(
            "STORY-007", ["STORY-001"], known_req_keys=known,
        ) == ["STORY-001"]
        assert decomposition._validate_story_requirement_keys(
            "STORY-008", ["FR-007", "EPIC-002"], known_req_keys=known,
        ) == ["FR-007", "EPIC-002"]


# ---------------------------------------------------------------------------
# v5 requirements ingest (parse SPEC_REQUIREMENTS.md -> requirements table)
# ---------------------------------------------------------------------------

class TestRequirementsIngest:
    """Phase 2 helper: ``_ingest_requirements`` UPSERTs spec rows into
    the requirements table before decomposition asks the LLM to cite
    requirement_keys."""

    SPEC = (
        "# Spec\n\n"
        "### FR-001: Login\n"
        "User can log in.\n\n"
        "### FR-002: Logout\n"
        "User can log out.\n\n"
        "#### NFR-SEC-001: Token hashing\n"
        "Tokens MUST be hashed.\n\n"
        "### US-03-02: Reset screen\n"
        "User sees a reset confirmation page.\n"
    )

    def test_ingest_inserts_fr_nfr_us(self, workspace: str):
        app = story_state.app_name_for_workspace(workspace)
        parsed, upserted = decomposition._ingest_requirements(
            workspace, app, self.SPEC,
        )
        assert parsed == 4
        assert upserted == 4
        conn = story_state.open_story_db()
        try:
            keys = {r["req_key"] for r in story_state.list_requirements(conn, app)}
        finally:
            conn.close()
        assert keys == {"FR-001", "FR-002", "NFR-SEC-001", "US-03-02"}

    def test_ingest_idempotent_on_rerun(self, workspace: str):
        app = story_state.app_name_for_workspace(workspace)
        decomposition._ingest_requirements(workspace, app, self.SPEC)
        decomposition._ingest_requirements(workspace, app, self.SPEC)
        conn = story_state.open_story_db()
        try:
            rows = story_state.list_requirements(conn, app)
        finally:
            conn.close()
        assert len(rows) == 4

    def test_ingest_upserts_changed_title(self, workspace: str):
        app = story_state.app_name_for_workspace(workspace)
        decomposition._ingest_requirements(workspace, app, self.SPEC)
        revised = self.SPEC.replace(
            "### FR-001: Login", "### FR-001: Login (revised)",
        )
        decomposition._ingest_requirements(workspace, app, revised)
        conn = story_state.open_story_db()
        try:
            row = story_state.get_requirement_by_key(conn, app, "FR-001")
        finally:
            conn.close()
        assert row["title"] == "Login (revised)"

    def test_ingest_captures_source_line(self, workspace: str):
        app = story_state.app_name_for_workspace(workspace)
        decomposition._ingest_requirements(workspace, app, self.SPEC)
        conn = story_state.open_story_db()
        try:
            row = story_state.get_requirement_by_key(conn, app, "FR-001")
        finally:
            conn.close()
        # 1-indexed line of "### FR-001: Login" within SPEC
        assert row["source_line"] == 3

    def test_ingest_empty_spec_is_noop(self, workspace: str):
        app = story_state.app_name_for_workspace(workspace)
        parsed, upserted = decomposition._ingest_requirements(workspace, app, "")
        assert parsed == 0 and upserted == 0
        conn = story_state.open_story_db()
        try:
            assert story_state.list_requirements(conn, app) == []
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Agile-vs-waterfall vocabulary branching in the planner prompt.
#
# Regression guard for a HITL where the planner prompt hardcoded
# waterfall identifiers (FR-NNN / NFR-XXX-NNN / US-NN-NN) even on agile
# workspaces, causing the LLM to invent TEST-NNN keys when the spec
# actually used EPIC/FEAT/STORY/STORY-NFR. The fix routes the actual
# ``known_req_keys`` snapshot into the prompt so the LLM sees ground
# truth instead of a vocabulary hint that may not match.
# ---------------------------------------------------------------------------


def test_format_guidance_agile_workspace_embeds_safe_keys_only():
    agile_keys = {
        "EPIC-001", "FEAT-001", "FEAT-002",
        "STORY-001", "STORY-002", "STORY-NFR-001",
    }
    example, constraint = decomposition._format_requirement_keys_guidance(
        agile_keys
    )
    # Example uses a real agile key the LLM can copy.
    assert "EPIC-001" in example
    assert "FR-" not in example and "NFR-" not in example and "US-" not in example
    # Constraint embeds the workspace's actual identifier list.
    for key in agile_keys:
        assert f"``{key}``" in constraint
    # No waterfall vocabulary leaks through.
    assert "FR-NNN" not in constraint
    assert "NFR-XXX-NNN" not in constraint
    assert "US-NN-NN" not in constraint


def test_format_guidance_waterfall_workspace_embeds_iso_keys_only():
    wf_keys = {"FR-001", "FR-002", "NFR-SEC-001", "US-03-02"}
    example, constraint = decomposition._format_requirement_keys_guidance(
        wf_keys
    )
    assert "FR-001" in example
    assert "EPIC-" not in example and "FEAT-" not in example
    for key in wf_keys:
        assert f"``{key}``" in constraint
    # No agile vocabulary leaks through.
    assert "EPIC-NNN" not in constraint
    assert "FEAT-NNN" not in constraint
    assert "STORY-NFR-NNN" not in constraint


def test_format_guidance_empty_falls_back_to_generic_pointer():
    """When the requirements ingest produced no headings (empty spec,
    parser miss), the prompt must still be valid — fall back to a
    generic pointer at SPEC_REQUIREMENTS.md rather than dictating
    either vocabulary."""
    for empty in (None, set()):
        example, constraint = decomposition._format_requirement_keys_guidance(
            empty
        )
        assert "<one valid req_key>" in example
        assert "docs/SPEC_REQUIREMENTS.md" in constraint
        # No hardcoded family hint in either direction.
        assert "FR-NNN" not in constraint and "EPIC-NNN" not in constraint


def test_format_guidance_caps_embedded_list_for_large_workspaces():
    """Token-budget guard: very large specs cap the embedded list. The
    validator still knows every key, so this is purely a prompt-size
    safeguard."""
    big = {f"FR-{i:03d}" for i in range(200)}
    _, constraint = decomposition._format_requirement_keys_guidance(big)
    embedded_count = constraint.count("``FR-")
    assert embedded_count <= decomposition._REQ_KEY_LIST_CAP
    assert "the validator knows all of them" in constraint


def test_build_decomposition_prompt_no_fr_leak_on_agile_workspace():
    """End-to-end: the full planner prompt rendered for an agile
    workspace must not contain the literal waterfall family hint
    anywhere — neither in the example block nor in the constraints."""
    agile_keys = {"EPIC-001", "FEAT-001", "STORY-001", "STORY-NFR-001"}
    prompt = decomposition._build_decomposition_prompt(
        "## EPIC-001: Auth\n", "", "/tmp/ws", known_req_keys=agile_keys,
    )
    assert "FR-007" not in prompt
    assert "FR-008" not in prompt
    assert "FR-NNN" not in prompt
    assert "NFR-XXX-NNN" not in prompt
    assert "US-NN-NN" not in prompt
    # And the agile vocabulary IS present.
    assert "EPIC-001" in prompt


def test_build_decomposition_augment_prompt_no_fr_leak_on_agile_workspace():
    agile_keys = {"EPIC-001", "STORY-001", "STORY-NFR-001"}
    prompt = decomposition._build_decomposition_augment_prompt(
        existing_features=[{"feature_key": "auth", "name": "Auth"}],
        existing_stories=[{
            "story_key": "STORY-001", "feature_key": "auth",
            "title": "Login", "status": "done", "acceptance_criteria": [],
        }],
        spec_requirements="## EPIC-001: Auth\n",
        spec_architecture="",
        workspace_path="/tmp/ws",
        known_req_keys=agile_keys,
    )
    assert "FR-007" not in prompt
    assert "FR-NNN" not in prompt
    assert "STORY-001" in prompt


def test_validator_error_no_longer_hardcodes_waterfall_hint():
    """The 'must cite at least one' error used to embed FR-NNN /
    NFR-XXX-NNN / US-NN-NN — wrong on agile workspaces. The full known
    set is reported by the separate 'unknown key' branch; this branch
    just needs to point at the spec."""
    with pytest.raises(ValueError) as exc_info:
        decomposition._validate_story_requirement_keys(
            "STORY-001", raw=[], known_req_keys={"EPIC-001"},
        )
    msg = str(exc_info.value)
    assert "FR-NNN" not in msg
    assert "NFR-XXX-NNN" not in msg
    assert "US-NN-NN" not in msg
    assert "docs/SPEC_REQUIREMENTS.md" in msg




# ---------------------------------------------------------------------------
# Prose-instead-of-JSON retry (lumina-testrun-20260911-1102)
#
# decomposition_node is a SINGLE-DISPATCH node, so one bad serialisation roll
# was a hard build failure at the very first node. deepseek-v4-pro in thinking
# mode emitted 33,814 chars of planning prose into ``content`` — finish=stop,
# tool_calls=0, every story and feature named correctly — and never produced
# the JSON object. The run died in two minutes having spent $0.009; a rerun on
# the same spec decomposed cleanly. regeneration_node already carries a
# block-only retry for the same model's same habit (lumina 019fd587); this is
# the decomposition-side twin.
# ---------------------------------------------------------------------------

_LUMINA_PROSE = (
    "Content model knows Python + React, wants JSON only. Need decide exact "
    "JSON.\n\nBut wait: The user asked to decompose the approved "
    "specification. Output strict JSON. So we should output JSON object "
    "only, no markdown/code fence. Need ensure all stories count and keys.\n"
)


class TestProseInsteadOfJsonRetries:

    def test_prose_then_json_recovers(self, workspace: str):
        """Prose first, then the serialise pass returns text JSON."""
        from harness.graph import set_gateway
        _write_spec(workspace)
        # Phase 2 dispatches but answers in text rather than a tool call;
        # the nudge attempt then lands the object.
        gw = _FakeGateway([_LUMINA_PROSE, "still prose", _valid_payload()])
        set_gateway(gw)
        out = asyncio.run(
            decomposition.decomposition_node(_build_state(workspace))
        )
        # The success path never sets ``decomposition_failed`` at all.
        assert not out["node_state"].get("decomposition_failed")
        assert out["node_state"]["story_count"] == 2
        assert len(gw.calls) == 3

    def test_retry_carries_a_json_only_nudge(self, workspace: str):
        """The second dispatch must actually tell the model what went
        wrong — a bare re-ask is just a re-roll."""
        from harness.graph import set_gateway
        _write_spec(workspace)
        gw = _FakeGateway([_LUMINA_PROSE, "still prose", _valid_payload()])
        set_gateway(gw)
        asyncio.run(decomposition.decomposition_node(_build_state(workspace)))
        # calls[1] is the phase-2 serialise pass; calls[2] carries the nudge.
        nudge = str(gw.calls[2]["messages"][-1].get("content", ""))
        assert "ONLY the JSON object" in nudge
        assert "no ``` code fences" in nudge
        # The original prompt is retained, not replaced — the retry must not
        # drop the spec it is meant to decompose.
        assert len(gw.calls[2]["messages"]) > len(gw.calls[0]["messages"])

    def test_empty_then_json_recovers(self, workspace: str):
        """The other half of the same failure mode: reasoning consumed the
        whole response and ``content`` came back empty."""
        from harness.graph import set_gateway
        _write_spec(workspace)
        gw = _FakeGateway(["", _valid_payload()])
        set_gateway(gw)
        out = asyncio.run(
            decomposition.decomposition_node(_build_state(workspace))
        )
        assert out["node_state"]["story_count"] == 2
        assert len(gw.calls) == 2

    def test_good_first_response_does_not_retry(self, workspace: str):
        """The retry is a fallback, not a tax on every build."""
        from harness.graph import set_gateway
        _write_spec(workspace)
        gw = _FakeGateway([_valid_payload()])
        set_gateway(gw)
        out = asyncio.run(
            decomposition.decomposition_node(_build_state(workspace))
        )
        assert out["node_state"]["story_count"] == 2
        assert len(gw.calls) == 1

    def test_retry_stops_at_two_attempts(self, workspace: str):
        """Bounded: never a third dispatch, however bad the rolls."""
        from harness.graph import set_gateway
        _write_spec(workspace)
        gw = _FakeGateway([
            _LUMINA_PROSE, _LUMINA_PROSE, _LUMINA_PROSE, _valid_payload(),
        ])
        set_gateway(gw)
        out = asyncio.run(
            decomposition.decomposition_node(_build_state(workspace))
        )
        assert out["node_state"]["decomposition_failed"] is True
        assert out["node_state"]["error"].startswith("invalid_json")
        # Two planning attempts plus one serialise pass — never a third
        # planning attempt, and never a serialise pass off the retry.
        assert len(gw.calls) == 3

    def test_last_error_is_reported_not_the_first(self, workspace: str):
        """When the two attempts fail differently, the surviving error is
        the one that actually ended the node."""
        from harness.graph import set_gateway
        _write_spec(workspace)
        gw = _FakeGateway(["", _LUMINA_PROSE])
        set_gateway(gw)
        out = asyncio.run(
            decomposition.decomposition_node(_build_state(workspace))
        )
        assert out["node_state"]["error"].startswith("invalid_json")

    def test_gateway_error_on_retry_is_reported_as_dispatch_failed(
        self, workspace: str,
    ):
        """An upstream failure during the retry must not be mislabelled as
        a parse problem."""
        from harness.graph import set_gateway

        class _FailSecond(_FakeGateway):
            async def dispatch(self, **kw):
                if len(self.calls) == 1:
                    self.calls.append(kw)
                    raise RuntimeError("upstream 503")
                return await super().dispatch(**kw)

        _write_spec(workspace)
        set_gateway(_FailSecond([_LUMINA_PROSE]))
        out = asyncio.run(
            decomposition.decomposition_node(_build_state(workspace))
        )
        assert out["node_state"]["error"].startswith("dispatch_failed")

    def test_no_stories_committed_when_both_attempts_fail(
        self, workspace: str,
    ):
        from harness.graph import set_gateway
        _write_spec(workspace)
        set_gateway(_FakeGateway([_LUMINA_PROSE, _LUMINA_PROSE]))
        asyncio.run(decomposition.decomposition_node(_build_state(workspace)))
        app = story_state.app_name_for_workspace(workspace)
        conn = story_state.open_story_db()
        try:
            assert story_state.list_stories(conn, app) == []
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# B3 — think, then serialise.
#
# The lumina failure was not bad planning. deepseek-v4-pro named every story,
# feature, dependency and scope file correctly across 33,814 chars of prose,
# then never serialised any of it. Re-planning throws that work away; phase 2
# keeps the plan and redoes only the step that failed.
#
# Phase 1  thinking ON, strict tools, tool_choice=auto.
#          strict survives thinking mode where a compelled tool_choice is a
#          400 (deepseek-v4-pro, verified live 2026-09-13).
# Phase 2  thinking OFF, tool FORCED, fed the prose from phase 1.
# Phase 3  the pre-existing JSON-only nudge, unchanged.
# ---------------------------------------------------------------------------

class TestThinkThenSerialize:

    def test_tool_call_is_read_before_content(self, workspace: str):
        """When the tool fires, real providers return EMPTY content — a node
        that parses content first would see nothing and declare failure."""
        from harness.graph import set_gateway
        _write_spec(workspace)
        gw = _FakeGateway([{"tool": json.loads(_valid_payload())}])
        set_gateway(gw)
        out = asyncio.run(
            decomposition.decomposition_node(_build_state(workspace))
        )
        assert out["node_state"]["story_count"] == 2
        assert len(gw.calls) == 1  # no retry, no serialise pass

    def test_phase_one_attaches_strict_tools_with_auto(self, workspace: str):
        from harness.graph import set_gateway
        _write_spec(workspace)
        gw = _FakeGateway([{"tool": json.loads(_valid_payload())}])
        set_gateway(gw)
        asyncio.run(decomposition.decomposition_node(_build_state(workspace)))
        call = gw.calls[0]
        tools = call["tools"]
        assert [t["name"] for t in tools] == ["submit_decomposition"]
        assert tools[0]["strict"] is True
        assert tools[0]["input_schema"]["additionalProperties"] is False
        # Forcing here would 400 on a thinking-mode planning role.
        assert call["tool_choice"] == "auto"

    def test_prose_is_serialized_rather_than_replanned(self, workspace: str):
        """The headline path: phase 1 answers in prose, phase 2 turns that
        same prose into the payload, and no third dispatch is needed."""
        from harness.graph import set_gateway
        _write_spec(workspace)
        gw = _FakeGateway([
            _LUMINA_PROSE,
            {"tool": json.loads(_valid_payload())},
        ])
        set_gateway(gw)
        out = asyncio.run(
            decomposition.decomposition_node(_build_state(workspace))
        )
        assert out["node_state"]["story_count"] == 2
        assert len(gw.calls) == 2

    def test_serialize_pass_carries_the_prose_and_forces_the_tool(
        self, workspace: str,
    ):
        from harness.graph import set_gateway
        _write_spec(workspace)
        gw = _FakeGateway([
            _LUMINA_PROSE,
            {"tool": json.loads(_valid_payload())},
        ])
        set_gateway(gw)
        asyncio.run(decomposition.decomposition_node(_build_state(workspace)))
        serialize = gw.calls[1]
        body = str(serialize["messages"][-1].get("content", ""))
        # The model's own words are handed back to it verbatim.
        assert _LUMINA_PROSE.strip()[:60] in body
        # And it is told not to re-plan.
        assert "do NOT re-plan" in body or "do not re-plan" in body.lower()
        assert serialize["tool_choice"] == "submit_decomposition"

    def test_serialize_pass_runs_with_thinking_off(self, workspace: str):
        """Forcing a tool is a 400 in thinking mode on the model this was
        built for, and the reasoning already happened in phase 1."""
        from harness.graph import set_gateway
        _write_spec(workspace)
        gw = _FakeGateway([
            _LUMINA_PROSE,
            {"tool": json.loads(_valid_payload())},
        ])
        set_gateway(gw)
        asyncio.run(decomposition.decomposition_node(_build_state(workspace)))
        assert gw.calls[1]["thinking_override"] is False

    def test_reasoning_content_is_used_when_content_is_empty(
        self, workspace: str,
    ):
        """The other shape of the same failure: the whole answer went to the
        reasoning channel. That is still a plan worth serialising."""
        from harness.graph import set_gateway
        _write_spec(workspace)
        gw = _FakeGateway([
            {"content": "", "reasoning_content": _LUMINA_PROSE},
            {"tool": json.loads(_valid_payload())},
        ])
        set_gateway(gw)
        out = asyncio.run(
            decomposition.decomposition_node(_build_state(workspace))
        )
        assert out["node_state"]["story_count"] == 2
        assert len(gw.calls) == 2

    def test_no_serialize_pass_when_there_is_nothing_to_serialize(
        self, workspace: str,
    ):
        """An empty response carries no plan — spending a dispatch on it
        would be pure waste."""
        from harness.graph import set_gateway
        _write_spec(workspace)
        gw = _FakeGateway(["", ""])
        set_gateway(gw)
        asyncio.run(decomposition.decomposition_node(_build_state(workspace)))
        assert len(gw.calls) == 2

    def test_serialize_failure_falls_through_to_the_nudge(
        self, workspace: str,
    ):
        """Phase 2 is an optimisation, not a dependency — if it throws, the
        pre-existing phase 3 still runs."""
        from harness.graph import set_gateway
        _write_spec(workspace)

        class _FailSerialize(_FakeGateway):
            async def dispatch(self, **kw):
                if len(self.calls) == 1:
                    self.calls.append(kw)
                    raise RuntimeError("serialise upstream 503")
                return await super().dispatch(**kw)

        gw = _FailSerialize([_LUMINA_PROSE, _valid_payload()])
        set_gateway(gw)
        out = asyncio.run(
            decomposition.decomposition_node(_build_state(workspace))
        )
        assert out["node_state"]["story_count"] == 2

    def test_wrong_tool_name_is_ignored(self, workspace: str):
        """A call to some other tool is not our payload."""
        from harness.graph import set_gateway
        _write_spec(workspace)
        gw = _FakeGateway([
            {"content": "", "tool_calls": [
                {"name": "read_file", "input": {"path": "x"}, "id": "1"},
            ]},
            _valid_payload(),
        ])
        set_gateway(gw)
        out = asyncio.run(
            decomposition.decomposition_node(_build_state(workspace))
        )
        assert out["node_state"]["story_count"] == 2

    def test_non_dict_tool_input_is_ignored(self, workspace: str):
        """Tool input arrives from a model; it is not trusted to be a dict."""
        from harness.graph import set_gateway
        _write_spec(workspace)
        gw = _FakeGateway([
            {"content": "", "tool_calls": [
                {"name": "submit_decomposition", "input": "not a dict", "id": "1"},
            ]},
            _valid_payload(),
        ])
        set_gateway(gw)
        out = asyncio.run(
            decomposition.decomposition_node(_build_state(workspace))
        )
        assert out["node_state"]["story_count"] == 2
