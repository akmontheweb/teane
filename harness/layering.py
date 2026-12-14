"""The layers of a specification, and what follows from them (ADR-0019).

An application is built from the bottom up. What every other part needs comes
first, then what other programs call, then what people use:

``foundation``
    The database interface and its models, configuration, errors, logging and
    tracing, the clock, shared client plumbing. Nothing is built on top of an
    unwritten foundation.
``interface``
    What other programs call: HTTP endpoints, commands, library functions,
    import and export. It owns the full behaviour of what it exposes.
``experience``
    What people see and do: screens and their interaction. It uses the
    interface and the foundation and does not restate their rules.

A product has the layers its notes call for: a service without a screen has no
experience layer, a page that only keeps data in the browser has no interface
layer. Only the order is fixed.

The requirements declare the foundation as an epic of its own
(``**Layer:** foundation``); the product's outcome epics carry no layer and each
of their features declares one (``**Layer:** interface`` or ``experience``). A
story takes its feature's layer. An experience story lists the stories it uses
(``**Uses:** STORY-008``, or ``none``). The reconciler stores features sorted by
layer (:func:`sort_features`) and writes the dependencies :func:`dependencies`
gives, so a story waits for the layers below it whatever order the text is in.

Everything here is a pure function of the document, so a finding is certain and
a rewrite that fixes it can be checked.
"""

from __future__ import annotations

import ast
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from harness import story_state

logger = logging.getLogger(__name__)

FOUNDATION, INTERFACE, EXPERIENCE = "foundation", "interface", "experience"
LAYERS = (FOUNDATION, INTERFACE, EXPERIENCE)
RANK = {name: i for i, name in enumerate(LAYERS)}

REPORT_PATH = os.path.join("docs", "LAYERING_CHECK.md")

#: Starts the one finding of a document that declares no layers.
NO_LAYERS_PREFIX = "The requirements declare no layers"

#: The rationale recorded for a foundation criterion, which has no acceptance test.
FOUNDATION_COVERED = "foundation: covered by unit tests"

_ALIASES = {
    "foundations": FOUNDATION, "platform": FOUNDATION,
    "interfaces": INTERFACE, "api": INTERFACE, "apis": INTERFACE,
    "experiences": EXPERIENCE, "ui": EXPERIENCE, "consumer": EXPERIENCE,
    "consumers": EXPERIENCE,
}

_EPIC_RE = re.compile(
    r"^#{1,3}[ \t]+(?:[\d.]+[ \t]+)?(?:Epic:[ \t]+)?(EPIC-\d+)[ \t]*[–—\-][ \t]*(.+?)[ \t]*$",
    re.M)
_FEAT_RE = re.compile(
    r"^#{2,6}[ \t]+(?:[\d.]+[ \t]+)?(?:Feature:[ \t]+)?(FEAT-\d+)[ \t]*[–—\-][ \t]*(.+?)[ \t]*$",
    re.M)
_ANY_HEADING_RE = re.compile(r"^(#{1,6})[ \t]", re.M)
_LAYER_LINE_RE = re.compile(
    r"^[ \t>]*(?:[-*][ \t]+)?\*\*Layer(?::\*\*|\*\*:)[ \t*_`\[(]*([A-Za-z]+)", re.M)
# The keys may follow on the same line or in a list under it.
_USES_LINE_RE = re.compile(
    r"^[ \t>]*(?:[-*][ \t]+)?\*\*Uses(?::\*\*|\*\*:)(.*(?:\n[ \t>]*[-*][ \t]+(?!\*\*).*)*)", re.M)
_PARENT_EPIC_RE = re.compile(r"\*\*Parent epic:\*\*[ \t]*(EPIC-\d+)", re.I)
_PARENT_FEAT_RE = re.compile(r"\*\*Parent feature:\*\*[ \t]*(FEAT-\d+)", re.I)
# One contract on the line, or several under it: a bulleted or numbered list
# (blank lines allowed) or indented lines, up to the next ``**Field:**``.
_CONTRACT_RE = re.compile(
    r"\*\*Contracts?(?::\*\*|\*\*:)(.*(?:"
    r"\n(?:[ \t>]*\n)*[ \t>]*(?:[-*+]|\d+[.)])[ \t]+(?!\*\*|\[[ xX]\]).*"
    r"|\n[ \t]+(?![-*+][ \t]|\*\*)\S.*)*)")
_STORY_KEY_RE = re.compile(r"STORY-[\w-]+")
_ENDPOINT_RE = re.compile(
    r"\b(GET|POST|PUT|PATCH|DELETE)[ \t]+`?(/[^\s`'\"?,;:)]*)")
# A story's server functions (written as calls, ``a.b(`` included), and where it
# says they live.
_PLACEMENT_RE = re.compile(r"\*\*Module placement(?::\*\*|\*\*:)(.+)")
_CLIENT_PATH_RE = re.compile(r"^(?:client|frontend)/|\.(?:tsx|jsx|vue|svelte)$")
_CALL_RE = re.compile(r"(?<!\w)([A-Za-z_]\w{3,})\(")
_GHERKIN_RE = re.compile(r"```gherkin\s*\n(.+?)\n```", re.S)
_HTTP_ASSERT_RE = re.compile(
    r"\bresponse status\b|\bstatus code\b|\bhttp (?:status|[1-5]\d\d)\b", re.I)
_LOGGING_RE = re.compile(
    r"\b(logging|logs?|tracing|traces?|request[ -]id|observability)\b", re.I)


@dataclass
class Node:
    """An epic or a feature."""
    key: str
    title: str
    start: int
    declared: Optional[str] = None       # the layer written on it
    layer: Optional[str] = None          # declared, else the parent epic's
    parent: Optional[str] = None


@dataclass
class Story:
    key: str
    title: str
    feature: Optional[str]
    declared: Optional[str]
    layer: Optional[str]
    uses: Optional[list[str]]            # None: no line; []: ``none``
    contracts: list[tuple[str, str]]     # endpoints its Implementation Note owns
    steps: list[tuple[str, str]]         # endpoints its criteria send a request to
    asserts_http: bool
    text: str


@dataclass
class Structure:
    epics: list[Node] = field(default_factory=list)
    features: list[Node] = field(default_factory=list)
    stories: list[Story] = field(default_factory=list)

    @property
    def layered(self) -> bool:
        return any(n.declared for n in (*self.epics, *self.features)) or any(
            s.declared for s in self.stories)

    def layers_present(self) -> set[str]:
        return {s.layer for s in self.stories if s.layer}


def _layer_word(word: str) -> Optional[str]:
    low = (word or "").strip().lower()
    low = _ALIASES.get(low, low)
    if low in RANK:
        return low
    return low[:-1] if low.endswith("s") and low[:-1] in RANK else None


def _endpoints(text: str) -> list[tuple[str, str]]:
    from harness import api_contract

    return [(m.group(1), api_contract._shape(m.group(2)))
            for m in _ENDPOINT_RE.finditer(text)]


def parse(text: str) -> Structure:
    """The epics, features and stories of an agile requirements document, with
    each one's layer, in document order. Headings inside a code block are not
    headings."""
    from harness import spec_criteria
    from harness.spec_reconciler import _KEY_HYPHEN_TO_ASCII, story_spans

    original = text or ""
    text = original.translate(_KEY_HYPHEN_TO_ASCII)
    fences = spec_criteria.fenced_blocks(text)

    def real(match: "re.Match[str]") -> bool:
        return not spec_criteria.in_fence(fences, match.start())

    headings = [m.start() for m in _ANY_HEADING_RE.finditer(text) if real(m)]

    def own(start: int) -> str:
        """The lines of a heading up to the next heading."""
        line_end = text.find("\n", start)
        line_end = len(text) if line_end < 0 else line_end
        later = [h for h in headings if h > start]
        return text[line_end:min(later) if later else len(text)]

    out = Structure()
    for m in filter(real, _EPIC_RE.finditer(text)):
        found = _LAYER_LINE_RE.search(own(m.start()))
        declared = _layer_word(found.group(1)) if found else None
        out.epics.append(Node(m.group(1), m.group(2), m.start(), declared, declared))
    epic_by_key = {e.key: e for e in out.epics}
    for m in filter(real, _FEAT_RE.finditer(text)):
        body = own(m.start())
        found = _LAYER_LINE_RE.search(body)
        declared = _layer_word(found.group(1)) if found else None
        parent = _PARENT_EPIC_RE.search(body)
        parent_key = parent.group(1) if parent else None
        if parent_key is None:
            before = [e for e in out.epics if e.start < m.start()]
            parent_key = before[-1].key if before else None
        inherited = epic_by_key[parent_key].layer if parent_key in epic_by_key else None
        out.features.append(Node(
            m.group(1), m.group(2), m.start(), declared, declared or inherited,
            parent_key))
    feature_by_key = {f.key: f for f in out.features}
    for key, title, start, end in story_spans(original):
        body = text[start:end]
        found = _LAYER_LINE_RE.search(body)
        declared = _layer_word(found.group(1)) if found else None
        parent = _PARENT_FEAT_RE.search(body)
        feature = parent.group(1) if parent else None
        inherited = feature_by_key[feature].layer if feature in feature_by_key else None
        uses_line = _USES_LINE_RE.search(body)
        uses: Optional[list[str]] = None
        if uses_line:
            uses = [story_state._canon(k) for k in _STORY_KEY_RE.findall(uses_line.group(1))]
        gherkin = "\n".join(_GHERKIN_RE.findall(body))
        out.stories.append(Story(
            key=story_state._canon(key), title=title, feature=feature,
            declared=declared, layer=declared or inherited, uses=uses,
            contracts=[e for line in _CONTRACT_RE.findall(body) for e in _endpoints(line)],
            steps=_endpoints(gherkin),
            asserts_http=bool(_HTTP_ASSERT_RE.search(gherkin)),
            text=body))
    return out


# ---------------------------------------------------------------------------
# What is wrong with a document
# ---------------------------------------------------------------------------


def _client_code(story: Story) -> bool:
    """Does the story place all it writes in the screens' own client?"""
    paths = [p for line in _PLACEMENT_RE.findall(story.text)
             for p in re.findall(r"`([^`\s]+/[^`\s]*)`", line)]
    return bool(paths) and all(_CLIENT_PATH_RE.search(p) for p in paths)


def _named(text: str) -> list[str]:
    """The functions ``text`` defines: the names it writes as calls."""
    return list(dict.fromkeys(_CALL_RE.findall(text)))


def _refers(line: str, name: str) -> bool:
    """Does ``line`` name the function ``name``? A name with an underscore is
    an identifier wherever it stands; a plain word must be written as a call or
    in backticks."""
    escaped = re.escape(name)
    pattern = (rf"\b{escaped}\b" if "_" in name
               else rf"(?<!\w){escaped}\(|`{escaped}`")
    return re.search(pattern, line) is not None


def unreachable(s: Structure) -> list[str]:
    """Screens that need a server function no endpoint exposes (lumina run
    01a26e0c: the import/export buttons and the leap-day setting called Python
    functions, and the only endpoints were the notes' six). ``[]`` for an
    application with no endpoints: there the screens and the functions run in
    one process.

    A server function is one named in the Contract of a lower-layer story that
    writes no endpoint and does not place its code in the client. An endpoint
    exposes it when the story owning the endpoint names it. A screen needs it
    when its own Contract names it, or when it uses an interface story none of
    whose functions is exposed."""
    lower = [st for st in s.stories if st.layer in (FOUNDATION, INTERFACE)]
    serving = [st for st in lower if st.contracts]
    if not serving:
        return []
    served = "\n".join(st.text for st in serving)
    owner: dict[str, str] = {}
    functions: dict[str, list[str]] = {}
    for st in lower:
        if st.contracts or _client_code(st):
            continue
        for line in _CONTRACT_RE.findall(st.text):
            for name in _named(line):
                owner.setdefault(name, st.key)
                functions.setdefault(st.key, []).append(name)
    exposed = {n for n in owner if re.search(rf"\b{re.escape(n)}\b", served)}
    interface = {st.key for st in lower if st.layer == INTERFACE}
    out: list[str] = []
    for st in s.stories:
        if st.layer != EXPERIENCE:
            continue
        # Its own calls are what its Contract names: prose may mention a
        # function that runs behind an endpoint.
        needed = [n for line in _CONTRACT_RE.findall(st.text) for n in owner
                  if n not in exposed and _refers(line, n)]
        for used in st.uses or []:
            names = functions.get(used, [])
            if used in interface and names and not exposed.intersection(names):
                needed += names
        if not needed:
            continue
        shown = ", ".join(f"`{n}` ({owner[n]})" for n in dict.fromkeys(needed))
        out.append(
            f"{st.key} (experience) needs {shown}, which no endpoint exposes: a "
            "screen reaches the server only through an endpoint. Add the "
            "endpoint it needs, in its simplest form, as the Contract of an "
            "interface story that also names that function, add that story to "
            f"{st.key}'s `**Uses:**`, and record it as an `ASM-NNN` assumption, "
            "correcting any assumption that says no endpoint is added. If that "
            "code runs in the screen's own client, give its story a `client/` "
            "Module placement instead.")
    return out


def divergences(text: str) -> list[str]:
    """What the requirements get wrong about their own layering, as sentences
    a rewrite can act on; ``[]`` when the structure is sound."""
    s = parse(text)
    if not s.stories:
        return []
    if not s.layered:
        return [
            NO_LAYERS_PREFIX + ". Put the foundation in an epic "
            "of its own with `**Layer:** foundation`, listed first, and give "
            "each feature of the other epics a `**Layer:** interface` or "
            "`**Layer:** experience` line (interface features first), and each "
            "experience story a `**Uses:**` line."]
    out: list[str] = []
    epics = {e.key: e for e in s.epics}
    for f in s.features:
        if f.layer is None:
            out.append(f"{f.key} declares no layer (foundation, interface or experience).")
            continue
        parent = epics.get(f.parent or "")
        in_foundation = bool(parent and parent.layer == FOUNDATION)
        if in_foundation and f.layer != FOUNDATION:
            out.append(
                f"{f.key} is {f.layer} but sits in the foundation epic "
                f"{parent.key if parent else ''}: move it to an outcome epic.")
        elif not in_foundation and f.layer == FOUNDATION and parent is not None:
            out.append(
                f"{f.key} is foundation but sits in {parent.key}: the "
                "foundation is one epic of its own.")
    foundation_epics = [e for e in s.epics if e.layer == FOUNDATION]
    if foundation_epics and s.epics and s.epics[0].key != foundation_epics[0].key:
        out.append(
            f"The foundation epic {foundation_epics[0].key} comes after "
            f"{s.epics[0].key}: list it first.")
    by_epic: dict[Optional[str], list[Node]] = {}
    for f in s.features:
        by_epic.setdefault(f.parent, []).append(f)
    for parent_key, group in by_epic.items():
        highest: Optional[Node] = None
        for f in group:
            if f.layer is None:
                continue
            if highest is not None and RANK[f.layer] < RANK[highest.layer or FOUNDATION]:
                out.append(
                    f"{f.key} ({f.layer}) comes after {highest.key} "
                    f"({highest.layer}) in {parent_key}: list interface "
                    "features before experience features.")
            elif highest is None or RANK[f.layer] > RANK[highest.layer or FOUNDATION]:
                highest = f
    features = {f.key: f for f in s.features}
    for st in s.stories:
        if st.feature is None or st.feature not in features:
            out.append(
                f"{st.key} has no `**Parent feature:**` naming a feature: every "
                "story, enabler stories included, belongs to one.")
        elif st.declared and features[st.feature].layer and st.declared != features[st.feature].layer:
            out.append(
                f"{st.key} is {st.declared} but its feature {st.feature} is "
                f"{features[st.feature].layer}.")
    present = s.layers_present()
    owners: dict[tuple[str, str], list[str]] = {}
    for st in s.stories:
        if st.layer == EXPERIENCE:
            if st.contracts:
                method, shape = st.contracts[0]
                out.append(
                    f"{st.key} (experience) writes the contract of {method} "
                    f"{shape}: the endpoint belongs to the interface story that "
                    "owns it; this story names what the person sees and does.")
            elif st.steps or st.asserts_http:
                shown = (f"{st.steps[0][0]} {st.steps[0][1]}" if st.steps
                         else "an HTTP status")
                out.append(
                    f"{st.key} (experience) has criteria that send a request to "
                    f"or assert {shown}: HTTP behaviour belongs to the interface "
                    "story; write what the person sees instead.")
            if INTERFACE in present and st.uses is None:
                out.append(
                    f"{st.key} (experience) has no `**Uses:**` line: name the "
                    "interface or foundation stories it builds on, or write "
                    "`**Uses:** none`.")
        else:
            for ep in st.contracts:
                owners.setdefault(ep, []).append(st.key)
    for (method, shape), keys in owners.items():
        if len(set(keys)) > 1:
            out.append(
                f"{method} {shape} is the contract of {', '.join(sorted(set(keys)))}: "
                "an endpoint has one owner; keep it in one story and let the "
                "others refer to it.")
    known = {st.key: st for st in s.stories}
    for st in s.stories:
        for used in st.uses or []:
            target = known.get(used)
            if target is None:
                out.append(f"{st.key} uses {used}, which is not a story.")
            elif (st.layer and target.layer
                  and RANK[target.layer] >= RANK[st.layer]):
                out.append(
                    f"{st.key} ({st.layer}) uses {used} ({target.layer}): a "
                    "story builds only on a lower layer.")
    out += unreachable(s)
    serves = bool(owners) or any(
        st.steps for st in s.stories if st.layer in (FOUNDATION, INTERFACE))
    if serves and not any(
            st.layer == FOUNDATION and _LOGGING_RE.search(st.title) for st in s.stories):
        out.append(
            "The application has endpoints but no foundation story for logging "
            "and tracing (structured logs that carry a request id, and the id "
            "in a response header): add one enabler story to the foundation "
            "epic and record it as an assumption, as it is the harness's "
            "standard, not a product requirement.")
    return out


def unusable(text: str) -> list[str]:
    """Why the layers cannot be built from, or ``[]``: a feature or story with
    no layer after inheritance, or no layer declared at all in a document that
    has stories. Dependencies cannot be written for these, so the run stops."""
    s = parse(text)
    if not s.stories:
        return []
    if not s.layered:
        return ["the requirements declare no layer at all"]
    out = [f"{f.key} has no layer" for f in s.features if f.layer is None]
    out += [f"{st.key} has no layer" for st in s.stories if st.layer is None]
    return out


# ---------------------------------------------------------------------------
# Order and what a story waits for
# ---------------------------------------------------------------------------


def story_layers(text: str) -> dict[str, str]:
    """``{story key: layer}`` for each story whose layer is known."""
    return {st.key: st.layer for st in parse(text).stories if st.layer}


def feature_layers(text: str) -> dict[str, str]:
    """``{feature key: layer}`` for each feature whose layer is known."""
    return {f.key: f.layer for f in parse(text).features if f.layer}


def sort_features(features: list[dict[str, Any]], layers: dict[str, str]) -> list[dict[str, Any]]:
    """``features`` (each with ``feature_key``) sorted by layer, keeping their
    order within a layer; a feature with no known layer sorts last."""
    return sorted(
        features,
        key=lambda f: RANK.get(layers.get(str(f.get("feature_key"))) or "", len(LAYERS)))


def dependencies(text: str) -> dict[str, list[str]]:
    """The dependencies the layers imply, ``{story key: [stories it waits for]}``.

    An interface story waits for every foundation story. An experience story
    waits for the stories it ``Uses`` and for the foundation; one with no
    ``Uses`` line waits for the whole interface layer. Only downward edges are
    written, so they cannot make a cycle. ``{}`` for a document that declares no
    layers."""
    s = parse(text)
    if not s.layered:
        return {}
    by_layer: dict[str, list[str]] = {name: [] for name in LAYERS}
    for st in s.stories:
        if st.layer:
            by_layer[st.layer].append(st.key)
    known = {x.key: x for x in s.stories}
    out: dict[str, list[str]] = {}
    for st in s.stories:
        if st.layer in (None, FOUNDATION):
            continue
        deps = list(by_layer[FOUNDATION])
        if st.layer == EXPERIENCE:
            if st.uses is None:
                deps += by_layer[INTERFACE]
            else:
                deps += [u for u in st.uses
                         if u in known and known[u].layer
                         and RANK[known[u].layer or FOUNDATION] < RANK[EXPERIENCE]]
        out[st.key] = [d for d in dict.fromkeys(deps) if d != st.key]
    return out


def points_up(dep: str, own: str, layers: dict[str, str]) -> bool:
    """Would ``own`` waiting for ``dep`` point from a lower layer up to a higher one?"""
    a, b = layers.get(own), layers.get(dep)
    return bool(a and b and RANK[b] > RANK[a])


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

_TEST_PATH_RE = re.compile(
    r"(^|/)(tests?|__tests__)/|(^|/)test_[^/]+$|_test\.py$|\.(test|spec)\.[jt]sx?$|(^|/)conftest\.py$")
_HARNESS_OR_BUILD_RE = re.compile(
    r"(^|/)(package(-lock)?\.json|tsconfig[^/]*\.json|vite\.config\.[jt]s|vite-env\.d\.ts|"
    r"tailwind\.config\.[jt]s|postcss\.config\.[jt]s|requirements[^/]*\.txt|pytest\.ini|"
    r"alembic\.ini|Makefile|README\.md|\.gitignore|gitignore|index\.html|index\.css|"
    r"main\.tsx|\.gitkeep|__init__\.py)$")
_FOUNDATION_SEGMENTS = {
    "models", "model", "repositories", "repository", "db", "database", "core",
    "migrations", "storage", "lib", "utils", "types"}
_FOUNDATION_STEMS = {
    "config", "db", "database", "errors", "exceptions", "logging", "logger",
    "tracing", "observability", "clock", "base", "types", "env", "models",
    "model", "repositories", "repository"}
_INTERFACE_STEMS = {
    "schemas", "services", "routes", "routers", "api", "cli", "commands",
    "handlers", "controllers", "endpoints"}
_INTERFACE_SEGMENTS = {
    "api", "routes", "routers", "controllers", "handlers", "endpoints", "cli",
    "commands", "schemas", "services", "interfaces"}
_EXPERIENCE_SEGMENTS = {
    "components", "pages", "views", "screens", "ui", "templates", "layouts",
    "hooks", "store", "stores", "context", "contexts"}


def layer_of_path(path: str) -> Optional[str]:
    """The layer a source file belongs to by where it sits, or ``None`` for a
    test, a build or configuration file, or a path no rule names."""
    p = (path or "").replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    if not p or _TEST_PATH_RE.search(p) or _HARNESS_OR_BUILD_RE.search(p):
        return None
    parts = p.split("/")
    segments, stem = set(parts[:-1]), os.path.splitext(parts[-1])[0]
    if segments & _EXPERIENCE_SEGMENTS or p.endswith("/App.tsx") or p == "App.tsx":
        return EXPERIENCE
    if parts[0] in ("client", "src", "frontend", "web") and "api" in segments:
        return FOUNDATION   # the client's API module and types
    if stem in _FOUNDATION_STEMS:
        return FOUNDATION   # errors.py belongs to the foundation wherever it sits
    if segments & _INTERFACE_SEGMENTS:
        return INTERFACE
    if segments & _FOUNDATION_SEGMENTS:
        return FOUNDATION
    return INTERFACE if stem in _INTERFACE_STEMS else None


_KINDS = (
    (re.compile(r"(^|/)(db|database|models?|repositor\w*|migrations?|alembic|storage|store)\b|/models/|/repositories/"),
     ("persist", "database", "storage", "table", "record", "relational", "schema", "data")),
    (re.compile(r"(logging|logger|tracing|observab)"),
     ("log", "trac", "observab", "request id")),
    (re.compile(r"(errors?|exceptions?)\b"), ("error", "exception", "fail")),
    (re.compile(r"(config|settings)"), ("config", "setting", "environment")),
    (re.compile(r"(clock|time|date)"), ("clock", "time", "timezone", "date")),
    (re.compile(r"(^|/)client/src/(api|lib|types)"), ("client", "api", "type")),
)


def scope_additions(
    stories: list[dict[str, Any]], layers: dict[str, str], inventory: Iterable[str],
) -> dict[str, list[str]]:
    """Files of the architecture that no story names, given to the story that
    owns them: ``{story key: [files]}``.

    A foundation file goes to the foundation story whose words fit what the
    file is for (a database module to the persistence story), else to the first
    foundation story, so the foundation has an owner. An interface or experience
    file goes to a story of its layer that shares a domain word with it, and is
    left alone when none does. ``stories`` carry ``story_key``, ``title``,
    ``description``, ``acceptance_criteria`` and ``scope_files``."""
    from harness.decomposition import (
        _context_tokens, _domain_tokens_match, _scope_path_tokens)

    owned = {p for s in stories for p in (s.get("scope_files") or [])}
    by_layer: dict[str, list[dict[str, Any]]] = {name: [] for name in LAYERS}
    for s in stories:
        layer = layers.get(story_state._canon(str(s.get("story_key") or "")))
        if layer:
            by_layer[layer].append(s)

    def words(s: dict[str, Any]) -> str:
        return " ".join([str(s.get("title") or ""), str(s.get("description") or ""),
                         *[str(a) for a in s.get("acceptance_criteria") or []]]).lower()

    out: dict[str, list[str]] = {}
    for path in inventory:
        layer = layer_of_path(path)
        if layer is None or path in owned or not by_layer[layer]:
            continue
        candidates = by_layer[layer]
        chosen: Optional[dict[str, Any]] = None
        if layer == FOUNDATION:
            kind_words: tuple[str, ...] = ()
            for pattern, hints in _KINDS:
                if pattern.search(path.lower()):
                    kind_words = hints
                    break
            scored = [(sum(w in words(s) for w in kind_words), -i, s)
                      for i, s in enumerate(candidates)]
            best = max(scored, key=lambda t: (t[0], t[1]))
            chosen = best[2] if best[0] > 0 else candidates[0]
        else:
            tokens = _scope_path_tokens(path)
            for s in candidates:
                ctx = _context_tokens(s.get("title"), s.get("description"),
                                      s.get("acceptance_criteria"))
                if _domain_tokens_match(tokens, ctx):
                    chosen = s
                    break
        if chosen is not None:
            out.setdefault(story_state._canon(str(chosen["story_key"])), []).append(path)
            owned.add(path)
    return out


# ---------------------------------------------------------------------------
# What a story is told about the layers
# ---------------------------------------------------------------------------

_BUILD_NOTE = {
    FOUNDATION: (
        "This story is in the FOUNDATION layer. Nothing is built on it yet; "
        "every later story imports what you write, under the names the "
        "architecture gives. Build each component whole and plainly: a database "
        "interface with its session and models, configuration, one error type "
        "and its handlers, logging that carries a request id, the clock. Put a "
        "thing in the one module the architecture names for it."),
    INTERFACE: (
        "This story is in the INTERFACE layer. The foundation is built and "
        "tested (see 'Already built'). Use its database session, models, "
        "repositories, errors, logging and clock as they are. Do not write a "
        "second session factory, error type, logger or model. If you need "
        "something the foundation lacks, edit that file (REPLACE_BLOCK or an "
        "insert) and keep what it already does."),
    EXPERIENCE: (
        "This story is in the EXPERIENCE layer. The foundation and the "
        "interface are built and verified (see 'Already built'). Call the "
        "endpoints exactly as the API contract gives them, through the client "
        "that exists; reuse its types, helpers and components. Do not repeat "
        "validation or business rules the interface already enforces: show "
        "what it returns. If you need something the layers below lack, edit "
        "that file and keep what it already does."),
}

_UNIT_NOTE = {
    FOUNDATION: (
        "LAYER: foundation. Write unit tests for the foundation's own files, "
        "run in the process with no browser and no HTTP: the tables and "
        "columns the data model gives, a repository round trip, the error "
        "type's shape, a log line carrying the request id, the clock. Nothing "
        "above the foundation exists to test."),
    INTERFACE: (
        "LAYER: interface. Write unit tests for the files of THIS story's "
        "layer (services, schemas, route handlers, commands). The foundation "
        "beneath is built and tested: use its session, models, errors and "
        "clock as they are and do not test them again."),
    EXPERIENCE: (
        "LAYER: experience. Write unit tests for this story's components, "
        "hooks and helpers. The interface and the foundation are built and "
        "verified: stand in for the client's calls and do not restate the "
        "interface's rules."),
}

#: What the acceptance scenarios of a story are told about its layer. The
#: foundation has none: its criteria are covered by unit tests (ADR-0019).
_ACCEPTANCE_NOTE = {
    INTERFACE: (
        "LAYER: interface. Test through the interface's own surface (HTTP "
        "requests, commands, function calls) against the contract: statuses, "
        "response shapes, error codes, validation. The foundation beneath is "
        "built: use it to arrange data and do not test it again. No screen, "
        "no browser."),
    EXPERIENCE: (
        "LAYER: experience. Test what a person sees and does in the browser. "
        "The interface is built and verified: arrange its data through it and "
        "assert on the page. Do not assert HTTP statuses, error codes or "
        "validation rules; the interface's tests own those."),
}


def instruction() -> str:
    """What the requirements writer is told about layers: the section of the
    requirements skill, so a rewrite for the layering reads what the first
    writing read. ``""`` when the skill cannot be read."""
    path = os.path.join(os.path.dirname(__file__), "skills", "docgen", "requirements_doc.md")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return ""
    start = text.find("### Layers")
    end = text.find("\n### ", start + 1) if start >= 0 else -1
    if start < 0:
        return ""
    gate_at = text.find("### Gate 10")
    gate_end = text.find("\n## ", gate_at + 1) if gate_at >= 0 else -1
    gate_text = text[gate_at:gate_end if gate_end > 0 else len(text)].strip() if gate_at >= 0 else ""
    return (text[start:end if end > 0 else len(text)].strip()
            + ("\n\n" + gate_text if gate_text else ""))


def build_note(layer: Optional[str]) -> str:
    return _BUILD_NOTE.get(layer or "", "")


def unit_note(layer: Optional[str]) -> str:
    return _UNIT_NOTE.get(layer or "", "")


def acceptance_note(layer: Optional[str]) -> str:
    return _ACCEPTANCE_NOTE.get(layer or "", "")


_LAYER_CACHE: dict[str, tuple[tuple[int, int], dict[str, str]]] = {}


def layer_of_story(workspace: str, story_key: str) -> Optional[str]:
    """The layer the workspace's requirements give a story, or ``None``."""
    path = os.path.join(workspace or "", "docs", "SPEC_REQUIREMENTS.md")
    try:
        info = os.stat(path)
        stamp = (info.st_mtime_ns, info.st_size)
    except OSError:
        return None
    cached = _LAYER_CACHE.get(path)
    if cached is None or cached[0] != stamp:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                layers = story_layers(fh.read())
        except OSError:
            return None
        _LAYER_CACHE[path] = (stamp, layers)
        cached = _LAYER_CACHE[path]
    return cached[1].get(story_state._canon(story_key))


_SKIP_DIRS = {
    ".git", ".teane", "node_modules", "venv", ".venv", "__pycache__", "dist",
    "build", "docs", "product_spec", "coverage", "alembic"}
_SOURCE_EXT = (".py", ".ts", ".tsx", ".js", ".jsx")
_TS_EXPORT_RE = re.compile(
    r"^export[ \t]+(?:default[ \t]+)?(?:async[ \t]+)?(?:function|const|class|interface|type|enum)[ \t]+(\w+)",
    re.M)


def _python_outline(source: str) -> list[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    out: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            args = ", ".join(a.arg for a in node.args.args)
            out.append(f"def {node.name}({args})")
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            methods = [n.name for n in node.body
                       if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                       and not n.name.startswith("_")]
            out.append(f"class {node.name}" + (f": {', '.join(methods[:8])}" if methods else ""))
    return out


def built_outline(workspace: str, max_chars: int) -> str:
    """What the workspace's source already holds, by layer: each file with the
    names it defines, in at most ``max_chars`` characters. ``""`` when there
    is nothing yet or ``max_chars`` is 0. Files the harness wrote as a
    placeholder are not listed (:func:`harness.app_shell.scaffold`)."""
    if max_chars <= 0 or not workspace or not os.path.isdir(workspace):
        return ""
    from harness import app_shell

    rows: dict[str, list[str]] = {name: [] for name in LAYERS}
    for root, dirs, files in os.walk(workspace):
        dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS and not d.startswith("."))
        for name in sorted(files):
            if not name.endswith(_SOURCE_EXT):
                continue
            rel = os.path.relpath(os.path.join(root, name), workspace).replace(os.sep, "/")
            layer = layer_of_path(rel)
            if layer is None or app_shell.scaffold(workspace, rel):
                continue
            try:
                with open(os.path.join(workspace, rel), "r", encoding="utf-8",
                          errors="replace") as fh:
                    source = fh.read()
            except OSError:
                continue
            names = (_python_outline(source) if rel.endswith(".py")
                     else _TS_EXPORT_RE.findall(source))
            rows[layer].append(f"- {rel}" + (f": {'; '.join(names[:12])}" if names else ""))
    parts: list[str] = []
    used = 0
    for layer in LAYERS:
        if not rows[layer]:
            continue
        block = f"{layer}:\n" + "\n".join(rows[layer])
        if used + len(block) > max_chars:
            block = (block[:max(0, max_chars - used)].rsplit("\n", 1)[0]
                     + "\n- … (more files; read them before creating one)")
        parts.append(block)
        used += len(block)
        if used >= max_chars:
            break
    return "\n".join(parts)


def already_built_block(workspace: str, layer: Optional[str], max_chars: int) -> str:
    """The text a story is given about what exists, or ``""`` when nothing is
    built or the story has no layer."""
    if layer is None:
        return ""
    listing = built_outline(workspace, max_chars)
    if not listing:
        return ""
    return (
        "Already built (earlier stories wrote these files; the names they "
        "define are listed). Before you create a file, look here: when a file "
        "does the job, edit it (REPLACE_BLOCK or an insert) and keep what it "
        "already does; create a new file only for something nothing here "
        "covers. Never write a second copy of a function, class or constant "
        "that is listed.\n" + listing)


def check(workspace: str, *, generated: bool) -> list[str]:
    """The last look at the requirements before the stories are planned:
    leaves what is still wrong in ``docs/LAYERING_CHECK.md`` (:func:`write_report`)
    and returns why the run cannot go on, or ``[]``.

    The run stops when a feature or story has no layer, and when a document
    this run generated declares none. A document made before layers existed
    (``generated`` false, no layer written anywhere) is built as it always was.
    Everything else that is wrong is reported and the build continues."""
    path = os.path.join(workspace or "", "docs", "SPEC_REQUIREMENTS.md")
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return []
    structure = parse(text)
    if not structure.stories:
        write_report(workspace, [])
        return []
    if not structure.layered and not generated:
        write_report(workspace, [])
        return []
    write_report(workspace, divergences(text))
    return unusable(text)


def progress(workspace: str) -> list[tuple[str, str, int, int]]:
    """``[(layer, completed|partial|not started, stories done, stories)]`` for
    each layer the requirements have stories in, bottom up; ``[]`` when the
    requirements declare no layers or there are no stories stored."""
    path = os.path.join(workspace or "", "docs", "SPEC_REQUIREMENTS.md")
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            layers = story_layers(fh.read())
    except OSError:
        return []
    if not layers:
        return []
    try:
        conn = story_state.open_story_db()
        try:
            stored = story_state.list_stories(
                conn, story_state.app_name_for_workspace(workspace))
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - a report must never raise
        logger.debug("[layering] progress unavailable: %s", exc)
        return []
    counts: dict[str, list[int]] = {name: [0, 0] for name in LAYERS}
    for s in stored:
        layer = layers.get(story_state._canon(str(s.get("story_key") or "")))
        if layer:
            counts[layer][1] += 1
            counts[layer][0] += 1 if s.get("status") == "done" else 0
    out = []
    for name in LAYERS:
        done, total = counts[name]
        if total:
            out.append((name, "completed" if done == total
                        else ("partial" if done else "not started"), done, total))
    return out


def write_report(workspace: str, gaps: list[str]) -> None:
    """Leave what is still wrong in ``docs/LAYERING_CHECK.md``; remove the file
    when nothing is. Never raises."""
    path = os.path.join(workspace, REPORT_PATH)
    try:
        if gaps:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(
                    "# Requirements: where the layering is still wrong\n\n"
                    "The stories are built foundation first, then interface, then "
                    "experience. Each line below can put a story in the wrong "
                    "place or make two stories write the same thing.\n\n"
                    + "\n".join(f"- {g}" for g in gaps) + "\n")
        elif os.path.isfile(path):
            os.remove(path)
    except OSError as exc:
        logger.warning("[layering] cannot write %s: %s", path, exc)
