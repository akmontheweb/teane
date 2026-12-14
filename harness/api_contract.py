"""One exact API contract, agreed before any code.

The code is written from the architecture and the acceptance tests from the
requirements. Where the two differ in a path, a status, an error code or the
shape of a value, every test that touches the difference fails and repair
cannot settle it. The architecture therefore carries one machine-read block,
given whole to the writer of the code and the writer of the tests, and this
module checks the requirements' criteria against it before any code exists.

The block is a fenced ``json`` block with an ``api_contract`` key (and
``test_seams``, what a test needs to drive the app). It lives in
SPEC_ARCHITECTURE.md and nowhere else, so the two writers cannot read
different copies.

The check is deliberately narrow: it reads ``METHOD /path`` requests in a
criterion's When step and the first status of its Then step, and says nothing
about prose it cannot read. What the architecture can put right (an endpoint,
a status or a code it does not list) goes to the rewrite. An example value
that is not of the declared type is only reported: the one way a rewrite could
satisfy it is by loosening the type.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional
from urllib.parse import parse_qsl

from harness import spec_criteria

#: Given to the architecture writer. Braces are literal: it is substituted
#: into the prompt, never formatted itself.
INSTRUCTION = """\
**Required when the application has an HTTP API: the API contract block.**
Under a heading `## API Contract`, give ONE fenced ```json block. The code is
written to it and the acceptance tests assert it, so it is the only place the
shapes of requests and responses are given: do not restate them in prose.

```json
{
  "api_contract": {
    "error_body": {"error": {"code": "string", "message": "string"}},
    "common_errors": [{"status": 500, "code": "INTERNAL_ERROR"}],
    "endpoints": [
      {
        "method": "GET",
        "path": "/api/v1/items/{id}",
        "path_params": {"id": "uuid"},
        "query": {"include": ["tags", "owner"]},
        "request": {},
        "success": [{"status": 200, "body": {"id": "uuid", "name": "string"}}],
        "errors": [{"status": 404, "code": "NOT_FOUND"}],
        "example": {
          "request": "GET /api/v1/items/5b0f0c52-8d1e-4d6a-9a53-1f2b7c9e4a10",
          "response": {"id": "5b0f0c52-8d1e-4d6a-9a53-1f2b7c9e4a10", "name": "Lamp"}
        }
      }
    ]
  },
  "test_seams": {
    "database_env_var": "APP_DATABASE_URL",
    "auth": null,
    "timezone": {"in": "header", "name": "X-Timezone"},
    "tables": {"items": ["id", "name", "created_at"]}
  }
}
```

Rules:
- Every endpoint the requirements name is listed, with every status and error
  code the requirements give for it. A code reported inside a successful
  response (a per-row error of an import) appears in that body's shape.
- A type is "string", "integer", "number", "boolean", "uuid", "date",
  "datetime", or the list of allowed values. Use the data model's types: never
  loosen one so that an example fits.
- `common_errors` are those every endpoint can return (an authentication or
  server error); leave it empty when there are none.
- An endpoint whose success body holds more than one list (a `today` list
  beside `groups`, a `created` and a `skipped` list) has a `notes` string: what
  each list holds, repeating any boundary the requirements give literally (a
  week "from today" includes today), and whether one record can be in more
  than one. The code and the tests are each written from this, and without it
  they guess differently.
- Every response key a story names for an endpoint is in its success body.
- Each endpoint has one worked example with real values.
- `auth` is null when the requirements ask for no authentication, else
  {"header": "...", "env_var": "..."}. `timezone` is null when no behaviour
  depends on the caller's time zone."""

#: Added for a Python backend. The same conventions the code writer is given
#: (``harness/skills/contract_*.md``, ADR-0013): an architect who did not see
#: them designed against them, and the tests could not drive the app.
SEAMS_INSTRUCTION = """\
**Required: the seams the tests drive.** The harness builds the app in-process,
gives it an empty database and a credential through the environment, pins the
clock and calls it over HTTP. Design exactly these, under `## Test Seams`:
- `server/app/main.py` defines `create_app()`; importing a module does nothing
  else.
- `server/app/clock.py` defines `now()` (the current instant, UTC) and
  `today()`. No other module reads the wall clock; a local date is derived
  from `clock.now()` in the caller's time zone.
- `server/app/config.py` holds the one `pydantic_settings.BaseSettings` class,
  with `env_prefix="APP_"` — or, where the requirements name environment
  variables, the prefix those names share, so that each field reads its named
  variable (no aliases). The database location is its `database_url` field
  (`APP_DATABASE_URL` under the default prefix), and the tables are created at
  start-up from it.
- Only when the requirements ask for authentication: a settings field ending
  in `api_key` or `token`, presented as `Authorization: Bearer` or in an
  `X-API-Key` header.
- When behaviour depends on the caller's time zone, the header or query
  parameter that carries it.
- Every table's name and columns, as the code will declare them.
Give the same values in `test_seams` of the API contract block, and list
`server/app/clock.py` and `server/app/config.py` in the file inventory."""

#: Added after :data:`SEAMS_INSTRUCTION` when the requirements are written in
#: layers (ADR-0019), whose foundation has a logging and tracing story.
OBSERVABILITY_INSTRUCTION = """\
**Required: logging and tracing.** `server/app/observability.py` (the
foundation's logging and tracing) defines `configure_logging()`, which makes
every log line structured and carrying the request id, and the middleware that
reads or creates a request id for each request, binds it to the log lines and
returns it in the `X-Request-ID` response header; `create_app()` installs both.
List `server/app/observability.py` in the file inventory."""

_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")
_REQUEST_RE = re.compile(
    r"\b(" + "|".join(_METHODS) + r")\b[`*]*[ \t]+(?:(?:request|call)[ \t]+)?"
    r"(?:(?:to|against|on)[ \t]+)?(?:the[ \t]+)?[`*]*"
    r"(?:https?://([^/\s`]+))?(/[^\s`'\"),;|]*)")
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]", "{host}", "<host>")
_STATUS_RES = tuple(re.compile(p, re.I) for p in (
    r"\bHTTP(?:/\d(?:\.\d)?)?[ \t]*(?:status[ \t]*)?(?:code[ \t]*)?[`*]*([1-5]\d\d)\b",
    r"\bstatus(?:[ \t]+code)?(?:[ \t]+(?:of|is))?[ \t]*[:=]?[ \t]*[`*]*([1-5]\d\d)\b",
    r"\b([1-5]\d\d)[`*]*[ \t]+(?:response\b|status\b|OK\b|Created\b|No Content\b|"
    r"Bad Request\b|Unauthorized\b|Forbidden\b|Not Found\b|Method Not Allowed\b|"
    r"Conflict\b|Unprocessable)",
    # Bare, and only where no counted noun follows: "returns 120 contacts".
    r"\b(?:returns?|responds?(?:[ \t]+with)?|rejected[ \t]+with|fails?[ \t]+with|"
    r"receives?)[ \t]+(?:an?[ \t]+)?[`*]*([1-5]\d\d)[`*]*"
    r"(?=[ \t]*(?:$|[.,;:)(]|(?:and|with|error)\b))",
))
_CODE_RE = re.compile(r"""[`"']([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)[`"']""")
_STEP_START_RE = re.compile(r"(?i)^(?:[\s>*+_`-]|\d+[.)])*(given|when|then)\b")
_STEP_WITHIN_RE = re.compile(r"(?i)(?<=[,;.])\s+\*{0,2}(when|then)\b")
_NEGATED_RE = re.compile(r"(?i)\b(?:no|not|never|without)\b[^.,;`]{0,20}[`*]*$")
#: "not HTTP 500", "there is no status 500", "no request returns 500", "without
#: returning 500" — but not "a request with no token returns 401", "an item
#: that does not exist returns 404" or "is not saved and returns 409".
_NEGATED_STATUS_RE = re.compile(
    r"(?i)(?:\b(?:no|not|never|without)(?:\s+(?:be|an?|the|any))*"
    r"|(?:\b(?:not|never|without)|(?:^|[,;]|\bthen\b|\band\b)\W*no(?:\s+\w+){1,2}?)"
    r"\s+(?:return|respond|answer|give|produce|yield|fail)\w*"
    r"(?:\s+(?:with|an?|the))*)"
    r"(?:\s+(?:HTTP|status|code|of))*[\s`*]*$")
#: A code that is written down somewhere, not sent back. Not "log in" or "logged
#: in", and not an application's own events or metrics.
_RECORDED_RE = re.compile(
    r"(?i)\b(?:logs|logged(?!\s+(?:in|out)\b)|audited"
    r"|(?:to|in)\s+(?:the|an?)\s+(?:\w+\s+)?log(?!\s+(?:in|out)\b)"
    r"|(?:the|an?)\s+(?:audit\s+)?log\s+(?:contains|shows|records|has|lists)"
    r"|(?:audit|log)(?:\s+log)?\s+(?:entry|record|event|line|message)"
    r"|(?:writes|records|emits|publishes)\b[^.;]{0,30}\b(?:audit|log|event|metric))\b")
#: Nothing but quoted names: it belongs to the clause before it.
_BARE_CLAUSE_RE = re.compile(r"""\s*(?:[`"'][^`"']*[`"']\s*)+[.:]?\s*""")
_CLAUSE_RE = re.compile(r"[,;]|\band\b")
#: Sections that record, repeat or rule out rather than require.
_BODY_START_RE = re.compile(r"\b2\d\d\b[`* \t]*(\{)")
_NOT_REQUIREMENTS = re.compile(
    r"(?ims)^#{1,6}[ \t]*(?:\d+(?:\.\d+)*\.?[ \t]*)?\**"
    r"(?:Traceability|Checked by hand|Answers to open questions|Assumptions|"
    r"Out[ -]of[ -]scope|Non-goals|Exclusions)\b[^\n]*$.*?(?=^#{1,6}[ \t]|\Z)")
_TYPE_RE = re.compile(
    r"(?i)^\s*(uuid|integer|int|number|boolean|bool|date-time|datetime|date)\b")
_UUID_RE = re.compile(r"(?i)^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def find_block(architecture: str) -> tuple[Optional[tuple[int, int]], Optional[dict[str, Any]], str]:
    """``(span of the fenced block, its data, error)``. No block: all empty."""
    for start, end in spec_criteria.fenced_blocks(architecture or ""):
        if '"api_contract"' not in architecture[start:end]:
            continue
        body = architecture[start:end].partition("\n")[2]
        # The span stops where the closing fence begins: take that line too.
        closing = re.compile(r"[ \t>]*(?:`{3,}|~{3,})[ \t]*(?:\n|$)").match(architecture, end)
        if closing:
            end = closing.end()
        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            return (start, end), None, f"line {exc.lineno}: {exc.msg}"
        contract = data.get("api_contract") if isinstance(data, dict) else None
        if not isinstance(contract, dict) or not isinstance(contract.get("endpoints"), list):
            return (start, end), None, "it has no `api_contract.endpoints` list"
        return (start, end), data, ""
    return None, None, ""


def block_text(architecture: str) -> str:
    """The fenced block as written, or ``""``."""
    span, _data, _error = find_block(architecture)
    return architecture[span[0]:span[1]].strip() if span else ""


#: Written by a run that changes an application already built: the block then
#: describes the code as it was. A new build wipes ``.teane/``.
SUPERSEDED = ".teane/contract_superseded"


def supersede(workspace: str) -> None:
    """Stop handing this workspace's contract to anyone as overriding its code."""
    if not block_in_workspace(workspace):
        return
    try:
        os.makedirs(os.path.join(workspace, ".teane"), exist_ok=True)
        with open(os.path.join(workspace, SUPERSEDED), "w", encoding="utf-8") as fh:
            fh.write("The code was changed after the API contract was written.\n")
    except OSError:
        pass


def block_in_workspace(workspace: str) -> str:
    """The block of ``docs/SPEC_ARCHITECTURE.md``, or ``""`` when there is
    none or the code has since been changed."""
    if os.path.exists(os.path.join(workspace, SUPERSEDED)):
        return ""
    try:
        with open(os.path.join(workspace, "docs", "SPEC_ARCHITECTURE.md"), "r",
                  encoding="utf-8", errors="replace") as fh:
            return block_text(fh.read())
    except OSError:
        return ""


def without_block(architecture: str) -> str:
    span, _data, _error = find_block(architecture)
    return architecture[:span[0]] + architecture[span[1]:] if span else architecture


def endpoints(architecture: str) -> list[dict[str, Any]]:
    _span, data, _error = find_block(architecture)
    if data is None:
        return []
    return [e for e in data["api_contract"]["endpoints"]
            if isinstance(e, dict) and e.get("method") and e.get("path")]


# ---------------------------------------------------------------------------
# Matching a request the requirements name to an endpoint
# ---------------------------------------------------------------------------


def _segments(path: str) -> list[str]:
    return [s for s in path.split("?", 1)[0].split("#", 1)[0].split("/") if s]


def _placeholder(segment: str) -> bool:
    return segment[:1] in ("{", "<", ":", "[")


def _match(method: str, path: str, listed: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    wanted = _segments(path)
    best, score = None, -1
    for endpoint in listed:
        if str(endpoint.get("method", "")).upper() != method:
            continue
        have = _segments(str(endpoint.get("path", "")))
        if len(have) != len(wanted):
            continue
        if all(_placeholder(h) or h == w for h, w in zip(have, wanted)):
            literal = sum(h == w for h, w in zip(have, wanted))
            if literal > score:
                best, score = endpoint, literal
    return best


def _requests(text: str, *, skip_negated: bool = False) -> list[tuple[str, str]]:
    """The application's own requests named in ``text``: not another site's,
    not a wildcard and not the page itself."""
    out: list[tuple[str, str]] = []
    for m in _REQUEST_RE.finditer(text):
        method, host, path = m.group(1), m.group(2), m.group(3)
        if host and host.split(":")[0] not in _LOCAL_HOSTS:
            continue
        path = re.sub(r"\*\*+$", "", path.rstrip(",:_"))
        if "*" in path or "..." in path or "\u2026" in path:
            continue
        path = path.rstrip(".")
        if path.endswith("]") and "[" not in path:
            path = path[:-1]
        line_start = text.rfind("\n", 0, m.start()) + 1
        if skip_negated and _NEGATED_RE.search(text[line_start:m.start()]):
            continue
        if _segments(path):
            out.append((method, path))
    return out


def _shape(path: str) -> str:
    return "/" + "/".join("{}" if _placeholder(s) else s for s in _segments(path))


def _key(method: str, path: str, listed: list[dict[str, Any]]) -> tuple[str, str]:
    """The endpoint a request is for: the contract's, else the path's shape."""
    endpoint = _match(method, path, listed)
    return method, _shape(str(endpoint["path"]) if endpoint else path)


# ---------------------------------------------------------------------------
# What a criterion sends and expects
# ---------------------------------------------------------------------------


def _steps(detail: str) -> tuple[str, str]:
    """``(When text, Then text)``. Without any step keyword, both are all of it."""
    parts: dict[str, list[str]] = {"given": [], "when": [], "then": []}
    current = ""
    for line in detail.split("\n"):
        start = _STEP_START_RE.match(line)
        if start:
            current = start.group(1).lower()
        pieces = [line]
        if start and current != "then":
            pieces = _STEP_WITHIN_RE.split(line)  # "Given a, when b, then c"
        if current:
            parts[current].append(pieces[0])
        for keyword, piece in zip(pieces[1::2], pieces[2::2]):
            current = keyword.lower()
            parts[current].append(piece)
    if not current:
        return detail, detail
    return "\n".join(parts["when"]), "\n".join(parts["then"])


def _line_status(line: str) -> Optional[int]:
    found = [m for pattern in _STATUS_RES for m in [pattern.search(line)] if m
             and not _NEGATED_STATUS_RE.search(line[:m.start(1)].rstrip("`*"))]
    return int(min(found, key=lambda m: m.start(1)).group(1)) if found else None


def _expected(then: str, sent: set[tuple[str, str]]) -> tuple[Optional[int], set[str]]:
    """The status of the response to the When request — the first the Then
    steps give; a later one, or a line naming another request, belongs to a
    later one — and its error codes."""
    status: Optional[int] = None
    codes: set[str] = set()
    for line in then.split("\n"):
        if sent and any((m, _shape(p)) not in sent for m, p in _requests(line)):
            break
        here = _line_status(line)
        if here is not None:
            if status is not None:
                break
            status = here
        error = bool(re.search(r"(?i)\berror\b", line))
        # With a success, only what the text calls an error.
        if (error if status is not None and status < 400
                else here is not None or error or re.search(r"(?i)\bcode\b", line)):
            recorded = False
            for clause in _CLAUSE_RE.split(line):
                recorded = bool(_RECORDED_RE.search(clause)) or (
                    recorded and bool(_BARE_CLAUSE_RE.fullmatch(clause)))
                if not recorded:
                    codes |= set(_CODE_RE.findall(clause))
    return status, codes


def _entries(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _statuses(endpoint: dict[str, Any], common: list[Any]) -> set[int]:
    out: set[int] = set()
    for item in _entries(endpoint.get("success")) + _entries(endpoint.get("errors")) + common:
        status = item.get("status") if isinstance(item, dict) else item
        if re.match(r"^[1-5][0-9][0-9]$", str(status)):
            out.add(int(str(status)))
    return out


def _kind(declared: Any) -> Any:
    """A declared type as ``list`` (allowed values), a type name, or ``""``
    for anything that admits any text."""
    if isinstance(declared, dict):
        declared = declared.get("values") or declared.get("enum") or declared.get("type")
    if isinstance(declared, list):
        return declared
    found = _TYPE_RE.match(str(declared or ""))
    return found.group(1).lower() if found else ""


def _fits(value: str, declared: Any) -> bool:
    kind = _kind(declared)
    if isinstance(kind, list):
        return value.casefold() in {str(k).casefold() for k in kind}
    if not kind:
        return True
    if kind == "uuid":
        return bool(_UUID_RE.match(value))
    if kind in ("integer", "int"):
        return bool(re.match(r"^-?\d+$", value))
    if kind == "number":
        return bool(re.match(r"^-?\d+(?:\.\d+)?$", value))
    if kind in ("boolean", "bool"):
        return value.lower() in ("true", "false", "1", "0")
    if kind == "date":
        return bool(re.match(r"^\d{4}-\d{2}-\d{2}$", value))
    return bool(re.match(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}", value))


def _stands_for(value: str) -> bool:
    """A value that stands for any: ``{n}``, ``<id>``, ``N``."""
    return _placeholder(value) or bool(re.match(r"^[A-Z]{1,3}$", value)) \
        or "..." in value or not value


def _declared(endpoint: dict[str, Any], key: str) -> dict[str, Any]:
    value = endpoint.get(key)
    return value if isinstance(value, dict) else {}


def _value_faults(path: str, endpoint: dict[str, Any]) -> list[str]:
    faults: list[str] = []
    types = _declared(endpoint, "path_params")
    for have, given in zip(_segments(str(endpoint.get("path", ""))), _segments(path)):
        name = have.strip("{}<>:[]")
        if _placeholder(have) and name in types and not _stands_for(given) \
                and not _fits(given, types[name]):
            faults.append(f"`{given}` is not what `{{{name}}}` is declared to be")
    query = path.split("?", 1)[1] if "?" in path else ""
    declared = _declared(endpoint, "query")
    for name, value in parse_qsl(query.split("#", 1)[0], keep_blank_values=True):
        if name in declared and not _stands_for(value) \
                and not _fits(value, declared[name]):
            faults.append(f"`{name}={value}` is not what `{name}` is declared to be")
    return faults


# ---------------------------------------------------------------------------
# The check
# ---------------------------------------------------------------------------


def _criteria(requirements: str) -> list[tuple[str, str, str]]:
    """``(story key, criterion title, steps)`` of every criterion."""
    from harness.spec_reconciler import story_spans

    return [(key, c.title, c.detail)
            for key, _title, start, end in story_spans(requirements)
            for c in spec_criteria.parse_criteria(requirements[start:end])]


def _top_keys(line: str, start: int) -> list[str]:
    """The keys of the JSON-like object opening at ``line[start]``, one level
    down. The text may stop short (``...``): the keys seen are returned."""
    keys: list[str] = []
    depth, i, n = 0, start, len(line)
    while i < n:
        c = line[i]
        if c == '"':
            j = i + 1
            while j < n and line[j] != '"':
                j += 2 if line[j] == "\\" else 1
            k = j + 1
            while k < n and line[k] in " \t":
                k += 1
            if depth == 1 and k < n and line[k] == ":":
                keys.append(line[i + 1:j])
            i = j + 1
            continue
        if c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                break
        i += 1
    return keys


def story_bodies(requirements: str) -> list[tuple[str, str, str, list[str]]]:
    """``(story key, method, path, response keys)`` for each line of a story
    that names one request and a 2xx body in braces after it."""
    from harness.spec_reconciler import story_spans

    stated = _NOT_REQUIREMENTS.sub("", requirements or "")
    out: list[tuple[str, str, str, list[str]]] = []
    for key, _title, start, end in story_spans(stated):
        for line in stated[start:end].split("\n"):
            found = {(m, _shape(p)): (m, p) for m, p in _requests(line, skip_negated=True)}
            if len(found) != 1:
                continue
            keys: list[str] = []
            for m in _BODY_START_RE.finditer(line):
                keys += _top_keys(line, m.start(1))
            if keys:
                method, path = next(iter(found.values()))
                out.append((key, method, path, list(dict.fromkeys(keys))))
    return out


def _lists(value: Any) -> int:
    """How many lists a body holds: a list, or an object of lists, is one."""
    if isinstance(value, list):
        return 1
    if isinstance(value, dict) and value:
        if all(isinstance(v, list) for v in value.values()):
            return 1
        return sum(_lists(v) for v in value.values())
    return 0


def _bodies(endpoint: dict[str, Any]) -> list[dict[str, Any]]:
    return [s["body"] for s in _entries(endpoint.get("success"))
            if isinstance(s, dict) and isinstance(s.get("body"), dict)]


def unmet(requirements: str, architecture: str) -> dict[tuple[str, ...], str]:
    """What the requirements need of the contract and it does not give: one
    entry per endpoint, status and code, each with the sentence that says so
    (several may share one). Adding to the contract only ever removes entries,
    so their number measures whether a rewrite came closer."""
    if not (requirements or "").strip() or not (architecture or "").strip():
        return {}
    stated = _NOT_REQUIREMENTS.sub("", requirements)
    named = _requests(stated, skip_negated=True)
    span, data, error = find_block(architecture)
    if span is None and not named:
        return {}
    listed = endpoints(architecture)
    contract = data["api_contract"] if data else {}
    common = _entries(contract.get("common_errors"))
    seams = data.get("test_seams") if data else None
    out: dict[tuple[str, ...], str] = {}

    unreadable = ""
    if span is None:
        unreadable = (
            "The architecture has no API contract block, and the requirements "
            "name requests such as "
            + ", ".join(f"`{m} {p}`" for m, p in named[:3]) + ". Add the block.")
    elif data is None:
        unreadable = (f"The API contract block cannot be read ({error}). "
                      "Give it as valid JSON, with no comments.")
    if unreadable:
        out[("block",)] = unreadable

    for endpoint in listed:
        if not endpoint.get("success") or not endpoint.get("example"):
            name = f"{endpoint['method']} {endpoint['path']}"
            out[("incomplete", name)] = (
                f"The contract endpoint `{name}` gives no success status or no "
                "worked example.")

    said: dict[tuple[str, str], dict[str, list[str]]] = {}
    for story, method, path, keys in story_bodies(requirements):
        endpoint = _match(method, path, listed)
        said.setdefault(_key(method, path, listed), {})[story] = keys
        bodies = _bodies(endpoint) if endpoint else []
        if not bodies:
            continue  # nothing to compare with
        have = {str(k) for b in bodies for k in b} | {
            str(k) for b in bodies for v in b.values() if isinstance(v, dict) for k in v}
        for k in keys:
            if k not in have:
                out[("body", method, _shape(path), k)] = unreadable or (
                    f"{story} gives `{method} {_shape(path)}` the response key "
                    f"`{k}`, and the success body of the contract has no such key.")
    for endpoint in listed:
        bodies = _bodies(endpoint)
        if max((sum(_lists(v) for v in b.values()) for b in bodies), default=0) < 2 \
                or str(endpoint.get("notes") or "").strip():
            continue
        name = f"{endpoint['method']} {endpoint['path']}"
        stories = said.get(_key(str(endpoint["method"]).upper(),
                                str(endpoint["path"]), listed), {})
        differ = (" " + "; ".join(
            f"{s} gives it {{{', '.join(k)}}}" for s, k in stories.items()) + "."
            if len({tuple(k) for k in stories.values()}) > 1 else "")
        names = sorted({str(k) for b in bodies for k, v in b.items() if _lists(v)})
        out[("notes", name)] = (
            f"The success body of `{name}` holds several lists "
            f"({', '.join(f'`{n}`' for n in names)}): add `notes` saying what "
            "each holds, repeating any boundary the requirements give "
            "literally, and whether one record can be in more than one."
            + differ)

    wanted: set[tuple[str, str]] = set()
    unwanted: set[tuple[str, str]] = set()
    for story, title, detail in _criteria(requirements):
        when, then = _steps(detail)
        sent = {_key(m, p, listed): (m, p) for m, p in _requests(when)}
        status, codes = _expected(then, {(m, _shape(p)) for m, p in sent.values()})
        if status in (404, 405) and not codes:
            unwanted |= set(sent)  # a request that is meant to find no route
        elif status is not None and status < 400:
            wanted |= set(sent)
        if len(sent) != 1:
            continue
        (key, (method, path)), = sent.items()
        here = f"{story} \"{title}\""
        name = f"`{method} {_shape(path)}`"
        endpoint = _match(method, path, listed)
        if endpoint is None and status in (404, 405) and not codes:
            continue
        gone = unreadable or (
            None if endpoint else
            f"The requirements use {name}, and the contract has no such endpoint.")
        if status is not None and (
                endpoint is None or status not in _statuses(endpoint, common)):
            out[("status", *key, str(status))] = gone or (
                f"{here} expects status {status} from {name}, which the contract "
                "does not give it.")
        known = set(re.findall(r"[A-Z][A-Z0-9_]*", json.dumps([endpoint, common]))) \
            if endpoint else set()
        for code in sorted(codes - known):
            out[("code", *key, code)] = gone or (
                f"{here} expects `{code}` from {name}, which the contract does "
                "not give it.")
        if status is None or status < 400:
            declared = _declared(endpoint, "query") if endpoint else {}
            query = path.partition("?")[2].split("#", 1)[0]
            for param, _value in parse_qsl(query, keep_blank_values=True):
                if re.match(r"^\w+$", param) and param not in declared:
                    out[("query", *key, param)] = gone or (
                        f"{here} sends the query parameter `{param}` to {name}, "
                        "which the contract does not declare.")
        if status == 401 and isinstance(seams, dict) and not seams.get("auth"):
            out[("auth",)] = (
                f"{here} expects HTTP 401, and `test_seams.auth` is null: say "
                "how a request is authenticated.")

    for method, path in named:
        key = _key(method, path, listed)
        if _match(method, path, listed) is None \
                and not (key in unwanted and key not in wanted):
            out[("endpoint", *key)] = unreadable or (
                f"The requirements use `{method} {_shape(path)}`, and the "
                "contract has no such endpoint.")
    return out


def mismatches(requirements: str, architecture: str) -> list[str]:
    """:func:`unmet` as sentences, each once."""
    return list(dict.fromkeys(unmet(requirements, architecture).values()))


def misfits(requirements: str, architecture: str) -> list[str]:
    """Criteria whose example values are not of the declared types. For the
    report and not the rewrite: the example may be the one that is wrong."""
    listed = endpoints(architecture or "")
    out: list[str] = []
    for story, title, detail in _criteria(requirements or "") if listed else []:
        when, then = _steps(detail)
        status, _codes = _expected(
            then, {(m, _shape(p)) for m, p in _requests(when)})
        if status is not None and status >= 400 and status != 404:
            continue  # the example is meant to be rejected
        for method, path in _requests(when):
            endpoint = _match(method, path, listed)
            if endpoint is None:
                continue
            out += [f"{story} \"{title}\": {fault} in `{method} {endpoint['path']}`."
                    for fault in _value_faults(path, endpoint)]
    return list(dict.fromkeys(out))


def counterpart(
    old: dict[str, Any], new: list[dict[str, Any]], before: list[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    """The endpoint ``old`` became: the same path, else a path that was not
    there before and ends the same (``/items/{id}`` moved under ``/api/v1``)."""
    def _of(endpoint: dict[str, Any]) -> tuple[str, list[str]]:
        return (str(endpoint["method"]).upper(),
                _segments(_shape(str(endpoint["path"]))))

    method, wanted = _of(old)
    stayed = [_of(e) for e in before]
    close = None
    for endpoint in new:
        verb, have = _of(endpoint)
        if verb != method:
            continue
        if have == wanted:
            return endpoint
        short = min(len(have), len(wanted))
        if short and have[-short:] == wanted[-short:] and (verb, have) not in stayed:
            close = close or endpoint
    return close


def loosened(before: str, after: str) -> list[str]:
    """Types ``before`` declared that ``after`` opens up to any text, or drops.
    A parameter renamed keeping its type is neither."""
    now, was_listed = endpoints(after), endpoints(before)
    out: list[str] = []
    for old in was_listed:
        new = counterpart(old, now, was_listed)
        if new is None:
            continue
        for key in ("path_params", "query"):
            was, kept = _declared(old, key), _declared(new, key)
            renamed = [_kind(v) for n, v in kept.items() if n not in was]
            for name, declared in was.items():
                kind = _kind(declared)
                if not kind or _kind(kept.get(name)):
                    continue
                if name not in kept and kind in renamed:
                    renamed.remove(kind)
                    continue
                out.append(f"`{name}` of {old['method']} {old['path']}")
    return out


def endpoint_count(architecture: str) -> int:
    """How many endpoints the block gives, counted in its text when it cannot
    be read."""
    if readable(architecture):
        return len(endpoints(architecture))
    return len(re.findall(r'"method"\s*:', block_text(architecture or "")))


def _seams(architecture: str) -> dict[str, Any]:
    data = find_block(architecture or "")[1]
    seams = data.get("test_seams") if data else None
    return seams if isinstance(seams, dict) else {}


def seams_lost(before: str, after: str) -> list[str]:
    """Test seams ``before`` declared and ``after`` does not."""
    was, now = _seams(before), _seams(after)
    declared = bool(was) or (
        not readable(before) and '"test_seams"' in block_text(before or ""))
    if declared and not now:
        return ["test_seams"]  # all of them: a null one is a statement too
    return [name for name, value in was.items() if value and not now.get(name)]


def readable(architecture: str) -> bool:
    return find_block(architecture or "")[1] is not None
