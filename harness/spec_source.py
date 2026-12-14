"""What the specification documents were made from.

``teane build`` reuses an existing docs/SPEC_REQUIREMENTS.md by default when
it is not run from a terminal, and until now nothing tied that file to the
product specification, the stories mode or the stack it was written for.
Review of the spec pipeline (2026-12-09): editing product_spec/, or turning
agile on, still built the old document; and a run that stopped between the
requirements and the architecture left a document pair that every later
reuse run took for finished, building with no architecture at all.

``docs/.spec_source.json`` records, when the specification stage ends, the
product specification's hash and the settings that shape the documents, and
whether the stage finished (the requirements are written first, the
architecture last). A reuse is taken only when the record matches the run
and says the stage finished.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any

#: Where the record lives, under the workspace.
RECORD_PATH = os.path.join("docs", ".spec_source.json")


def fingerprint(product_spec: str, config: dict[str, Any]) -> dict[str, Any]:
    """The inputs the documents depend on: the product specification and the
    settings that change what is written from it."""
    from harness.cli import resolve_core_languages

    cores = resolve_core_languages(config or {})
    return {
        "product_sha": hashlib.sha256((product_spec or "").encode("utf-8")).hexdigest(),
        "backend": str(cores.get("backend_language", "")),
        "embed_constraint_nfrs": bool(
            ((config or {}).get("planning") or {}).get("embed_constraint_nfrs", False)),
        "architecture": bool(((config or {}).get("architecture") or {}).get("enabled", True)),
        # Requirements written in layers (ADR-0019). Documents made before it
        # have no layers, and a default reuse of them would build in the old order.
        "layers": 1,
    }


def write(workspace_path: str, fingerprint_: dict[str, Any], *, complete: bool) -> None:
    """Record ``fingerprint_``; ``complete`` is true once the architecture is
    written (or the architecture stage is off). Never raises: a record that
    cannot be written only means the next run regenerates."""
    from harness.metrics import write_atomic

    try:
        write_atomic(
            os.path.join(workspace_path, RECORD_PATH),
            json.dumps({**fingerprint_, "complete": bool(complete)}, indent=2, sort_keys=True) + "\n",
        )
    except OSError:
        pass


def read(workspace_path: str) -> dict[str, Any]:
    try:
        with open(os.path.join(workspace_path, RECORD_PATH), "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def stale_reason(workspace_path: str, current: dict[str, Any]) -> str:
    """Why the documents on disk cannot be reused for this run, or ``""``."""
    recorded = read(workspace_path)
    if not recorded:
        return "nothing records what the documents were made from"
    if not recorded.get("complete"):
        return "the run that wrote them stopped before the architecture was written"
    names = {
        "product_sha": "the product specification changed",
        "backend": "the backend language changed",
        "embed_constraint_nfrs": "planning.embed_constraint_nfrs changed",
        "architecture": "architecture.enabled changed",
        "layers": "the requirements are written in layers now (ADR-0019)",
    }
    for key, message in names.items():
        if recorded.get(key) != current.get(key):
            return message
    return ""
