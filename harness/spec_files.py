"""Shared helpers for product-spec and change-request file ingestion.

One source of truth for which file extensions count as a "spec file"
(product spec or change request), how to extract their text content, and how
a product-spec folder becomes one document.

cli.py and graph.py both scan operator-supplied folders for spec files
and consolidate the contents before handing them to the LLM. Without a
shared helper, each call site re-implemented the ``.txt``-only filter
and re-opened the file as UTF-8, which made adding ``.md``/``.pdf``
support a multi-site change and risked drift between them.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

SPEC_FILE_EXTS: tuple[str, ...] = (".txt", ".md", ".pdf")

#: Folder read when the config does not name one (``product_spec_dir``).
DEFAULT_PRODUCT_SPEC_DIR = "product_spec"


def is_spec_file(filename: str) -> bool:
    """True when ``filename`` has one of the allowed spec extensions
    (case-insensitive)."""
    return filename.lower().endswith(SPEC_FILE_EXTS)


def list_spec_files(directory: str, *, exclude: frozenset[str] = frozenset()) -> list[str]:
    """Return the sorted basenames of spec files at the top of ``directory``.

    Skips entries in ``exclude`` (the change_requests archive subdir is the
    only real-world caller) and anything that is not a regular file with
    a supported extension. Returns ``[]`` when the directory is missing
    or unreadable so callers can treat "no spec files" uniformly.
    """
    if not os.path.isdir(directory):
        return []
    try:
        entries = os.listdir(directory)
    except OSError:
        return []
    out: list[str] = []
    for name in sorted(entries):
        if name in exclude:
            continue
        if not is_spec_file(name):
            continue
        if not os.path.isfile(os.path.join(directory, name)):
            continue
        out.append(name)
    return out


def read_spec_file(path: str) -> str:
    """Extract text from a product-spec / change-request file.

    ``.txt`` and ``.md`` are read as UTF-8 with ``errors='replace'`` so
    stray bytes do not abort consolidation. ``.pdf`` is parsed via
    :mod:`pypdf` and the text of every page is joined by blank lines.

    Raises :class:`OSError` on read failure and :class:`ValueError` when
    PDF parsing fails or ``pypdf`` is missing (which should not happen
    under a normal install — it ships as a required dependency).
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError(
                f"PDF spec file {path!r} requires the `pypdf` package; "
                "reinstall teane to pick up the bundled dependency."
            ) from exc
        try:
            reader = PdfReader(path)
            pages = [(page.extract_text() or "") for page in reader.pages]
        except Exception as exc:
            raise ValueError(f"could not extract text from {path!r}: {exc}") from exc
        return "\n\n".join(p.rstrip() for p in pages).strip() + "\n"
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


#: Longest change request taken whole, in characters, when the config does not
#: say (``change_requests.max_file_chars``).
DEFAULT_CHANGE_REQUEST_MAX_CHARS = 200_000


def read_change_request_file(path: str, max_chars: int = DEFAULT_CHANGE_REQUEST_MAX_CHARS) -> str:
    """The text of one change request, or a ``ValueError`` saying why it
    cannot be used: empty, not text, undecodable, or longer than ``max_chars``.

    Unlike :func:`read_spec_file` this never hands a model garbage: a request
    that is not read is reported and left where it is, not archived as used.
    UTF-8 (with or without a byte-order mark) and UTF-16 with a byte-order mark
    (what Windows Notepad writes) are accepted.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        text = read_spec_file(path)  # ValueError when the PDF cannot be parsed
    else:
        with open(path, "rb") as fh:
            raw = fh.read()
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            try:
                text = raw.decode("utf-16")
            except UnicodeDecodeError as exc:
                raise ValueError(f"not valid UTF-16 text: {exc}") from exc
        else:
            if b"\x00" in raw[:8192]:
                raise ValueError("not a text file (it holds binary data)")
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise ValueError(
                    "not valid UTF-8 text; save it as UTF-8 and run again") from exc
    if not text.strip():
        raise ValueError(
            "it holds no text" + (" (a scanned PDF has no text to read)" if ext == ".pdf" else ""))
    if len(text) > max_chars:
        raise ValueError(
            f"it is {len(text):,} characters, over the {max_chars:,} limit "
            "(change_requests.max_file_chars); split it into smaller requests")
    return text


def consolidate_spec_files(directory: str) -> str:
    """Every spec file at the top of ``directory`` as one document.

    Files are read in name order, each under a ``## <filename>`` header so a
    model can see where one ends. A file that cannot be read is skipped.
    Returns ``""`` when the folder has no spec file.
    """
    names = list_spec_files(directory)
    if not names:
        return ""
    sections: list[str] = [
        f"# Product Specification (consolidated from {len(names)} file(s))",
        "",
        "Source files:",
        *(f"  - {name}" for name in names),
        "",
    ]
    for name in names:
        path = os.path.join(directory, name)
        try:
            content = read_spec_file(path)
        except (OSError, ValueError) as exc:
            logger.warning(
                "[product_spec] Could not read %s: %s — skipping.", path, exc,
            )
            continue
        sections.extend(["---", f"## {name}", "", content.rstrip(), ""])
    return "\n".join(sections)


def read_product_spec(workspace_path: str, spec_dir_name: str = "") -> str:
    """The operator's product specification for a workspace, or ``""``.

    ``spec_dir_name`` is the config's ``product_spec_dir``. Everything that
    shows a model the product specification reads it this way, so no reader
    sees fewer files than the build was written from.
    """
    if not workspace_path:
        return ""
    name = (spec_dir_name or "").strip() or DEFAULT_PRODUCT_SPEC_DIR
    return consolidate_spec_files(os.path.join(workspace_path, name))
