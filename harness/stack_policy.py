"""The locked technology stack as data: one source for the prompt rule and the check.

The harness builds only React + TypeScript + Tailwind (Vite) frontends and a
Python (FastAPI) or Java (Spring Boot) backend, chosen by
``core_languages.backend_language``. Every planning and coding prompt states
that rule (``graph._render_core_languages_directive``), and the architecture
step is checked against it here, because an architecture written for another
stack is appended to every later prompt and contradicts the story plan
(lumina 01a255c8: a "vanilla-JS" architecture under a React build).

The forbidden lists below are what the prompt names, so the rule the model
reads and the rule the check enforces cannot drift apart.
"""

from __future__ import annotations

import os
import re

# (label shown in the prompt, stack-hint tokens that mean it)
FORBIDDEN_FRONTEND: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Next.js", ("next", "nextjs")),
    ("Vue", ("vue", "vuejs")),
    ("Svelte", ("svelte",)),
    ("Angular", ("angular", "angularjs")),
    ("Nuxt", ("nuxt", "nuxtjs")),
    ("SvelteKit", ("sveltekit",)),
    ("Remix", ("remix",)),
    ("plain JavaScript", ("vanilla", "vanillajs")),
    ("jQuery", ("jquery",)),
    ("Bootstrap", ("bootstrap",)),
    ("Bulma", ("bulma",)),
    ("Material UI as a styling layer", ("mui", "materialui")),
)

FORBIDDEN_BACKEND: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Node.js / Express / Fastify / NestJS",
     ("node", "nodejs", "express", "expressjs", "fastify", "nestjs")),
    ("Ruby / Rails", ("ruby", "rails")),
    ("Go", ("go", "golang", "gin")),
    ("PHP / Laravel", ("php", "laravel")),
    # ``_tokens`` drops dots, so ".NET" reads as "net" and "ASP.NET" as
    # "aspnet"; "C#" keeps its "#".
    (".NET / C#", ("dotnet", "aspnet", "net", "csharp", "c#")),
    ("Rust", ("rust", "actix", "axum")),
    ("Elixir", ("elixir", "phoenix")),
    ("Scala", ("scala",)),
    ("Kotlin (server)", ("kotlin", "ktor")),
    ("Deno", ("deno",)),
    ("Bun", ("bun",)),
)

# Runtimes that also run a frontend's build and test tools. In a root that
# declares frontend tooling, "node" is the toolchain ("react-vite (node
# toolchain)", "playwright/node"), not a Node.js backend (review of
# 2026-12-08: both were reported as Node.js / Express).
_TOOLCHAIN_RUNTIMES = frozenset({"node", "nodejs", "bun"})
# Only words a Node.js backend would not use of itself: "typescript", "npm"
# or "jest" describe a Node.js API as well, and must not excuse one.
_FRONTEND_TOOLING = frozenset({
    "react", "vite", "tailwind", "tailwindcss", "playwright", "vitest",
    "cypress", "frontend", "spa", "e2e",
})

# The backend the operator did NOT pick, by the one they did. One-sided on
# purpose for Python: the harness writes its acceptance tests in Python
# (pytest) whatever the backend, so ``.py`` files in a Java build's inventory
# are not a departure, while ``.java`` files in a Python build are.
_OTHER_BACKEND: dict[str, tuple[str, tuple[str, ...]]] = {
    "Python": ("Java / Spring Boot", ("java", "spring", "springboot")),
    "Java": ("Python / FastAPI", ("python", "fastapi", "flask", "django")),
}

# Source files in a language the stack forbids, whichever backend is chosen.
_FORBIDDEN_SOURCE_SUFFIXES: dict[str, str] = {
    ".vue": "Vue", ".svelte": "Svelte",
    ".go": "Go", ".rb": "Ruby", ".php": "PHP", ".rs": "Rust",
    ".ex": "Elixir", ".exs": "Elixir", ".cs": "C#", ".scala": "Scala",
    ".kt": "Kotlin",
}
_PLAIN_JS_SUFFIXES = (".js", ".jsx", ".mjs", ".cjs")
# JavaScript that is not application source: tool configs
# (``vite.config.js``, ``postcss.config.cjs``, ``.eslintrc.js``) and files
# served as-is from a ``public/`` folder.
_JS_TOOL_CONFIG_RE = re.compile(r"\.(config|conf|rc)\.(c|m)?js$")


def forbidden_labels(table: tuple[tuple[str, tuple[str, ...]], ...]) -> str:
    """The labels of a forbidden table, comma-separated, as the prompt shows them."""
    return ", ".join(label for label, _ in table)


def _tokens(stack_hint: str) -> set[str]:
    folded = stack_hint.lower().replace(".", "")
    return {t for t in re.split(r"[^a-z0-9#]+", folded) if t}


def _is_plain_js_source(path: str) -> bool:
    if not path.lower().endswith(_PLAIN_JS_SUFFIXES):
        return False
    base = os.path.basename(path)
    if base.startswith(".") or _JS_TOOL_CONFIG_RE.search(base.lower()):
        return False
    return "public" not in path.replace("\\", "/").split("/")[:-1]


def architecture_stack_violations(spec_md: str, backend_language: str) -> list[str]:
    """Each way an architecture document departs from the locked stack.

    Reads the document's ``workspace_layout`` root ``stack`` hints and its
    ``files`` inventory (``harness.architecture_inventory``). A document with
    neither block has nothing to check and returns no violations.
    """
    from harness.architecture_inventory import parse_inventory, parse_layout

    violations: list[str] = []
    layout = parse_layout(spec_md or "")
    forbidden = list(FORBIDDEN_FRONTEND) + list(FORBIDDEN_BACKEND)
    if backend_language in _OTHER_BACKEND:
        forbidden.append(_OTHER_BACKEND[backend_language])
    for root in layout.roots:
        tokens = _tokens(root.stack)
        if tokens & _FRONTEND_TOOLING:
            tokens -= _TOOLCHAIN_RUNTIMES
        for label, words in forbidden:
            if tokens & set(words):
                violations.append(
                    f"workspace_layout root `{root.path}` declares stack "
                    f"`{root.stack}`, which is {label}; the locked stack is "
                    f"React + TypeScript + Tailwind (Vite) for the frontend and "
                    f"{backend_language} for the backend"
                )
                break

    inventory = parse_inventory(spec_md or "")
    paths = [f.path for f in inventory.files] if inventory.ok else []
    plain_js = [p for p in paths if _is_plain_js_source(p)]
    if plain_js:
        violations.append(
            "plain JavaScript source files (the frontend must be React + "
            "TypeScript, `.tsx` / `.ts`): " + ", ".join(plain_js)
        )
    by_language: dict[str, list[str]] = {}
    for p in paths:
        lang = _FORBIDDEN_SOURCE_SUFFIXES.get(os.path.splitext(p)[1].lower())
        if lang:
            by_language.setdefault(lang, []).append(p)
    if backend_language == "Python":
        java = [p for p in paths if p.lower().endswith(".java")]
        if java:
            by_language.setdefault("Java", []).extend(java)
    for lang, files in by_language.items():
        violations.append(
            f"{lang} source files, outside the locked stack: " + ", ".join(files)
        )
    return violations
