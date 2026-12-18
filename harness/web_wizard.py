"""Web-first onboarding wizard.

Phase 3 of the consumer-grade UI overhaul (see plan file
``~/.claude/plans/make-a-plan-for-staged-quasar.md``).

This module owns:

- **State detection** — :func:`wizard_state` walks the current install
  and reports which of three states the /home page should render:
    1. ``needs_setup``    — no ``config/config.json`` yet, or the
                            config's routed models reference API keys
                            that aren't set.
    2. ``no_sessions``    — config OK but no runs have ever landed
                            here. Shows "what do you want to build?"
                            + starter template cards.
    3. ``has_sessions``   — config OK, at least one run in
                            ``log_dir``. Shows the same "build"
                            prompt plus a resume panel.
- **Setup application** — :func:`apply_wizard_choice` saves the API
  key of a chosen provider to ``~/.teane/env.sh`` and, when the
  existing ``config.json`` does not already use that provider, points
  its model routing at it. It changes the existing config, never
  replaces it with a stub, and validates before it writes. It never
  puts secrets inside ``config.json`` — the harness architecture
  already separates secrets via env vars. ``teane web start`` loads
  the saved keys back into its environment (:func:`load_env_sh_into_environ`).
- **Starter templates** — :func:`load_starter_templates` reads the
  three JSON descriptors under ``harness/static/templates/`` that
  drive the "no sessions yet — try one of these" cards.

Deliberately no HTTP concerns here. The HTTP handlers live in
:mod:`harness.dashboard`; this module is a plain library so the CLI
wizard could adopt the same building blocks later without pulling in
the dashboard server.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import stat
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger("harness.web_wizard")


# ---------------------------------------------------------------------------
# Provider catalogue
# ---------------------------------------------------------------------------
# Kept in sync with scripts/setup.py's phase-8 defaults. Any new provider
# added to the gateway (harness.gateway._provider_classes) that a hobbyist
# is expected to hit through the web wizard belongs here.

DEFAULT_MODELS_BY_PROVIDER: dict[str, str] = {
    "anthropic": "anthropic:claude-sonnet-4-6",
    "openai":    "openai:gpt-4o-mini",
    "deepseek":  "deepseek:deepseek-v4-flash",
    "moonshot":  "moonshot:kimi-latest",
    "ollama":    "ollama:llama3.2",
}

PROVIDER_ENV_VAR: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai":    "OPENAI_API_KEY",
    "deepseek":  "DEEPSEEK_API_KEY",
    "moonshot":  "MOONSHOT_API_KEY",
    # Ollama runs locally; no key. Kept in the map so the caller can
    # treat every provider uniformly.
    "ollama":    "",
}

# Providers that don't need an API key. Mirrors cli.py:_LOCAL_PROVIDERS.
_LOCAL_PROVIDERS: frozenset[str] = frozenset({"ollama"})


# ---------------------------------------------------------------------------
# State detection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WizardState:
    """The three-way rendering signal for the Home page.

    ``kind`` is one of ``needs_setup`` / ``no_sessions`` / ``has_sessions``.
    All other fields are informational — they let the renderer show
    contextual help (e.g. which providers already have a key set).
    """

    kind: str
    config_path: str
    has_config: bool
    missing_env_vars: tuple[str, ...] = ()
    providers_with_key_set: tuple[str, ...] = ()
    session_count: int = 0
    log_dir: str = ""


def _providers_with_key_set() -> tuple[str, ...]:
    """Which of the four known providers currently have their env var
    populated in this process. Used to prefer the already-configured
    provider when auto-picking the wizard's default choice."""
    have: list[str] = []
    for provider, env_var in PROVIDER_ENV_VAR.items():
        if not env_var:  # local provider, always "available"
            have.append(provider)
            continue
        if os.environ.get(env_var, "").strip():
            have.append(provider)
    return tuple(have)


def wizard_state(dashboard_cfg: Any) -> WizardState:
    """Compute the state the Home page should render.

    Never raises. If any subsystem probe fails we degrade to
    ``needs_setup`` so the page prompts the operator to fix things,
    rather than crashing before they see the wizard.
    """
    # Import lazily so a broken cli import doesn't take down the
    # whole dashboard module at load time.
    try:
        from harness.cli import (  # type: ignore
            _get_global_config_path,
            discover_config,
            find_missing_api_keys,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("[wizard] cli import failed: %s", exc)
        return WizardState(
            kind="needs_setup",
            config_path="",
            has_config=False,
            providers_with_key_set=_providers_with_key_set(),
        )

    config_path = _get_global_config_path()
    log_dir = os.path.expanduser(getattr(dashboard_cfg, "log_dir", "") or "")

    has_config = os.path.isfile(config_path)
    missing: dict[str, list[str]] = {}
    if has_config:
        try:
            cfg_dict = discover_config(None)
            missing = find_missing_api_keys(cfg_dict) or {}
        except Exception as exc:  # noqa: BLE001
            # Malformed config or missing required fields — treat as
            # needing setup so the wizard shows.
            logger.info("[wizard] config load failed, needs setup: %s", exc)
            return WizardState(
                kind="needs_setup",
                config_path=config_path,
                has_config=False,
                providers_with_key_set=_providers_with_key_set(),
            )

    session_count = 0
    if log_dir and os.path.isdir(log_dir):
        try:
            from harness.metrics import list_sessions
            session_count = len(list_sessions(log_dir))
        except Exception as exc:  # noqa: BLE001
            logger.warning("[wizard] list_sessions failed: %s", exc)

    missing_env = tuple(sorted(missing.keys()))
    if not has_config or missing_env:
        return WizardState(
            kind="needs_setup",
            config_path=config_path,
            has_config=has_config,
            missing_env_vars=missing_env,
            providers_with_key_set=_providers_with_key_set(),
            session_count=session_count,
            log_dir=log_dir,
        )

    kind = "has_sessions" if session_count > 0 else "no_sessions"
    return WizardState(
        kind=kind,
        config_path=config_path,
        has_config=True,
        providers_with_key_set=_providers_with_key_set(),
        session_count=session_count,
        log_dir=log_dir,
    )


# ---------------------------------------------------------------------------
# Setup application — write config + env file
# ---------------------------------------------------------------------------

_TEANE_HOME_DIR_ENV = "TEANE_HOME"


def _teane_home_dir() -> str:
    """Resolve the ~/.teane directory (or ``$TEANE_HOME`` override).
    Used only for the wizard's env-var sidecar; the harness itself
    still uses ``~/.harness/`` for its state (see [[project_teane_brand]])."""
    override = os.environ.get(_TEANE_HOME_DIR_ENV, "").strip()
    if override:
        return os.path.expanduser(override)
    return os.path.expanduser(os.path.join("~", ".teane"))


_ENV_KEY_SAFE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_ENV_VAL_UNSAFE = re.compile(r"[\r\n\x00]")


def _validate_env_pair(name: str, value: str) -> None:
    """Refuse env-var names/values that would break a sourceable
    ``env.sh``. Names must be shell-legal; values must not contain
    control characters that could smuggle extra statements past the
    single-quote escape."""
    if not _ENV_KEY_SAFE.match(name):
        raise ValueError(f"unsafe env var name: {name!r}")
    if _ENV_VAL_UNSAFE.search(value):
        raise ValueError("env var value contains a control character")


def write_env_sh(pairs: dict[str, str], *, dest: Optional[str] = None) -> str:
    """Write a sourceable shell env file at ``~/.teane/env.sh`` (or
    ``dest``). Uses ``export VAR='value'`` with the value single-quoted
    and single quotes escaped POSIX-portably (``'\\''``).

    Overwrites existing values for the given keys; leaves any other
    exports in the file untouched so a user who has hand-tuned the
    file doesn't lose their changes.

    Sets mode 0600 (owner-read/write only) — the file may contain
    API keys.

    Returns the absolute path written.
    """
    if not pairs:
        return ""
    for name, value in pairs.items():
        _validate_env_pair(name, str(value))
    path = os.path.abspath(dest) if dest else os.path.join(_teane_home_dir(), "env.sh")
    os.makedirs(os.path.dirname(path), exist_ok=True)

    existing_lines: list[str] = []
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                existing_lines = f.read().splitlines()
        except OSError:
            existing_lines = []

    def _fmt(name: str, value: str) -> str:
        escaped = str(value).replace("'", "'\\''")
        return f"export {name}='{escaped}'"

    seen: set[str] = set()
    out: list[str] = []
    export_re = re.compile(r"^\s*export\s+([A-Z][A-Z0-9_]*)=")
    for line in existing_lines:
        m = export_re.match(line)
        if m and m.group(1) in pairs:
            out.append(_fmt(m.group(1), pairs[m.group(1)]))
            seen.add(m.group(1))
        else:
            out.append(line)
    # Header if this is a fresh file.
    if not existing_lines:
        out.append("# Generated by teane web wizard. `source ~/.teane/env.sh`")
        out.append("# to make API keys available to the CLI. Regenerate any time.")
    for name, value in pairs.items():
        if name in seen:
            continue
        out.append(_fmt(name, value))

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out).rstrip("\n") + "\n")
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    return path


def read_env_sh(*, path: Optional[str] = None) -> dict[str, str]:
    """The ``export NAME='value'`` pairs in ``~/.teane/env.sh`` (or
    ``path``). Reads only lines :func:`write_env_sh` could have written;
    anything else in the file is ignored, never executed."""
    path = path or os.path.join(_teane_home_dir(), "env.sh")
    pairs: dict[str, str] = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return pairs
    line_re = re.compile(r"^\s*export\s+([A-Z][A-Z0-9_]*)='((?:[^']|'\\'')*)'\s*$")
    for line in lines:
        m = line_re.match(line)
        if m:
            pairs[m.group(1)] = m.group(2).replace("'\\''", "'")
    return pairs


def load_env_sh_into_environ(*, path: Optional[str] = None) -> list[str]:
    """Put the wizard's saved keys into this process's environment so
    runs the dashboard starts can use them after a restart. A variable
    that is already set wins. Returns the names that were added."""
    added: list[str] = []
    for name, value in read_env_sh(path=path).items():
        if not os.environ.get(name, "").strip() and value.strip():
            os.environ[name] = value
            added.append(name)
    return added


@dataclass
class ApplyResult:
    """What :func:`apply_wizard_choice` did (or refused to do)."""

    ok: bool
    config_path: str = ""
    env_sh_path: str = ""
    error: str = ""
    backup_path: str = ""


_ROUTING_MODEL_SUFFIXES = ("_primary", "_fallback")


def _pick_model_key(provider: str, models: Any) -> str:
    """The model the wizard routes to for ``provider``: its default when
    the config's ``models`` registry has it, else the first registry
    entry of that provider. Empty when the registry has none."""
    if not isinstance(models, dict):
        return ""
    default = DEFAULT_MODELS_BY_PROVIDER[provider]
    if default in models:
        return default
    for key in sorted(models):
        spec = models[key]
        if isinstance(spec, dict) and str(spec.get("provider", "")).lower() == provider:
            return str(key)
    return ""


def _route_everything_to(routing: dict[str, Any], model_key: str) -> dict[str, Any]:
    """Every model slot that is in use points at ``model_key``. A slot
    left on the old provider would keep asking for that provider's key.
    Empty slots stay empty; modes and flags are not touched."""
    out = dict(routing)
    for field_name, value in routing.items():
        if (
            field_name.endswith(_ROUTING_MODEL_SUFFIXES)
            and isinstance(value, str) and value.strip()
        ):
            out[field_name] = model_key
    return out


def apply_wizard_choice(
    *,
    provider: str,
    api_key: str,
    dashboard_cfg: Any,
    dest_config_path: Optional[str] = None,
    dest_env_sh_path: Optional[str] = None,
    validate: bool = True,
) -> ApplyResult:
    """Make ``provider`` usable: save its API key to ``~/.teane/env.sh``
    and, when the config does not already use that provider, point the
    model routing at it.

    The existing ``config.json`` is the base and is never replaced by a
    stub: only ``model_routing`` model slots change, everything else is
    kept. The result is validated BEFORE anything is written, so a
    refusal leaves the config and the key file as they were; a change
    keeps the previous file next to it as ``config.json.bak-<time>``.

    The key goes into the sidecar, never into ``config.json``.
    """
    import copy
    import time as _time
    import uuid as _uuid

    from harness.cli import (
        _expand_env_placeholders, _get_global_config_path, _strip_comments,
        find_missing_api_keys,
    )

    def _as_loaded(cfg: dict[str, Any]) -> dict[str, Any]:
        # What discover_config sees: comment keys (_help, _comment)
        # dropped and placeholders expanded. The file keeps its comments.
        return _expand_env_placeholders(_strip_comments(cfg))

    provider = (provider or "").strip().lower()
    if provider not in DEFAULT_MODELS_BY_PROVIDER:
        return ApplyResult(
            ok=False,
            error=(
                f"unknown provider {provider!r}; "
                f"pick one of {sorted(DEFAULT_MODELS_BY_PROVIDER)}"
            ),
        )
    api_key = (api_key or "").strip()
    env_var = PROVIDER_ENV_VAR[provider]
    if provider not in _LOCAL_PROVIDERS and not api_key:
        return ApplyResult(ok=False, error=f"{env_var} is required for {provider}")

    configured = getattr(dashboard_cfg, "config_path", "") or ""
    config_path = os.path.abspath(os.path.expanduser(
        dest_config_path or configured or _get_global_config_path()
    ))
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        return ApplyResult(
            ok=False, config_path=config_path,
            error=(
                f"cannot read {config_path}: {exc}. The wizard changes the "
                f"existing config and will not replace it with a stub; "
                f"restore it first (git checkout config/config.json)."
            ),
        )
    if not isinstance(existing, dict):
        return ApplyResult(
            ok=False, config_path=config_path,
            error=f"{config_path} is not a JSON object; restore it first.",
        )

    # The key is set while validating (the validator wants it), and put
    # back if anything fails.
    previous_env = os.environ.get(env_var) if env_var else None
    if env_var and api_key:
        os.environ[env_var] = api_key

    def _undo_env() -> None:
        if not env_var:
            return
        if previous_env is None:
            os.environ.pop(env_var, None)
        else:
            os.environ[env_var] = previous_env

    # A config that already routes to this provider only lacked its key.
    config_already_uses_provider = False
    if env_var:
        saved = os.environ.pop(env_var, None)
        try:
            config_already_uses_provider = env_var in (find_missing_api_keys(_as_loaded(existing)) or {})
        finally:
            if saved is not None:
                os.environ[env_var] = saved
    elif provider in _LOCAL_PROVIDERS:
        config_already_uses_provider = any(
            isinstance(v, str) and v.startswith(f"{provider}:")
            for k, v in (existing.get("model_routing") or {}).items()
            if k.endswith(_ROUTING_MODEL_SUFFIXES)
        )

    updated = copy.deepcopy(existing)
    changed = False
    if not config_already_uses_provider:
        model_key = _pick_model_key(provider, existing.get("models"))
        if not model_key:
            _undo_env()
            return ApplyResult(
                ok=False, config_path=config_path,
                error=(
                    f"{config_path} has no {provider} model under 'models'. "
                    f"Add one there, or pick a provider it already lists."
                ),
            )
        routing = existing.get("model_routing")
        if not isinstance(routing, dict):
            _undo_env()
            return ApplyResult(
                ok=False, config_path=config_path,
                error=f"{config_path} has no model_routing section to point at {provider}.",
            )
        updated["model_routing"] = _route_everything_to(routing, model_key)
        changed = updated != existing

    if validate:
        try:
            from harness.cli import validate_config_strict
            validate_config_strict(_as_loaded(updated), source=config_path)
        except Exception as exc:  # noqa: BLE001
            _undo_env()
            return ApplyResult(
                ok=False, config_path=config_path,
                error=f"the config would not pass strict validation, nothing was changed: {exc}",
            )

    env_sh_path = ""
    if env_var and api_key:
        try:
            env_sh_path = write_env_sh({env_var: api_key}, dest=dest_env_sh_path)
        except ValueError as exc:
            _undo_env()
            return ApplyResult(ok=False, config_path=config_path, error=str(exc))
        except OSError as exc:
            _undo_env()
            return ApplyResult(
                ok=False, config_path=config_path,
                error=f"could not write env sidecar: {exc}",
            )

    backup_path = ""
    if changed:
        backup_path = f"{config_path}.bak-{_time.strftime('%Y%m%dT%H%M%S')}"
        tmp = f"{config_path}.{os.getpid()}.{_uuid.uuid4().hex[:8]}.tmp"
        try:
            shutil.copy2(config_path, backup_path)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(updated, f, indent=4, ensure_ascii=False)
                f.write("\n")
            os.replace(tmp, config_path)
        except OSError as exc:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return ApplyResult(
                ok=False, config_path=config_path, env_sh_path=env_sh_path,
                error=f"config write failed: {exc}",
            )

    return ApplyResult(
        ok=True, config_path=config_path, env_sh_path=env_sh_path,
        backup_path=backup_path,
    )


# ---------------------------------------------------------------------------
# Starter templates
# ---------------------------------------------------------------------------

_TEMPLATES_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "static", "templates"
)


@dataclass(frozen=True)
class StarterTemplate:
    """One entry on the 'no sessions yet — try one of these' page."""

    slug: str
    title: str
    description: str
    prompt: str
    suggested_workspace: str = ""


def load_starter_templates(*, templates_dir: Optional[str] = None) -> list[StarterTemplate]:
    """Load every ``starter-*.json`` descriptor. Sorted by title so
    the page order is deterministic."""
    root = templates_dir or _TEMPLATES_DIR
    if not os.path.isdir(root):
        return []
    out: list[StarterTemplate] = []
    for entry in sorted(os.listdir(root)):
        if not entry.startswith("starter-") or not entry.endswith(".json"):
            continue
        path = os.path.join(root, entry)
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("[wizard] skipping bad template %s: %s", entry, exc)
            continue
        if not isinstance(raw, dict):
            continue
        slug = entry.removeprefix("starter-").removesuffix(".json")
        try:
            out.append(StarterTemplate(
                slug=slug,
                title=str(raw.get("title", slug)),
                description=str(raw.get("description", "")),
                prompt=str(raw.get("prompt", "")),
                suggested_workspace=str(raw.get("suggested_workspace", "")),
            ))
        except Exception as exc:  # noqa: BLE001
            logger.warning("[wizard] skipping malformed template %s: %s", entry, exc)
    out.sort(key=lambda t: t.title)
    return out
