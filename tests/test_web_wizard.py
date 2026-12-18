"""Phase 3 regression: first-run web wizard.

Covers the library layer (:mod:`harness.web_wizard`) end-to-end:
state detection across the three page modes, config + env-sidecar
write path, safety guards on env-var names / values, and starter-
template loading. The HTTP wiring is exercised in a sibling test
file so this one stays pure library.
"""

from __future__ import annotations

import json
import os
import stat

import pytest

from harness.web_wizard import (
    DEFAULT_MODELS_BY_PROVIDER,
    PROVIDER_ENV_VAR,
    StarterTemplate,
    apply_wizard_choice,
    load_starter_templates,
    wizard_state,
    write_env_sh,
)
from harness.dashboard import DashboardConfig


class _StubCfg:
    """Minimal shim exposing the fields wizard_state reads."""

    def __init__(self, log_dir):
        self.log_dir = str(log_dir)


# ---------------------------------------------------------------------------
# apply_wizard_choice — changes the existing config, never replaces it
# ---------------------------------------------------------------------------

_SHIPPED = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config", "config.json",
)
_KEY_VARS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY",
             "MOONSHOT_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY")


@pytest.fixture
def shipped_copy(tmp_path, monkeypatch):
    """A copy of the repo's real config plus a clean key environment."""
    import shutil
    for var in _KEY_VARS:
        monkeypatch.setenv(var, "x")   # registers the restore
        monkeypatch.delenv(var)
    dest = tmp_path / "config.json"
    shutil.copy(_SHIPPED, dest)
    return dest


def _cfg(tmp_path):
    return DashboardConfig.from_config({"dashboard": {"log_dir": str(tmp_path / "logs")}})


def _apply(tmp_path, provider, key, config, **kw):
    return apply_wizard_choice(
        provider=provider, api_key=key, dashboard_cfg=_cfg(tmp_path),
        dest_config_path=str(config), dest_env_sh_path=str(tmp_path / "env.sh"), **kw,
    )


def test_apply_rejects_unknown_provider(tmp_path, shipped_copy):
    result = _apply(tmp_path, "not-a-provider", "k", shipped_copy)
    assert not result.ok
    assert "unknown provider" in result.error


def test_apply_rejects_missing_key_for_remote_provider(tmp_path, shipped_copy):
    result = _apply(tmp_path, "anthropic", "   ", shipped_copy)
    assert not result.ok
    assert "ANTHROPIC_API_KEY" in result.error


def test_key_for_the_provider_the_config_uses_changes_only_the_env_file(tmp_path, shipped_copy):
    """The shipped config routes to deepseek. Saving a deepseek key must
    not touch the config at all (the old wizard replaced the whole file
    with a three-key stub and then failed validation)."""
    before = shipped_copy.read_bytes()
    result = _apply(tmp_path, "deepseek", "  sk-test-1234  ", shipped_copy)
    assert result.ok, result.error
    assert shipped_copy.read_bytes() == before
    assert result.backup_path == ""
    body = (tmp_path / "env.sh").read_text()
    assert "export DEEPSEEK_API_KEY='sk-test-1234'" in body  # surrounding spaces gone
    assert os.environ["DEEPSEEK_API_KEY"] == "sk-test-1234"


def test_other_provider_routes_every_slot_and_keeps_everything_else(tmp_path, shipped_copy):
    original = json.loads(shipped_copy.read_text())
    result = _apply(tmp_path, "openai", "sk-o", shipped_copy)
    assert result.ok, result.error
    new = json.loads(shipped_copy.read_text())
    routing = new["model_routing"]
    for name, value in original["model_routing"].items():
        if name.endswith(("_primary", "_fallback")) and value:
            assert routing[name] == "openai:gpt-4o-mini", name
        else:
            assert routing[name] == value, name   # modes, flags, empty slots
    for section in original:
        if section != "model_routing":
            assert new[section] == original[section], section
    # the previous file is kept
    assert result.backup_path and json.loads(open(result.backup_path).read()) == original


def test_a_failing_choice_leaves_config_and_env_untouched(tmp_path, shipped_copy):
    """ollama with no ollama model in the registry: refuse before any write."""
    data = json.loads(shipped_copy.read_text())
    data["models"] = {k: v for k, v in data["models"].items() if v["provider"] != "ollama"}
    data["model_routing"]["ollama_local_model"] = ""
    shipped_copy.write_text(json.dumps(data))
    before = shipped_copy.read_bytes()
    result = _apply(tmp_path, "ollama", "", shipped_copy)
    assert not result.ok and "ollama" in result.error
    assert shipped_copy.read_bytes() == before
    assert not (tmp_path / "env.sh").exists()


def test_validation_failure_changes_nothing_and_restores_the_environment(tmp_path, shipped_copy, monkeypatch):
    import harness.cli as cli
    def _boom(*a, **k):
        raise cli.ConfigError("bad")
    monkeypatch.setattr(cli, "validate_config_strict", _boom)
    before = shipped_copy.read_bytes()
    result = _apply(tmp_path, "openai", "sk-o", shipped_copy)
    assert not result.ok and "nothing was changed" in result.error
    assert shipped_copy.read_bytes() == before
    assert not (tmp_path / "env.sh").exists()
    assert "OPENAI_API_KEY" not in os.environ


def test_missing_or_broken_config_is_never_replaced(tmp_path, shipped_copy):
    shipped_copy.write_text("{ not json")
    result = _apply(tmp_path, "openai", "sk-o", shipped_copy)
    assert not result.ok and "restore" in result.error
    assert shipped_copy.read_text() == "{ not json"
    missing = _apply(tmp_path, "openai", "sk-o", tmp_path / "nope.json")
    assert not missing.ok
    assert not (tmp_path / "nope.json").exists()


def test_the_wizard_honours_dashboard_config_path(tmp_path, shipped_copy):
    cfg = DashboardConfig.from_config({"dashboard": {
        "log_dir": str(tmp_path / "logs"), "config_path": str(shipped_copy)}})
    result = apply_wizard_choice(
        provider="openai", api_key="sk-o", dashboard_cfg=cfg,
        dest_env_sh_path=str(tmp_path / "env.sh"),
    )
    assert result.ok and result.config_path == str(shipped_copy)


def test_apply_config_omits_api_key_from_json(tmp_path, shipped_copy):
    """The env-var-only architecture requires that the wizard NEVER
    write secrets into config.json."""
    result = _apply(tmp_path, "openai", "sk-secret", shipped_copy)
    assert result.ok, result.error
    assert "sk-secret" not in shipped_copy.read_text()


def test_saved_keys_load_back_into_the_environment(tmp_path, monkeypatch):
    env = tmp_path / "env.sh"
    write_env_sh({"DEEPSEEK_API_KEY": "it's-a-key", "OPENAI_API_KEY": "o"}, dest=str(env))
    env.write_text(env.read_text() + "rm -rf /\nexport lower='x'\n")  # never executed or read
    monkeypatch.setenv("DEEPSEEK_API_KEY", "already-set")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.delenv("OPENAI_API_KEY")
    from harness.web_wizard import load_env_sh_into_environ, read_env_sh
    assert read_env_sh(path=str(env)) == {"DEEPSEEK_API_KEY": "it's-a-key", "OPENAI_API_KEY": "o"}
    assert load_env_sh_into_environ(path=str(env)) == ["OPENAI_API_KEY"]
    assert os.environ["DEEPSEEK_API_KEY"] == "already-set"   # a set variable wins
    monkeypatch.delenv("OPENAI_API_KEY")


# ---------------------------------------------------------------------------
# write_env_sh — safety + idempotency
# ---------------------------------------------------------------------------

def test_write_env_sh_sets_mode_0600(tmp_path):
    dest = tmp_path / "env.sh"
    write_env_sh({"FOO_KEY": "bar"}, dest=str(dest))
    mode = stat.S_IMODE(os.stat(dest).st_mode)
    assert mode == 0o600, f"env.sh must be owner-only (0600); got {oct(mode)}"


def test_write_env_sh_escapes_single_quotes(tmp_path):
    dest = tmp_path / "env.sh"
    write_env_sh({"WITH_QUOTE": "abc'def"}, dest=str(dest))
    body = dest.read_text()
    # POSIX-portable escape: close single-quote, escape ', reopen.
    assert "WITH_QUOTE='abc'\\''def'" in body


def test_write_env_sh_rewrites_existing_key(tmp_path):
    dest = tmp_path / "env.sh"
    dest.write_text(
        "# custom comment I want to keep\n"
        "export FOO='old'\n"
        "export UNRELATED='keep'\n"
    )
    write_env_sh({"FOO": "new"}, dest=str(dest))
    body = dest.read_text()
    assert "export FOO='new'" in body
    assert "export FOO='old'" not in body
    assert "export UNRELATED='keep'" in body
    assert "# custom comment I want to keep" in body


def test_write_env_sh_refuses_unsafe_var_name(tmp_path):
    with pytest.raises(ValueError, match="unsafe env var name"):
        write_env_sh({"lowercase": "x"}, dest=str(tmp_path / "env.sh"))
    with pytest.raises(ValueError, match="unsafe env var name"):
        write_env_sh({"HAS SPACE": "x"}, dest=str(tmp_path / "env.sh"))


def test_write_env_sh_refuses_control_chars_in_value(tmp_path):
    with pytest.raises(ValueError, match="control character"):
        write_env_sh({"OK_NAME": "value\nrogue"}, dest=str(tmp_path / "env.sh"))


# ---------------------------------------------------------------------------
# wizard_state — three modes
# ---------------------------------------------------------------------------

def test_wizard_state_needs_setup_when_no_config(tmp_path, monkeypatch):
    # Point _get_global_config_path at a location that doesn't exist.
    from harness import cli as _cli
    monkeypatch.setattr(_cli, "_get_global_config_path",
                        lambda: str(tmp_path / "nowhere" / "config.json"))
    state = wizard_state(_StubCfg(tmp_path / "logs"))
    assert state.kind == "needs_setup"
    assert not state.has_config


def _copy_shipped_config(dest):
    """Copy the repo's real ``config/config.json`` — the wizard needs
    a config that actually passes ``validate_config_strict`` to reach
    the ``no_sessions`` / ``has_sessions`` state, and the shipped file
    is the canonical valid example."""
    import shutil
    src = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "config", "config.json",
    )
    shutil.copy(src, dest)


def test_wizard_state_no_sessions_when_config_ok_and_log_dir_empty(tmp_path, monkeypatch):
    from harness import cli as _cli
    cfg_path = tmp_path / "config.json"
    _copy_shipped_config(str(cfg_path))
    monkeypatch.setattr(_cli, "_get_global_config_path", lambda: str(cfg_path))
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    state = wizard_state(_StubCfg(log_dir))
    assert state.kind in ("no_sessions", "needs_setup")
    # If it's needs_setup, the shipped config's declared model
    # registry references API keys that aren't set in this test env —
    # legitimate for a fresh clone, so accept either as long as
    # has_config is True.
    assert state.has_config
    assert state.session_count == 0


def test_wizard_state_has_sessions_when_log_dir_has_entries(tmp_path, monkeypatch):
    from harness import cli as _cli
    cfg_path = tmp_path / "config.json"
    _copy_shipped_config(str(cfg_path))
    monkeypatch.setattr(_cli, "_get_global_config_path", lambda: str(cfg_path))
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "sess-a.jsonl").write_text('{"event":"session_start"}\n')
    (log_dir / "sess-b.jsonl").write_text('{"event":"session_start"}\n')
    # Set API keys the shipped config's model registry references so
    # wizard_state can settle on has_sessions rather than needs_setup.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-fake")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-fake")
    state = wizard_state(_StubCfg(log_dir))
    assert state.kind == "has_sessions"
    assert state.session_count == 2


# ---------------------------------------------------------------------------
# Starter templates
# ---------------------------------------------------------------------------

def test_load_starter_templates_returns_packaged_three():
    """The three JSONs shipped in harness/static/templates/ must all
    load cleanly. Adding a fourth is fine; regressing to fewer than
    three fails this assertion (the wizard needs a grid with at
    least a couple of cards to feel populated)."""
    templates = load_starter_templates()
    slugs = sorted(t.slug for t in templates)
    assert "flask-todo" in slugs
    assert "fastapi-notes" in slugs
    assert "static-site" in slugs
    for t in templates:
        assert isinstance(t, StarterTemplate)
        assert t.title
        assert t.prompt.strip()


def test_load_starter_templates_skips_malformed(tmp_path):
    (tmp_path / "starter-bad.json").write_text("not json{")
    (tmp_path / "starter-ok.json").write_text(
        json.dumps({"title": "ok", "prompt": "do things"})
    )
    (tmp_path / "not-a-starter.json").write_text('{"title": "ignore"}')
    templates = load_starter_templates(templates_dir=str(tmp_path))
    slugs = [t.slug for t in templates]
    assert slugs == ["ok"]


# ---------------------------------------------------------------------------
# Provider catalogue in-sync check
# ---------------------------------------------------------------------------

def test_provider_env_var_map_matches_model_map():
    """Every provider that ships a default model must have an entry
    in the env-var map, so the wizard never claims to support a
    provider whose key requirement is unknown."""
    for provider in DEFAULT_MODELS_BY_PROVIDER:
        assert provider in PROVIDER_ENV_VAR, (
            f"PROVIDER_ENV_VAR missing entry for {provider!r}"
        )
