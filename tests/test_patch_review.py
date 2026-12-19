"""Fixes from the review of ``teane patch``.

Each class names the fault it covers. None of them changes what
``teane build`` does; the build-side checks at the end say so.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import stat
import subprocess

import pytest

from harness import graph as graph_mod
from harness.graph import route_after_ingest, route_after_start
from harness.security import GitGuardian
from harness.spec_files import read_change_request_file


def _git(path, *args):
    return subprocess.run(
        ["git", "-C", str(path), *args], capture_output=True, text=True, check=True,
    ).stdout


@pytest.fixture
def repo(tmp_path):
    """A git repository with one commit on ``main``."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "t")
    (root / "app.py").write_text("print(1)\n")
    (root / ".gitignore").write_text(".env\n.harness_session.lock\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "init")
    return root


# ---------------------------------------------------------------------------
# Routing: change requests are read before anything else
# ---------------------------------------------------------------------------

class TestPatchRouting:

    def test_change_requests_come_before_spec_generation(self):
        state = {"flow": "patch", "generate_specs": True, "change_request_mode": True}
        assert route_after_start(state) == "ingest_change_requests_node"

    def test_spec_generation_without_change_requests_still_goes_first(self):
        state = {"flow": "patch", "generate_specs": True, "change_request_mode": False}
        assert route_after_start(state) == "reverse_spec_node"

    def test_after_ingest_generating_specs_goes_to_reverse_spec(self):
        assert route_after_ingest(
            {"flow": "patch", "generate_specs": True}) == "reverse_spec_node"

    def test_after_ingest_with_specs_goes_to_the_architecture_pass(self):
        assert route_after_ingest(
            {"flow": "patch", "generate_specs": False}) == "reverse_engineer_architecture_node"
        assert route_after_ingest({"flow": "build"}) == "reverse_engineer_architecture_node"

    def test_after_a_failed_ingest_the_run_ends(self):
        assert route_after_ingest(
            {"flow": "patch", "generate_specs": True,
             "change_requests_aborted": True}) == "__end__"

    def test_the_compiled_graph_reaches_both_spec_nodes_from_ingest(self):
        graph = graph_mod.build_graph().compile().get_graph()
        targets = {e.target for e in graph.edges if e.source == "ingest_change_requests_node"}
        assert {"reverse_spec_node", "reverse_engineer_architecture_node"} <= targets


# ---------------------------------------------------------------------------
# Reading a change request
# ---------------------------------------------------------------------------

class TestReadChangeRequest:

    def test_plain_utf8_and_bom_and_utf16(self, tmp_path):
        (tmp_path / "a.txt").write_text("add a thing", encoding="utf-8")
        (tmp_path / "b.txt").write_bytes(b"\xef\xbb\xbfwith bom")
        (tmp_path / "c.txt").write_text("windows notepad", encoding="utf-16")
        assert read_change_request_file(str(tmp_path / "a.txt")) == "add a thing"
        assert read_change_request_file(str(tmp_path / "b.txt")) == "with bom"
        assert read_change_request_file(str(tmp_path / "c.txt")) == "windows notepad"

    @pytest.mark.parametrize("name, data, words", [
        ("empty.txt", b"", "no text"),
        ("blank.md", b"  \n\n", "no text"),
        ("binary.txt", b"abc\x00\x01\x02def", "binary"),
        ("latin1.txt", "caf\xe9 au lait".encode("latin-1"), "UTF-8"),
    ])
    def test_unusable_files_say_why(self, tmp_path, name, data, words):
        path = tmp_path / name
        path.write_bytes(data)
        with pytest.raises(ValueError, match=words):
            read_change_request_file(str(path))

    def test_over_the_limit(self, tmp_path):
        path = tmp_path / "big.txt"
        path.write_text("x" * 50)
        with pytest.raises(ValueError, match="max_file_chars"):
            read_change_request_file(str(path), max_chars=10)
        assert read_change_request_file(str(path), max_chars=50) == "x" * 50

    def test_corrupt_pdf(self, tmp_path):
        path = tmp_path / "x.pdf"
        path.write_bytes(b"not a pdf")
        with pytest.raises(ValueError):
            read_change_request_file(str(path))


def _ingest_state(cr_dir, **extra):
    return {
        "change_request_mode": True,
        "change_requests_dir_abs": str(cr_dir),
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "seed"}],
        **extra,
    }


class TestIngestKeepsUnreadableRequestsPending:

    def test_an_unreadable_request_is_not_numbered_or_used(self, tmp_path, capsys):
        cr = tmp_path / "change_requests"
        cr.mkdir()
        (cr / "a-good.txt").write_text("fix the login")
        (cr / "b-bad.txt").write_bytes(b"\x00\x00binary")
        out = asyncio.run(graph_mod.ingest_change_requests_node(_ingest_state(cr)))
        records = out["change_request_files"]
        assert [r["original_name"] for r in records] == ["a-good.txt"]
        assert "b-bad.txt" not in out["messages"][1]["content"]
        assert "b-bad.txt" in capsys.readouterr().err
        assert not out.get("change_requests_aborted")

    def test_when_none_can_be_read_the_run_stops(self, tmp_path):
        cr = tmp_path / "change_requests"
        cr.mkdir()
        (cr / "only.txt").write_bytes(b"")
        out = asyncio.run(graph_mod.ingest_change_requests_node(_ingest_state(cr)))
        assert out["change_requests_aborted"] is True
        assert out["exit_code"] == 1
        assert out["change_request_files"] == []

    def test_the_size_limit_comes_from_config(self, tmp_path):
        cr = tmp_path / "change_requests"
        cr.mkdir()
        (cr / "long.txt").write_text("y" * 100)
        out = asyncio.run(graph_mod.ingest_change_requests_node(
            _ingest_state(cr, change_requests_config={"max_file_chars": 10})))
        assert out["change_requests_aborted"] is True

    def test_an_id_collision_ends_the_run_instead_of_continuing(self, tmp_path):
        cr = tmp_path / "change_requests"
        (cr / "applied" / "s1").mkdir(parents=True)
        (cr / "applied" / "s1" / "CR-3-old.txt").write_text("old")
        (cr / "CR-3-new.txt").write_text("new")
        out = asyncio.run(graph_mod.ingest_change_requests_node(_ingest_state(cr)))
        assert out["change_requests_aborted"] is True
        assert route_after_ingest({"flow": "patch", **out}) == "__end__"


def test_the_config_keys_are_known_and_documented():
    from harness import cli

    assert "max_file_chars" in cli._KNOWN_NESTED_KEYS["change_requests"]
    assert cli._TYPE_SCHEMA["change_requests.max_file_chars"] == (int,)
    here = os.path.dirname(os.path.dirname(__file__))
    with open(os.path.join(here, "config", "config_help.md")) as fh:
        assert "max_file_chars" in fh.read()
    with open(os.path.join(here, "config", "config.json")) as fh:
        assert json.load(fh)["change_requests"]["max_file_chars"] == 200000


# ---------------------------------------------------------------------------
# Reopened stories take the revised criteria
# ---------------------------------------------------------------------------

class TestReopenVerdicts:

    def test_plain_json(self):
        got = graph_mod._parse_reopen_verdicts(
            '{"verdicts": [{"story_key": "STORY-1", "verdict": "reopen"}]}')
        assert got[0]["story_key"] == "STORY-1"

    def test_a_code_fence_with_a_language_tag(self):
        got = graph_mod._parse_reopen_verdicts(
            '```json\n{"verdicts": [{"story_key": "STORY-1", "verdict": "reopen"}]}\n```')
        assert got and got[0]["verdict"] == "reopen"

    def test_prose_around_the_json(self):
        got = graph_mod._parse_reopen_verdicts(
            'Here you go:\n```json\n{"verdicts": []}\n```\nHope that helps.')
        assert got == []

    def test_unreadable_is_none_not_an_empty_list(self):
        assert graph_mod._parse_reopen_verdicts("I cannot decide.") is None


class TestRefreshStoryCriteria:

    def _db(self, tmp_path, monkeypatch):
        from harness import story_state

        monkeypatch.setenv("HARNESS_STATE_DB", str(tmp_path / "state.db"))
        monkeypatch.setattr(story_state, "state_db_path", lambda: str(tmp_path / "state.db"))
        return story_state

    def test_retitled_criteria_are_replaced_and_new_ones_added(self, tmp_path, monkeypatch):
        story_state = self._db(tmp_path, monkeypatch)
        from harness import spec_criteria

        conn = story_state.open_story_db(str(tmp_path))
        story_state.ensure_feature(conn, "app", "f", name="F", description="")
        keys = story_state.create_stories(conn, "app", [{
            "title": "Login", "feature": "f", "description": "d",
            "acceptance_criteria": ["Keeps old rule", "Dropped rule"],
            "depends_on": [], "scope_files": [],
        }])
        spec = tmp_path / "SPEC_REQUIREMENTS.md"
        spec.write_text(
            f"### FEAT-001 — Accounts\n\n#### {keys[0]} — Login\n\n**Acceptance Criteria:**\n\n"
            "- Scenario: Keeps old rule\n  Given a\n  Then b\n"
            "- Scenario: Brand new rule\n  Given c\n  Then d\n")
        changes = spec_criteria.refresh_story_criteria(conn, "app", str(spec), keys)
        story = story_state.get_story(conn, "app", keys[0])
        texts = [a["text"] for a in story_state.list_acceptance_criteria(conn, "app", story["id"])]
        conn.close()
        assert "Dropped rule" not in texts
        assert "Brand new rule" in texts and "Keeps old rule" in texts
        assert changes[keys[0]] == (1, 1)


# ---------------------------------------------------------------------------
# Archive policy
# ---------------------------------------------------------------------------

class TestArchivePolicy:

    def _records(self, tmp_path):
        cr = tmp_path / "change_requests"
        cr.mkdir()
        (cr / "a.txt").write_text("x")
        return cr, [{"cr_id": 1, "original_name": "a.txt", "abs_path": str(cr / "a.txt")}]

    def _finish(self, tmp_path, records, *, exit_code, node_state=None):
        from harness import cli

        state = {
            "change_request_mode": True, "change_request_files": records,
            "archive_target_dir": str(tmp_path / "change_requests" / "applied" / "s"),
            "modified_files": [], "node_state": node_state or {},
        }
        cli._finish_run(
            state, workspace_path=str(tmp_path), session_id="s", flow="patch",
            config={}, prompt="", exit_code=exit_code)

    @pytest.fixture(autouse=True)
    def _quiet(self, monkeypatch):
        from harness import cli

        for name in ("_report_api_criteria", "_report_screen_criteria", "_report_layers",
                     "_report_unwritten_app", "_report_hand_checks", "_report_spec_check",
                     "_report_repeats", "_append_repo_memory_safely"):
            monkeypatch.setattr(cli, name, lambda *a, **k: None)
        from harness import flow_state

        monkeypatch.setattr(flow_state, "record_flow_completion", lambda **k: None)

    def test_a_failed_run_leaves_its_requests_pending(self, tmp_path, capsys):
        cr, records = self._records(tmp_path)
        self._finish(tmp_path, records, exit_code=1)
        assert (cr / "a.txt").is_file()
        assert not (cr / "applied").exists()
        assert "stay in the" in capsys.readouterr().err

    def test_a_finished_run_archives_them(self, tmp_path):
        cr, records = self._records(tmp_path)
        self._finish(tmp_path, records, exit_code=0)
        assert not (cr / "a.txt").exists()
        manifest = json.loads((cr / "applied" / "s" / "manifest.json").read_text())
        assert manifest["status"] == "success"

    def test_a_partial_finish_is_not_called_success(self, tmp_path):
        cr, records = self._records(tmp_path)
        self._finish(tmp_path, records, exit_code=0, node_state={"criteria_unmet": True})
        manifest = json.loads((cr / "applied" / "s" / "manifest.json").read_text())
        assert manifest["status"] == "partial"

    def test_a_second_archive_call_does_not_replace_the_manifest(self, tmp_path):
        from harness import cli

        cr, records = self._records(tmp_path)
        target = str(cr / "applied" / "s")
        cli._archive_consumed_change_requests(
            records, target, session_id="s", status="success", modified_files=["x"])
        first = (cr / "applied" / "s" / "manifest.json").read_text()
        cli._archive_consumed_change_requests(
            records, target, session_id="s", status="success", modified_files=[])
        assert (cr / "applied" / "s" / "manifest.json").read_text() == first


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

class TestPatchCli:

    def test_preflight_runs_after_the_wizard_picks_the_workspace(self, tmp_path):
        from harness import cli

        empty = tmp_path / "empty"
        empty.mkdir()
        args = argparse.Namespace(generate_specs=None)
        assert cli._patch_preflight(args, str(empty), {}) == 2

    def test_a_workspace_that_does_not_exist_is_named(self, tmp_path, capsys):
        from harness import cli

        args = argparse.Namespace(generate_specs=None)
        assert cli._patch_preflight(args, str(tmp_path / "typo"), {}) == 2
        assert "does not exist" in capsys.readouterr().err

    def test_preflight_runs_once(self, tmp_path):
        from harness import cli

        (tmp_path / "app.py").write_text("x = 1\n")
        args = argparse.Namespace(generate_specs=None)
        assert cli._patch_preflight(args, str(tmp_path), {}) is None
        assert args.generate_specs is True  # specs missing -> generated
        (tmp_path / "docs").mkdir()
        (tmp_path / "docs" / "SPEC_REQUIREMENTS.md").write_text("x")
        (tmp_path / "docs" / "SPEC_ARCHITECTURE.md").write_text("x")
        assert cli._patch_preflight(args, str(tmp_path), {}) is None
        assert args.generate_specs is True  # not decided a second time

    def test_messages_name_commands_that_exist(self):
        import inspect

        from harness import cli

        src = inspect.getsource(cli.cmd_run) + inspect.getsource(cli.cmd_gh_issue) \
            if hasattr(cli, "cmd_gh_issue") else inspect.getsource(cli.cmd_run)
        assert "pass --new-build true" not in src

    def test_generate_specs_help_says_either(self):
        from harness import cli

        parser = cli.build_parser() if hasattr(cli, "build_parser") else None
        if parser is None:
            pytest.skip("no parser factory")
        text = parser.format_help()
        assert "only when both spec files are missing" not in text


class TestGithubIssueNumbering:

    def test_archived_numbers_are_taken(self, tmp_path):
        from harness.github_integration import _next_cr_number

        cr = tmp_path / "change_requests"
        (cr / "applied" / "sess").mkdir(parents=True)
        (cr / "applied" / "sess" / "CR-4-old.txt").write_text("x")
        (cr / "CR-2-pending.txt").write_text("x")
        assert _next_cr_number(str(cr)) == 5


# ---------------------------------------------------------------------------
# Git handling (patch with --git true)
# ---------------------------------------------------------------------------

class TestGitGuardianStash:

    def test_the_session_lock_does_not_make_the_tree_dirty(self, repo):
        (repo / ".harness_session.lock").write_text("123")
        guardian = GitGuardian(str(repo))
        assert not guardian.has_uncommitted_changes()
        assert guardian.stash_if_dirty("sess") is False

    def test_a_users_older_stash_is_not_popped(self, repo):
        (repo / "app.py").write_text("print('mine')\n")
        _git(repo, "stash", "push", "-m", "my own stash")
        guardian = GitGuardian(str(repo))
        assert guardian.stash_if_dirty("sess") is False
        assert guardian.pop_stash() is False
        assert "my own stash" in _git(repo, "stash", "list")
        assert (repo / "app.py").read_text() == "print(1)\n"

    def test_its_own_stash_is_given_back(self, repo):
        (repo / "app.py").write_text("print('edited')\n")
        guardian = GitGuardian(str(repo))
        assert guardian.stash_if_dirty("sess") is True
        assert (repo / "app.py").read_text() == "print(1)\n"
        assert guardian.pop_stash() is True
        assert (repo / "app.py").read_text() == "print('edited')\n"

    def test_resume_takes_over_the_original_runs_stash(self, repo):
        (repo / "app.py").write_text("print('edited')\n")
        GitGuardian(str(repo)).stash_if_dirty("sess")
        resumed = GitGuardian(str(repo))
        assert resumed.expect_stash("sess") is True
        assert resumed.pop_stash() is True
        assert (repo / "app.py").read_text() == "print('edited')\n"


class TestGitGuardianBranch:

    def test_another_sessions_branch_is_not_reused_or_deleted(self, repo):
        first = GitGuardian(str(repo))
        assert first.create_patch_branch("abcdefgh-1111")
        _git(repo, "checkout", "-q", "main")
        second = GitGuardian(str(repo))
        assert second.create_patch_branch("abcdefgh-2222")
        assert second.patch_branch != first.patch_branch
        second.rollback([])
        assert first.patch_branch in _git(repo, "branch", "--list")

    def test_a_resumed_session_reuses_its_own_branch(self, repo):
        first = GitGuardian(str(repo))
        first.create_patch_branch("abcdefgh-1111")
        _git(repo, "checkout", "-q", "main")
        again = GitGuardian(str(repo))
        assert again.create_patch_branch("abcdefgh-1111", resume=True)
        assert again.patch_branch == first.patch_branch

    def test_detached_head_says_why(self, repo):
        sha = _git(repo, "rev-parse", "HEAD").strip()
        _git(repo, "checkout", "-q", "--detach", sha)
        guardian = GitGuardian(str(repo))
        assert guardian.create_patch_branch("s") is False
        assert "detached" in guardian.unavailable_reason

    def test_not_a_repository_says_why(self, tmp_path):
        guardian = GitGuardian(str(tmp_path))
        assert guardian.create_patch_branch("s") is False
        assert "not a git repository" in guardian.unavailable_reason

    def test_a_failed_commit_keeps_the_workspace_on_the_patch_branch(self, repo):
        guardian = GitGuardian(str(repo))
        guardian.create_patch_branch("sess1234")
        (repo / "app.py").write_text("print(2)\n")
        hook = repo / ".git" / "hooks" / "pre-commit"
        hook.write_text("#!/bin/sh\nexit 1\n")
        hook.chmod(0o755)
        assert guardian.commit_all_changes("sess1234", ["app.py"], 0) is False
        assert guardian.last_error
        assert guardian.restore_original_branch() is False
        assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD").strip() == guardian.patch_branch


class TestRollbackKeepsTheUsersFiles:

    def test_an_ignored_file_the_run_edited_is_left_in_place(self, repo):
        (repo / ".env").write_text("SECRET=1\n")
        guardian = GitGuardian(str(repo))
        guardian.create_patch_branch("sess1234")
        (repo / ".env").write_text("SECRET=2\n")
        (repo / "new.py").write_text("x = 1\n")
        guardian.rollback([".env", "new.py"])
        assert (repo / ".env").read_text() == "SECRET=2\n"   # the user's, kept
        assert not (repo / "new.py").exists()               # created by the run, removed

    def test_a_previously_untracked_file_survives(self, repo):
        (repo / "notes.txt").write_text("mine")
        guardian = GitGuardian(str(repo))
        guardian.create_patch_branch("sess1234")
        guardian.rollback(["notes.txt"])
        assert (repo / "notes.txt").read_text() == "mine"


class TestFailedPatchKeepsItsWork:

    def test_what_a_failed_patch_completed_is_committed_on_its_branch(self, repo, capsys):
        from harness import cli

        guardian = GitGuardian(str(repo))
        guardian.create_patch_branch("sess1234")
        (repo / "app.py").write_text("print('half done')\n")
        cli._keep_failed_patch(guardian, "sess1234", ["app.py"], str(repo), 1)
        assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD").strip() == "main"
        assert (repo / "app.py").read_text() == "print(1)\n"
        assert "half done" in _git(repo, "show", f"{guardian.patch_branch}:app.py")
        assert guardian.patch_branch in capsys.readouterr().err

    def test_success_names_the_branch_to_merge(self, repo, capsys):
        from harness import cli

        guardian = GitGuardian(str(repo))
        guardian.create_patch_branch("sess1234")
        cli._say_where_the_patch_is(guardian, committed=True, flow="patch")
        assert "git merge" in capsys.readouterr().err
        cli._say_where_the_patch_is(guardian, committed=True, flow="build")
        assert capsys.readouterr().err == ""


class TestStageOnlyThePatch:

    def test_patch_commits_leave_unrelated_files_alone(self, repo):
        from harness import story_loop

        (repo / "app.py").write_text("print(2)\n")
        (repo / "users_notes.txt").write_text("not the patch's")
        (repo / ".harness_session.lock").write_text("1")
        sha = story_loop._stage_and_commit(
            str(repo), "BATCH-1", "t", paths=["app.py", ".harness_session.lock"])
        assert sha
        assert _git(repo, "show", "--name-only", "--format=", "HEAD").split() == ["app.py"]

    def test_build_commits_still_take_everything_but_the_lock(self, repo):
        from harness import story_loop

        (repo / "new.py").write_text("x = 1\n")
        (repo / ".harness_session.lock").write_text("1")
        (repo / ".gitignore").write_text(".env\n")  # lock no longer ignored
        sha = story_loop._stage_and_commit(str(repo), "BATCH-1", "t")
        assert sha
        files = _git(repo, "show", "--name-only", "--format=", "HEAD").split()
        assert "new.py" in files and ".harness_session.lock" not in files

    def test_patch_paths_only_for_patch(self, tmp_path):
        from harness import story_loop

        state = {"flow": "patch", "modified_files": [str(tmp_path / "a.py"), "b.py", "../x"]}
        assert story_loop._patch_paths(state, str(tmp_path)) == ["a.py", "b.py"]
        assert story_loop._patch_paths({"flow": "build", "modified_files": ["a.py"]},
                                       str(tmp_path)) is None


# ---------------------------------------------------------------------------
# Best-of-N: the variants are given what git does not carry
# ---------------------------------------------------------------------------

class TestBestOfSeeding:

    def test_untracked_inputs_are_copied_into_the_worktree(self, tmp_path):
        from harness.best_of_n_runner import seed_worktree

        ws, wt = tmp_path / "ws", tmp_path / "wt"
        (ws / "change_requests" / "applied").mkdir(parents=True)
        (ws / "change_requests" / "a.txt").write_text("do it")
        (ws / "change_requests" / "applied" / "old.txt").write_text("done")
        wt.mkdir()
        seed_worktree(str(ws), str(wt), ["change_requests", "docs"])
        assert (wt / "change_requests" / "a.txt").read_text() == "do it"
        assert not (wt / "change_requests" / "applied").exists()

    def test_the_originals_are_archived_after_a_winner(self, tmp_path):
        from harness import cli

        cr = tmp_path / "change_requests"
        cr.mkdir()
        (cr / "a.txt").write_text("x")
        cli._archive_change_requests_after_best_of(str(tmp_path), "change_requests", "abcdef123456", None)
        assert not (cr / "a.txt").exists()
        assert list((cr / "applied" / "abcdef12").glob("CR-1-*"))


# ---------------------------------------------------------------------------
# Patcher: the user's files keep their mode and line endings
# ---------------------------------------------------------------------------

class TestPatcherKeepsFileStyle:

    def test_mode_is_kept(self, tmp_path):
        from harness.patcher import _awrite

        path = tmp_path / "run.sh"
        path.write_text("echo 1\n")
        path.chmod(0o755)
        asyncio.run(_awrite(str(path), "echo 2\n"))
        assert stat.S_IMODE(path.stat().st_mode) == 0o755
        assert path.read_text() == "echo 2\n"

    def test_a_new_file_is_readable_by_other_users(self, tmp_path, monkeypatch):
        """The temp file is 0600; a new file left that way cannot be read by
        the non-root user an app's container runs as (lumina 01a27566)."""
        from harness import patcher
        from harness.patcher import _awrite

        monkeypatch.setattr(patcher, "_UMASK", 0o022)
        path = tmp_path / "pkg" / "__init__.py"
        path.parent.mkdir()
        asyncio.run(_awrite(str(path), "x = 1\n"))
        assert stat.S_IMODE(path.stat().st_mode) == 0o644
        # a stricter umask is honoured, not overridden
        monkeypatch.setattr(patcher, "_UMASK", 0o077)
        other = tmp_path / "pkg" / "secret.py"
        asyncio.run(_awrite(str(other), "y = 2\n"))
        assert stat.S_IMODE(other.stat().st_mode) == 0o600

    def test_crlf_is_kept(self, tmp_path):
        from harness.patcher import _awrite

        path = tmp_path / "w.txt"
        path.write_bytes(b"one\r\ntwo\r\n")
        asyncio.run(_awrite(str(path), "one\ntwo\nthree\n"))
        assert path.read_bytes() == b"one\r\ntwo\r\nthree\r\n"

    def test_an_lf_file_stays_lf(self, tmp_path):
        from harness.patcher import _awrite

        path = tmp_path / "w.txt"
        path.write_bytes(b"one\ntwo\n")
        asyncio.run(_awrite(str(path), "one\ntwo\nthree\n"))
        assert path.read_bytes() == b"one\ntwo\nthree\n"

    def test_a_new_file_is_written_as_before(self, tmp_path):
        from harness.patcher import _awrite

        path = tmp_path / "new.txt"
        asyncio.run(_awrite(str(path), "a\nb\n"))
        assert path.read_bytes() == b"a\nb\n"

    def test_a_binary_file_is_a_failed_patch_not_a_crash(self, tmp_path):
        from harness.patcher import HybridPatcher, OperationType, PatchBlock

        (tmp_path / "logo.dat").write_bytes(b"\xff\xfe\x00\x81\x80binary")
        patcher = HybridPatcher(str(tmp_path))
        block = PatchBlock(
            operation=OperationType.REPLACE_BLOCK, file="logo.dat",
            search="a", replace="b")
        result = asyncio.run(patcher.apply_patch(block))
        assert result.success is False
        assert "not UTF-8" in (result.error or "")


class TestEnvFileIsNotDeletable:

    def _delete(self, root, name):
        from harness.patcher import HybridPatcher, OperationType, PatchBlock

        return asyncio.run(HybridPatcher(str(root)).apply_patch(
            PatchBlock(operation=OperationType.DELETE_FILE, file=name)))

    def test_a_foreign_repos_env_survives(self, tmp_path):
        (tmp_path / ".env").write_text("SECRET=1\n")
        result = self._delete(tmp_path, ".env")
        assert result.success is False and "environment settings" in result.error
        assert (tmp_path / ".env").exists()

    def test_an_example_file_can_still_be_deleted(self, tmp_path):
        (tmp_path / ".env.example").write_text("A=\n")
        assert self._delete(tmp_path, ".env.example").success is True


class TestOwnedFileNamesIgnoreCase:

    def test_lowercase_makefile_is_the_owned_makefile(self, tmp_path, monkeypatch):
        from harness import appbuild

        monkeypatch.setattr(appbuild, "protected_paths", lambda ws: {"Makefile"})
        assert appbuild.refusal_for(str(tmp_path), "makefile")
        assert appbuild.refusal_for(str(tmp_path), "Makefile")
        assert appbuild.refusal_for(str(tmp_path), "other.txt") == ""


# ---------------------------------------------------------------------------
# Lint gate: a patch does not rewrite the user's files
# ---------------------------------------------------------------------------

class TestLintgateInPatch:

    def test_formatting_of_existing_files_is_off_for_a_patch_whatever_the_config(
            self, tmp_path, monkeypatch):
        from harness import lintgate

        _git(tmp_path, "init", "-q", "-b", "main")
        (tmp_path / "old.py").write_text("x=1\n")
        _git(tmp_path, "add", "-A")
        _git(tmp_path, "-c", "user.email=t@e.c", "-c", "user.name=t", "commit", "-q", "-m", "i")
        (tmp_path / "old.py").write_text("x=2\n")      # modified by the patch
        (tmp_path / "new.py").write_text("y=1\n")      # created by the patch

        seen: list[list[str]] = []

        async def fake_run(cmd, **kw):
            seen.append(list(cmd))
            return 0, b"", b"", False

        monkeypatch.setattr("harness.sandbox.run_subprocess_kill_on_timeout", fake_run)
        monkeypatch.setattr(lintgate, "is_tool_available", lambda c: True)
        # Another test registers its own ".py" formatter globally; use ruff's.
        monkeypatch.setitem(lintgate._DEFAULT_FORMATTERS, ".py", lintgate.FormatterSpec(
            command="ruff", args=["format", "--quiet"], linter_command="ruff",
            linter_args=["check", "--fix", "--quiet"]))
        base = {
            "workspace_path": str(tmp_path), "modified_files": ["old.py", "new.py"],
            "lintgate_config": {"format_modified_files": True}, "messages": [],
        }
        asyncio.run(lintgate.lintgate_node({**base, "flow": "patch"}))
        patch_calls = [c for c in seen if any(a.endswith("old.py") for a in c)]
        assert patch_calls and all("--fix" not in c for c in patch_calls)
        assert not any(a.endswith("old.py") and "format" in c for c in seen for a in c)

        seen.clear()
        asyncio.run(lintgate.lintgate_node({**base, "flow": "build"}))
        build_old = [c for c in seen if any(a.endswith("old.py") for a in c)]
        assert build_old  # the build still formats modified files


# ---------------------------------------------------------------------------
# --git true on a patch must have a branch
# ---------------------------------------------------------------------------

def test_the_null_guardian_has_the_new_interface():
    from harness.cli import _NullGitGuardian

    g = _NullGitGuardian("/x")
    assert g.stash_if_dirty("s") is False and g.expect_stash("s") is False
    assert g.create_patch_branch("s", resume=True) is False
    assert g.branch_ready is False and g.patch_branch is None
