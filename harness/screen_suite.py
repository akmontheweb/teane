"""The build's screen tests, run against a built image (ADR-0016 decisions 4
and 8).

The application is copied out of the image — its server code, its built pages
and its locked dependencies — and served inside the same sandbox container the
build uses, one fresh server and empty database per test. A running deployment
is never opened, so its data is never touched, and a page is given no
credential. What this does not exercise is the image's own operating system and
the deployed database: :func:`harness.appdeploy.verify_stack` starts those.

Two callers: the last step of a build, and ``teane test``. No model is called.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import shutil
import uuid
from typing import Any, Optional

from harness import acceptance_gen as ag
from harness import acceptance_run as ar
from harness import appbuild, appdeploy
from harness import screen_criteria
from harness import screen_probe as sp
from harness import screen_test_files as files
from harness import screen_tests as st
from harness import story_state

logger = logging.getLogger(__name__)

APP_DIR = os.path.join(sp.PROBE_DIR, "app")
_FAILED_DETAIL = "failed against the built image: "
_COPY_TIMEOUT_SECONDS = 300


@dataclasses.dataclass
class SuiteResult:
    """What each criterion that needs a screen check did."""

    image: str = ""
    passed: list[tuple[st.Criterion, str]] = dataclasses.field(default_factory=list)
    failed: list[tuple[st.Criterion, dict[str, Any]]] = dataclasses.field(default_factory=list)
    #: A test exists and did not give an answer: AC key → why.
    unchecked: dict[str, str] = dataclasses.field(default_factory=dict)
    #: There is no test to run: AC key → why.
    untested: dict[str, str] = dataclasses.field(default_factory=dict)
    flaky: list[str] = dataclasses.field(default_factory=list)
    #: Why nothing at all could be run, or ``""``.
    problem: str = ""

    @property
    def ran(self) -> int:
        return len(self.passed) + len(self.failed)


async def extract_app(image: str, dest: str, *, workspace: str) -> str:
    """Copy ``/app`` out of ``image`` to ``dest``. Returns why it could not be
    done, or ``""``. A Docker outage is waited out, then raised (ADR-0011)."""
    from harness import infra

    # Named here: the output mixes the id with warnings, and a create that was
    # cut off prints none.
    container = f"teane-suite-{uuid.uuid4().hex[:12]}"
    attempt = 0
    try:
        while True:
            rc, out = await appdeploy.run_cmd(
                ["docker", "create", "--pull", "never", "--name", container, image],
                cwd=workspace, timeout=_COPY_TIMEOUT_SECONDS)
            if rc == 0:
                break
            if rc == 127:
                raise infra.InfrastructureUnavailable(
                    infra.KIND_DOCKER, out, node="screen_suite")
            hit = infra.classify_output(out)
            if hit is not None and await infra.recover_or_suspend(
                hit, node="screen_suite", workspace_path=workspace, attempt=attempt,
            ):
                attempt += 1
                continue
            return (f"the image {image} cannot be opened (if it was removed, run "
                    f"`teane deploy` again): {out.strip()[-300:]}")
        shutil.rmtree(dest, ignore_errors=True)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        rc, out = await appdeploy.run_cmd(
            ["docker", "cp", f"{container}:/app", dest],
            cwd=workspace, timeout=_COPY_TIMEOUT_SECONDS)
        if rc != 0:
            return f"the application could not be copied out of {image}: {out.strip()[-300:]}"
    finally:
        await appdeploy.run_cmd(
            ["docker", "rm", "-f", "-v", container], cwd=workspace, timeout=60)
    for rel in (appbuild.SERVE_FILE, "server/app/main.py", "client/dist/index.html"):
        if not os.path.isfile(os.path.join(dest, rel)):
            return f"{image} was not built by teane with a frontend: it has no /app/{rel}"
    return ""


def _install_step(app_dir: str) -> str:
    """Install exactly what the image installed."""
    from harness.graph import _uv_venv_prefix

    lock = f"{app_dir.replace(os.sep, '/')}/server/requirements.lock"
    return f"{_uv_venv_prefix()} && uv pip install -r {lock} && uv pip install pytest"


def _runnable(workspace: str, criteria: list[st.Criterion], result: SuiteResult) -> list[st.Criterion]:
    """The criteria that have a test for what they say now."""
    records = files.load_records(workspace)
    on_disk = {k: files.tests_on_disk(workspace, k) for k in {c.story_key for c in criteria}}
    ready: list[st.Criterion] = []
    for c in criteria:
        record = records.get(c.ac_key) or {}
        current = record.get("digest") == c.digest
        if current and record.get("cannot"):
            result.untested[c.ac_key] = f"cannot be checked on a screen: {record['cannot']}"
        elif c.ac_key not in on_disk[c.story_key]:
            result.untested[c.ac_key] = "no screen test has been written for it"
        elif not current:
            result.untested[c.ac_key] = "its screen test was written for an earlier wording"
        else:
            ready.append(c)
    return ready


async def run(
    workspace: str, image: str, *, acceptance_config: Optional[dict[str, Any]] = None,
    sandbox_config: Optional[dict[str, Any]] = None,
) -> SuiteResult:
    """Run every screen test the workspace has against ``image``.

    Blames nothing on the application that it did not show: a broken test, a
    browser fault and a run cut short are ``unchecked``."""
    result = SuiteResult(image=image)
    screen_criteria.sync_checks(workspace)
    ready = _runnable(workspace, st.every_criterion(workspace), result)
    if not ready:
        return result
    app = os.path.join(workspace, APP_DIR)
    try:
        result.problem = await extract_app(image, app, workspace=workspace)
        if result.problem:
            return result
        shape, why = appbuild.detect_shape(app)
        if shape is None:
            result.problem = f"the image holds no application teane can serve: {why}"
            return result
        shape = dataclasses.replace(shape, has_client=True)
        missing = sp.unserved(app, shape)
        if missing:
            result.problem = (f"the app needs {', '.join(missing)}, which the "
                              "screen tests do not run")
            return result
        outcomes, problem = await st.run_tests(
            workspace, ready, install_step=_install_step(APP_DIR),
            probe_settings=sp.ProbeSettings.from_config(acceptance_config),
            settings=st.TestSettings.from_config(acceptance_config),
            sandbox_config=dict(sandbox_config or {}), shape=shape, built_app=APP_DIR)
    finally:
        shutil.rmtree(os.path.join(workspace, sp.PROBE_DIR), ignore_errors=True)
    for c in ready:
        outcome = outcomes.get(c.ac_key) or {}
        kind = outcome.get("outcome")
        message = str(outcome.get("message") or "")
        if kind == "passed":
            result.passed.append((c, str(outcome.get("function") or "")))
            if outcome.get("flaky"):
                result.flaky.append(c.ac_key)
        elif kind in ("failed", "error") and not st.is_broken_test(outcome):
            result.failed.append((c, outcome))
        elif kind in ("failed", "error"):
            result.unchecked[c.ac_key] = f"its test is broken: {st.first_line(message)}"
        else:
            result.unchecked[c.ac_key] = (
                f"not run: {st.first_line(message or problem or 'the test gave no result')}")
    if not result.ran:
        result.problem = problem or "no test gave an answer"
    return result


def record(workspace: str, result: SuiteResult, *, reopen: bool) -> None:
    """Store what was found. A criterion that fails is no longer verified and
    waits for the next build or patch to try it again.

    ``reopen`` does the same for one whose test the build had already given up
    repairing; without it that one is left as the build recorded it."""
    st.record_passed(workspace, result.passed)
    for c, _function in result.passed:
        _release(workspace, c)

    def _work(conn: Any, app: str) -> list[st.Criterion]:
        deferrals = st._deferrals(conn, app)
        released: list[st.Criterion] = []
        for c, outcome in result.failed:
            status, detail = deferrals.get(c.ac_key, ("", ""))
            given_up = detail.startswith(st._FAILED_PREFIX)
            story_state.unlink_ac_tests(conn, app, c.ac_id, "screen")
            if given_up and not reopen:
                continue
            if given_up or status in ("", ar.STATUS_DEFERRED_SCREEN):
                story_state.record_acceptance_deferral(
                    conn, app, c.ac_id, ar.STATUS_DEFERRED_SCREEN,
                    _FAILED_DETAIL + st.first_line(str(outcome.get("message") or "")))
            released.append(c)
        return released

    if result.failed:
        for c in st._with_db(workspace, _work):
            _release(workspace, c)


def _release(workspace: str, c: st.Criterion) -> None:
    st._edit_file(workspace, c.story_key,
                  lambda src: ag.unquarantine_criterion(src, c.ac_key))


def as_event(result: SuiteResult) -> dict[str, Any]:
    return {
        "image": result.image, "problem": result.problem,
        "passed": [c.ac_key for c, _ in result.passed],
        "failed": [c.ac_key for c, _ in result.failed],
        "unchecked": result.unchecked, "untested": result.untested,
        "flaky": result.flaky,
    }


async def run_at_end_of_build(state: dict, workspace: str, image: str) -> None:
    """The final run of a build (decision 4): what ships is what was checked.

    A screen a later story broke is found here. It is recorded, which makes the
    build partial, and left for ``teane patch``; nothing is repaired now."""
    cfg = state.get("acceptance_config") or {}
    if (state.get("flow") not in ("build", "patch") or not cfg.get("enabled", False)
            or not st.TestSettings.from_config(cfg).enabled):
        return
    try:
        result = await run(workspace, image, acceptance_config=cfg,
                           sandbox_config=state.get("sandbox_config"))
        record(workspace, result, reopen=False)
    except Exception as exc:  # noqa: BLE001 — a harness bug must never fail a finished build
        logger.warning("[screen-suite] final run skipped: %s", exc, exc_info=True)
        return
    st._event("screen_suite", **as_event(result))
    if result.problem:
        logger.warning("[screen-suite] the final run could not check anything: %s",
                       result.problem)
    logger.info(
        "[screen-suite] final run against %s: %d passed, %d failed, %d not run, "
        "%d without a test.", image, len(result.passed), len(result.failed),
        len(result.unchecked), len(result.untested))
    if result.failed:
        logger.warning("[screen-suite] no longer met: %s",
                       ", ".join(c.ac_key for c, _ in result.failed))
