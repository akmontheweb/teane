"""
Pluggable Human-in-the-Loop (HITL) transport.

All interactive prompts in the harness — gatekeeper approvals, repair hints,
deploy previews, purge confirmations, discovery Q&A — are routed through a
HitlChannel so the I/O surface can be swapped without touching call sites.

Built-in implementations:
  StdinChannel  — current stdin/print behaviour (default when neither
                  HARNESS_HITL_WEBHOOK_URL nor HARNESS_HITL_FILE is set).
  FileChannel   — pre-recorded answers loaded from a JSON file specified by
                  the HARNESS_HITL_FILE environment variable. Used for scripted
                  integration tests and CI runs without a TTY.
  HttpChannel   — POSTs each prompt to a webhook URL (HARNESS_HITL_WEBHOOK_URL)
                  and reads the JSON reply. Enables IDE plugins, agent-servers,
                  and any integration that wants to drive the harness over HTTP.

Environment variable priority in get_channel():
  HARNESS_HITL_WEBHOOK_URL → HttpChannel
  HARNESS_HITL_FILE        → FileChannel
  (default)                → StdinChannel

Usage in call sites::

    from harness.hitl import get_channel

    choice = get_channel().prompt("Select action", ["a", "e", "m", "s"])
    ok = get_channel().confirm("Proceed?")
    hint = get_channel().notes("Enter feedback")
    get_channel().wait_for_manual_edit("/path/to/file.md")
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import logging
import os
import select
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Iterator, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. HitlChannel ABC
# ---------------------------------------------------------------------------

class HitlChannelUnavailable(RuntimeError):
    """Raised by a channel when its transport is unreachable.

    Used by HttpChannel to fail-CLOSED instead of silently returning
    the gate's ``default`` when the webhook is down (audit §5.7).
    The caller should treat this as "operator absent" and refuse the
    pending action — never assume approval.
    """


#: Opens a question about a specification. Answers recorded in advance for
#: approval gates never answer one (:class:`FileChannel`).
QUESTION_MARK = "[SPEC QUESTION]"


class HitlStopped(KeyboardInterrupt):
    """Ctrl-C or Ctrl-D at an approval: stop the run, approving nothing.

    A ``KeyboardInterrupt``, so that no ``except Exception`` around a gate
    turns it into an answer."""


class HitlChannel(ABC):
    """Abstract base for all HITL I/O transports."""

    @abstractmethod
    def prompt(
        self,
        message: str,
        options: list[str],
        default: Optional[str] = None,
        option_labels: Optional[dict[str, str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        """
        Present a menu prompt and return the user's selection.

        Args:
            message: The prompt text (shown once before option list).
            options: Valid single-character (or short) answer strings.
            default: Answer returned automatically in non-interactive mode.
                     If None and the channel is non-interactive, raises.
            option_labels: Optional human-readable description for each
                     option key. Stdin/File channels ignore this; the
                     HttpChannel forwards it in the webhook body so a
                     UI on the other end can render a labeled dropdown
                     instead of a free-text input.
            metadata: Optional structured envelope the caller wants
                     forwarded to a remote UI. The HttpChannel embeds
                     this into the webhook payload under ``"metadata"``
                     so the dashboard can surface a labelled trigger
                     reason, an LLM escalation summary, an
                     outside-harness fix list, etc. Stdin/File channels
                     ignore the field — they only see the message and
                     options string.

        Returns:
            The selected option string (lowercased).
        """

    @abstractmethod
    def confirm(self, message: str, default: bool = False) -> bool:
        """Present a y/N confirmation. Returns True if confirmed."""

    @abstractmethod
    def notes(self, message: str) -> str:
        """
        Prompt for multi-word free-text input (e.g., a repair hint).
        Returns the text entered by the user (may be empty string).
        """

    @abstractmethod
    def wait_for_manual_edit(self, filepath: str) -> None:
        """
        Block until the user signals they have finished editing ``filepath``.
        In non-interactive channels, returns immediately.
        """

    def is_interactive(self) -> bool:
        """Return True when the channel is connected to a live human."""
        return False

    def can_ask(self) -> bool:
        """Return True when a question put to this channel gets an answer
        chosen for it: a live human, or answers recorded in advance."""
        return self.is_interactive()

    def take_notes(self) -> str:
        """Notes the person sent alongside their answers, once."""
        return ""


# ---------------------------------------------------------------------------
# 2. StdinChannel
# ---------------------------------------------------------------------------

_TRUE_VALUES = {"true", "1", "yes", "on", "y"}


def _is_truthy_answer(answer: str) -> bool:
    """Shared truthy interpretation for confirm() across all channels.

    StdinChannel still loops on bad input rather than calling this
    (so a misread keystroke can be corrected interactively), but
    FileChannel and HttpChannel route the recorded/HTTP answer here
    so the same string yields the same boolean regardless of transport.
    """
    return (answer or "").strip().lower() in _TRUE_VALUES


def _is_truthy_env(name: str) -> bool:
    """Treat the env var as truthy if its lowered value is in the
    canonical set (audit §5.5). Earlier code compared CI strictly to
    "true" — GitLab/Jenkins/CircleCI/TeamCity commonly set CI=1 or
    CI=yes, leaving those CI runs to hit the interactive input() path
    and hang on non-TTY."""
    return _is_truthy_answer(os.environ.get(name, ""))


def _auto_approve() -> bool:
    """True when the environment requests non-interactive execution."""
    return (
        _is_truthy_env("CI")
        or _is_truthy_env("HARNESS_AUTO_APPROVE")
        or not sys.stdin.isatty()
    )


@contextlib.contextmanager
def _ctrl_c_raises() -> Iterator[None]:
    """Let Ctrl-C interrupt a prompt. ``asyncio.run`` turns it into a
    cancellation of the running task, which a blocking ``input()`` never
    sees: it kept waiting and took the next line typed as the answer."""
    previous = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.getsignal(signal.SIGINT)
    if previous is None or previous == signal.SIG_IGN:
        yield
        return
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


#: Set once Ctrl-C was pressed, for a prompt waiting off the main thread.
_CTRL_C = threading.Event()
_watching = False


@contextlib.contextmanager
def watch_ctrl_c() -> Iterator[None]:
    """From the main thread, around a run: note Ctrl-C, then do what was done
    before. A signal reaches only the main thread, and the review gate, the
    interview and the patch approval prompt from other threads."""
    global _watching
    previous = signal.getsignal(signal.SIGINT)
    if threading.current_thread() is not threading.main_thread() \
            or not callable(previous):
        yield
        return

    def _note(signum: int, frame: Any) -> None:
        _CTRL_C.set()
        previous(signum, frame)

    _CTRL_C.clear()
    signal.signal(signal.SIGINT, _note)
    _watching = True
    try:
        yield
    finally:
        _watching = False
        signal.signal(signal.SIGINT, previous)


def _read_line(prompt: str) -> str:
    if (_watching and os.name == "posix"
            and threading.current_thread() is not threading.main_thread()
            and sys.stdin.isatty()):
        # Wait in short steps so Ctrl-C is seen: nothing interrupts input().
        sys.stdout.write(prompt)
        sys.stdout.flush()
        while not _CTRL_C.is_set():
            if select.select([sys.stdin], [], [], 0.1)[0]:
                line = sys.stdin.readline()
                if not line:
                    raise EOFError
                return line.rstrip("\n")
        raise KeyboardInterrupt
    with _ctrl_c_raises():
        return input(prompt)


class StdinChannel(HitlChannel):
    """
    Interactive stdin/stdout channel — the default.

    Respects HARNESS_AUTO_APPROVE=true, CI=true, and non-TTY stdin by
    returning the ``default`` value without blocking. If no default is
    provided in auto-approve mode, the first option is used.
    """

    #: True when the last free-text read ended with the input closed or
    #: interrupted rather than with a reply.
    interrupted = False

    def is_interactive(self) -> bool:
        return not _auto_approve()

    def prompt(
        self,
        message: str,
        options: list[str],
        default: Optional[str] = None,
        option_labels: Optional[dict[str, str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        del option_labels, metadata  # stdin prints its own menu pre-call
        opts_str = "/".join(options)
        if _auto_approve():
            chosen = default if default is not None else (options[0] if options else "")
            logger.info("[hitl] Auto-approved prompt %r → %r", message[:60], chosen)
            return chosen

        opts_lower = [o.lower() for o in options]
        while True:
            try:
                answer = _read_line(f"{message} [{opts_str}]: ").strip().lower()
            except (EOFError, KeyboardInterrupt) as exc:
                raise HitlStopped(f"stopped at: {message}") from exc
            if not options or answer in opts_lower:
                return answer
            # Explicit invalid-input feedback. The previous behaviour
            # silently re-prompted, which looked indistinguishable from
            # an unresponsive terminal — operators kept retrying the
            # same wrong keystroke and assumed the harness had frozen.
            shown = answer if answer else "(empty)"
            print(
                f"[HITL] '{shown}' is not one of the available options. "
                f"Please choose one of: [{opts_str}].",
                file=sys.stderr,
            )

    def confirm(self, message: str, default: bool = False) -> bool:
        if _auto_approve():
            logger.info("[hitl] Auto-confirmed: %r → %s", message[:60], default)
            return default

        hint = "[Y/n]" if default else "[y/N]"
        # Loop with friendly feedback on bad input rather than the
        # previous "anything other than y/yes silently becomes no"
        # behaviour, which made typos on a destructive prompt
        # (e.g. --new-build reset) indistinguishable from a deliberate
        # decline. ENTER alone still accepts the default.
        while True:
            try:
                answer = _read_line(f"{message} {hint}: ").strip().lower()
            except (EOFError, KeyboardInterrupt) as exc:
                raise HitlStopped(f"stopped at: {message}") from exc
            if not answer:
                return default
            if answer in ("y", "yes"):
                return True
            if answer in ("n", "no"):
                return False
            shown = answer if answer else "(empty)"
            print(
                f"[HITL] '{shown}' is not a valid answer. Please answer "
                f"'y' or 'n' (press ENTER to accept the default).",
                file=sys.stderr,
            )

    def notes(self, message: str) -> str:
        self.interrupted = False
        if _auto_approve():
            return ""
        try:
            return _read_line(f"{message}\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[HITL] Input interrupted.", file=sys.stderr)
            self.interrupted = True
            return ""

    def wait_for_manual_edit(self, filepath: str) -> None:
        if _auto_approve():
            logger.info("[hitl] Auto-skipping wait_for_manual_edit: %s", filepath)
            return
        try:
            _read_line(f"[HITL] Edit {filepath} then press Enter to continue...")
        except (EOFError, KeyboardInterrupt) as exc:
            raise HitlStopped(f"stopped while {filepath} was being edited") from exc


# ---------------------------------------------------------------------------
# 3. FileChannel
# ---------------------------------------------------------------------------

class FileChannel(HitlChannel):
    """
    Pre-recorded answers loaded from a JSON file.

    The file path is taken from the HARNESS_HITL_FILE environment variable.
    File format::

        [
          {"prompt": "REQUIREMENTS", "answer": "a"},
          {"prompt": "deploy preview", "answer": "y"},
          {"prompt": "refine", "answer": "add more detail about auth"},
          {"prompt": "currency", "answer": "GBP", "kind": "question"},
          {"prompt": "", "answer": "", "kind": "question"}
        ]

    A question about a specification (:data:`QUESTION_MARK`) is answered only
    by an entry of ``"kind": "question"``, and such an entry answers nothing
    else. An entry whose ``prompt`` is empty matches every question, and an
    empty ``answer`` accepts the recommendation.

    Matching is by substring — the first entry whose ``prompt`` value is a
    substring of the actual prompt message (case-insensitive) is used.

    Unmatched prompts raise :class:`HitlChannelUnavailable`, a
    ``RuntimeError`` (fail-closed). This is
    intentional: a script that doesn't pre-record all prompts should fail
    loudly rather than silently proceeding or hanging.
    """

    def __init__(self, answers_path: str) -> None:
        with open(answers_path, "r", encoding="utf-8") as f:
            raw: list[dict[str, str]] = json.load(f)
        self._answers: list[tuple[str, str, bool]] = [
            (entry["prompt"], entry["answer"], entry.get("kind") == "question")
            for entry in raw
        ]
        self._used: set[int] = set()
        logger.info("[hitl:file] Loaded %d pre-recorded answers from %s", len(self._answers), answers_path)

    def _lookup(self, message: str) -> str:
        message_lower = message.lower()
        # Two-pass: prefer a not-yet-consumed entry (preserves the
        # one-shot semantics callers rely on for distinct prompts), but
        # fall back to ANY substring match if every match has been
        # consumed. The earlier first-pass-only shape raised RuntimeError
        # on the second occurrence of an identical prompt (e.g. two
        # batches both hitting the STORIES gate), even though an entry
        # for it existed.
        question = message.startswith(QUESTION_MARK)
        for i, (prompt, answer, for_question) in enumerate(self._answers):
            if for_question == question and prompt.lower() in message_lower and i not in self._used:
                self._used.add(i)
                logger.info("[hitl:file] Matched prompt %r → %r", prompt, answer)
                return answer
        for prompt, answer, for_question in self._answers:
            if for_question == question and prompt.lower() in message_lower:
                logger.info(
                    "[hitl:file] Replaying prompt %r → %r (all matching "
                    "entries already used; falling back to replay).",
                    prompt, answer,
                )
                return answer
        raise HitlChannelUnavailable(
            f"[hitl:file] No pre-recorded answer for prompt: {message[:120]!r}. "
            f"Add an entry to the HARNESS_HITL_FILE to cover this prompt."
        )

    def is_interactive(self) -> bool:
        return False

    def can_ask(self) -> bool:
        return True

    def prompt(
        self,
        message: str,
        options: list[str],
        default: Optional[str] = None,
        option_labels: Optional[dict[str, str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        del option_labels, metadata  # file channel matches by message substring
        answer = self._lookup(message)
        logger.info("[hitl:file] prompt → %r", answer)
        return answer

    def confirm(self, message: str, default: bool = False) -> bool:
        answer = self._lookup(message)
        return _is_truthy_answer(answer)

    def notes(self, message: str) -> str:
        return self._lookup(message)

    def wait_for_manual_edit(self, filepath: str) -> None:
        logger.info("[hitl:file] Skipping wait_for_manual_edit: %s", filepath)


# ---------------------------------------------------------------------------
# 4. HttpChannel — HTTP webhook transport
# ---------------------------------------------------------------------------

class HttpChannel(HitlChannel):
    """
    HTTP webhook HITL channel.

    Sends each prompt to a remote HTTP endpoint and reads the response.
    Designed for IDE plugins, agent-server orchestrators, and any integration
    that needs to drive the harness over a network interface.

    Configuration (via environment variables):
        HARNESS_HITL_WEBHOOK_URL      — Required. HTTP/HTTPS endpoint to POST to.
        HARNESS_HITL_WEBHOOK_SECRET   — Optional. HMAC-SHA256 signing key. When
                                        set, a ``X-Harness-Signature`` header
                                        (``sha256=<hex>``) is added to each
                                        request so the server can verify origin.
        HARNESS_HITL_WEBHOOK_TIMEOUT  — Optional. Request timeout in seconds
                                        (default 30). Increase for slow human
                                        review workflows.
        HARNESS_HITL_WEBHOOK_RETRIES  — Optional. Number of retries on transient
                                        errors (default 2).

    Request format (POST, Content-Type: application/json):
        {
          "type":    "prompt" | "confirm" | "notes" | "wait_for_edit",
          "message": "<prompt text>",
          "options": ["a", "b", "c"],          // only for "prompt" type
          "default": "a",                        // null if no default
          "option_labels": {"a": "Approve",     // optional; only for "prompt".
                            "b": "Edit hint",   // present when the caller wants
                            "c": "Manual"}      // the UI to render a labeled dropdown
        }

    Expected response (HTTP 200, Content-Type: application/json):
        { "answer": "<string>" }

    For "confirm" the answer is interpreted as truthy when it equals
    "y", "yes", "true", or "1" (case-insensitive).
    For "wait_for_edit" the answer is ignored — any 200 response unblocks.

    If the server returns a non-200 status or the request fails, an error
    is logged and the ``default`` value is used as a fallback.
    """

    def __init__(
        self,
        url: str,
        secret: Optional[str] = None,
        timeout: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        self.url = url
        self._secret = secret
        self.timeout = timeout
        self.max_retries = max_retries
        self._notes: list[str] = []
        logger.info("[hitl:http] Webhook channel configured → %s", url)

    def is_interactive(self) -> bool:
        return True  # a human is on the other end of the webhook

    def _build_payload(self, type_: str, message: str,
                       options: Optional[list[str]] = None,
                       default: Optional[str] = None,
                       option_labels: Optional[dict[str, str]] = None,
                       metadata: Optional[dict[str, Any]] = None) -> bytes:
        body: dict[str, Any] = {
            "type": type_,
            "message": message,
            "options": options or [],
            "default": default,
        }
        if option_labels:
            body["option_labels"] = option_labels
        if metadata and metadata.get("takes_notes"):
            # The gate reads queued chat notes (take_notes): a UI may send
            # them with this answer.
            body["takes_notes"] = True
            metadata = {k: v for k, v in metadata.items() if k != "takes_notes"}
        if metadata:
            # Structured envelope for the receiving UI — e.g. the
            # dashboard's HITL panel reads ``metadata.hitl_trigger`` to
            # paint a red trigger tag and ``metadata.hitl_escalation_summary``
            # to render the markdown briefing. Forwarded as-is.
            body["metadata"] = metadata
        return json.dumps(body, ensure_ascii=False).encode("utf-8")

    def _sign(self, body: bytes) -> str:
        """Return ``sha256=<hex>`` HMAC signature for the body."""
        assert self._secret is not None
        sig = hmac.new(
            self._secret.encode("utf-8"), body, hashlib.sha256
        ).hexdigest()
        return f"sha256={sig}"

    def _post(self, payload: bytes, default_answer: str) -> str:
        """
        POST ``payload`` to the webhook URL and return the ``answer`` string.
        Retries on transient network errors; returns ``default_answer`` on failure.

        Emits ``hitl_pending`` / ``hitl_resolved`` structured events into
        the per-session JSONL so the dashboard's SSE stream can surface
        the HITL banner the instant the prompt is sent — and clear it
        the instant the operator's answer comes back. The harness uses
        ``emit_event`` (deferred import) to avoid bootstrap-order tangles.
        """
        headers = {"Content-Type": "application/json"}
        if self._secret:
            headers["X-Harness-Signature"] = self._sign(payload)

        # Decode just enough metadata for the structured event. The
        # payload was JSON-encoded in ``_build_payload`` immediately
        # before this call, so ``json.loads`` here is cheap and reliable.
        meta_type = ""
        meta_message = ""
        try:
            meta = json.loads(payload.decode("utf-8"))
            meta_type = str(meta.get("type", ""))
            meta_message = str(meta.get("message", ""))[:200]
        except Exception:  # noqa: BLE001
            pass
        try:
            from harness.observability import emit_event
            # Avoid kwarg names that collide with reserved LogRecord
            # attributes (``message`` / ``asctime`` raise KeyError when
            # passed via ``extra=``); ``prompt_message`` is a safe alias.
            emit_event(
                "hitl_pending",
                hitl_type=meta_type,
                webhook_url=self.url,
                prompt_message=meta_message,
            )
        except Exception:  # noqa: BLE001
            pass

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                req = urllib.request.Request(
                    self.url,
                    data=payload,
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8")
                    data = json.loads(raw)
                    answer = str(data.get("answer", default_answer))
                    extra = str(data.get("extra_notes") or "").strip()
                    # A free-text reply is already the answer.
                    if extra and meta_type != "notes":
                        self._notes.append(extra)
                    try:
                        from harness.observability import emit_event
                        emit_event(
                            "hitl_resolved",
                            hitl_type=meta_type,
                            answer=answer[:200],
                        )
                    except Exception:  # noqa: BLE001
                        pass
                    return answer
            except urllib.error.HTTPError as exc:
                logger.warning(
                    "[hitl:http] Webhook returned HTTP %d on attempt %d/%d.",
                    exc.code, attempt + 1, self.max_retries + 1,
                )
                last_err = exc
            except json.JSONDecodeError as exc:
                # Protocol-layer error: the server returned 200 but the
                # body isn't valid JSON. Retrying won't fix this — the
                # server response format is wrong. Fail-closed
                # immediately so the operator gets an actionable error
                # instead of burning the retry budget on a permanent
                # condition.
                logger.error(
                    "[hitl:http] Webhook returned malformed JSON "
                    "(non-transient): %s. Failing closed.", exc,
                )
                try:
                    from harness.observability import emit_event
                    emit_event(
                        "hitl_resolved",
                        hitl_type=meta_type,
                        answer="",
                        error=f"malformed_json: {exc}",
                    )
                except Exception:  # noqa: BLE001
                    pass
                raise HitlChannelUnavailable(
                    f"webhook {self.url!r} returned malformed JSON: {exc}"
                ) from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                logger.warning(
                    "[hitl:http] Webhook error on attempt %d/%d: %s",
                    attempt + 1, self.max_retries + 1, exc,
                )
                last_err = exc

            if attempt < self.max_retries:
                # Bounded backoff. Synchronous sleep — HttpChannel is a
                # sync-interface channel, so callers running from an
                # asyncio loop block. Per audit §5.8 the per-attempt
                # cap is reduced from 8s to 2s so the total maximum
                # blocking (across the default 3 retries) is ≤ 6s
                # rather than ~14s. Callers needing zero loop blocking
                # should drive HttpChannel via run_in_executor.
                time.sleep(min(2 ** attempt, 2))

        # Fail-CLOSED (audit §5.7): when the webhook is unreachable we
        # were returning the gate's ``default``. For REQUIREMENTS /
        # ARCHITECTURE gates the default is "approve", so an unreachable
        # operator silently auto-approved destructive workflow advances.
        # Now: raise so the caller decides (cmd_run wraps gatekeeper
        # calls and surfaces a clear "HITL channel unavailable" error
        # rather than silently approving).
        logger.error(
            "[hitl:http] Webhook failed after %d attempt(s): %s. "
            "Raising HitlChannelUnavailable instead of silently "
            "returning the default %r — audit §5.7.",
            self.max_retries + 1, last_err, default_answer,
        )
        # Always close the loop on the structured event: every
        # ``hitl_pending`` we emitted at the top of this call must be
        # matched by an ``hitl_resolved`` so the dashboard SSE banner
        # clears, even on failure. Earlier shape only emitted on the
        # success branch, leaving stuck banners after a webhook outage.
        try:
            from harness.observability import emit_event
            emit_event(
                "hitl_resolved",
                hitl_type=meta_type,
                answer="",
                error=str(last_err) if last_err else "unreachable",
            )
        except Exception:  # noqa: BLE001
            pass
        raise HitlChannelUnavailable(
            f"webhook {self.url!r} unreachable after "
            f"{self.max_retries + 1} attempt(s); last error: {last_err}"
        )

    def prompt(
        self,
        message: str,
        options: list[str],
        default: Optional[str] = None,
        option_labels: Optional[dict[str, str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> str:
        effective_default = default if default is not None else (options[0] if options else "")
        payload = self._build_payload(
            "prompt", message, options, effective_default,
            option_labels=option_labels, metadata=metadata,
        )
        answer = self._post(payload, effective_default)
        logger.info("[hitl:http] prompt %r → %r", message[:60], answer)
        return answer

    def confirm(self, message: str, default: bool = False) -> bool:
        default_str = "y" if default else "n"
        payload = self._build_payload("confirm", message, None, default_str)
        answer = self._post(payload, default_str)
        result = _is_truthy_answer(answer)
        logger.info("[hitl:http] confirm %r → %s", message[:60], result)
        return result

    def notes(self, message: str) -> str:
        payload = self._build_payload("notes", message, None, "")
        answer = self._post(payload, "")
        logger.info("[hitl:http] notes → %d chars", len(answer))
        return answer

    def take_notes(self) -> str:
        notes, self._notes = "\n".join(self._notes), []
        return notes

    def wait_for_manual_edit(self, filepath: str) -> None:
        payload = self._build_payload("wait_for_edit", filepath, None, "done")
        self._post(payload, "done")
        logger.info("[hitl:http] wait_for_manual_edit %s — unblocked.", filepath)


# ---------------------------------------------------------------------------
# 5. Module-level channel registry
# ---------------------------------------------------------------------------

_channel: Optional[HitlChannel] = None


def get_channel() -> HitlChannel:
    """
    Return the active HITL channel.

    Selection order:
      1. A channel explicitly installed via set_channel().
      2. HttpChannel  when HARNESS_HITL_WEBHOOK_URL is set.
      3. FileChannel  when HARNESS_HITL_FILE is set.
      4. StdinChannel (default).
    """
    global _channel
    if _channel is not None:
        return _channel

    webhook_url = os.environ.get("HARNESS_HITL_WEBHOOK_URL", "").strip()
    if webhook_url:
        secret = os.environ.get("HARNESS_HITL_WEBHOOK_SECRET", "").strip() or None
        try:
            timeout = float(os.environ.get("HARNESS_HITL_WEBHOOK_TIMEOUT", "30"))
        except ValueError:
            timeout = 30.0
        try:
            retries = int(os.environ.get("HARNESS_HITL_WEBHOOK_RETRIES", "2"))
        except ValueError:
            retries = 2
        _channel = HttpChannel(webhook_url, secret=secret, timeout=timeout, max_retries=retries)
        return _channel

    hitl_file = os.environ.get("HARNESS_HITL_FILE", "").strip()
    if hitl_file:
        _channel = FileChannel(hitl_file)
        return _channel

    _channel = StdinChannel()
    return _channel


def set_channel(channel: HitlChannel) -> None:
    """Install a specific channel — useful in tests and embeddings."""
    global _channel
    _channel = channel


def reset_channel() -> None:
    """Reset the channel to auto-detect on next call — use in tests."""
    global _channel
    _channel = None
