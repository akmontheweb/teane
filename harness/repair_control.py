"""What the repair loop does next: one decision, over one history (ADR-0023).

The loop used to be steered by a counter per incident, each with its own
limit, its own reset sites and its own copy in the function that names why a
run stopped. This module replaces them. It holds

* a small **history** of the current failure episode, kept under
  ``loop_counter[KEY]`` and folded forward once per rebuild, and
* :func:`decide`, which reads it and answers: another repair round (ordinary,
  rewriting a file whole, or thinking), or stop, and why.

``graph.route_after_compiler``, ``graph._infer_hitl_trigger`` and
``graph.repair_node`` all ask :func:`decide`, so they cannot disagree.

Everything here is pure: no I/O, no model calls, and no argument is modified.

What counts as progress
-----------------------
A rebuild moved the episode forward when a failure is gone **for the first
time**, or fewer failures are left than ever before. A failure that went, came
back and went again is the loop going round, not forward.

One fault can hide the rest: a module that does not import shows one error in
place of forty failing tests. When everything that was failing gives way to
fewer, other failures, what it gave way to is followed as a stretch of its own
and the tally before it is set aside (``behind``). If any of the old failures
show again they were hidden, not fixed, and that tally is taken up where it
was left.

An episode begins with the first failing build after a green one and ends with
the next green build, a sealed or parked batch, or a person resuming the run.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

KEY = "repair_history"
#: ``{file: times its content returned to an earlier state}``, kept by
#: ``graph._detect_state_reverts`` and passed to :func:`decide` as ``cycling``.
CYCLES_KEY = "file_revert_counts"
#: The second opinion on the episode's failure (``harness.repair_opinion``),
#: also read by the post-mortem and the test author.
OPINION_KEY = "last_reflection_verdict"

# How a repair round ended (see :func:`record`).
LANDED = "landed"        # at least one edit changed a file
AUTOFIX = "autofix"      # fixed without a model call
OUTSIDE = "outside"      # every edit was for a path repair may not write
UNLANDED = "unlanded"    # edits refused, or a file re-sent as it already is
UNREAD = "unread"        # the answer was cut off, or in a syntax not understood

#: Stands for a failing build that reported nothing to locate.
_UNLOCATED = "unlocated"


@dataclass(frozen=True)
class Limits:
    """``node_throttle`` settings the decision depends on."""

    #: Rebuilds in a row without progress before the run stops.
    stall_rounds: int = 5
    #: Rounds, in all, that brought the failures to no new low before it
    #: stops, however much each of them seemed to move.
    ceiling_rounds: int = 20
    #: Rebuilds without progress before the model is asked to think. 0 = never.
    think_after: int = 2
    #: Rounds a file's edits may miss before it is asked for whole.
    rewrite_after: int = 2
    #: Rounds in a row with nothing but edits outside the allowlist.
    outside_rounds: int = 2

    @classmethod
    def from_config(cls, config: Any) -> "Limits":
        def read(name: str, default: int) -> int:
            value = getattr(config, name, None)
            return default if value is None else int(value)

        stall = read("max_patch_repair_iterations", cls.stall_rounds)
        return cls(
            stall_rounds=stall,
            ceiling_rounds=stall * read("total_hard_cap_multiplier", 4),
            think_after=read("repair_thinking_after_rounds", cls.think_after),
            rewrite_after=read("stuck_target_limit", cls.rewrite_after),
            outside_rounds=read(
                "max_outside_allowlist_rounds", cls.outside_rounds),
        )


@dataclass(frozen=True)
class Decision:
    """The next step. ``stop`` names the reason when there is none."""

    stop: str = ""
    think: bool = False
    #: Files to ask for whole this round.
    rewrite: tuple[str, ...] = ()
    #: Rebuilds in a row without progress, up to now.
    stalled: int = 0


#: Labels a stop carries, up to the first ``:``. Every step had been tried by
#: then, so repeating the episode unattended would only repeat it.
STOP_REASONS = frozenset({
    "no_progress_repairs", "hard_iteration_ceiling", "all_allowlist_rejected",
    "replace_block_stuck", "same_missing_dep",
})


def is_repair_stop(trigger: str) -> bool:
    """Whether a stop's label is one :func:`decide` gives."""
    return (trigger or "").split(":", 1)[0] in STOP_REASONS


def _history(raw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "failing": None,       # ids failing at the last rebuild
        "went": [],            # ids that have gone at least once
        "count": 0,            # failures at the last rebuild
        "lowest": None,        # fewest failures so far
        "stalled": 0,          # rebuilds in a row without progress
        "not_lower": 0,        # rounds, in all, that reached no new low
        "behind": [],          # tallies set aside (see "hide" above)
        "pending": 0,          # rounds taken since the last rebuild
        "pending_free": 0,     # ... of which cost no model call
        "unlanded": 0,         # rounds in a row that changed nothing
        "outside": 0,          # rounds in a row with only refused paths
        "rewrite_asked": [],   # files asked for whole and still missing
    }
    if isinstance(raw, Mapping):
        base.update({k: raw[k] for k in base if k in raw})
    return base


#: What is set aside while other failures may be hiding the old ones.
_TALLY = ("failing", "count", "lowest", "stalled")


def _uncover(h: dict[str, Any], now: set[str]) -> None:
    """Take up the tally set aside for failures that show again."""
    for i, tally in enumerate(h["behind"]):
        if now & set(tally["failing"]):
            # What hid them, and anything set aside since, has gone. That is
            # no credit: fixing it only brings back what was there.
            seen = set(h["failing"]).union(
                *(t["failing"] for t in h["behind"][i + 1:]))
            h["went"] = sorted(set(h["went"]) | (seen - now))
            h.update(tally)
            h["behind"] = h["behind"][:i]
            return


def _id(failure: str) -> str:
    return hashlib.sha1(failure.encode("utf-8", "replace")).hexdigest()[:12]


def observe(raw: Any, failures: Iterable[str], count: int) -> dict[str, Any]:
    """The history after a failing rebuild.

    ``failures`` identifies what is failing (``graph._failure_identity``);
    ``count`` is how many failures there are (``graph._failure_count``).
    Called again on the same rebuild it changes nothing further.
    """
    h = _history(raw)
    now = {_id(f) for f in failures} or {_UNLOCATED}
    count = max(1, int(count or 0))
    if h["failing"] is None:
        # Rounds before the first failing build were the type checker's.
        return {**h, "failing": sorted(now), "count": count, "lowest": count,
                "pending": 0, "pending_free": 0}
    if now != set(h["failing"]):
        _uncover(h, now)

    before, went = set(h["failing"]), set(h["went"])
    gone = before - now
    replaced = gone == before
    hides = replaced and count < h["count"]
    new_low = count < h["lowest"]
    if hides:
        h["behind"] = [*h["behind"], {k: h[k] for k in _TALLY}]
        h["stalled"] = 0
    else:
        if h["pending"]:
            # Rebuilds, not rounds: the type checker can ask for several
            # rounds before one rebuild, and only a rebuild tests the failure.
            h["stalled"] = 0 if new_low or gone - went else h["stalled"] + 1
        h["went"] = sorted(went | gone)
    if not new_low:
        h["not_lower"] += h["pending"] - h["pending_free"]
    # Where everything failing was replaced by failures not seen before, one
    # fault was hiding the other: count down from the new total.
    if new_low or hides or (replaced and not now & went):
        h["lowest"] = count
    h["failing"], h["count"] = sorted(now), count
    h["pending"] = h["pending_free"] = 0
    return h


def record(
    raw: Any,
    outcome: str,
    *,
    rewrite: Iterable[str] = (),
    missing: Iterable[str] = (),
) -> dict[str, Any]:
    """The history after a repair round.

    ``rewrite`` is what the round was asked to write whole, ``missing`` the
    files whose edits still do not match what is on disk after it.
    """
    h = _history(raw)
    h["pending"] += 1
    if outcome == AUTOFIX:
        h["pending_free"] += 1
    if outcome in (LANDED, AUTOFIX):
        h["unlanded"] = h["outside"] = 0
    elif outcome in (OUTSIDE, UNLANDED):
        h["unlanded"] += 1
        h["outside"] = h["outside"] + 1 if outcome == OUTSIDE else 0
    h["rewrite_asked"] = sorted(
        (set(h["rewrite_asked"]) | set(rewrite)) & set(missing))
    return h


def decide(
    raw: Any,
    limits: Limits,
    *,
    misses: Optional[Mapping[str, Any]] = None,
    cycling: Iterable[str] = (),
    missing_dependency: str = "",
) -> Decision:
    """What to do about the failure the history was last observed with.

    ``misses`` counts, per file, the rounds in a row whose edits did not match
    it; ``cycling`` names files that keep returning to content they had
    before; ``missing_dependency`` is what the build could not find, if that
    is what it reported.
    """
    h = _history(raw)
    stuck = sorted(
        f for f, n in (misses or {}).items()
        if isinstance(n, int) and n >= limits.rewrite_after
    )
    stalled = int(h["stalled"])

    stop = ""
    if h["outside"] >= limits.outside_rounds:
        stop = f"all_allowlist_rejected:{h['outside']}"
    elif stalled >= limits.stall_rounds:
        if missing_dependency:
            stop = f"same_missing_dep:{missing_dependency}"
        elif stuck:
            more = f"+{len(stuck) - 1}" if len(stuck) > 1 else ""
            stop = f"replace_block_stuck:{stuck[0]}{more}"
        else:
            stop = f"no_progress_repairs:{stalled}/{limits.stall_rounds}"
    elif h["not_lower"] >= limits.ceiling_rounds:
        stop = f"hard_iteration_ceiling:{h['not_lower']}/{limits.ceiling_rounds}"
    if stop:
        return Decision(stop=stop, stalled=stalled)

    rewrite = tuple(f for f in stuck if f not in h["rewrite_asked"])
    think = limits.think_after > 0 and (
        max(stalled, int(h["unlanded"])) >= limits.think_after
        or bool(list(cycling))
        or any(f in h["rewrite_asked"] for f in stuck)
    )
    return Decision(think=think, rewrite=rewrite, stalled=stalled)


def _recorded(loop_counter: Any, name: str) -> int:
    raw = loop_counter.get(KEY) if isinstance(loop_counter, Mapping) else None
    return int(_history(raw)[name])


def stalled_rounds(loop_counter: Any) -> int:
    """Rebuilds in a row without progress, as last recorded."""
    return _recorded(loop_counter, "stalled")


def rounds_since_rebuild(loop_counter: Any) -> int:
    """Repair rounds begun since the last rebuild, as last recorded."""
    return _recorded(loop_counter, "pending")


def rounds_without_a_change(loop_counter: Any) -> int:
    """Repair rounds in a row that changed no file, as last recorded."""
    return _recorded(loop_counter, "unlanded")


def asked_whole(raw: Any) -> frozenset[str]:
    """Files asked for whole whose edits still do not fit."""
    return frozenset(_history(raw)["rewrite_asked"])


def reset(loop_counter: dict[str, Any]) -> None:
    """Begin a new episode: the next failing build starts from nothing."""
    loop_counter.pop(KEY, None)
    loop_counter.pop(CYCLES_KEY, None)
    loop_counter.pop(OPINION_KEY, None)
