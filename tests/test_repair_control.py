"""What repair does next (``harness.repair_control``, ADR-0023).

Each guard the repair loop used to have was written after a run went wrong.
The guards are gone; the runs are here, as the sequence of failing builds they
went through, with what the loop has to do about each.
"""

from __future__ import annotations

import copy
import json
import random

import pytest

from harness import repair_control as rc

LIMITS = rc.Limits()


def play(rounds, *, limits=LIMITS, start=None, misses=None, cycling=(),
         missing=""):
    """The decisions over a run of failing builds.

    Each round is ``(failures, outcome)`` or ``(failures, outcome, count)``:
    what the build showed, then how the repair round after it ended. ``misses``
    may be a list, one mapping per build. Stops at the first stop.
    """
    history, decisions = start, []
    for i, (failures, outcome, *count) in enumerate(rounds):
        history = rc.observe(
            history, failures, count[0] if count else len(failures))
        decision = rc.decide(
            history, limits, cycling=cycling, missing_dependency=missing,
            misses=misses[i] if isinstance(misses, list) else misses)
        decisions.append(decision)
        if decision.stop:
            break
        history = rc.record(
            history, outcome, rewrite=decision.rewrite,
            missing=[f for f, n in (
                (misses[i] if isinstance(misses, list) else misses) or {}
            ).items() if n])
    return decisions, history


# --- runs that never ended by themselves --------------------------------------


def test_cec4d124_edits_land_and_the_failure_stays():
    """19 headless stops in two hours on one failure. Edits kept landing, so
    nothing that counted failed edits ever tripped."""
    decisions, _ = play([(["a"], rc.LANDED)] * 30)
    assert [d.think for d in decisions[:5]] == [False, False, True, True, True]
    assert decisions[-1].stop == "no_progress_repairs:5/5"
    assert len(decisions) == 6
    assert rc.is_repair_stop(decisions[-1].stop)


def test_54f4eaf2_rounds_that_change_nothing():
    """21 rounds with nothing changed, each judged to be progress."""
    decisions, _ = play([(["a"], rc.UNLANDED)] * 30)
    assert len(decisions) == 6 and decisions[-1].stop


def test_083770ac_a_dependency_no_manifest_can_add():
    """``pip`` itself was missing: 21 installs, none of them a model call."""
    decisions, _ = play(
        [(["pip"], rc.AUTOFIX)] * 30, missing="pip")
    assert decisions[-1].stop == "same_missing_dep:pip"
    assert len(decisions) == 6


def test_083770ac_two_dependencies_taking_turns():
    """A, B, A, B: never the same one twice in a row."""
    decisions, _ = play(
        [(["pip"], rc.AUTOFIX), (["make"], rc.AUTOFIX)] * 15, missing="pip")
    assert decisions[-1].stop and len(decisions) <= 9


def test_run_24_two_tests_that_want_opposite_things():
    """Fixing one broke the other; every round "resolved" a failure."""
    decisions, _ = play([(["t1"], rc.LANDED), (["t2"], rc.LANDED)] * 15)
    assert decisions[-1].stop.startswith("no_progress_repairs")
    assert len(decisions) <= 9


def test_an_import_broken_and_fixed_forever_meets_the_ceiling():
    """Each round shows a failure not seen before, never fewer of them."""
    decisions, _ = play(
        [([f"new{i}", "x"], rc.LANDED) for i in range(60)])
    assert decisions[-1].stop == "hard_iteration_ceiling:20/20"


# --- runs that were right to go on -------------------------------------------


def test_523e86a7_a_long_repair_that_keeps_shrinking():
    """More rounds than any fixed count allowed, each leaving fewer."""
    names = [f"e{i}" for i in range(26)]
    decisions, _ = play([(names[i:], rc.LANDED) for i in range(25)])
    assert len(decisions) == 25
    assert not any(d.stop or d.think for d in decisions)


def test_fewer_of_the_same_failure_is_progress():
    """One error code in one file, reported at fewer and fewer places."""
    decisions, _ = play([(["a"], rc.LANDED, n) for n in range(30, 5, -1)])
    assert not any(d.stop for d in decisions)


def test_7c30bce2_a_build_that_at_last_says_what_is_wrong():
    """First a failure with nothing to locate, then forty real ones: one
    fault was hiding the rest, and forty is where counting begins."""
    real = [f"e{i}" for i in range(40)]
    decisions, history = play(
        [([], rc.LANDED)] * 3 + [(real[i:], rc.LANDED) for i in range(12)])
    assert not any(d.stop for d in decisions)
    assert history["stalled"] == 0


def test_one_fixed_by_luck_after_four_flat_rounds_starts_over():
    decisions, _ = play(
        [(["a", "b"], rc.LANDED)] * 5 + [(["b"], rc.LANDED)])
    assert [d.stalled for d in decisions] == [0, 1, 2, 3, 4, 0]


# --- one fault hiding the rest ------------------------------------------------


@pytest.mark.parametrize("hidden_by", [["smoke"], []])
def test_a_build_that_hides_the_tests_costs_nothing_learnt(hidden_by):
    """Nine failing tests, one module that does not import, then eight, seven
    ... Read as nine fixed and eight returned, every real fix after it counted
    as none and the run stopped in the middle of converging."""
    names = [f"t{i}" for i in range(9)]
    decisions, history = play(
        [(names, rc.LANDED), (hidden_by, rc.LANDED)]
        + [(names[i:], rc.LANDED) for i in range(1, 9)])
    assert len(decisions) == 10
    assert not any(d.stop or d.think or d.stalled for d in decisions)
    assert history["behind"] == []


def test_hidden_again_and_again_between_real_fixes():
    names = [f"t{i}" for i in range(9)]
    rounds = []
    for i in range(8):
        rounds += [(names[i:], rc.LANDED), (["smoke"], rc.LANDED)]
    decisions, _ = play(rounds)
    assert not any(d.stop for d in decisions)


def test_two_faults_in_turn_hide_the_same_tests():
    names = [f"t{i}" for i in range(9)]
    decisions, history = play([
        (names, rc.LANDED), (["smoke", "lock"], rc.LANDED),
        (["syntax"], rc.LANDED), (names[1:], rc.LANDED)])
    assert decisions[-1].stalled == 0 and history["behind"] == []


def test_hiding_the_tests_is_not_a_way_to_go_on_forever():
    """The same nine come back after every fault that hid them, each new."""
    names = [f"t{i}" for i in range(9)]
    rounds = []
    for i in range(40):
        rounds += [(names, rc.LANDED), ([f"fault{i}"], rc.LANDED)]
    decisions, _ = play(rounds)
    assert decisions[-1].stop == "no_progress_repairs:5/5"
    assert len(decisions) == 11


def test_the_fault_that_hides_them_is_given_up_on_like_any_other():
    decisions, _ = play(
        [([f"t{i}" for i in range(9)], rc.LANDED)] * 4
        + [(["smoke"], rc.LANDED)] * 20)
    # A failure of its own: it does not inherit the three flat rebuilds.
    assert [d.stalled for d in decisions[3:]] == [3, 0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize("seed", range(200))
def test_every_run_of_paid_rounds_comes_to_an_end(seed):
    rnd = random.Random(seed)
    pool = [f"e{i}" for i in range(rnd.randint(1, 12))]
    history, rounds = None, 0
    while True:
        failures = rnd.choice([
            rnd.sample(pool, rnd.randint(0, len(pool))),
            [f"new{rounds}-{i}" for i in range(rnd.randint(1, 9))]])
        history = rc.observe(history, failures, len(failures))
        assert rc.observe(history, failures, len(failures)) == history
        assert json.loads(json.dumps(history)) == history
        if rc.decide(history, LIMITS).stop:
            return
        for _ in range(rnd.randint(1, 3)):
            history = rc.record(history, rc.LANDED)
            rounds += 1
        assert rounds < 100


# --- edits that do not fit the file ------------------------------------------


def test_19b28eff_a_file_whose_edits_keep_missing():
    """Asked for whole first, then with thinking, then it stops by name."""
    misses = [{"a.py": n} for n in range(12)]
    decisions, _ = play(
        [(["e"], rc.UNLANDED)] * 12, misses=misses)
    assert [d.rewrite for d in decisions[:4]] == [(), (), ("a.py",), ()]
    assert decisions[3].think
    assert decisions[-1].stop == "replace_block_stuck:a.py"


def test_a_file_that_answers_may_be_asked_for_whole_again():
    """Once its edits fit again the request is spent only for that time."""
    h = rc.observe(None, ["e"], 1)
    h = rc.record(h, rc.UNLANDED, rewrite=["a.py"], missing=["a.py"])
    assert rc.decide(h, LIMITS, misses={"a.py": 3}).rewrite == ()
    h = rc.record(h, rc.LANDED, missing=[])
    assert rc.decide(h, LIMITS, misses={"a.py": 2}).rewrite == ("a.py",)


def test_several_stuck_files_are_named_and_counted():
    decisions, _ = play([(["e"], rc.UNLANDED)] * 9,
                        misses={"b.py": 4, "a.py": 3, "c.py": 1})
    assert decisions[0].rewrite == ("a.py", "b.py")
    assert decisions[-1].stop == "replace_block_stuck:a.py+1"


def test_01a269ec_the_file_is_already_correct():
    """Three rounds sent the file back unchanged; an ordinary repeat of the
    question was all that followed. Now the third is asked to think."""
    decisions, _ = play([(["e"], rc.UNLANDED)] * 4)
    assert [d.think for d in decisions] == [False, False, True, True]


def test_01a27566_edits_land_around_the_fault():
    decisions, _ = play([(["import"], rc.LANDED)] * 4)
    assert [d.think for d in decisions] == [False, False, True, True]


def test_lumina_run_6_one_file_going_round_while_others_advance():
    """config.py reverted seven times; progress elsewhere hid it."""
    names = [f"e{i}" for i in range(9)]
    decisions, _ = play([(names[i:], rc.LANDED) for i in range(8)],
                        cycling=["config.py"])
    assert all(d.think for d in decisions)
    assert not any(d.stop for d in decisions)


# --- rounds that say nothing about the repair --------------------------------


def test_an_answer_that_was_cut_off_does_not_ask_for_thinking_by_itself():
    """Cut off or unreadable is not a refusal (runs 7 and 01a21db1); the
    build still did not move, so it counts there."""
    h = rc.observe(None, ["e"], 1)
    for _ in range(3):
        h = rc.record(h, rc.UNREAD)
    assert h["unlanded"] == 0
    assert rc.observe(h, ["e"], 1)["stalled"] == 1


def test_rounds_for_the_type_checker_are_not_rebuilds():
    """The type checker may ask for rounds of its own before the rebuild.
    Counted as rebuilds, two real ones would have ended the run."""
    h = rc.observe(None, ["e"], 1)
    for rebuilds in range(1, 5):
        for _ in range(3):
            h = rc.record(h, rc.LANDED)
        h = rc.observe(h, ["e"], 1)
        assert h["stalled"] == rebuilds and not rc.decide(h, LIMITS).stop
    # They are paid for all the same, so the ceiling counts them.
    assert h["not_lower"] == 12


def test_edits_only_for_paths_repair_may_not_write():
    """Nothing changes until somebody widens the allowlist."""
    decisions, _ = play([(["e"], rc.OUTSIDE)] * 9)
    assert decisions[-1].stop == "all_allowlist_rejected:2"
    assert len(decisions) == 3


def test_a_round_that_lands_clears_the_outside_count():
    decisions, _ = play(
        [(["e"], rc.OUTSIDE), (["e"], rc.LANDED)] * 2)
    assert not any(d.stop for d in decisions)


# --- one history, asked by everyone ------------------------------------------


def test_22471c0c_a_resume_begins_again():
    """Every resume stopped again in twenty seconds, before any repair."""
    _, stopped = play([(["a"], rc.LANDED)] * 9)
    assert rc.decide(stopped, LIMITS).stop
    counters = {rc.KEY: stopped, rc.CYCLES_KEY: {"a.py": 4}, "total_repairs": 9,
                rc.OPINION_KEY: {"real_blocker": "a.py"}}
    rc.reset(counters)
    assert counters == {"total_repairs": 9}
    assert not rc.decide(rc.observe(None, ["a"], 1), LIMITS).stop


def test_asking_twice_about_one_build_changes_nothing():
    """The router, the stop's label and the repair node each ask."""
    h = rc.record(rc.observe(None, ["a"], 1), rc.LANDED)
    once = rc.observe(h, ["a"], 1)
    assert rc.observe(once, ["a"], 1) == once


def test_no_argument_is_changed():
    h = rc.record(rc.observe(None, ["a", "b"], 2), rc.LANDED, missing=["x"])
    before = copy.deepcopy(h)
    rc.observe(h, ["c"], 1)
    rc.record(h, rc.OUTSIDE, rewrite=["x"], missing=["x"])
    rc.decide(h, LIMITS, misses={"x": 9})
    assert h == before


@pytest.mark.parametrize("junk", [None, "x", 3, [], {"other": 1}])
def test_a_checkpoint_without_a_history_is_a_new_episode(junk):
    h = rc.observe(junk, ["a"], 1)
    assert rc.decide(h, LIMITS) == rc.Decision()


def test_every_stop_has_a_known_label():
    stops = [
        play([(["a"], rc.LANDED)] * 9)[0][-1].stop,
        play([(["a"], rc.OUTSIDE)] * 9)[0][-1].stop,
        play([(["a"], rc.LANDED)] * 9, missing="pip")[0][-1].stop,
        play([(["a"], rc.UNLANDED)] * 9, misses={"a.py": 9})[0][-1].stop,
        play([([f"n{i}", "x"], rc.LANDED) for i in range(60)])[0][-1].stop,
    ]
    assert {s.split(":")[0] for s in stops} == rc.STOP_REASONS
    assert all(rc.is_repair_stop(s) for s in stops)
    for other in ("", "persistent_build_failure", "zero_patch_loop:2",
                  "env_misconfig:pytest"):
        assert not rc.is_repair_stop(other)


# --- the settings ------------------------------------------------------------


def test_the_defaults_are_the_configs():
    from harness.gateway import GatewayConfig

    assert rc.Limits.from_config(GatewayConfig()) == rc.Limits()
    assert rc.Limits.from_config(None) == rc.Limits()


def test_settings_reach_the_decision():
    class Config:
        max_patch_repair_iterations = 3
        total_hard_cap_multiplier = 2
        repair_thinking_after_rounds = 0
        stuck_target_limit = 1
        max_outside_allowlist_rounds = 4

    limits = rc.Limits.from_config(Config())
    assert limits == rc.Limits(3, 6, 0, 1, 4)
    decisions, _ = play([(["a"], rc.LANDED)] * 9, limits=limits)
    assert decisions[-1].stop == "no_progress_repairs:3/3"
    assert not any(d.think for d in decisions)


def test_rounds_before_the_first_build_are_not_counted_against_it():
    """The type checker can ask for some before anything was built."""
    h = rc.record(rc.record(None, rc.LANDED), rc.LANDED)
    h = rc.observe(h, ["a"], 1)
    assert (h["pending"], h["stalled"], h["not_lower"]) == (0, 0, 0)
    h = rc.observe(rc.record(h, rc.LANDED), ["a"], 1)
    assert (h["stalled"], h["not_lower"]) == (1, 1)
