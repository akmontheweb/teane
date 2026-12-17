"""Every failed test reaches repair as its own diagnostic, with its node id.

Four failures came back as one whose message was "AssertionError" (found
2026-12-16): the merge went by file and error type, and a project's own
exception class was not recognised at all. The text below is pytest's own.
"""

import os
import subprocess
import sys

import pytest

from harness import acceptance_run, unit_birth
from harness.parser_registry import PythonParser, pytest_block_title

OUTPUT = '''\
==================================== ERRORS ====================================
___________________________ ERROR at setup of test_g ___________________________
file /w/tests/test_m.py, line 16
  def test_g(nofix): pass
E       fixture 'nofix' not found
>       available fixtures: bad, capfd

/w/tests/test_m.py:16
=================================== FAILURES ===================================
____________________________________ test_a ____________________________________

>   def test_a(): assert 1 == 2
E   assert 1 == 2

tests/test_m.py:5: AssertionError
____________________________________ test_c ____________________________________

>   def test_c(): pytest.fail("boom")
E   Failed: boom

tests/test_m.py:7: Failed
____________________________________ test_d ____________________________________

>   def test_d(): prod(3)

tests/test_m.py:8: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

x = 3

    def prod(x):
>       raise NotFound("no pet %s" % x)
E       app.errors.NotFound: no pet 3

app/pets.py:4: NotFound
_________________________________ test_e[x y] __________________________________

>   def test_e(v): assert v == "q"
E   AssertionError: assert 'x y' == 'q'

tests/test_m.py:10: AssertionError
_________________________________ TestK.test_a _________________________________

>   def test_a(self): assert 3 == 4
E   assert 3 == 4

tests/test_m.py:12: AssertionError
=========================== short test summary info ============================
ERROR tests/test_m.py::test_g
FAILED tests/test_m.py::test_a - assert 1 == 2
FAILED tests/test_m.py::test_c - Failed: boom
FAILED tests/test_m.py::test_d - app.errors.NotFound: no pet 3
FAILED tests/test_m.py::test_e[x y] - AssertionError: assert 'x y' == 'q'
FAILED tests/test_m.py::TestK::test_a - assert 3 == 4
FAILED tests/test_n.py::test_lost - app.errors.NotFound: gone
6 failed, 1 error in 0.02s
'''


def test_one_diagnostic_per_failure():
    got = {d.pytest_nodeid.partition("::")[2]: (d.file, d.line, d.error_code, d.message)
           for d in PythonParser.parse_diagnostics(OUTPUT)}
    assert got == {
        "test_g": ("/w/tests/test_m.py", 16, "FixtureLookupError",
                   "FixtureLookupError: fixture 'nofix' not found"),
        "test_a": ("tests/test_m.py", 5, "AssertionError", "AssertionError: assert 1 == 2"),
        "test_c": ("tests/test_m.py", 7, "Failed", "Failed: boom"),
        "test_d": ("app/pets.py", 4, "NotFound", "NotFound: no pet 3"),
        "test_e[x y]": ("tests/test_m.py", 10, "AssertionError",
                        "AssertionError: assert 'x y' == 'q'"),
        "TestK::test_a": ("tests/test_m.py", 12, "AssertionError",
                          "AssertionError: assert 3 == 4"),
        # Its block was cut from the output: the row still counts.
        "test_lost": ("tests/test_n.py", 0, "NotFound", "gone"),
    }


def test_two_files_may_use_one_test_name():
    text = (
        "____ test_x ____\n>   assert 1 == 2\nE   assert 1 == 2\n\na/test_m.py:3: AssertionError\n"
        "____ test_x ____\n>   assert 5 == 6\nE   assert 5 == 6\n\nb/test_m.py:4: AssertionError\n"
        "FAILED a/test_m.py::test_x - assert 1 == 2\nFAILED b/test_m.py::test_x - assert 5 == 6\n")
    assert [(d.file, d.pytest_nodeid) for d in PythonParser.parse_diagnostics(text)] == [
        ("a/test_m.py", "a/test_m.py::test_x"), ("b/test_m.py", "b/test_m.py::test_x")]


def test_failures_known_only_by_their_summary_row_stay_apart():
    got = PythonParser.parse_diagnostics(
        "FAILED tests/test_m.py::test_1 - assert 1 == 2\n"
        "FAILED tests/test_m.py::test_2 - assert 1 == 3\n"
        "FAILED tests/test_m.py::TestC::test_1 - assert [1] == [4]\n")
    assert [(d.pytest_nodeid.partition("::")[2], d.message) for d in got] == [
        ("test_1", "assert 1 == 2"), ("test_2", "assert 1 == 3"),
        ("TestC::test_1", "assert [1] == [4]")]


def test_a_parametrised_id_may_hold_the_separator():
    got = PythonParser.parse_diagnostics(
        "FAILED tests/test_m.py::test_p[a - b] - AssertionError: no [x] - y\n"
        "ERROR tests/test_m.py::test_p[c - d]\n")
    assert [d.pytest_nodeid.partition("::")[2] for d in got] == ["test_p[a - b]", "test_p[c - d]"]
    assert got[0].message == "no [x] - y"


LONG = "test_the_owner_is_told_" + "why_" * 14 + "once"  # 83 characters


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    """What pytest itself prints."""
    root = tmp_path_factory.mktemp("suite")
    (root / "test_owners.py").write_text(
        "import pytest\n@pytest.fixture\ndef db():\n    raise RuntimeError('no db')\n"
        "def test_create(db): pass\n")
    (root / "test_pets.py").write_text(
        "import pytest\ndef test_create():\n    assert 1 == 2\n"
        f"def {LONG}():\n    assert 3 == 4\n"
        "@pytest.mark.parametrize('v', ['a::b'])\ndef test_p(v):\n    assert v == 'x'\n")
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--tb=long", "."],
        cwd=root, capture_output=True, text=True, env={**os.environ, "COLUMNS": "80"}).stdout


def test_an_error_and_a_failure_of_one_name_are_not_swapped(report):
    got = {d.pytest_nodeid: (d.file, d.line) for d in PythonParser.parse_diagnostics(report)}
    assert got == {
        "test_owners.py::test_create": ("test_owners.py", 4),
        "test_pets.py::test_create": ("test_pets.py", 3),
        f"test_pets.py::{LONG}": ("test_pets.py", 5),
        "test_pets.py::test_p[a::b]": ("test_pets.py", 8),
    }


def test_every_reader_of_the_report_knows_a_long_name(report):
    outcomes = {o.nodeid.partition("::")[2]: o.message
                for o in acceptance_run.parse_pytest_outcomes(report)}
    assert outcomes[LONG].startswith("assert 3 == 4")
    assert LONG in {title for title, _ in unit_birth._blocks(report)}


@pytest.mark.parametrize("line", ["_ _ _ _ _ _ _ _", "_ = f(x) _", "___", "_ a b _"])
def test_what_is_no_header(line):
    assert pytest_block_title(line) == ""


def test_the_parts_of_a_node_id():
    assert unit_birth._split_nodeid("a.py::TestK::test_p[x::y z]") == (
        "a.py", "test_p", "TestK.test_p[x::y z]")
    row = unit_birth._SUMMARY_ROW.match("FAILED a.py::test_p[x y] - assert 1 == 2")
    assert row.group("nodeid") == "a.py::test_p[x y]"
