"""Which files count as tests (harness/graph.py::_is_test_artifact).

The dir-based _is_test_path misses co-located tests (Button.test.tsx,
foo_test.py next to the source — the norm in React/TS). Everything that asks
"is this a test file?" uses the union _is_test_artifact (_is_test_path OR
_is_test_file): the patching phase's test filter, and the review that every
repair edit to a test goes through (ADR-0010 step 4). These tests lock the
predicate in and guard against production files being misclassified.
"""

from __future__ import annotations

import pytest

from harness.graph import _is_test_artifact, _is_test_path


class TestPredicate:
    @pytest.mark.parametrize("path", [
        "src/components/Button.test.tsx",
        "app/foo_test.py",
        "pkg/service.spec.ts",
        "a/b/thing_test.go",
        "web/src/Widget.spec.jsx",
    ])
    def test_colocated_tests_now_caught(self, path):
        # These were missed by the old dir-based predicate.
        assert _is_test_artifact(path) is True
        assert _is_test_path(path) is False

    @pytest.mark.parametrize("path", [
        "tests/test_x.py", "test/x.py", "__tests__/a.js", "conftest.py", "pytest.ini",
    ])
    def test_dir_based_still_caught(self, path):
        assert _is_test_artifact(path) is True

    @pytest.mark.parametrize("path", [
        "src/app/service.py", "lib/util.ts", "components/Button.tsx", "main.py",
    ])
    def test_production_not_flagged(self, path):
        assert _is_test_artifact(path) is False
