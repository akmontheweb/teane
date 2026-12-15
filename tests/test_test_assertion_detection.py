"""Verify the persistent-blocker directive (Fixes #2/#3) — when the judge
names the same ``(file, line)`` two rounds running, the repair prompt
injects a hard directive requiring the LLM to alter that exact line."""



def _errs(*pairs):
    return [
        {"file": f, "line": ln, "error_code": "SyntaxError", "message": "x"}
        for f, ln in pairs
    ]


class TestFixGTestAssertionMode:
    """Fix G — for pytest assertion failures the judge is asked to name the
    impl file the test exercises; the seeder swaps that in for the compiler-
    errors-derived test file so the ``MUST MODIFY`` banner points at the
    impl instead of the test. Session 52c16e16-* burned 3 rounds patching
    ``tests/unit/backend/test_edgar.py`` when the fix belonged in
    ``backend/services/edgar.py``."""

    def test_detector_matches_assertion_in_test_file(self):
        from harness.graph import _top_error_is_test_assertion
        diags = [{
            "file": "tests/unit/backend/test_edgar.py",
            "line": 49,
            "error_code": "AssertionError",
            "message": "assert len(result) >= 1",
        }]
        assert _top_error_is_test_assertion(diags) is True

    def test_detector_test_filename_pattern_outside_tests_dir(self):
        from harness.graph import _top_error_is_test_assertion
        diags = [{
            "file": "backend/test_edgar.py",
            "line": 10,
            "error_code": "AssertionError",
            "message": "assertion failed",
        }]
        assert _top_error_is_test_assertion(diags) is True

    def test_detector_rejects_non_test_file(self):
        from harness.graph import _top_error_is_test_assertion
        diags = [{
            "file": "backend/services/edgar.py",
            "line": 100,
            "error_code": "AssertionError",
            "message": "assert x is None",
        }]
        assert _top_error_is_test_assertion(diags) is False

    def test_detector_rejects_compile_error_in_test_file(self):
        from harness.graph import _top_error_is_test_assertion
        diags = [{
            "file": "tests/unit/backend/test_edgar.py",
            "line": 5,
            "error_code": "ImportError",
            "message": "cannot import name X",
        }]
        assert _top_error_is_test_assertion(diags) is False

    def test_detector_rejects_empty(self):
        from harness.graph import _top_error_is_test_assertion
        assert _top_error_is_test_assertion([]) is False
