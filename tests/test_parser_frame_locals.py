"""A diagnostic re-anchored on an inner workspace frame shows THAT frame's locals.

lumina run 01a22794 lost an hour and 31 repair rounds to one line:

    return f"sqlite+pysqlcipher://:{db_path}"

SQLAlchemy parses the empty host and port of ``://:`` and raises
``ValueError: invalid literal for int() with base 10: ''`` from inside
``sqlalchemy/engine/url.py``. The harness re-anchors that onto the innermost
WORKSPACE frame, ``_build_engine``, whose ``url`` local held the malformed URL.
But ``--showlocals`` prints locals per frame and the parser kept the first ten
``name = value`` lines of the whole failure block — all of them the test
fixture's, the outermost frame — so the repair model was shown ``_db``,
``_dir``, ``request`` and ``channel`` and never the URL. It read ``int(port)``
as a missing ``db_port`` setting and added one. ``failing source: return
int(port)`` was the *library's* line, not the workspace's.

The fixture below is real ``pytest --tb=long --showlocals`` output for that
shape (paths normalised, library frames between the workspace chain and the
raising frame trimmed), not a hand-written approximation: the layout —
argument dump, snippet, locals dump, then the frame's own ``path:line:`` — is
exactly what the parser has to attribute.
"""

from __future__ import annotations

from harness.parser_registry import PythonParser

REAL_PYTEST_OUTPUT = """\
E                                                                        [100%]
==================================== ERRORS ====================================
___________________________ ERROR at setup of test_x ___________________________

    @pytest.fixture
    def client():
        _dir = tempfile.mkdtemp(prefix='acc_')
        _db = os.path.join(_dir, 'acceptance.db')
        _prev = os.environ.get('X')
        _prev_port = os.environ.get('P')
        app = object()
        request = "req"
        channel = "chan"
        asyncio_mode = "auto"
        fixturedef = "fd"
        self_ = "s"
>       get_engine(_db)

_db        = '/tmp/acc_abc123/acceptance.db'
_dir       = '/tmp/acc_abc123'
_prev      = None
_prev_port = None
app        = <object object at 0xffff91234567>
asyncio_mode = 'auto'
channel    = 'chan'
fixturedef = 'fd'
request    = 'req'
self_      = 's'

tests/conftest.py:17: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

db_path = '/tmp/acc_abc123/acceptance.db'
encryption = 'sqlcipher'

    def get_engine(db_path="/tmp/x.db", encryption="sqlcipher"):
>       return _build_engine(db_path, encryption)
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

db_path    = '/tmp/acc_abc123/acceptance.db'
encryption = 'sqlcipher'

app/database.py:8: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

db_path = '/tmp/acc_abc123/acceptance.db'
encryption = 'sqlcipher'

    def _build_engine(db_path, encryption):
        url = f"sqlite+pysqlcipher://:{db_path}"
>       return create_engine(url, connect_args={"check_same_thread": False})
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

db_path    = '/tmp/acc_abc123/acceptance.db'
encryption = 'sqlcipher'
url        = 'sqlite+pysqlcipher://:/tmp/acc_abc123/acceptance.db'

app/database.py:5: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

cls = <class 'sqlalchemy.engine.url.URL'>, port = ''

    @classmethod
    def _assert_port(cls, port: Optional[int]) -> Optional[int]:
        if port is None:
            return None
        try:
>           return int(port)
                   ^^^^^^^^^
E           ValueError: invalid literal for int() with base 10: ''

cls        = <class 'sqlalchemy.engine.url.URL'>
port       = ''

/tmp/teane-venv/lib/python3.12/site-packages/sqlalchemy/engine/url.py:223: ValueError
=========================== short test summary info ============================
ERROR tests/test_a.py::test_x - ValueError: invalid literal for int() with ba...
1 error in 0.02s
"""


def _diag():
    diags = PythonParser().parse_diagnostics(REAL_PYTEST_OUTPUT)
    anchored = [d for d in diags if d.file.endswith("app/database.py")]
    assert anchored, [(d.file, d.line, d.message) for d in diags]
    return anchored[0]


class TestInnerFrameEvidence:
    def test_the_malformed_url_is_shown(self):
        # THE datum. Without it the failure reads as an empty port.
        ctx = _diag().semantic_context
        assert "url = 'sqlite+pysqlcipher://:/tmp/acc_abc123/acceptance.db'" in ctx

    def test_the_workspace_frames_own_source_line_is_shown(self):
        ctx = _diag().semantic_context
        assert "failing source: return create_engine(url, connect_args=" in ctx
        # Not the library's line, which is what the old output led with.
        assert "failing source: return int(port)" not in ctx

    def test_the_outermost_frames_locals_do_not_crowd_it_out(self):
        ctx = _diag().semantic_context
        for fixture_local in ("_prev_port", "fixturedef", "channel", "asyncio_mode"):
            assert fixture_local not in ctx

    def test_the_diagnostic_is_still_anchored_on_the_workspace_frame(self):
        d = _diag()
        assert d.file.endswith("app/database.py") and d.line == 5

    def test_the_library_location_is_still_reported(self):
        ctx = _diag().semantic_context
        assert "raised in library frame:" in ctx
        assert "sqlalchemy/engine/url.py:223" in ctx

    def test_the_call_chain_is_unchanged(self):
        ctx = _diag().semantic_context
        assert "tests/conftest.py:17 in client" in ctx
        assert "app/database.py:5 in _build_engine" in ctx


SINGLE_FRAME = """\
=================================== FAILURES ===================================
__________________________________ test_total __________________________________

    def test_total():
        rows = [1, 2, 3]
        expected = 7
>       assert sum(rows) == expected
E       assert 6 == 7
E        +  where 6 = sum([1, 2, 3])

expected   = 7
rows       = [1, 2, 3]

tests/test_a.py:5: AssertionError
=========================== short test summary info ============================
FAILED tests/test_a.py::test_total - assert 6 == 7
"""


class TestASingleFrameIsUnchanged:
    def test_its_locals_and_source_are_still_reported(self):
        diags = PythonParser().parse_diagnostics(SINGLE_FRAME)
        ctx = " ".join(d.semantic_context or "" for d in diags)
        assert "expected = 7" in ctx and "rows = [1, 2, 3]" in ctx
        assert "assert sum(rows) == expected" in ctx
