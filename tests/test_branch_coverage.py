"""The branch recorder (`tests/branch_coverage.py`) behind the rule model's coverage gate: a detector must be shown able
to tell a branch that ran from one that did not, on functions whose branches are known."""
import functools
import sys
from pathlib import Path

import pytest

from tests.branch_coverage import HAVE_MONITORING, BranchRecorder, outside, window

pytestmark = pytest.mark.skipif(not HAVE_MONITORING, reason="needs sys.monitoring (Python 3.12+)")

THIS = sys.modules[__name__]
FILE = Path(__file__).resolve().relative_to(Path(__file__).resolve().parent.parent).as_posix()


# ----- functions with known branches (line numbers do not matter: arms are keyed by source text) -------------------

def chain(x, y=None):
    if x > 0 and y is not None:
        out = 1
    elif x < -5:
        out = 2
    else:
        out = 3
    z = 10 if out == 1 else 20
    if z == 99:
        out += 1
    return out + z


def last_statement_if(x):
    if x:
        return 1


def guarded(x):
    try:
        return 1 / x
    except ZeroDivisionError:
        return 0


def helper(x):
    return "yes" if x else "no"


def caller(x):
    return helper(x)


def twice(x):
    if x:
        x += 1
    if x:
        x += 1
    return x


def never_called(x):
    if x:
        return 1
    return 2


RULES = {(FILE, name) for name in ("chain", "last_statement_if", "guarded", "never_called", "twice")}


def _taken(recorder) -> dict[tuple[str, str, str], bool]:
    """(function, condition text, arm) -> taken."""
    return {(arm.function, arm.test, arm.arm): taken for arm, taken in recorder.arms()}


def test_a_condition_repeated_in_a_function_is_keyed_apart():
    with BranchRecorder([THIS], RULES) as recorder:
        pass
    keys = [arm.key for arm, _ in recorder.arms()]
    assert len(keys) == len(set(keys))
    assert (FILE, "twice", "if", "x", "true") in keys and (FILE, "twice", "if", "x #2", "true") in keys


def _record(*calls) -> dict:
    with BranchRecorder([THIS], RULES) as recorder:
        for call in calls:
            with window():
                call()
    return _taken(recorder)


def test_if_elif_else_and_conditional_expressions_report_the_arms_taken():
    taken = _record(lambda: chain(-10), lambda: chain(1))
    both = "x > 0 and y is not None"
    assert taken[("chain", both, "true")] is False       # x > 0 held, but y was never given
    assert taken[("chain", both, "false")] is True
    assert taken[("chain", "x < -5", "true")] and taken[("chain", "x < -5", "false")]
    assert taken[("chain", "out == 1", "true")] is False and taken[("chain", "out == 1", "false")] is True
    assert taken[("chain", "z == 99", "true")] is False and taken[("chain", "z == 99", "false")] is True
    # each arm fires as soon as an input takes it
    taken = _record(lambda: chain(1, 1), lambda: chain(-10))
    assert taken[("chain", both, "true")] and taken[("chain", "out == 1", "true")]


def test_an_if_that_ends_the_function_reports_its_false_arm():
    """The implicit return after a last `if` carries the position of the `if` itself: still the other arm."""
    taken = _record(lambda: last_statement_if(0))
    assert taken[("last_statement_if", "x", "false")] is True and taken[("last_statement_if", "x", "true")] is False
    taken = _record(lambda: last_statement_if(1))
    assert taken[("last_statement_if", "x", "true")] is True and taken[("last_statement_if", "x", "false")] is False


def test_an_except_handler_is_an_arm_that_fires_when_it_runs():
    assert _record(lambda: guarded(2))[("guarded", "ZeroDivisionError", "except ZeroDivisionError")] is False
    assert _record(lambda: guarded(0))[("guarded", "ZeroDivisionError", "except ZeroDivisionError")] is True


def test_only_the_window_counts_and_helpers_count_once_entered():
    with BranchRecorder([THIS], RULES) as recorder:
        chain(1, 1)                                  # outside the window: not recorded
        with window():
            caller(1)
    taken = _taken(recorder)
    assert taken[("chain", "x > 0 and y is not None", "true")] is False
    # `helper` is not a named rule function: it counts because the window entered it
    assert taken[("helper", "x", "true")] is True and taken[("helper", "x", "false")] is False
    # a named rule function that never ran is reported, with every arm missing
    assert taken[("never_called", "x", "true")] is False and taken[("never_called", "x", "false")] is False
    # a function nobody named and nothing entered is not part of the universe
    assert not any(function == "unlisted" for function, _, _ in taken)


def test_outside_a_window_inside_it_nothing_counts():
    with BranchRecorder([THIS], RULES) as recorder:
        with window():
            caller(1)
            with outside():
                caller(0)
                chain(1, 1)
            chain(-10)
    taken = _taken(recorder)
    assert taken[("helper", "x", "true")] is True and taken[("helper", "x", "false")] is False
    assert taken[("chain", "x > 0 and y is not None", "true")] is False
    assert taken[("chain", "x > 0 and y is not None", "false")] is True     # the window counts again after it


def unlisted(x):
    return 1 if x else 2


def _decorate(fn):
    @functools.wraps(fn)
    def wrapper(x):
        return fn(x)
    return wrapper


@_decorate
def decorated(x):
    return "yes" if x else "no"


@functools.cache
def cached_helper(x):
    return "yes" if x else "no"


def test_a_decorated_helper_counts_its_own_body():
    """A module attribute that wraps its function (`functools.wraps`, `functools.cache`) is watched through
    ``__wrapped__``: the body's branches count once the window enters it."""
    with BranchRecorder([THIS], RULES) as recorder:
        with window():
            decorated(1)
            cached_helper(0)
    taken = _taken(recorder)
    assert taken[("decorated", "x", "true")] is True and taken[("decorated", "x", "false")] is False
    assert taken[("cached_helper", "x", "true")] is False and taken[("cached_helper", "x", "false")] is True


def test_the_parse_shared_between_recorders_is_a_fresh_parse_of_the_same_source(monkeypatch):
    """Recorders of one source share its parse (`_collected`); the shared one reports what a fresh one does, and
    another source (or file name) is parsed again."""
    from tests import branch_coverage
    cached = branch_coverage._collected
    source = Path(__file__).read_text(encoding="utf-8")
    assert cached(FILE, source) is cached(FILE, source)
    edited = source.replace("if z == 99:", "if z == 98:")
    assert cached(FILE, edited) is not cached(FILE, source)
    assert any(cond.arm_true.test == "z == 98" for cond in cached(FILE, edited).conds["chain"])
    assert cached("other.py", source) is not cached(FILE, source)
    shared = _record(lambda: chain(-10), lambda: guarded(0))
    monkeypatch.setattr(branch_coverage, "_collected", cached.__wrapped__)
    assert _record(lambda: chain(-10), lambda: guarded(0)) == shared
