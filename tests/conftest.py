"""Test-suite configuration: markers and shared fixtures.

Markers only select tests; an unmarked run executes everything.
  * ``lean``: the test runs Lean (`lake`). Derived from `tests.lean_runner.requires_lean`, which every Lean test
    carries, so `-m "not lean"` drops them all.
  * ``slow``: the test takes more than ~10 s (measured; the list is `SLOW` below).
  * ``reference``: the test compares against a reference implementation (the `prodigyopt` package or a clone under
    `references/`); `-m "not reference"` drops them where none is installed.

Useful runs (the dev extra installs pytest-xdist; `--basetemp` avoids a stale per-user temp directory):

    python -m pytest                                          # everything, serial
    python -m pytest -n 8 --dist loadfile --basetemp=<dir>    # parallel; one worker per file (module fixtures are
                                                              # computed once per file, not once per test)
    python -m pytest -m "not lean"                            # no Lean toolchain needed
    python -m pytest -m "not slow and not lean"               # the quick loop
Lean tests need `lake` on PATH, otherwise they skip.
"""
import pytest
import torch

from tests.lean_runner import LEAN_SKIP_REASON

# node ids (file::test, without parameters) of the tests that take more than ~10 s
SLOW: frozenset[str] = frozenset()


def pytest_configure(config):
    for line in ("lean: runs Lean (`lake`); deselect with -m 'not lean'",
                 "slow: takes more than ~10 s; deselect with -m 'not slow'",
                 "reference: compares with a reference implementation that may not be installed"):
        config.addinivalue_line("markers", line)


def pytest_collection_modifyitems(items):
    for item in items:
        if any(m.kwargs.get("reason") == LEAN_SKIP_REASON for m in item.iter_markers("skipif")):
            item.add_marker(pytest.mark.lean)
        if item.nodeid.split("[", 1)[0] in SLOW:
            item.add_marker(pytest.mark.slow)


@pytest.fixture(scope="module")
def one_thread():
    """Small matrices: one intra-op thread is faster, in particular on a loaded machine (restored afterwards).
    A module opts in with `pytestmark = pytest.mark.usefixtures("one_thread")`."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)
