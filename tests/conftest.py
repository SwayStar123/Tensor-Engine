"""Test-suite configuration: markers and shared fixtures; the train-only options are `tests/merge_train.py`'s.

Markers only select tests, except ``torch_threads(n)`` (run with n torch threads) and ``shares(key)`` (a module's tests
with one key run consecutively, for a `tests.cached.single` value); an unmarked run executes everything.
  * ``lean``: the test runs Lean (`lake`). Derived from `tests.lean_runner.requires_lean`, which every Lean test
    carries, so `-m "not lean"` drops them all.
  * ``slow``: the test takes more than ~10 s, measured under `-n 4 --dist loadfile` on 4 cores in the full run and in
    the run without them (a cached derivation is paid by whichever test asks first). Each test file lists its own in
    `SLOW_TESTS`: a test's name (every parametrisation) or its name with parameters (that case only); the Lean tests
    are `lean`, not listed.
  * ``corpus``: needs `tests/requirements-corpus.txt`; selecting one with a package missing aborts the run.
  * ``full_replica``: the test asserts the full frontier replicas' exact configuration (op names that depend on the
    layer count, exposure constants, the frozen snapshot); skipped under ``--replicas reduced``.

``--replicas full|reduced`` (default full, printed in the header) picks the frontier replicas the replica tests trace
and derive: the full ones (integration trains) or the reduced ones (task PRs; `experiments.models.frontier.REDUCED`).

Useful runs (the dev extra installs pytest-xdist; `--basetemp` avoids a stale per-user temp directory):

    python -m pytest -n 4 --dist loadfile --basetemp=<dir> -m "not slow and not lean"   # fast tier
    python -m pytest ... -m "not slow and not lean" --replicas reduced   # task-PR tier (touched files)
    python -m pytest -n 4 --dist loadfile --basetemp=<dir>   # everything: one worker per file, so module
                                                             # fixtures are computed once per file, not per test
    python -m pytest                                         # everything, serial
    python -m pytest -m "not lean"                           # no Lean toolchain needed
Lean tests need `lake` on PATH, otherwise they skip.
"""
import ctypes
import gc
import importlib.metadata
import os
import platform
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

# An xdist worker gets its share of the cores (every worker with every core's threads oversubscribes the machine);
# torch and OpenBLAS read OMP_NUM_THREADS at import, so set it first; the user's own setting wins.
if "PYTEST_XDIST_WORKER" in os.environ:
    from tests.child_process import cores
    share = max(1, cores() // int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1")))
    os.environ.setdefault("OMP_NUM_THREADS", str(share))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")     # the suite runs on the CPU unless the user picks devices

import pytest
import torch
from packaging.requirements import Requirement

from tests import cached, disk_cache, prebuild
from tests.prebuild import Prebuild, cache_root, file_of, shared_build
from tests.lean_runner import LAKE, LEAN_SKIP_REASON, lean_required

pytest_plugins = ["tests.merge_train"]  # test-select: tests.merge_train (the plugin it loads)
# whether this run freezes survivors (`module_boundary`): only if nothing was frozen when it configured
FREEZING = pytest.StashKey[bool]()
CORPUS_REQUIREMENTS = Path(__file__).with_name("requirements-corpus.txt")


@shared_build("tests.rulecheck_differential_shared:prebuild", ("corpus", "witnesses"))
def rulecheck_corpus():  # test-select: tests.rulecheck_differential_shared (the builder it declares)
    """Requested by the tests that read the rulecheck attribute corpus or its encoding witnesses
    (`tests.rulecheck_differential_shared`)."""


@shared_build("tests.cross_arch_gpt:build_gpt_setup", ("cross-arch-gpt",), on_demand=True)
def cross_arch_gpt_setup():
    from tests.cross_arch_gpt import gpt_setup
    return gpt_setup


@shared_build("tests.primcheck_replay:build_replays", ("primcheck-replays",), on_demand=True)
def primcheck_replays():  # test-select: tests.primcheck_replay (the builder it declares)
    def read(args, sources):
        return disk_cache.payload("primcheck-replays", prebuild.BUILDS["primcheck_replays"], args, sources)
    return read


def pytest_addoption(parser):
    parser.addoption("--replicas", choices=("full", "reduced"), default="full",
                     help="frontier replicas the replica tests use: full (trains, default) or reduced (task PRs)")


def pytest_report_header(config):
    return [f"frontier replicas: {config.getoption('replicas')} (--replicas)"]


def pytest_configure(config):
    config.stash[FREEZING] = gc.get_freeze_count() == 0     # a caller's own freeze (an outer run's) is left alone
    for line in ("lean: runs Lean (`lake`); deselect with -m 'not lean'",
                 "slow: takes more than ~10 s; deselect with -m 'not slow'",
                 "corpus: needs tests/requirements-corpus.txt (aborts when missing)",
                 "full_replica: asserts the full frontier replicas' exact configuration; skipped under --replicas "
                 "reduced",
                 "torch_threads(count): run the test (or module) with this many torch intra-op threads",
                 "shares(key): the tests of a module with the same key run consecutively (`tests.cached.single`)"):
        config.addinivalue_line("markers", line)
    if not hasattr(config, "workerinput"):      # an xdist worker's nonce is its controller's (`tests.merge_train`)
        config.stash[prebuild.RUN_NONCE] = uuid.uuid4().hex
        os.environ["DISK_CACHE_SOURCE_KEY"] = disk_cache.build_key(disk_cache.default_sources())
    prebuild.guard()
    if not config.option.collectonly:
        config.pluginmanager.register(Prebuild(config), "prebuild")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """After a module's last item, once its fixtures are released: `module_boundary` (freezing the survivors spares
    later collections walking them: ~9 % of a derivation-heavy file's time)."""
    with prebuild.running(item):
        result = yield
    if nextitem is None or nextitem.module is not item.module:
        module_boundary(item.config)
    return result


def pytest_unconfigure(config):
    if config.stash.get(FREEZING, False):
        gc.unfreeze()       # `module_boundary`'s freezes end with the run


def module_boundary(config):
    """A module's end, in every run: cached values and a failure's frames dropped, every cyclic garbage collected (also
    among survivors of earlier boundaries since released), the freed pages returned; in a run that owns its freezes
    (`FREEZING`), the survivors frozen out of later collections."""
    sys.last_exc = sys.last_type = sys.last_value = sys.last_traceback = None
    cached.clear()
    freezing = config.stash[FREEZING]
    if freezing:
        gc.unfreeze()
    gc.collect()
    if freezing:
        gc.freeze()
    release_freed_memory()


def is_slow(slow, name):
    """Whether the test ``name`` (its node id past the file) is in ``slow`` (its file's `SLOW_TESTS`), with its
    parameters or without."""
    return name in slow or name.split("[", 1)[0] in slow


def corpus_distributions():
    """The distribution names of `requirements-corpus.txt`."""
    with open(CORPUS_REQUIREMENTS) as lines:
        specs = [line.split("#")[0].strip() for line in lines]
    return [Requirement(spec).name for spec in specs if spec]


def missing_corpus_packages():
    """The distributions of `requirements-corpus.txt` that are not installed."""
    missing = []
    for name in corpus_distributions():
        try:
            importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
    return missing


@pytest.hookimpl(tryfirst=True)     # aborts before xdist reports the collection
def pytest_collection_finish(session):
    """Aborts the run (never skips) when a selected ``corpus`` test lacks a package of `requirements-corpus.txt`, or
    ``TE_REQUIRE_LEAN=1`` and a selected ``lean`` test has no `lake`."""
    if any(item.get_closest_marker("corpus") for item in session.items) and (missing := missing_corpus_packages()):
        raise pytest.UsageError(f"corpus tests are selected but {missing} are not installed: "
                                "pip install -r tests/requirements-corpus.txt")
    if lean_required() and LAKE is None and any(item.get_closest_marker("lean") for item in session.items):
        raise pytest.UsageError("TE_REQUIRE_LEAN=1 but `lake` is not on PATH and Lean tests are selected")


def pytest_terminal_summary(terminalreporter):
    lean_skip = f"Skipped: {LEAN_SKIP_REASON}"
    skipped = sum(report.longrepr[2] == lean_skip for report in terminalreporter.stats.get("skipped", ()))
    terminalreporter.write_line(f"lean skips: {skipped}")


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_collection_modifyitems(config, items):
    for item in items:
        if any(m.kwargs.get("reason") == LEAN_SKIP_REASON for m in item.iter_markers("skipif")):
            item.add_marker(pytest.mark.lean)
        if is_slow(getattr(item.module, "SLOW_TESTS", ()), item.nodeid.split("::", 1)[1]):
            item.add_marker(pytest.mark.slow)
        if config.getoption("replicas") == "reduced" and item.get_closest_marker("full_replica"):
            item.add_marker(pytest.mark.skip(reason="full_replica: needs --replicas full"))
    items[:] = grouped_by_share(items)
    # the files with slow tests first (`--dist loadfile` orders its scopes by file_times.json itself)
    slow_files = {file_of(item.nodeid) for item in items if item.get_closest_marker("slow")}
    items.sort(key=lambda item: file_of(item.nodeid) not in slow_files)
    return (yield)


def grouped_by_share(items):
    """``items`` with each module's ``shares`` items moved together, each key's at its first one's place (the others
    keep their order)."""
    first = {}
    for index, item in enumerate(items):
        mark = item.get_closest_marker("shares")
        first.setdefault((file_of(item.nodeid), mark.args) if mark else index, index)

    def place(pair):
        index, item = pair
        mark = item.get_closest_marker("shares")
        return (first[file_of(item.nodeid), mark.args] if mark else index), index
    return [item for _, item in sorted(enumerate(items), key=place)]


@contextmanager
def torch_threads(count):
    """Small matrices: few intra-op threads are faster, in particular on a loaded machine (restored afterwards). Under
    `-n 4` on 4 cores a worker has one thread already (`OMP_NUM_THREADS`): ``torch_threads(1)`` changes serial runs."""
    threads = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def one_thread():
    """One torch thread for a module that opts in with `pytestmark = pytest.mark.usefixtures("one_thread")`."""
    with torch_threads(1):
        yield


@pytest.fixture(autouse=True)
def _marked_torch_threads(request):
    """`@pytest.mark.torch_threads(n)` on a test, or `pytestmark` on a module: that test runs with n threads. Any test's
    own setting is undone after it (an experiment's ``main`` sets its own count; kept, it oversubscribes the worker's
    cores for every later test)."""
    marker = request.node.get_closest_marker("torch_threads")
    if marker:
        assert len(marker.args) == 1 and isinstance(marker.args[0], int) and not marker.kwargs, (
            f"torch_threads takes exactly one int (the thread count), got {marker.args} {marker.kwargs}")
    with torch_threads(marker.args[0] if marker else torch.get_num_threads()):
        yield


@pytest.fixture(scope="session")
def replica_tier(pytestconfig):
    """The frontier replicas of this run (``--replicas``): "full" or "reduced"."""
    return pytestconfig.getoption("replicas")


@pytest.fixture(autouse=True, scope="session")
def _disk_cache_root(pytestconfig):
    """Where the processes of this run share `tests.disk_cache` entries (`cache_root`; entries are keyed on their
    sources, so a ``DISK_CACHE_ROOT`` directory may outlive the run)."""
    if disk_cache.ROOT is None:
        disk_cache.ROOT = cache_root(pytestconfig)


def release_freed_memory():
    """Give glibc's freed-but-unreturned heap pages back to the OS (no-op elsewhere). A worker's RSS otherwise only
    grows over its files: after a module the live objects are the same, but the heap keeps ~3x as many pages."""
    if sys.platform == "linux" and platform.libc_ver()[0] == "glibc":
        ctypes.CDLL("libc.so.6").malloc_trim(0)
