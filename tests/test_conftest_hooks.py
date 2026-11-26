"""conftest's per-test and per-module cleanup: a test's own torch thread count is undone (`_marked_torch_threads`; the
first two tests run in file order); a boundary rescans the frozen survivors once the RSS has grown; a run's end
unfreezes what its module boundaries froze, and a run started with objects already frozen leaves them so."""
import sys
from types import SimpleNamespace

import pytest
import torch

THREADS = torch.get_num_threads()      # the worker's count, at collection


def test_a_test_sets_its_own_thread_count():
    torch.set_num_threads(THREADS + 1)
    assert torch.get_num_threads() == THREADS + 1


def test_the_next_test_runs_with_the_workers_count():
    assert torch.get_num_threads() == THREADS


def test_a_cycle_frozen_at_a_boundary_is_collected_after_the_run():
    """`conftest.module_boundary` freezes the survivors in a run that owns its freezes (`FREEZING`); that run's end
    (`pytest_unconfigure`) unfreezes them, so a cycle held through a boundary and released afterwards is collected
    with no further boundary (and nothing is left frozen)."""
    import gc
    import weakref
    from tests.conftest import FREEZING, module_boundary, pytest_unconfigure

    class Node:
        pass

    node = Node()
    node.self = node
    alive = weakref.ref(node)
    config = SimpleNamespace(stash=pytest.Stash())
    config.stash[FREEZING] = True       # the run froze nothing before: it owns its freezes
    module_boundary(config)
    del node
    pytest_unconfigure(config)
    gc.collect()
    assert alive() is None


@pytest.mark.skipif(sys.platform != "linux", reason="off Linux every boundary rescans (no RSS reading)")
def test_a_cycle_released_among_the_frozen_is_collected_once_the_rss_has_grown(monkeypatch):
    """`conftest.module_boundary` leaves the frozen survivors unscanned while the RSS stays within `RESCAN_GROWTH` of
    its lowest reading since the last rescan, and rescans them (collecting a cycle released among them) once it grows
    past that: here after a fall below the rescan's own reading."""
    import gc
    import weakref
    from tests import conftest

    class Node:
        pass

    rss = [1.0]
    monkeypatch.setattr(conftest, "proc_gib", lambda path, field: rss[0])
    config = SimpleNamespace(stash=pytest.Stash())
    config.stash[conftest.FREEZING] = True
    try:
        conftest.module_boundary(config)        # the first boundary rescans
        node = Node()
        node.self = node
        alive = weakref.ref(node)
        conftest.module_boundary(config)        # frozen
        del node
        rss[0] = 0.25
        conftest.module_boundary(config)
        rss[0] = 0.25 + conftest.RESCAN_GROWTH
        conftest.module_boundary(config)
        assert alive() is not None
        rss[0] += 0.125
        conftest.module_boundary(config)
        assert alive() is None
        assert gc.get_freeze_count() > 0
    finally:
        conftest.pytest_unconfigure(config)


@pytest.mark.parametrize("collect_only", [False, True], ids=["run", "collect-only"])
def test_a_nested_run_leaves_its_callers_freeze(tmp_path, monkeypatch, request, collect_only):
    """A run that starts with objects already frozen (its caller's) neither freezes nor unfreezes: after an in-process
    run, whether it runs a test or only collects, a cycle the caller froze is still frozen (a collection leaves it)
    and nothing more is frozen."""
    import gc
    import os
    import sys
    import weakref
    from tests.conftest import FREEZING

    class Node:
        pass

    node = Node()
    node.self = node
    alive = weakref.ref(node)
    owned = gc.get_freeze_count() == 0
    gc.freeze()
    try:
        monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
        monkeypatch.setenv("DISK_CACHE_SOURCE_KEY", os.environ.get("DISK_CACHE_SOURCE_KEY", "nested"))
        monkeypatch.delitem(sys.modules, "test_inner", raising=False)
        (tmp_path / "pytest.ini").write_text("[pytest]\n")      # the nested run's ini and confcutdir: tmp_path
        (tmp_path / "test_inner.py").write_text(       # a cycle of its own, alive at its module's boundary
            "import sys\nimport weakref\n\n\nclass Node:\n    pass\n\n\nnode = Node()\nnode.self = node\n"
            "sys.inner_cycle = weakref.ref(node)\n\n\ndef test_inner():\n    pass\n")
        args = [str(tmp_path / "test_inner.py"), "-q", "-p", "no:cacheprovider", "-p", "no:xdist", "-p",
                "tests.conftest", "--import-mode=importlib", f"--rootdir={tmp_path}", "--basetemp", str(tmp_path / "b")]
        assert pytest.main(args + (["--collect-only"] if collect_only else [])) == 0
        sys.modules.pop("test_inner", None)
        del node
        gc.collect()
        assert alive() is not None and sys.inner_cycle() is None     # the run froze nothing of its own
    finally:
        sys.modules.pop("test_inner", None)
        vars(sys).pop("inner_cycle", None)
        if owned or request.config.stash.get(FREEZING, False):
            gc.unfreeze()
