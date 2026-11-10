"""conftest's per-test and per-module cleanup: a test's own torch thread count is undone (`_marked_torch_threads`; the
first two tests run in file order); a run's end unfreezes what its module boundaries froze, and a run started with
objects already frozen leaves them so."""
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
    """`conftest.module_boundary` freezes the survivors; the run's end (`pytest_unconfigure`, also a nested in-process
    run's) unfreezes them, so a cycle held through a boundary and released afterwards is collected with no further
    boundary."""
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


@pytest.mark.parametrize("collect_only", [False, True], ids=["run", "collect-only"])
def test_a_nested_run_leaves_its_callers_freeze(tmp_path, monkeypatch, collect_only):
    """A run that starts with objects already frozen (its caller's) neither freezes nor unfreezes: after an in-process
    run, whether it runs a test or only collects, a cycle the caller froze is still frozen (a collection leaves it)."""
    import gc
    import os
    import weakref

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
        (tmp_path / "test_inner.py").write_text("def test_inner():\n    pass\n")
        args = [str(tmp_path / "test_inner.py"), "-q", "-p", "no:cacheprovider", "-p", "no:xdist", "-p",
                "tests.conftest", "--import-mode=importlib", f"--rootdir={tmp_path}", "--basetemp", str(tmp_path / "b")]
        assert pytest.main(args + (["--collect-only"] if collect_only else [])) == 0
        del node
        gc.collect()
        assert alive() is not None
    finally:
        if owned:
            gc.unfreeze()
