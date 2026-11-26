"""conftest's per-test and per-module cleanup: a test's own torch thread count is undone (`_marked_torch_threads`; the
first two tests run in file order); a run's end unfreezes what its module boundaries froze, and a run started with
objects already frozen leaves them so."""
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


@pytest.mark.parametrize("release", [False, True], ids=["train", "release"])
def test_the_release_tier_is_deselected_unless_release_selects_it(tmp_path, monkeypatch, release):
    """A `release`-marked test is reported deselected (`pytest_deselected`), unless ``--release`` keeps it."""
    import os

    class Seen:
        def __init__(self):
            self.collected, self.deselected = [], []

        def pytest_collection_finish(self, session):
            self.collected = [item.name for item in session.items]

        def pytest_deselected(self, items):
            self.deselected += [item.name for item in items]

    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    monkeypatch.setenv("DISK_CACHE_SOURCE_KEY", os.environ.get("DISK_CACHE_SOURCE_KEY", "nested"))
    monkeypatch.delitem(sys.modules, "test_tiered", raising=False)
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_tiered.py").write_text("import pytest\n\n\n@pytest.mark.release\ndef test_release():\n    pass"
                                             "\n\n\ndef test_train():\n    pass\n")
    seen = Seen()
    args = [str(tmp_path / "test_tiered.py"), "-q", "--collect-only", "-p", "no:cacheprovider", "-p", "no:xdist", "-p",
            "tests.conftest", "--import-mode=importlib", f"--rootdir={tmp_path}", "--basetemp", str(tmp_path / "b")]
    try:
        assert pytest.main(args + (["--release"] if release else []), plugins=[seen]) == 0
    finally:
        sys.modules.pop("test_tiered", None)
    assert seen.collected == (["test_release", "test_train"] if release else ["test_train"])
    assert seen.deselected == ([] if release else ["test_release"])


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
