"""conftest's per-test and per-module cleanup: a test's own torch thread count is undone (`_marked_torch_threads`; the
first two tests run in file order), and a module boundary's freeze keeps later cycles collectable."""
import pytest
import torch

THREADS = torch.get_num_threads()      # the worker's count, at collection


def test_a_test_sets_its_own_thread_count():
    torch.set_num_threads(THREADS + 1)
    assert torch.get_num_threads() == THREADS + 1


def test_the_next_test_runs_with_the_workers_count():
    assert torch.get_num_threads() == THREADS


def test_a_cycle_held_across_a_nested_run_is_collected_after_it(tmp_path):
    """A nested in-process run freezes survivors at its module boundaries (`conftest.module_boundary`); its end
    unfreezes them, so a cycle the caller held through it and releases afterwards is collected with no further
    boundary."""
    import gc
    import weakref

    class Node:
        pass

    node = Node()
    node.self = node
    alive = weakref.ref(node)
    (tmp_path / "test_inner.py").write_text("def test_inner():\n    pass\n")
    assert pytest.main([str(tmp_path / "test_inner.py"), "-q", "-p", "no:cacheprovider", "-p", "tests.conftest",
                        f"--rootdir={tmp_path}", "--basetemp", str(tmp_path / "base")]) == 0
    del node
    gc.collect()
    assert alive() is None
