"""conftest's per-test and per-module cleanup: a test's own torch thread count is undone (`_marked_torch_threads`; the
first two tests run in file order), and the run's end unfreezes what its module boundaries froze."""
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
    from tests.conftest import module_boundary, pytest_unconfigure

    class Node:
        pass

    node = Node()
    node.self = node
    alive = weakref.ref(node)
    module_boundary()
    del node
    pytest_unconfigure(None)
    gc.collect()
    assert alive() is None
