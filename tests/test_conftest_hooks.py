"""conftest's per-test and per-module cleanup: a test's own torch thread count is undone (`_marked_torch_threads`; the
first two tests run in file order), and a module boundary's freeze keeps later cycles collectable."""
import torch

THREADS = torch.get_num_threads()      # the worker's count, at collection


def test_a_test_sets_its_own_thread_count():
    torch.set_num_threads(THREADS + 1)
    assert torch.get_num_threads() == THREADS + 1


def test_the_next_test_runs_with_the_workers_count():
    assert torch.get_num_threads() == THREADS


def test_a_cycle_alive_at_a_module_boundary_is_collected_once_released():
    """`conftest.module_boundary` freezes what survives, yet a cycle that survives one boundary (an outer test's
    objects at a nested run's boundary) is collected at the next one after its owner releases it."""
    import gc
    import weakref
    from tests.conftest import module_boundary

    class Node:
        pass

    node = Node()
    node.self = node
    alive = weakref.ref(node)
    module_boundary()
    del node
    module_boundary()
    assert alive() is None
