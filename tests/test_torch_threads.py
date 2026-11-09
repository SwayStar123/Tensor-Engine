"""conftest undoes a test's own torch thread count (`_marked_torch_threads`); the two tests run in file order."""
import torch

THREADS = torch.get_num_threads()      # the worker's count, at collection


def test_a_test_sets_its_own_thread_count():
    torch.set_num_threads(THREADS + 1)
    assert torch.get_num_threads() == THREADS + 1


def test_the_next_test_runs_with_the_workers_count():
    assert torch.get_num_threads() == THREADS
