"""HDiT's rope tables are built the same on every CPU (the execution golden hashes their bytes)."""
import torch

from tensor_engine.model_zoo.hdit import float32_linspace


def test_float32_linspace_is_exact_at_the_ends_and_within_an_ulp_of_torchs():
    for start, end, steps in ((-1, 1, 16), (1.0, 10.0, 2), (0.0, 1.0, 7)):
        ours, theirs = float32_linspace(start, end, steps), torch.linspace(start, end, steps)
        assert ours[0] == start and ours[-1] == end and ours.dtype == torch.float32
        assert (ours - theirs).abs().max() <= torch.finfo(torch.float32).eps * max(abs(start), abs(end))
