"""The chronology guard on parameter views (`Linear.matrix_use`): a use reading a selection of the stored tensor reads
another matrix, so its source is not certified and `random backward independence` stays stated; a view of the whole
stored tensor (a lookup's transposed table) is still counted. Traced by the frontend; the executed control runs the
shipped ops against the exact law of the uncertified program."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from scipy.stats import chi2
from torch import nn

from tensor_engine import Assumptions, chronology, derive_for, provenance, torch_ops
from tensor_engine.assumptions import RANDOM_BACKWARD_INDEPENDENCE, TRANSPOSE_PROGRAM_BRIDGE
from tensor_engine.calculus import SGD
from tensor_engine.frontend import trace

INIT = Assumptions(gradient_scale="init")
SEEDS = 8
ALPHA = 1e-6                # two-sided failure probability per exact chi-square check


def _reuse(slice_first: bool):
    class Reuse(nn.Module):
        """W stored (n^2, n): W[:n] on data behind a detach, the full W on a trainable embedding (the first output, the
        loss's input), traced in either order."""
        def __init__(self, width):
            super().__init__()
            self.emb = nn.Embedding(8, width)
            self.weight = nn.Parameter(torch.randn(width * width, width) / math.sqrt(width))

        def forward(self, data, ids):
            if slice_first:
                side = F.linear(data, self.weight[:self.weight.shape[1], :]).detach()
                return F.linear(self.emb(ids), self.weight), side
            full = F.linear(self.emb(ids), self.weight)
            return full, F.linear(data, self.weight[:self.weight.shape[1], :]).detach()
    return Reuse


@pytest.mark.parametrize("slice_first", [True, False])
def test_a_selection_and_the_full_matrix_of_one_storage_are_not_one_source(slice_first):
    """The square slice and the (n^2 x n) full read are different matrices: W is not certified, the embedding keeps
    the init reading stated (no bridge); the lookup's whole transposed table is still certified. Slice first declares
    W square (the regression); slice second declares it (n^2, n), a growing fan ratio refused either way."""
    example = lambda m: (torch.randn(2, m.weight.shape[1]), torch.randint(0, 8, (2,)))  # noqa: E731
    graph = trace(_reuse(slice_first), example, (4, 8), {"data": "BF", "ids": "B"}).graph
    d = derive_for(graph, SGD, INIT)
    reads = provenance.backward_reads(d.graph, d.assumptions, d.scales)
    chron = chronology.analyse(d.graph, {op.output.name: frozenset(f) for op, f in reads.items()})
    assert dict(chron.flipped) == {"emb.weight": True}
    assert RANDOM_BACKWARD_INDEPENDENCE in d.param_stated["emb.weight"]
    assert TRANSPOSE_PROGRAM_BRIDGE not in d.param_stated["emb.weight"]


def _full_ratio(n: int, seed: int) -> float:
    """h -> g = W h (W: n^2 x n, N(0, 1/n)), loss |g|^2 / 2: |W^T g|^2 / |g|^2 at h's gradient."""
    gen = torch.Generator().manual_seed(seed)
    W = torch.randn(n * n, n, generator=gen, dtype=torch.float64) / math.sqrt(n)
    h = torch.randn(1, n, generator=gen, dtype=torch.float64).requires_grad_()
    g = torch_ops.linear(h, W, 1, 1)
    g.pow(2).sum().div(2).backward()
    return float(h.grad.pow(2).sum() / g.detach().pow(2).sum())


def test_the_full_matrix_backward_ratio_grows_with_width_executed():
    """Exact law: with z = W h / (|h| / sqrt n) ~ N(0, I_m) and W's orthogonal complement to h independent of z, each
    seed's n |W^T g|^2 / |g|^2 = |z|^2 + chi^2_{n-1} ~ chi^2_{m+n-1} (m = n^2), so n * the seeds' sum is
    chi^2_{S(m+n-1)}, mean (m + n - 1) / n ~ n + 1. Each width's mean lies in that law's two-sided ALPHA interval,
    the intervals leave the square-fan band 1 + rho = 2 the false certificate claimed, and the larger width's lower
    end clears the smaller's upper end."""
    found, intervals = [], []
    for n in (16, 32):
        dof = SEEDS * (n * n + n - 1)
        low, high = (chi2.ppf(q, dof) / (SEEDS * n) for q in (ALPHA / 2, 1 - ALPHA / 2))
        mean = sum(_full_ratio(n, seed) for seed in range(SEEDS)) / SEEDS
        assert low <= mean <= high, (n, mean, low, high)
        found.append(mean)
        intervals.append((low, high))
    (small_low, small_high), (large_low, _) = intervals
    assert small_low > 2 and large_low > small_high, intervals
    assert found[1] > found[0], found
