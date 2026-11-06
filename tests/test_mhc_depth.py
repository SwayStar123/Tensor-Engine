"""mHC depth transfer: the executed Sinkhorn's column sums and consensus form (p21 Lemma 1, 4), the engine's stated
consensus and leakage, and the builder's gap check."""
from __future__ import annotations

import pytest
import torch

from tensor_engine import ADAM, Graph, Mono
from tensor_engine.primitives.hyper_residual import conformance_graph
from tensor_engine.primitives.sinkhorn import Sinkhorn
from tensor_engine.solve import derive_for
from tensor_engine.torch_ops import sinkhorn


def _logits(n, scale):
    z = torch.randn(64, n, n, dtype=torch.float64, generator=torch.Generator().manual_seed(0)) * scale
    sharp = torch.zeros(1, n, n, dtype=torch.float64)
    sharp[..., :, 0] = 40.0
    return torch.cat([z, sharp, 40 * z])


@pytest.mark.parametrize("n", [2, 4, 8])
@pytest.mark.parametrize("eps", [1e-6, 1e-3, 1e-1])
@pytest.mark.parametrize("iters", [1, 2, 20])
def test_executed_column_sums_bounds(n, eps, iters):
    sums = sinkhorn(_logits(n, 2.0), iters, eps).sum(-2)
    assert sums.max() <= 1 - eps / (n * (1 + n * eps) + eps)
    if iters >= 2:
        assert sums.max() <= n / (n + eps)


@pytest.mark.parametrize("n", [2, 4, 8])
@pytest.mark.parametrize("eps", [1e-3, 1e-1])
def test_one_iteration_can_exceed_the_two_iteration_bound(n, eps):
    sharp = torch.zeros(n, n, dtype=torch.float64)
    sharp[:, 0] = 60.0                       # all mass in one column
    total = sinkhorn(sharp, 1, eps).sum(-2).max()
    assert total == pytest.approx(n * (1 + eps) / (n * (1 + eps) + eps), abs=1e-12)
    assert total > n / (n + eps)


@pytest.mark.parametrize("n", [2, 3, 5])
@pytest.mark.parametrize("eps", [1e-6, 1e-2, 1e-1])
@pytest.mark.parametrize("iters", [1, 2, 7])
@pytest.mark.parametrize("d0", [0.0, 0.7, -1.3])
def test_symmetric_logits_give_the_closed_form(n, eps, iters, d0):
    z = d0 * torch.eye(n, dtype=torch.float64)
    j = torch.full((n, n), 1 / n, dtype=torch.float64)
    q = torch.eye(n, dtype=torch.float64) - j
    s = (1 - eps) / (1 - (n + 1) * eps ** (2 * iters) / (1 + n * eps))
    e = torch.exp(torch.tensor(d0, dtype=torch.float64))
    r = s * (e - 1) / ((1 + n * eps) * (e + n - 1))
    assert torch.allclose(sinkhorn(z, iters, eps), s * j + r * q, atol=1e-12, rtol=0)


def _leakage(iters, depth):
    g = Graph()
    n = g.dim("n")
    op = g.sinkhorn(g.input("z", (n, n), encoding="dense"), n, n, "B", iters=iters, eps=1e-6).producer
    bound = Sinkhorn().mixing_bound(op, n.name, depth)
    return next(s.statement for s in bound.stated if s.name == "Sinkhorn leakage over depth")


def test_stated_consensus_and_leakage():
    positive = {s.name: s.statement for s in derive_for(conformance_graph(eps=1e-6), ADAM).stated}
    assert "stream consensus" in positive and "uniform init mixing" in positive
    assert "eps=1e-06" in positive["Sinkhorn leakage over depth"]
    exact = {s.name for s in derive_for(conformance_graph(eps=0.0), ADAM).stated}
    assert "stream consensus" in exact
    assert "Sinkhorn leakage over depth" not in exact


def test_leakage_cap_depends_on_the_iteration_count():
    many, one = _leakage(20, Mono.of(depth=1)), _leakage(1, Mono.of(depth=1))
    assert "n/(n+eps) (gpt-6-pro p21 Lemma 1, unverified, task 85)" in many
    assert "n/(n+eps)" not in one and "and 1 - eps/(n(1+n eps)+eps) (m >=" in one
    assert all("loss is <= eta if 4 exp(8H) L eps <= eta" in text for text in (many, one))


def test_leakage_transfer_clause_needs_a_composed_depth():
    composed, plain = _leakage(20, Mono.of(depth=1)), _leakage(20, Mono())
    assert "composed depth fixed" in composed and "loss grows with L" not in composed
    assert "composed depth fixed" not in plain and "loss grows with L" in plain


def test_builder_rejects_a_vanishing_gap(monkeypatch):
    real = Sinkhorn.mixing_bound

    def vanishing(self, op, source, composition_depth=None):
        bound = real(self, op, source, composition_depth)
        return None if bound is None else type(bound)(bound.stated, bound.defect, Mono.of(depth=-1))

    monkeypatch.setattr(Sinkhorn, "mixing_bound", vanishing)
    with pytest.raises(ValueError, match="gap"):
        conformance_graph(eps=1e-6)
