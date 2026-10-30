"""A softmax over an explicit feature dim (`primitives.feature_softmax`): its rules are the n-slot softmax claims read
with n the dim's size, the executed op and its predicted moments, the order-statistic deviation of a top-k selection of
its weights (the conformance case's expected entries), and the frontend's rejection of an axis it cannot execute."""
from fractions import Fraction as F

import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Graph, Mono, derive_for, parameterize, rules
from tensor_engine.claims import BLOCK_SOFTMAX_DERIVATIVE, BLOCK_SOFTMAX_WEIGHTS
from tensor_engine.frontend import FrontendError, trace
from tensor_engine.primitives import of
from tensor_engine.primitives.route import MOE_BASE, moe_block
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import measure

N = Mono.of(experts=1, width=F(1, 2))       # a member count growing along two axes


class _Ctx:
    channel = "shared"
    assumptions = rules.Assumptions()

    def factor(self, op):
        return Mono()

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass


def _router() -> Graph:
    g = Graph()
    d, out = g.dim("d", width=1), g.dim("out")
    members = g.dim("members", experts=1, width=F(1, 2))
    probs = g.feature_softmax(g.linear(g.input("x", d, encoding="dense"), members, "W_router"), members, "probs")
    g.loss(g.linear(probs, out, "W_out"))
    return g


def test_rules_read_the_n_slot_softmax_claims_at_the_dims_size():
    op = next(op for op in _router().ops if op.kind == "feature_softmax")
    dx, g = Mono.of(width=F(-1, 2)), Mono.of(width=-1)
    assert rules.forward(op, [Mono()], None, _Ctx()) == BLOCK_SOFTMAX_WEIGHTS.exponent(size=N) == [-N]
    assert rules.delta(op, [Mono()], [dx], None, _Ctx()) == BLOCK_SOFTMAX_DERIVATIVE.exponent(v=dx, size=N) == [dx - N]
    assert rules.delta(op, [Mono()], [None], None, _Ctx()) == []
    assert rules.backward(op, [Mono()], g, None, None, rules.Assumptions()) == [g - N]


def test_the_executed_map_is_the_claims_softmax():
    """torch's softmax along the last axis, and its backward the claimed map p (v - <p, v>)."""
    op = next(op for op in _router().ops if op.kind == "feature_softmax")
    x = torch.randn(2, 3, 5, dtype=torch.float64, requires_grad=True)
    p = of(op).run(op, [x], None, None)
    assert torch.allclose(p, x.exp() / x.exp().sum(-1, keepdim=True))
    v = torch.randn_like(p)
    (dx,) = torch.autograd.grad(p, x, v)
    assert torch.allclose(dx, p * (v - (p * v).sum(-1, keepdim=True)))


def test_predicted_moments_match_the_executed_probabilities():
    """The weights' RMS and cross-position correlation at init from the logits' (independent positions: the shared
    1/N mean makes the correlation 1 / (N E sum p^2))."""
    g = Graph()
    d, members = g.dim("d", width=1), g.dim("members")
    probs = g.feature_softmax(g.linear(g.input("x", d, encoding="dense"), members, "W_router"), members, "probs")
    g.loss(g.linear(probs, g.dim("out"), "W_out"))
    derivation = derive_for(g, ADAM)
    model = GraphModel(g, derivation, parameterize(derivation, ADAM),
                       Shape({"d": 64, "members": 8, "out": 4}, {"width": 1.0}, {}))
    torch.manual_seed(0)
    with torch.no_grad():
        _, rec = model(None, record=True, inputs={"x": torch.randn(64, 32, 64)})
    p = rec["probs"][0].double()
    rms, rho = model.predicted_rms(32, with_rho=True)["probs"][0]
    gram = torch.einsum("bte,bse->ts", p, p) / p.shape[0]
    off = ~torch.eye(32, dtype=torch.bool)
    assert p.pow(2).mean().sqrt().item() == pytest.approx(rms, rel=0.05)
    assert (gram[off].mean() / gram.diagonal().mean()).item() == pytest.approx(rho, rel=0.05)
    assert rho < 0.9                     # the logits' spread is resolved (uniform weights would give 1)


def test_a_top_k_of_the_weights_carries_the_order_statistic_factor():
    """The conformance case's expected deviation (`feature_softmax.SELECTED_WEIGHTS`): read without renormalising, the
    routed output follows the RMS of the k largest of N softmax weights at the measured logit RMS (fixed-seed draws),
    not the engine's asymptotic -1 (the factor e^{sigma E max_N} is below any power of N)."""
    ratios = (1, 2, 4)
    _, _, data = measure(moe_block("softmax", shared_act="softplus", normalize=False), ADAM, "experts", ratios,
                         MOE_BASE, {}, seq=16, batch=2, seeds=3)
    sigma = data[1][("forward", "W_router")]
    counts = [MOE_BASE["experts"] * r for r in ratios]
    rng = np.random.default_rng(0)
    top = []
    for n in counts:
        s = rng.standard_normal((100000, n)) * sigma
        p = np.exp(s - s.max(1, keepdims=True))
        top.append(np.sqrt((np.sort(p / p.sum(1, keepdims=True), 1)[:, -MOE_BASE["topk"]:] ** 2).sum(1).mean()))
    predicted = np.polyfit(np.log(counts), np.log(top), 1)[0]
    measured = np.polyfit(np.log(counts), np.log([data[r][("forward", "routed")] for r in ratios]), 1)[0]
    assert measured == pytest.approx(predicted, abs=0.1)
    assert measured > -1 + 0.3           # the engine's exponent is not what the finite sizes show


def test_a_softmax_over_a_feature_axis_not_executed_last_is_rejected():
    class Heads(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.proj, self.out = nn.Linear(width, 8), nn.Linear(8, 4)

        def forward(self, x):
            h = self.proj(x).view(*x.shape[:2], 2, 4)
            return self.out(h.softmax(2).flatten(2))

    with pytest.raises(FrontendError, match="softmax over a feature axis that is not executed last"):
        trace(Heads, lambda m: (torch.randn(2, 3, m.proj.in_features),), (16, 32), {"x": "BTF"})
