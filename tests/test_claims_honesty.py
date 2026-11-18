"""Executed negative controls for claims whose lower (attained) side the engine no longer reads, or reads only under a
stated premise: each runs the shipped ops at two sizes where that side fails, and checks the derivation's reading."""
from __future__ import annotations

import pytest
import torch

from tensor_engine import derive_for, primitives, torch_ops
from tensor_engine.calculus import ADAM
from tensor_engine.claims import (ACT_LIPSCHITZ, GAIN_PARAM_GRADIENT, LERP_DELTA, NORMALIZED_RESIDUAL_BACKWARD,
                                  NORMALIZED_RESIDUAL_STREAM_BACKWARD)
from tensor_engine.graph import Graph
from tensor_engine.model_zoo import models as zoo
from tensor_engine.primitives.lerp import Lerp
from tensor_engine.solve import unattained_gradients
from tools import formalization_map as fm

SIZES = (256, 4096)


def _ms(t):
    return t.double().pow(2).mean().item()


# ----- act_lipschitz: upper only ------------------------------------------------------------------------------------

def test_act_lipschitz_change_vanishes_on_a_relu_input_shifted_negative():
    """relu(x + d) - relu(x) = 0 for x < -1 and |d| < 1, so its [dx] is not attained; the derivation leaves the
    activations out of the non-laziness desideratum."""
    gen = torch.Generator().manual_seed(0)
    for n in SIZES:
        x = -1 - torch.rand(64, n, generator=gen, dtype=torch.float64)
        d = torch.randn(64, n, generator=gen, dtype=torch.float64) / n ** 0.5
        assert _ms(d) > 0.5 / n and _ms(torch_ops.act(x + d, "relu") - torch_ops.act(x, "relu")) == 0
    assert ACT_LIPSCHITZ.unattained and fm._demoted(ACT_LIPSCHITZ, "rule", frozenset()) == "rule"
    d = derive_for(zoo.mlp(2, "relu", biases=False), ADAM)
    assert {"h0", "h1"} <= set(d.exempt)


# ----- lerp_delta: upper only, its products' moments a stated premise ------------------------------------------------

def _lerp(a, b, w):
    return Lerp.run(None, None, [a, b], w, None)


def test_lerp_delta_aliased_ends_do_not_change_with_the_weight():
    gen = torch.Generator().manual_seed(1)
    for n in SIZES:
        a = torch.randn(64, n, generator=gen, dtype=torch.float64)
        w, dw = torch.full((n,), 0.5, dtype=torch.float64), torch.randn(n, generator=gen, dtype=torch.float64)
        assert _ms(dw) * _ms(a) > 0.5 and _ms(_lerp(a, a, w + dw) - _lerp(a, a, w)) == 0
    assert LERP_DELTA.unattained
    g = Graph()
    x = g.input("x", g.dim("d", width=1), encoding="dense")
    y = g.lerp(x, x, "y", "w")
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    der = derive_for(g, ADAM)
    assert "y" in der.exempt and der.attained_delta.get("y") is None


def test_lerp_delta_upper_bound_reads_product_moments_under_the_stated_premise():
    """ms(w db) grows like n against ms(w) ms(db) = 1 for a weight and change on one entry: even the upper bound's
    scale reading needs `product change moments`, which every lerp logs."""
    for n in SIZES:
        a, b = (torch.zeros(1, n, dtype=torch.float64) for _ in range(2))
        spike = torch.zeros(n, dtype=torch.float64)
        spike[0] = n ** 0.5
        change = _lerp(a, b + spike, spike) - _lerp(a, b, spike)
        assert _ms(spike) == pytest.approx(1) and _ms(change) == pytest.approx(n)
    assert "product change moments" in fm.conditions(LERP_DELTA)
    g = Graph()
    d = g.dim("d", width=1)
    y = g.lerp(g.input("a", d, encoding="dense"), g.input("b", d, encoding="dense"), "y", "w")
    g.loss(g.linear(y, g.dim("out"), "W_out"))
    assert "product change moments" in {s.name for s in derive_for(g, ADAM).stated}


# ----- gain_param_gradient: upper only -----------------------------------------------------------------------------

def test_gain_param_gradient_coherent_term_over_reads_random_sign_inputs():
    """The coherent term K x m over-reads a random-sign x by sqrt(K); the gains' updates are then not attained."""
    gen = torch.Generator().manual_seed(2)
    ratios = []
    for k in SIZES:
        x = torch_ops.norm(torch.randn(k, 64, generator=gen, dtype=torch.float64), (1,))
        w = torch.ones(64, dtype=torch.float64, requires_grad=True)
        dy = 1.0 + torch.randn(k, 64, generator=gen, dtype=torch.float64)
        (torch_ops.gain(x, w) * dy).sum().backward()
        ratios.append(_ms(w.grad) / (k * k * _ms(x)))       # against the coherent reading (K x m)^2, m = 1
    assert ratios[1] < ratios[0] / 8 and ratios[0] < 0.05      # falls like 1 / K
    assert GAIN_PARAM_GRADIENT.unattained
    der = derive_for(zoo.prenorm_mlp_stack(gain=True, final_gain=True), ADAM)
    weak, _ = unattained_gradients(der.graph, der.assumptions, set())
    gains = {op.param.name for op in der.graph.ops if op.kind in ("gain", "norm") and op.param is not None}
    assert gains and gains <= weak


# ----- nGPT stream gradient: its own claim, attained under `bounded radial share` -----------------------------------

def test_normalized_residual_stream_gradient_drops_a_radial_output_gradient():
    gen = torch.Generator().manual_seed(3)
    for n in SIZES:
        x = torch.randn(8, n, generator=gen, dtype=torch.float64)
        x = (x / x.pow(2).mean(-1, keepdim=True).sqrt()).requires_grad_(True)
        b = torch.randn(8, n, generator=gen, dtype=torch.float64)
        out = torch_ops.normalized_residual(x, b, torch.full((n,), 0.05, dtype=torch.float64), 1.0)
        (dx_random,) = torch.autograd.grad(out, x, torch.randn(out.shape, generator=gen, dtype=torch.float64),
                                           retain_graph=True)
        (dx_radial,) = torch.autograd.grad(out, x, out.detach())
        assert _ms(dx_random) > 0.8 and _ms(dx_radial) < 1e-20
    premise = "bounded radial share"
    for claim in (NORMALIZED_RESIDUAL_STREAM_BACKWARD, NORMALIZED_RESIDUAL_BACKWARD):
        assert premise in fm.conditions(claim) and fm._demoted(claim, "rule", frozenset()) == fm.CONDITIONAL
    graph = zoo.deep_transformer(stream="normalized")
    residual = next(op for op in graph.ops if op.kind == "residual")
    assert premise in {s.name for s in primitives.of(residual).stated(residual)}
    assert premise in {s.name for s in derive_for(graph, ADAM).stated}
