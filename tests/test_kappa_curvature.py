"""`tp.kappa._curvature_stated`: the network-curvature term E[r0^T fddot] of the loss curvature b vanishes in the
width limit (P122 §1.1), so the limit b is its Gauss-Newton term E[fdot^T H0 fdot].

Measured through the shipped executed ops (`GraphModel`, `EngineOptimizer`), as the P122 referee's `readout_defs.py`
measures it: a hidden group steps once from the frozen residual r0 = 1/K - e_y, fddot by a central second difference
of the held-out logits along the step. The readout's sign flip negates r0^T fddot exactly per draw; over independent
draws n E[r0^T fddot] / E[b0] is consistent with 0 at each width, against two controls that fire: the realised
residual softmax(f) - e_y (the readout's finite-width 1/n term) and a step with a part even in the gradient.
"""
import math

import pytest
import torch

from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine.assumptions import DataLaw
from tensor_engine.errors import LimitRefusal
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import DEFAULT_EPS, EngineOptimizer
from tensor_engine.tp import kappa
from tensor_engine.validate import _ratios_of

from .test_tp_kappa import MLP_BASE, mlp

Z = 4.0
K = MLP_BASE["out"]
BETAS = (0.9, 0.99)
STEP = 1e-3         # the second difference's step in c (fddot's error O(STEP^2), relative)
DATA = DataLaw.zipf(K)


@pytest.fixture(scope="module", params=[SGD, ADAM], ids=["sgd", "adam"])
def setup(request):
    optimizer = request.param
    graph = mlp()
    derivation = derive_for(graph, optimizer)
    return optimizer, graph, derivation, parameterize(derivation, optimizer)


def curvature(setup, width: float, seed: int, *, flip=False, realised=False, even=0.0) -> tuple[float, float]:
    """(r^T fddot, fdot^T H0 fdot) on the held-out rows, means over them, after W_h's first step at base constant 1 from
    the residual seed r (r0 = 1/K - e_y, or softmax(f) - e_y if ``realised``); ``flip`` negates the readout W_out,
    ``even`` adds that multiple of the gradient's square (RMS-normalised) to the step."""
    optimizer, graph, derivation, rules = setup
    torch.manual_seed(seed)
    net = GraphModel(graph, derivation, rules, Shape(MLP_BASE, _ratios_of({"width": width}), {})).double()
    gen = torch.Generator().manual_seed(seed)
    (tokens, targets, inputs), (held, held_targets, held_inputs) = [kappa.probe(graph, MLP_BASE, 8, 4, DATA, gen)
                                                                    for _ in range(2)]
    if flip:
        with torch.no_grad():
            for key, p in net.params.items():
                if key.rsplit("__", 1)[0] == "W_out":
                    p.neg_()

    def residual(f):
        prior = torch.softmax(f, -1) if realised else torch.full_like(f, 1 / K)
        return prior.detach() - torch.nn.functional.one_hot(targets if f.shape[0] == tokens.shape[0] else held_targets,
                                                            K)
    f = net(tokens, inputs=inputs or None)[0][0]
    (f * residual(f)).sum().div(f.shape[0] * f.shape[1]).backward()
    before = {k: p.detach().clone() for k, p in net.params.items()}
    grads = {k: p.grad for k, p in net.params.items()}
    EngineOptimizer([g for g in param_groups(net, 1.0, DEFAULT_EPS, optimizer=optimizer, base_betas=BETAS)
                     if g["name"].rsplit("__", 1)[0] == "W_h"]).step()
    step = {k: net.params[k].detach() - before[k] for k in before}
    for k, g in grads.items():
        if even and k.rsplit("__", 1)[0] == "W_h":
            step[k] = step[k] + even * g * g / g.pow(2).mean().sqrt()

    @torch.no_grad()
    def at(c: float) -> torch.Tensor:
        for k, p in net.params.items():
            p.copy_(before[k] + c * step[k])
        return net(held, inputs=held_inputs or None)[0][0]
    zero, plus, minus = at(0.0), at(STEP), at(-STEP)
    fddot, fdot = (plus + minus - 2 * zero) / STEP ** 2, (plus - minus) / (2 * STEP)
    h0 = torch.eye(K, dtype=torch.float64) / K - 1 / K ** 2
    return ((residual(zero) * fddot).sum(-1).mean().item(),
            torch.einsum("bpk,kl,bpl->bp", fdot, h0, fdot).mean().item())


def test_the_readouts_sign_flip_negates_the_network_curvature(setup):
    """Per draw, flipping W_out negates r0^T fddot (to rounding) and keeps b0, while a step with a part even in the
    gradient breaks the antisymmetry (the hypothesis `_odd_step` probes)."""
    for seed in range(3):
        (s, b0), (s_flip, b0_flip) = curvature(setup, 1.0, seed), curvature(setup, 1.0, seed, flip=True)
        assert abs(s) > 1e-6 * b0 and s_flip == pytest.approx(-s, rel=1e-6) and b0_flip == pytest.approx(b0, rel=1e-6)
        (s, _), (s_flip, _) = (curvature(setup, 1.0, seed, flip=flip, even=0.5) for flip in (False, True))
        assert abs(s + s_flip) > 0.01 * abs(s), (s, s_flip)


@pytest.mark.slow
@pytest.mark.parametrize("width", [1.0, 4.0])
def test_the_network_curvature_has_mean_zero_at_frozen_residuals_against_the_realised_ones(setup, width):
    """Over 400 independent draws (16 and 64 hidden particles): n E[r0^T fddot] / E[b0] is within Z standard errors of 0,
    and the realised residual's n E[r^T fddot] / E[b0] is beyond Z of them (its 1/n term, P122's -13.8 there)."""
    n = MLP_BASE["hidden"] * width
    found = {}
    for realised in (False, True):
        draws = torch.tensor([curvature(setup, width, seed, realised=realised) for seed in range(400)])
        scaled = n * draws[:, 0] / draws[:, 1].mean()
        found[realised] = (scaled.mean().item(), scaled.std().item() / math.sqrt(len(scaled)))
    (frozen, frozen_se), (live, live_se) = found[False], found[True]
    assert abs(frozen) <= Z * frozen_se, found
    assert abs(live) > Z * live_se, found


def test_the_curvature_hypotheses_are_decided_from_the_graph_and_the_executed_step(setup):
    """SGD's and Adam's first steps are probed odd, so nothing is stated for a hidden group (no `KAPPA_ODD_STEP`), nor
    for the readout (its logits linear in it); a readout whose init is not a sign-symmetric draw refuses."""
    optimizer, graph, derivation, rules = setup
    model = GraphModel(graph, derivation, rules, Shape(MLP_BASE, _ratios_of({}), {}))
    assert kappa._odd_step(model, "W_h", optimizer, BETAS) is True
    assert kappa._curvature_stated(model, "W_h", optimizer, BETAS) == ()
    assert kappa._curvature_stated(model, "W_out", optimizer, BETAS) == ()
    graph.params["W_out"].init_law = "const"
    try:
        with pytest.raises(LimitRefusal, match="sign-symmetric"):
            kappa._curvature_stated(model, "W_h", optimizer, BETAS)
    finally:
        graph.params["W_out"].init_law = None
