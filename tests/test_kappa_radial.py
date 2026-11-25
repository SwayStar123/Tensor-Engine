"""`tp.kappa`'s finite-vocabulary readout term b_perp (`kappa._perp`, `KAPPA_LIMIT_READOUT`) against the executed
model at n = 32: x -> W_in -> tanh -> W -> eps-free RMSNorm (gain) -> out, Adam, base hidden 1 at width ratio 32 (the
readout's entries of variance 1/n^2: init logits of std n^-1/2).

b_perp = (K - 1 - R) v / (2K) d^2/dc^2 ||z||^2 (R the residual directions the step fixes per readout column) is
exactly 0 for W (behind the norm) and out (z fixed), and the closed form (K - 2) v n eta^2 / K for the norm's gain under
Adam's first step (sign: its gradient fixes one direction per column, R = 1). The engine's E[b] (`kappa._run`, the
shipped replica path at one virtual width) matches the executed E[b] (`kappa.executed`) within `Z` standard errors; the
previous R = D (every in-span direction fixed, findings 2026-11-19) and a mutant without b_perp miss it.
"""
import math
from dataclasses import replace

import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.assumptions import DataLaw
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp import kappa
from tensor_engine.validate import _ratios_of

pytestmark = pytest.mark.torch_threads(1)

Z = 4.0
WIDTH = 32
BATCH, SEQ = 4, 4       # 16 step rows: D <= 16, the previous R = D's miss resolved
SEEDS = 512             # executed seeds
REPLICAS = 96           # engine replicas
VIRTUAL = 32


def graph() -> Graph:
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), "tanh")
    z = g.norm(g.linear(h, n, "W"), "norm", eps=0.0)
    g.loss(g.linear(z, g.dim("out"), "out"))
    return g


def model(k: int) -> GraphModel:
    g = graph()
    derivation = derive_for(g, ADAM)
    return GraphModel(g, derivation, parameterize(derivation, ADAM),
                      Shape({"in": 8, "hidden": 1, "out": k}, _ratios_of({"width": float(WIDTH)}), {}))


def probe(k: int) -> dict:
    return {"betas": DEFAULT_BETAS, "batch": BATCH, "seq_len": SEQ, "data": DataLaw.zipf(k), "run": kappa.Run()}


def engine(m: GraphModel, group: str, k: int) -> list[tuple[float, float, int]]:
    """Per replica (E[b] Richardson-extrapolated in the step, its b_perp, the step's distinct targets D, the measured
    d^2/dc^2 (||z||^2 / n) at h and h / 2, the step h)."""
    rules = {name: r if name == group else replace(r, lr=None) for name, r in m.rules.items()}
    data, out, step = probe(k)["data"], [], None
    for seed in range(REPLICAS):
        gen = torch.Generator().manual_seed(seed)
        batches = [kappa.probe(m.graph, m.shape.base, BATCH, SEQ, data, gen) for _ in range(2)]
        replica = kappa._run(m, group, rules, ADAM, DEFAULT_BETAS, VIRTUAL, seed, data, batches, step, kappa.Run())
        step = replica.step
        classes = kappa._classes(torch.tensor(data.targets), batches[0][1], BATCH * SEQ, False, torch.Generator())
        perp = kappa._perp(m, group, m.graph.tensors[m.graph.loss_inputs[0].name].producer, classes)
        b = (4 * replica.row[3] - replica.row[1]) / 3
        out.append((b, perp * (4 * replica.radial[1] - replica.radial[0]) / 3, len(classes.labels), replica.radial,
                    replica.step))
    return out


def mean_se(x) -> tuple[float, float]:
    x = torch.tensor(x, dtype=torch.float64)
    return x.mean().item(), x.std().item() / math.sqrt(len(x))


@pytest.mark.parametrize("k", [64, 512])
def test_the_norm_gains_b_perp_is_its_closed_form_and_matches_the_executed_b(k):
    """norm.weight: b_perp per replica is (K - 2) sigma^2 eta^2 / (K n) (sigma^2 = n^2 v, eta its lr) to rounding
    (sign: Adam's first step to its eps share) and nearly all of b; the executed E[b] matches the engine's within Z
    standard errors, and both the previous in-span reading (K - 1 - D) and a mutant without b_perp miss it."""
    m = model(k)
    op = m.graph.tensors[m.graph.loss_inputs[0].name].producer
    sigma2, eta = WIDTH ** 2 * m.weight_std(op) ** 2, m.rules["norm"].lr.value(m.shape.ratios)
    rows = engine(m, "norm", k)
    for _, perp, _, radial, _ in rows:
        # Adam's first step is g / (|g| + eps): sign to its eps share eps / |g| (~1e-9 here)
        assert radial == pytest.approx((2 * eta ** 2,) * 2, rel=1e-6)
        assert perp == pytest.approx((k - 2) * sigma2 * eta ** 2 / (k * WIDTH), rel=1e-6)
    found = kappa.executed(m, ADAM, "norm", **probe(k), seeds=range(SEEDS))
    b, b_se = mean_se([r[0] for r in rows])
    assert mean_se([r[1] for r in rows])[0] > 0.9 * b, "b_perp is not the gain's dominant term"
    assert abs(found.b - b) <= Z * math.hypot(found.b_se, b_se), (found.b, found.b_se, b, b_se)
    for mutant in ([r[0] - r[1] * (r[2] - 1) / (k - 2) for r in rows], [r[0] - r[1] for r in rows]):
        mean, se = mean_se(mutant)
        assert abs(found.b - mean) > Z * math.hypot(found.b_se, se), (found.b, mean, se)


@pytest.mark.parametrize("k", [64, 512])
@pytest.mark.parametrize("group", ["W", "out"])
def test_a_group_behind_the_norm_or_the_readout_itself_has_no_b_perp(group, k):
    """W (z on the norm's sphere) and out (z fixed): b_perp is 0 on every replica, and the measured d^2 (||z||^2 / n)
    along the line is float64 rounding: a second difference at step c of three evaluations of ||z||^2 / n = 1, each
    within a few ulps, is at most 16 eps / c^2 (measured: 4 eps / c^2 at most). At K = 64 W's engine E[b]
    matches the executed one within Z standard errors (at K = 512 its E[b] is within noise of 0, where `executed`
    refuses some seed sets; out's executed b carries a finite-n excess that closes with width, findings 2026-11-19,
    so only their zero terms are asserted)."""
    m = model(k)
    rows = engine(m, group, k)
    eps = torch.finfo(torch.float64).eps
    for _, perp, _, radial, h in rows:
        assert perp == 0 and all(abs(q) <= 16 * eps / c ** 2 for q, c in zip(radial, (h, h / 2))), (radial, h)
    if group == "W" and k == 64:
        found = kappa.executed(m, ADAM, group, **probe(k), seeds=range(SEEDS))
        b, b_se = mean_se([r[0] for r in rows])
        assert abs(found.b - b) <= Z * math.hypot(found.b_se, b_se), (found.b, found.b_se, b, b_se)


def test_a_moving_readout_input_off_any_sphere_refuses_b_perp():
    """Without the norm, W's readout input tanh(W h) moves nonlinearly off any sphere: no b_perp is derived, so W's
    kappa is refused saying so (no default 0), and the readout itself (input fixed) reads none."""
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), "tanh")
    g.loss(g.linear(g.act(g.linear(h, n, "W"), "tanh"), g.dim("out"), "out"))
    derivation = derive_for(g, ADAM)
    m = GraphModel(g, derivation, parameterize(derivation, ADAM),
                   Shape({"in": 8, "hidden": 16, "out": 8}, _ratios_of({"width": 1.0}), {}))
    op = m.graph.tensors[m.graph.loss_inputs[0].name].producer
    with pytest.raises(kappa.LimitRefusal, match="neither on a fixed sphere"):
        kappa._radial(m, "W", op)
    assert kappa._radial(m, "out", op) is False
    found = kappa.first_steps(m, ADAM, **probe(8), replicas=2, virtual=4, groups={"W"})["W"]
    assert "neither on a fixed sphere" in found.reason, found


def test_integrated_targets_read_a_gains_b_perp_and_refuse_a_wider_producers():
    """Under SGD the step's targets are integrated (`kappa._classes`, no D drawn): the gain fixes one direction per
    readout column whatever D is, so its b_perp is derived; a linear producer of fan-in 8 fixes min(8, D) and refuses."""
    integrated = kappa._classes(torch.tensor(DataLaw.zipf(64).targets), torch.zeros(4, dtype=torch.long), 4, True,
                                torch.Generator())
    gain = model(64)
    op = gain.graph.tensors[gain.graph.loss_inputs[0].name].producer
    assert kappa._perp(gain, "norm", op, integrated) == pytest.approx(
        62 / 128 * gain.weight_std(op) ** 2 * gain.shape.size(gain.graph, "hidden"))
    g = Graph()
    g.loss(g.linear(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W"), g.dim("out"), "out"))
    derivation = derive_for(g, ADAM)
    wide = GraphModel(g, derivation, parameterize(derivation, ADAM),
                      Shape({"in": 8, "hidden": 1, "out": 64}, _ratios_of({"width": float(WIDTH)}), {}))
    with pytest.raises(kappa.LimitRefusal, match="integrated targets"):
        kappa._perp(wide, "W", wide.graph.tensors[wide.graph.loss_inputs[0].name].producer, integrated)
