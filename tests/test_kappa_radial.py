"""`tp.kappa`'s finite-vocabulary readout term b_perp (`kappa._perp`, `KAPPA_LIMIT_READOUT`) against the executed
model at n = 32: x -> W_in -> tanh -> W -> eps-free RMSNorm (gain) -> out, Adam, base hidden 1 at width ratio 32 (the
readout's entries of variance 1/n^2: init logits of std n^-1/2).

b_perp = (K - 1 - D) v / (2K) d^2/dc^2 ||z||^2 is exactly 0 for W (behind the norm) and out (z fixed), the closed
form (K - 1 - D) v n eta^2 / K for the norm's gain under Adam's first step (sign), and read from the stencil where the
readout's input moves off any sphere (`off_sphere`). The engine's E[b] (`kappa._run`, the
shipped replica path at one virtual width) brackets the executed E[b] (`kappa.executed`): from below within `Z`
standard errors, from above by the D in-span directions' share D / (K - 1 - D) of b_perp, which the width limit drops
at finite n (findings 2026-11-19). Few step rows keep that share small. A mutant without b_perp misses the gain's.
Calibrated on three further seed sets per K: the upper side sat within -1.0 to 1.7 standard errors, W within 1.6, the
mutant 139 to 565 below.
"""
import math
from dataclasses import replace

import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.assumptions import DataLaw
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS
from tensor_engine.tp import kappa
from tensor_engine.validate import _ratios_of

pytestmark = pytest.mark.torch_threads(1)

Z = 4.0
WIDTH = 32
BATCH, SEQ = 2, 2       # 4 step rows: D <= 4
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
    return {"betas": DEFAULT_BETAS, "batch": BATCH, "seq_len": SEQ, "data": DataLaw.zipf(k)}


def engine(m: GraphModel, group: str, k: int) -> list[tuple[float, float, int]]:
    """Per replica (E[b] Richardson-extrapolated in the step, its b_perp, the step's distinct targets D, the measured
    d^2/dc^2 (||z||^2 / n) at h and h / 2, the step h)."""
    rules = {name: r if name == group else replace(r, lr=None) for name, r in m.rules.items()}
    data, out, step = probe(k)["data"], [], None
    for seed in range(REPLICAS):
        gen = torch.Generator().manual_seed(seed)
        batches = [kappa.probe(m.graph, m.shape.base, BATCH, SEQ, data, gen) for _ in range(2)]
        replica = kappa._run(m, group, rules, ADAM, DEFAULT_BETAS, DEFAULT_EPS, VIRTUAL, seed, data, batches, step)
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
def test_the_norm_gains_b_perp_is_its_closed_form_and_brackets_the_executed_b(k):
    """norm.weight: b_perp per replica is (K - 1 - D) sigma^2 eta^2 / (K n) (sigma^2 = n^2 v, eta its lr) to rounding
    (sign: Adam's first step to its eps share) and nearly all of b; the executed E[b] lies in the engine's bracket, and
    a mutant without b_perp misses it."""
    m = model(k)
    op = m.graph.tensors[m.graph.loss_inputs[0].name].producer
    sigma2, eta = WIDTH ** 2 * m.weight_std(op) ** 2, m.rules["norm"].lr.value(m.shape.ratios)
    rows = engine(m, "norm", k)
    for _, perp, d, radial, _ in rows:
        # Adam's first step is g / (|g| + eps): sign to its eps share eps / |g| (~1e-9 here)
        assert radial == pytest.approx((2 * eta ** 2,) * 2, rel=1e-6)
        assert perp == pytest.approx((k - 1 - d) * sigma2 * eta ** 2 / (k * WIDTH), rel=1e-6)
    found = kappa.executed(m, ADAM, "norm", **probe(k), seeds=range(SEEDS))
    b, b_se = mean_se([r[0] for r in rows])
    share = mean_se([r[1] * r[2] / (k - 1 - r[2]) for r in rows])[0]
    mutant, mutant_se = mean_se([r[0] - r[1] for r in rows])
    se = math.hypot(found.b_se, b_se)
    assert mean_se([r[1] for r in rows])[0] > 0.9 * b, "b_perp is not the gain's dominant term"
    assert b - Z * se <= found.b <= b + share + Z * se, (found.b, found.b_se, b, b_se, share)
    assert not found.b <= mutant + Z * math.hypot(found.b_se, mutant_se), (found.b, mutant)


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


def off_sphere(k: int) -> GraphModel:
    """`model` without the norm: the readout's input tanh(W h) moves nonlinearly, off any sphere, along W's step."""
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), "tanh")
    g.loss(g.linear(g.act(g.linear(h, n, "W"), "tanh"), g.dim("out"), "out"))
    derivation = derive_for(g, ADAM)
    return GraphModel(g, derivation, parameterize(derivation, ADAM),
                      Shape({"in": 8, "hidden": 1, "out": k}, _ratios_of({"width": float(WIDTH)}), {}))


@pytest.mark.parametrize("k", [64, 512])
def test_a_readout_input_moving_off_any_sphere_reads_b_perp_from_the_stencil(k, monkeypatch):
    """W's b_perp is read from the stencil's second difference of ||z||^2 and extrapolated with b: the executed E[b]
    lies within the estimator's own bound (`FirstStep.b_error`) plus Z of its standard errors, from above also by the
    in-span share D / (K - 1 - D) of b_perp (the replicas' mean, `engine`). At K = 512 (b_perp most of b) the estimator
    without b_perp misses the executed E[b] by its own bound. The readout itself (z fixed) reads none."""
    m = off_sphere(k)
    op = m.graph.tensors[m.graph.loss_inputs[0].name].producer
    assert kappa._radial(m, "W", op) is True and kappa._radial(m, "out", op) is False
    limit = {"replicas": 24, "virtual": VIRTUAL, "groups": {"W"}}
    found = kappa.first_steps(m, ADAM, **probe(k), **limit)["W"]
    found = getattr(found, "estimate", found)
    run = kappa.executed(m, ADAM, "W", **probe(k), seeds=range(SEEDS))
    share = mean_se([perp * d / (k - 1 - d) for _, perp, d, _, _ in engine(m, "W", k)])[0]
    assert found.b - found.b_error - Z * run.b_se <= run.b <= found.b + share + found.b_error + Z * run.b_se, (
        run, found)
    if k == 512:
        monkeypatch.setattr(kappa, "_perp", lambda *args: 0.0)
        mutant = kappa.first_steps(m, ADAM, **probe(k), **limit)["W"]
        mutant = getattr(mutant, "estimate", mutant)
        assert run.b > mutant.b + share + mutant.b_error + Z * run.b_se, (run, mutant)


def test_the_gains_b_perp_under_integrated_targets_is_refused():
    """Under SGD the step's targets are integrated (`kappa._classes`): no D is drawn, so the gain's b_perp refuses."""
    gain = model(64)
    integrated = kappa._classes(torch.tensor(DataLaw.zipf(64).targets), torch.zeros(4, dtype=torch.long), 4, True,
                                torch.Generator())
    with pytest.raises(kappa.LimitRefusal, match="integrated targets"):
        kappa._perp(gain, "norm", gain.graph.tensors[gain.graph.loss_inputs[0].name].producer, integrated)
