"""`tp.kappa`'s finite-vocabulary readout term b_perp (`kappa._self_weight`, `KAPPA_LIMIT_READOUT`) against the
executed model: b_perp = sum_j (1/2) d^2/dc^2 z_j^2 W_j^T H0 W_j, split into the part of W_j outside the step residuals'
span (mean v (K - 1 - dim S) / K, never read by the step) and the in-span part read off the run's reduced rows.

The norm gain (x -> W_in -> tanh -> W -> eps-free RMSNorm (gain) -> out, Adam's first step at eps 0, base hidden 1 at
width ratio 32, the readout's entries of variance 1/n^2): z is affine in c and zdot_j^2 = eta^2 z_j^2 does not read W,
so E[b_perp] = (K - 1) v n eta^2 / K, most of b. The engine's E[b] (`kappa._run`, the shipped replica path at one
virtual width) matches the executed E[b] (`kappa.executed`) within `bands.z` standard errors; dropping the in-span part
(the reading K - 1 - D), dropping b_perp and, at K = 8, a one-fixed-direction reading (K - 2) miss it. Calibrated on
three further seed sets s = 1, 2, 3: engine replica seeds and executed seeds each offset by 100000 s (K = 8: 512
replicas, 1024 executed seeds; else 96, 512); z = (executed - engine) / hypot of their se's, per set s = 1 / 2 / 3:
  K = 8:   match -1.79 / -0.93 / -1.74, (K - 2) +5.6 / +6.6 / +5.6, in-span +43.2 / +44.0 / +42.9,
           none +52.9 / +53.7 / +53.0
  K = 64:  match +0.17 / +0.38 / +0.82, (K - 2) +2.5 / +2.6 / +3.1, in-span +23.0 / +24.0 / +23.3,
           none +154.9 / +144.7 / +147.4
  K = 512: match +0.73 / -0.41 / -0.60, (K - 2) +2.0 / +0.8 / +0.6, in-span +16.6 / +15.5 / +15.0,
           none +648.6 / +632.4 / +652.1
(keep K = 8's seeds and replicas: its (K - 2) margin over the band is about 2; (K - 2) is asserted at K = 8 only).

At K = 8 against the executed b: two groups reaching the sphere through mixed coordinates, each with a planted in-span
term read on the tangent alone (zdot_j^2 for (1/2) d^2 z_j^2) that misses it, and the gain under a damped step.
"""
import math
from dataclasses import replace

import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.assumptions import DataLaw
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp import kappa
from tensor_engine.validate import _ratios_of
from tests import bands

pytestmark = pytest.mark.torch_threads(1)

WIDTH = 32
BATCH, SEQ = 4, 4       # 16 step rows: D <= 16
SEEDS = 512             # executed seeds
REPLICAS = 96           # engine replicas (`SMALL_K_*` at K = 8, where the one-direction reading is b_perp / 7)
SMALL_K_REPLICAS, SMALL_K_SEEDS = 512, 1024
VIRTUAL = 32
CALIBRATION, CALIBRATION_OFFSET = (1, 2, 3), 100000    # the docstring's seed sets s
SIGN = kappa.Run(eps=0.0)       # Adam's first step a pure sign: the engine's eps rule holds eps at its gradient's scale


def graph() -> Graph:
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), "tanh")
    z = g.norm(g.linear(h, n, "W"), "norm", eps=0.0)
    g.loss(g.linear(z, g.dim("out"), "out"), CROSS_ENTROPY)
    return g


def _built(g: Graph, base: dict) -> GraphModel:
    derivation = derive_for(g, ADAM)
    return GraphModel(g, derivation, parameterize(derivation, ADAM),
                      Shape(base, _ratios_of({"width": float(WIDTH)}), {}))


def model(k: int) -> GraphModel:
    return _built(graph(), {"in": 8, "hidden": 1, "out": k})


def probe(k: int, run: kappa.Run = SIGN, batch: int = BATCH, seq: int = SEQ) -> dict:
    return {"betas": DEFAULT_BETAS, "batch": batch, "seq_len": seq, "data": DataLaw.zipf(k), "run": run}


def _tangent(line, step: float, weight) -> float:
    """The planted in-span term: b_perp read on the tangent, zdot_j^2 for (1/2) d^2 z_j^2 (`_replica`'s reading)."""
    ends = []
    for c in (step, -step):
        line.forward(c)
        ends.append(line.held_input())
    zdot = (ends[0] - ends[1]) / (2 * step)
    return line.squared(zdot * zdot * weight).mean().item()


def engine(m: GraphModel, group: str, settings: dict, replicas: int = REPLICAS, offset: int = 0,
           virtual: int = VIRTUAL, monkeypatch=None) -> list[tuple]:
    """Per replica (E[b] Richardson-extrapolated in the step, its b_perp likewise, the step's distinct targets D, the
    planted tangent reading at h (`_tangent`): with ``monkeypatch``, from the shipped
    `_replica`'s own line), at replica seeds ``offset`` onward."""
    rules = {name: r if name == group else replace(r, lr=None) for name, r in m.rules.items()}
    data, out, step, planted = settings["data"], [], None, []
    if monkeypatch is not None:
        shipped = kappa._replica

        def spy(line, step, weight):
            found = shipped(line, step, weight)
            planted[-1] = _tangent(line, step, weight)
            return found
        monkeypatch.setattr(kappa, "_replica", spy)
    for seed in range(offset, offset + replicas):
        planted.append(None)        # stays None for a replica `_run` returns without `_replica` (unread)
        gen = torch.Generator().manual_seed(seed)
        batches = [kappa.probe(m.graph, m.shape.base, settings["batch"], settings["seq_len"], data, gen)
                   for _ in range(2)]
        replica = kappa._run(m, group, rules, ADAM, DEFAULT_BETAS, virtual, seed, data, batches, step,
                             settings["run"])
        step = replica.step
        classes = kappa._classes(torch.tensor(data.targets), batches[0][1], batches[0][1].numel(), False,
                                 torch.Generator())
        row, perp = replica.row.mean(0), [p.mean().item() for p in replica.perp]
        out.append(((4 * row[3] - row[1]).item() / 3, (4 * perp[1] - perp[0]) / 3, len(classes.labels),
                    planted[-1]))
    return out


def mean_se(x) -> tuple[float, float]:
    x = torch.tensor(x, dtype=torch.float64)
    return x.mean().item(), x.std().item() / math.sqrt(len(x))


def gain_against_executed(k: int, offset: int) -> None:
    """norm.weight: E[b_perp] is (K - 1) sigma^2 eta^2 / (K n) (sigma^2 = n^2 v, eta its lr; Adam's first step at eps
    0: sign) within its band, and most of b; the executed E[b] (seeds ``offset`` onward) matches the engine's within
    `bands.z` standard errors, and the in-span-dropped reading (K - 1 - D), a mutant without b_perp and, at K = 8, the
    one-direction reading (K - 2) miss it."""
    m = model(k)
    op = m.graph.tensors[m.graph.loss_inputs[0].name].producer
    sigma2, eta = WIDTH ** 2 * m.weight_std(op) ** 2, m.rules["norm"].lr.value(m.shape.ratios)
    rows = engine(m, "norm", probe(k), SMALL_K_REPLICAS if k == 8 else REPLICAS, offset)
    perps = [r[1] for r in rows]
    closed = (k - 1) * sigma2 * eta ** 2 / (k * WIDTH)
    assert abs(mean_se(perps)[0] - closed) <= bands.mean(perps, 2), (mean_se(perps), closed)
    seeds = SMALL_K_SEEDS if k == 8 else SEEDS
    found = kappa.executed(m, ADAM, "norm", **probe(k), seeds=range(offset, offset + seeds))
    b, b_se = mean_se([r[0] for r in rows])
    dominance = 0.5 if k == 8 else 0.9      # at K = 8 (the one-direction reading's workload) b_perp is 75% of b
    assert mean_se(perps)[0] > dominance * b, "b_perp is not the gain's dominant term"
    mutants = [[r[0] - r[1] * min(r[2], k - 1) / (k - 1) for r in rows], [r[0] - r[1] for r in rows]]
    mutants += [[r[0] - r[1] / (k - 1) for r in rows]] if k == 8 else []
    z = bands.z(1 + len(mutants))
    assert abs(found.b - b) <= z * math.hypot(found.b_se, b_se), (found.b, found.b_se, b, b_se)
    for mutant in mutants:
        mean, se = mean_se(mutant)
        assert abs(found.b - mean) > z * math.hypot(found.b_se, se), (found.b, mean, se)


@pytest.mark.parametrize("k", [8, 64, 512])
def test_the_norm_gains_b_perp_is_its_mean_and_matches_the_executed_b(k):
    gain_against_executed(k, 0)


@pytest.mark.parametrize("s", CALIBRATION)
@pytest.mark.parametrize("k", [8, 64, 512])
def test_the_calibration_sets_reproduce(k, s):
    """The module docstring's calibration sets, each at seeds offset by CALIBRATION_OFFSET * s."""
    gain_against_executed(k, CALIBRATION_OFFSET * s)


def test_the_readout_itself_has_no_b_perp_and_a_group_behind_the_norm_matches_the_executed_b():
    """out's step leaves z fixed (`kappa._moves_input`), so it reads no b_perp; W, behind the norm's sphere, reads only its
    in-span part (the out-of-span part sums to 0 on the sphere), and at K = 64 its engine E[b] matches the executed one
    within `bands.z` standard errors (out's executed b carries a finite-n excess that closes with width, findings
    2026-11-19, so only its absence is asserted)."""
    m = model(64)
    assert not kappa._moves_input(m, "out", m.graph.tensors[m.graph.loss_inputs[0].name].producer)
    rows = engine(m, "W", probe(64))
    found = kappa.executed(m, ADAM, "W", **probe(64), seeds=range(SEEDS))
    b, b_se = mean_se([r[0] for r in rows])
    assert abs(found.b - b) <= bands.z() * math.hypot(found.b_se, b_se), (found.b, found.b_se, b, b_se)


def against_executed(m: GraphModel, group: str, settings: dict, replicas: int, seeds: int, monkeypatch,
                     virtual: int = VIRTUAL) -> None:
    """``group``'s engine E[b] (b_perp split) matches the executed E[b] within `bands.z` standard errors, and the planted
    in-span term read on the tangent (`_tangent`) misses it."""
    rows = engine(m, group, settings, replicas, virtual=virtual, monkeypatch=monkeypatch)
    found = kappa.executed(m, ADAM, group, **settings, seeds=range(seeds))
    z = bands.z(2)
    b, b_se = mean_se([r[0] for r in rows])
    assert abs(found.b - b) <= z * math.hypot(found.b_se, b_se), (found.b, found.b_se, b, b_se)
    mean, se = mean_se([r[0] - r[1] + r[3] for r in rows])
    assert abs(found.b - mean) > z * math.hypot(found.b_se, se), (found.b, mean, se)


def test_a_gain_mixed_along_a_fixed_head_axis_before_the_sphere_matches_the_executed_b(monkeypatch):
    """A gain over (heads, channels), a 2 x 2 projection of the channels within each growing head, an eps-free norm and
    a readout over both axes (one token id, so held-out rows share the step's features): each channel's tangent mixes
    both channels' sign steps, its square correlated with its own readout column's in-span energy. K = 8."""
    g = Graph()
    heads, channels, mixed = g.dim("heads", width=1), g.dim("channels"), g.dim("mixed")
    s = g.gain(g.linear(g.input("tokens", g.dim("vocab")), (heads, channels), "E"), "s", (heads, channels))
    z = g.norm(g.linear(s, mixed, "P", over=(channels,)), "norm", gain=False, eps=0.0)
    g.loss(g.linear(z, g.dim("out"), "out"), CROSS_ENTROPY)
    m = _built(g, {"vocab": 1, "heads": 1, "channels": 2, "mixed": 2, "out": 8})
    against_executed(m, "s", probe(8), 128, 1024, monkeypatch)


def test_a_gain_behind_a_dense_mix_before_the_sphere_matches_the_executed_b(monkeypatch):
    """A gain s, a dense n x n matrix, tanh and an eps-free norm, which mixes the coordinates: s's tangent at z_j
    reads its own column through the matrix's Z-dot term. One step row of two positions keeps the run's Z-dot
    regressions few for V = 128 particles (its particle bias: `KAPPA_PARTICLE_BIAS`). K = 8."""
    g = Graph()
    n = g.dim("hidden", width=1)
    s = g.gain(g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), "tanh"), "s", (n,))
    z = g.norm(g.act(g.linear(s, n, "W"), "tanh", name="t"), "norm", gain=False, eps=0.0)
    g.loss(g.linear(z, g.dim("out"), "out"), CROSS_ENTROPY)
    m = _built(g, {"in": 8, "hidden": 1, "out": 8})
    against_executed(m, "s", probe(8, batch=1, seq=2), 128, 2048, monkeypatch, virtual=128)


def test_a_damped_gain_step_matches_the_executed_b():
    """The norm gain at Adam's default eps (the damped step's zdot_j^2 reads |g_j|, so its readout column): the
    split's E[b] matches the executed one within `bands.z` standard errors. K = 8 (the mean reading v (K - 1) / K
    lies within the band too: the in-span covariance is below its resolution here)."""
    m, settings = model(8), probe(8, kappa.Run())
    b, b_se = mean_se([r[0] for r in engine(m, "norm", settings, 256)])
    found = kappa.executed(m, ADAM, "norm", **settings, seeds=range(1024))
    assert abs(found.b - b) <= bands.z() * math.hypot(found.b_se, b_se), (found.b, found.b_se, b, b_se)
