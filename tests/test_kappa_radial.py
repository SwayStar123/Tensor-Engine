"""`tp.kappa`'s finite-vocabulary readout term b_perp (`kappa._perp`, `KAPPA_LIMIT_READOUT`) against the executed
model at n = 32: x -> W_in -> tanh -> W -> eps-free RMSNorm (gain) -> out, Adam, base hidden 1 at width ratio 32 (the
readout's entries of variance 1/n^2: init logits of std n^-1/2).

b_perp = (K - 1) v / (2K) d^2/dc^2 ||z||^2 (the readout's self-terms, which the halves' product drops) is exactly 0 for
W (behind the norm) and out (z fixed), and the closed form (K - 1) v n eta^2 / K for the norm's gain under Adam's first
step at eps 0 (a pure sign: zdot_j^2 does not read W; a retained eps refuses). The engine's E[b] (`kappa._run`, the
shipped replica path at one virtual width) matches the executed E[b] (`kappa.executed`) within `bands.z` standard errors; the
previous in-span reading (K - 1 - D), a mutant without b_perp and, at K = 8 where it is 1/7 of b_perp, a one-fixed-direction
reading (K - 2) miss it. Calibrated at eps 0 (`test_the_calibration_sets_reproduce`; eps 1e-12 gives the same
digits) on three further seed sets s = 1, 2, 3: engine replica seeds and executed seeds each offset by 100000 s (K = 8:
512 replicas, 1024 executed seeds; else 96, 512). The engine and executed rows are independent seed streams (different
generators), so z = (executed - engine) / hypot of their se's, per set s = 1 / 2 / 3:
  K = 8:   match -1.47 / -0.77 / -1.94, (K - 2) +6.3 / +7.0 / +5.9, in-span +43.5 / +44.0 / +43.2,
           none +52.9 / +53.7 / +53.0
  K = 64:  match +0.00 / +0.30 / +1.00, (K - 2) +2.5 / +2.6 / +3.3, in-span +24.0 / +24.1 / +23.9,
           none +154.9 / +144.7 / +147.4
  K = 512: match +0.71 / -0.49 / -0.55, (K - 2) +2.0 / +0.7 / +0.7, in-span +16.8 / +15.5 / +15.6,
           none +648.6 / +632.4 / +652.1
(keep K = 8's seeds and replicas: its (K - 2) margin over the band is about 2; (K - 2) is asserted at K = 8 only).
"""
from tensor_engine.objectives import CROSS_ENTROPY
import math
from dataclasses import replace

import pytest
import torch

from tensor_engine import ADAFACTOR, ADAM, SGD, Graph, derive_for, parameterize
from tensor_engine.assumptions import DataLaw
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.tp import kappa
from tensor_engine.validate import _ratios_of
from tests import bands

from .tp_kappa_helpers import MLP_BASE, SIGN_PROBE, _model, mlp

pytestmark = pytest.mark.torch_threads(1)

WIDTH = 32
BATCH, SEQ = 4, 4       # 16 step rows: D <= 16, the previous R = D's miss resolved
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


def model(k: int) -> GraphModel:
    g = graph()
    derivation = derive_for(g, ADAM)
    return GraphModel(g, derivation, parameterize(derivation, ADAM),
                      Shape({"in": 8, "hidden": 1, "out": k}, _ratios_of({"width": float(WIDTH)}), {}))


def probe(k: int, run: kappa.Run = SIGN) -> dict:
    return {"betas": DEFAULT_BETAS, "batch": BATCH, "seq_len": SEQ, "data": DataLaw.zipf(k), "run": run}


def engine(m: GraphModel, group: str, k: int, replicas: int = REPLICAS, offset: int = 0) -> list[tuple]:
    """Per replica (E[b] Richardson-extrapolated in the step, its b_perp, the step's distinct targets D, the measured
    2 ||zdot||^2 / n at h and h / 2 (d^2/dc^2 (||z||^2 / n) where z is affine in c), the step h), at replica seeds
    ``offset`` onward."""
    rules = {name: r if name == group else replace(r, lr=None) for name, r in m.rules.items()}
    data, out, step = probe(k)["data"], [], None
    for seed in range(offset, offset + replicas):
        gen = torch.Generator().manual_seed(seed)
        batches = [kappa.probe(m.graph, m.shape.base, BATCH, SEQ, data, gen) for _ in range(2)]
        replica = kappa._run(m, group, rules, ADAM, DEFAULT_BETAS, VIRTUAL, seed, data, batches, step, SIGN)
        step = replica.step
        classes = kappa._classes(torch.tensor(data.targets), batches[0][1], BATCH * SEQ, False, torch.Generator())
        row, radial = replica.row.mean(0), tuple(r.mean().item() for r in replica.radial)     # the replica's means
        b = (4 * row[3] - row[1]) / 3
        out.append((b, replica.perp * (4 * radial[1] - radial[0]) / 3, len(classes.labels), radial, replica.step))
    return out


def mean_se(x) -> tuple[float, float]:
    x = torch.tensor(x, dtype=torch.float64)
    return x.mean().item(), x.std().item() / math.sqrt(len(x))


def gain_against_executed(k: int, offset: int) -> None:
    """norm.weight: b_perp per replica is (K - 1) sigma^2 eta^2 / (K n) (sigma^2 = n^2 v, eta its lr) to rounding
    (Adam's first step at eps 0: sign) and most of b; the executed E[b] (seeds ``offset`` onward) matches the
    engine's within `bands.z` standard errors, and the in-span reading (K - 1 - D), a mutant without b_perp and, at K = 8,
    the one-direction reading (K - 2) miss it."""
    m = model(k)
    op = m.graph.tensors[m.graph.loss_inputs[0].name].producer
    sigma2, eta = WIDTH ** 2 * m.weight_std(op) ** 2, m.rules["norm"].lr.value(m.shape.ratios)
    rows = engine(m, "norm", k, SMALL_K_REPLICAS if k == 8 else REPLICAS, offset)
    for _, perp, _, radial, _ in rows:
        assert radial == pytest.approx((2 * eta ** 2,) * 2, rel=1e-6)
        assert perp == pytest.approx((k - 1) * sigma2 * eta ** 2 / (k * WIDTH), rel=1e-6)
    seeds = SMALL_K_SEEDS if k == 8 else SEEDS
    found = kappa.executed(m, ADAM, "norm", **probe(k), seeds=range(offset, offset + seeds))
    b, b_se = mean_se([r[0] for r in rows])
    dominance = 0.5 if k == 8 else 0.9      # at K = 8 (the one-direction reading's workload) b_perp is 75% of b
    assert mean_se([r[1] for r in rows])[0] > dominance * b, "b_perp is not the gain's dominant term"
    mutants = [[r[0] - r[1] * min(r[2], k - 1) / (k - 1) for r in rows], [r[0] - r[1] for r in rows]]
    mutants += [[r[0] - r[1] / (k - 1) for r in rows]] if k == 8 else []
    z = bands.z(1 + len(mutants))
    assert abs(found.b - b) <= z * math.hypot(found.b_se, b_se), (found.b, found.b_se, b, b_se)
    for mutant in mutants:
        mean, se = mean_se(mutant)
        assert abs(found.b - mean) > z * math.hypot(found.b_se, se), (found.b, mean, se)


@pytest.mark.parametrize("k", [8, 64, 512])
def test_the_norm_gains_b_perp_is_its_closed_form_and_matches_the_executed_b(k):
    gain_against_executed(k, 0)


@pytest.mark.parametrize("s", CALIBRATION)
@pytest.mark.parametrize("k", [8, 64, 512])
def test_the_calibration_sets_reproduce(k, s):
    """The module docstring's calibration sets, each at seeds offset by CALIBRATION_OFFSET * s."""
    gain_against_executed(k, CALIBRATION_OFFSET * s)


@pytest.mark.parametrize("k", [64, 512])
@pytest.mark.parametrize("group", ["W", "out"])
def test_a_group_behind_the_norm_or_the_readout_itself_has_no_b_perp(group, k):
    """W (z on the norm's sphere: its tangent moves, its radius does not, `_radial`) and out (z fixed: no tangent):
    b_perp is 0 on every replica. At K = 64 W's engine E[b] matches the executed one within `bands.z` standard errors (at
    K = 512 its E[b] is within noise of 0, where `executed` refuses some seed sets; out's executed b carries a finite-n
    excess that closes with width, findings 2026-11-19, so only their zero terms are asserted)."""
    m = model(k)
    rows = engine(m, group, k)
    for _, perp, _, radial, _ in rows:
        assert perp == 0 and (group == "W" or radial == (0.0, 0.0)), (perp, radial)
    if group == "W" and k == 64:
        found = kappa.executed(m, ADAM, group, **probe(k), seeds=range(SEEDS))
        b, b_se = mean_se([r[0] for r in rows])
        assert abs(found.b - b) <= bands.z() * math.hypot(found.b_se, b_se), (found.b, found.b_se, b, b_se)


def test_a_moving_readout_input_off_any_sphere_refuses_b_perp():
    """Without the norm, W's readout input tanh(W h) moves nonlinearly off any sphere: no b_perp is derived, so W's
    kappa is refused saying so (no default 0), and the readout itself (input fixed) reads none."""
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), "tanh")
    g.loss(g.linear(g.act(g.linear(h, n, "W"), "tanh"), g.dim("out"), "out"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM)
    m = GraphModel(g, derivation, parameterize(derivation, ADAM),
                   Shape({"in": 8, "hidden": 16, "out": 8}, _ratios_of({"width": 1.0}), {}))
    op = m.graph.tensors[m.graph.loss_inputs[0].name].producer
    with pytest.raises(kappa.LimitRefusal, match="neither on a fixed sphere"):
        kappa._radial(m, "W", op)
    assert kappa._radial(m, "out", op) == "unmoved"
    found = kappa.first_steps(m, ADAM, **probe(8), replicas=2, virtual=4, groups={"W"})["W"]
    assert "neither on a fixed sphere" in found.reason, found


def test_a_step_other_than_sign_or_a_wider_producer_refuses_b_perp():
    """Where zdot_j^2 reads W the self-term is not v (K - 1) / K E zdot_j^2: the gain's b_perp under SGD (column response
    1) and Adafactor (None: its response is not declared) refuses, and so does a linear producer of fan-in 8 under Adam."""
    classes = kappa._classes(torch.tensor(DataLaw.zipf(64).targets), torch.tensor([0, 1, 2, 3]), 4, False,
                             torch.Generator())
    gain = model(64)
    op = gain.graph.tensors[gain.graph.loss_inputs[0].name].producer
    for optimizer, response in ((SGD, "1"), (ADAFACTOR, "None")):
        with pytest.raises(kappa.LimitRefusal, match=f"column response {response}"):
            kappa._perp(gain, "norm", op, classes, optimizer, None)
    g = Graph()
    g.loss(g.linear(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W"), g.dim("out"), "out"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM)
    wide = GraphModel(g, derivation, parameterize(derivation, ADAM),
                      Shape({"in": 8, "hidden": 1, "out": 64}, _ratios_of({"width": float(WIDTH)}), {}))
    with pytest.raises(kappa.LimitRefusal, match="fan-in 8"):
        kappa._perp(wide, "W", wide.graph.tensors[wide.graph.loss_inputs[0].name].producer, classes, ADAM, None)


def test_a_retained_eps_refuses_the_gains_b_perp():
    """At the default eps the engine's eps rule holds Adam's eps at the gain gradient's width scale: the step
    g / (|g| + eps) is damped, its square reads W_j through |g_j|, so `first_steps` refuses the gain's kappa naming
    the regime (at eps 0 it is derived: the test above)."""
    found = kappa.first_steps(model(64), ADAM, **probe(64, kappa.Run()), replicas=2, virtual=VIRTUAL,
                              groups={"norm"})["norm"]
    assert found.reason == ("its b_perp reads the readout's self-terms E[zdot_j^2 W_j^T H0 W_j], derived for a pure "
                            "sign step only: Adam's eps (r^-1) is held at its gradient's width scale (r^-1): the step "
                            "is damped, so zdot_j^2 reads W_j through |g_j|"), found


def test_every_b_perp_path_goes_through_the_sign_step_guard():
    """The fixed-sphere zero (W behind the norm) rests on the same mean W_j^T H0 W_j = v (K - 1) / K as the gain's
    closed form, so a damped step or a step linear in the gradient refuses it too; an unmoved readout input (out) has
    no self-term under any step and reads 0."""
    classes = kappa._classes(torch.tensor(DataLaw.zipf(64).targets), torch.tensor([0, 1, 2, 3]), 4, False,
                             torch.Generator())
    m = model(64)
    op = m.graph.tensors[m.graph.loss_inputs[0].name].producer
    assert [kappa._radial(m, group, op) for group in ("out", "W", "norm")] == ["unmoved", "sphere", "affine"]
    assert kappa._perp(m, "W", op, classes, ADAM, None) == 0
    for group in ("W", "norm"):
        with pytest.raises(kappa.LimitRefusal, match="derived for a pure sign step only: damped"):
            kappa._perp(m, group, op, classes, ADAM, "damped")
        with pytest.raises(kappa.LimitRefusal, match="column response 1"):
            kappa._perp(m, group, op, classes, SGD, None)
    assert kappa._perp(m, "out", op, classes, ADAM, "damped") == 0
    assert kappa._perp(m, "out", op, classes, SGD, None) == 0


def test_a_sphere_reached_through_mixed_coordinates_refuses_b_perp():
    """The sphere's zero rests on z_j's tangent reading the readout only through column j's backward, up to scale (a
    sign step), so independent of that column's energy. An upstream gain behind a dense projection mixes the gain's
    signed entries into every z_j (the tangent sgn(X + Y) + sgn(X - Y) squares to 1{|X| > |Y|}, correlated with X^2):
    refused, naming the mixing op (here, and through `first_steps` on the shared MLP's W_in); the matrix behind the norm
    through a map local along the width (W through tanh) keeps its derived zero."""
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), "tanh")
    s = g.gain(h, "s", (n,))
    z = g.norm(g.act(g.linear(s, n, "W"), "tanh", name="t"), "norm", gain=False, eps=0.0)
    g.loss(g.linear(z, g.dim("out"), "out"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM)
    m = GraphModel(g, derivation, parameterize(derivation, ADAM),
                   Shape({"in": 8, "hidden": 1, "out": 64}, _ratios_of({"width": float(WIDTH)}), {}))
    op = m.graph.tensors[m.graph.loss_inputs[0].name].producer
    for group in ("s", "W_in"):
        with pytest.raises(kappa.LimitRefusal, match="but W mixes its input's coordinates along hidden"):
            kappa._radial(m, group, op)
    assert kappa._radial(m, "W", op) == "sphere"
    found = kappa.first_steps(_model(mlp(), ADAM, MLP_BASE), ADAM, **SIGN_PROBE, replicas=2, virtual=8,
                              groups={"W_in"})["W_in"]
    assert "but W_h mixes its input's coordinates along hidden" in found.reason, found


@pytest.mark.parametrize("shared", [False, True], ids=["scalar", "twice"])
def test_a_sphere_reached_through_one_slice_for_every_coordinate_or_a_reused_parameter_refuses_b_perp(shared):
    """A scalar gain hands every z_j the same slice (its sign reads every readout column); a gain applied twice is not
    one linear use: both refused by name."""
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), "tanh")
    s = g.gain(g.gain(h, "s1", (n,), param_name="S"), "s2", (n,), param_name="S") if shared else g.gain(h, "S", ())
    g.loss(g.linear(g.norm(s, "norm", gain=False, eps=0.0), g.dim("out"), "out"), CROSS_ENTROPY)
    derivation = derive_for(g, ADAM)
    m = GraphModel(g, derivation, parameterize(derivation, ADAM),
                   Shape({"in": 8, "hidden": 1, "out": 64}, _ratios_of({"width": float(WIDTH)}), {}))
    op = m.graph.tensors[m.graph.loss_inputs[0].name].producer
    reason = "S enters s2 other than once" if shared else "S sums S's slices along hidden"
    with pytest.raises(kappa.LimitRefusal, match=reason):
        kappa._radial(m, "S", op)
