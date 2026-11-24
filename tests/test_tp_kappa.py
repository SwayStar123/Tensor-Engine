"""`tp.kappa`: the first-step quadratic model in the width limit against the executed one at growing width
(`GraphModel` + `EngineOptimizer`), against the step constants' first-order gain, under a Jacobian-only rescale, and
its refusals; `architecture_part` on identical models."""
import math
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, Graph, Mono, architecture_part, derive_for, parameterize
from tensor_engine.frontend import ParameterMap
from tensor_engine.assumptions import (FIXED_EPS_PARTICLES, KAPPA_LIMIT_READOUT, KAPPA_PARTICLE_BIAS, KAPPA_SAMPLING_NORMAL,
                                      KAPPA_STEP_EXPANSION, DataLaw)
from tensor_engine.errors import LimitRefusal, UnsupportedMeasurementError
from tensor_engine.graph import Dim, Reduction
from tensor_engine.param_geometry import param_geometry
from tensor_engine.primitives import norm as norm_module
from tensor_engine.primitives import of
from tensor_engine.primitives.norm import _degenerate, _reach
from tensor_engine.sde import Undetermined
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS
from tensor_engine.tp import kappa, program
from tensor_engine.tp.kappa import FirstStep, executed, first_steps
from tensor_engine.tp.program import COUPLED_DECAY, LATER_DECAY, LimitModel, lookup_dims, to_scalar
from tensor_engine.tp.spaces import split
from tensor_engine.tp.select import UNTRACKED
from tensor_engine.tp.series import Scalar, Series, Term
from tensor_engine.validate import _ratios_of, expected_loss, mean_loss
from tests.known_misses import listed

from .tp_models import attention_growing_heads_and_dim, mlp_zero_readout

BATCH, SEQ = 8, 4
PROBE = {"betas": DEFAULT_BETAS, "batch": BATCH, "seq_len": SEQ, "data": DataLaw.zipf(8)}
Z = 3.0         # every band: z standard errors (two-sided 0.27% under the null)
REPLICAS = 64   # the held-out a's scatter needs them for a bound below kappa
MLP_BASE = {"in": 8, "hidden": 16, "out": 8}


def readout(g: Graph, x, out, name: str):
    """A plain readout ``name`` of ``x`` behind an eps-free norm of constant gain: z on its sphere, so every upstream
    group's b_perp is exactly 0 (`kappa._radial`)."""
    return g.linear(g.norm(x, f"{name}_sphere", gain=False, eps=0.0), out, name)


def mlp(sphere: bool = True) -> Graph:
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh", name="h0")
    h = g.act(g.linear(h, n, "W_h"), "tanh", name="h1")
    g.loss(readout(g, h, d_out, "W_out") if sphere else g.linear(h, d_out, "W_out"))
    return g


def _model(graph, optimizer, base, width=1.0, rules=None, ratios=None, base_std=None) -> GraphModel:
    derivation = derive_for(graph, optimizer)
    return GraphModel(graph, derivation, rules or parameterize(derivation, optimizer),
                      Shape(base, _ratios_of({"width": width, **(ratios or {})}), {}), base_std)


def finite_kappa(graph, optimizer, base, width: float, group: str, seeds, rules=None) -> tuple[float, float]:
    """`tp.kappa.executed`'s kappa and standard error at width ratio ``width``."""
    found = executed(_model(graph, optimizer, base, width, rules), optimizer, group, **PROBE, seeds=seeds)
    return found.kappa, found.se


def limit(graph, optimizer, base, group: str, replicas: int, rules=None, ratios=None) -> FirstStep:
    (found,) = first_steps(_model(graph, optimizer, base, rules=rules, ratios=ratios), optimizer, **PROBE,
                           replicas=replicas, groups={group}).values()
    assert isinstance(found, FirstStep), found
    return found


def test_the_step_term_reads_each_replicas_removed_term_so_opposite_ones_do_not_cancel():
    """Replicas at their own steps: removed h^2 terms of opposite signs (mean 0) still bound the step error by their
    mean size with its t-quantile se, widened by the remainder at the reach."""
    y = torch.zeros(4, 12, dtype=torch.float64)
    y[:, 8] = torch.tensor([3.0, -3.0, 6.0, -6.0])     # x(h) - x(h/2) = 3 T_r, x(h/2) = 0
    removed = kappa._removed(lambda m: (4 * m[10] - m[8]) / 3, y)
    assert removed.tolist() == pytest.approx([-1.0, 1.0, -2.0, 2.0]) and removed.mean().item() == pytest.approx(0)
    size = torch.tensor([1.0, 1.0, 2.0, 2.0], dtype=torch.float64)
    expected = kappa._step_bound(size.mean().item() + 3.0 * kappa._se(size), 0.4)
    assert kappa._step_term(removed, 3.0, 0.4) == pytest.approx(expected) and expected > 1.5
    assert kappa._bounded(y, 0, 3.0, 0.4)[2] >= expected


@pytest.mark.parametrize("reach, why", [(lambda c, h: 0.9, "a smaller step does not bring its reach"),
                                        (lambda c, h: 1e3 * abs(c) / h, "float64 rounding")],
                         ids=["not-a-distance", "below-the-floor"])
def test_a_reach_halving_cannot_bring_under_its_bound_refuses(reach, why, monkeypatch):
    """Still forced: a reach that does not shrink with the step (no distance in c), and one needing a step below
    `kappa.FLOOR` of the piloted one, where second differences are rounding."""
    admissible, piloted = kappa._admissible, []

    def pilot(change):
        piloted.append(kappa_pilot(change))
        return piloted[-1]
    kappa_pilot = kappa._pilot
    monkeypatch.setattr(kappa, "_pilot", pilot)
    monkeypatch.setattr(kappa, "_admissible", lambda line, c: (admissible(line, c)[0], {"k": reach(c, piloted[0])}))
    found = first_steps(_model(mlp(), ADAM, MLP_BASE), ADAM, **PROBE, replicas=2, virtual=4, groups={"W_h"})["W_h"]
    assert isinstance(found, Undetermined) and found.reason.startswith("no admissible step") and why in found.reason


WD = 0.1    # the release demo's AdamW base decay
STRONG = 1.0    # a base decay whose first-step effect stands above the paired bounds


def _decay(model, group: str, weight_decay: float) -> float:
    """k = lr wd at c = 1 in the limit (`Hyper.decay`): its r^0 coefficient, 0 where it vanishes with width."""
    rule = model.rules[group]
    k = to_scalar(rule.lr, {}) * Scalar(weight_decay) * to_scalar(rule.weight_decay, {})
    assert k.exp <= 0, k
    return k.coef if k.exp == 0 else 0.0


def _invariant() -> Graph:
    """W_h read only through an eps-free norm: its loss is scale-invariant in W_h."""
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.act(g.linear(g.input("x", g.dim("in")), n, "W_in"), "tanh", name="h0")
    g.loss(g.linear(g.norm(g.linear(h, n, "W_h"), "z", gain=False, eps=0.0), g.dim("out"), "W_out"))
    return g


def _first_step(found) -> FirstStep:
    """A group's `FirstStep`, kept by `Unbounded` where its kappa's own bound reaches 0."""
    found = found.estimate if isinstance(found, kappa.Unbounded) else found
    assert isinstance(found, FirstStep), found
    return found


def test_decay_of_a_scale_invariant_group_moves_b_by_minus_2k_a():
    """L(theta0 (1 - c k) + c u) = L(theta0 + c u / (1 - c k)) behind an eps-free norm: a is unchanged and b moves by
    2 k grad L . u = -2 k a (the network-curvature term, by Euler's identity), per replica on the same seeds. The paired
    difference b_decayed - b + 2 k a is 0 within its own bound (`kappa._bounded`); without the -2 k a it is not."""
    model = _model(_invariant(), ADAM, MLP_BASE)
    k = _decay(model, "W_h", STRONG)
    plain, decayed = (_first_step(first_steps(model, ADAM, **PROBE, weight_decay=wd, replicas=12,
                                              groups={"W_h"})["W_h"]) for wd in (0.0, STRONG))
    moved = decayed.replicas - plain.replicas
    gain = torch.zeros_like(moved)
    gain[:, 1::2] = plain.replicas[:, 0::2]       # each b column's a
    z, reach = kappa._quantile(len(moved)), max(plain.reach, decayed.reach)
    for column in (0, 1):
        value, _, error = kappa._bounded(moved + 2 * k * gain, column, z, reach)
        assert abs(value) <= error, (column, value, error, k)
    value, _, error = kappa._bounded(moved, 1, z, reach)
    assert abs(value) > error, (value, error, k)


def test_the_limit_runs_decoupled_decay_on_a_curved_group_as_the_executed_step():
    """W_h behind tanh: its decay's cross term with the step moves b at leading order (the readout's init
    twice), a not at all (behind the sphere, no finite-K term). The changes in a and b, paired on the same seeds, of the
    executed AdamW step at width ratio 16 lie within the limit's paired changes' bounds (`kappa._bounded`) plus Z of
    their own standard errors; b's lies outside them if decay is left out (a change of 0)."""
    graph = mlp()
    model, wide = _model(graph, ADAM, MLP_BASE), _model(graph, ADAM, MLP_BASE, 16.0)
    plain, decayed = (_first_step(first_steps(model, ADAM, **PROBE, weight_decay=wd, replicas=12,
                                              groups={"W_h"})["W_h"]) for wd in (0.0, STRONG))
    moved = decayed.replicas - plain.replicas
    runs = [executed(wide, ADAM, "W_h", **PROBE, weight_decay=wd, seeds=range(64)) for wd in (0.0, STRONG)]
    z, reach = kappa._quantile(len(moved)), max(plain.reach, decayed.reach)
    for column in (0, 1):
        predicted, _, error = kappa._bounded(moved, column, z, reach)
        change = runs[1].seeded[:, column] - runs[0].seeded[:, column]
        run, band = change.mean().item(), Z * kappa._se(change)
        assert abs(run - predicted) <= band + error, (column, run, band, predicted, error)
    assert abs(run) > band + error, (run, band, predicted, error)


READOUT_K = 256     # classes against at most 8 step rows: the dropped in-span share D / (K - 1 - D) stays ~3%
READOUT_PROBE = {"betas": DEFAULT_BETAS, "batch": 2, "seq_len": 4, "data": DataLaw.zipf(READOUT_K)}
READOUT_STD = {"W_out": 0.08}      # v n = 0.1: the init logits small enough for L_perp's quadratic expansion


def test_the_readouts_own_decay_adds_its_finite_k_terms_and_nothing_at_leading_order():
    """The readout's init logits vanish in the limit, so its decay leaves fdot (and r0^T fddot) unchanged; its rows
    outside the step residuals' span scale by 1 - c k, adding L_perp = P (1 - c k)^2 q with q = ||z||^2 / n = 1 behind
    the eps-free norm and P = (K - 1 - D) v n / (2K) (`KAPPA_LIMIT_READOUT`): per replica a moves by 2 k P and b by
    2 k^2 P exactly (to rounding), D its step batch's distinct targets. The executed change in a, paired on the same
    seeds at the model's own shape, lies within the limit's paired bound plus Z of its standard error, and outside it
    without the term (b's is not compared: the stated cross term with the step's finite-K gradient delta dominates it).
    Under SGD's integrated targets (no D) it refuses."""
    base = {**MLP_BASE, "out": READOUT_K}
    model = _model(mlp(), ADAM, base, base_std=READOUT_STD)
    k = _decay(model, "W_out", STRONG)
    plain, decayed = (_first_step(first_steps(model, ADAM, **READOUT_PROBE, weight_decay=wd, replicas=12,
                                              groups={"W_out"})["W_out"]) for wd in (0.0, STRONG))
    distinct = []
    for seed in plain.seeds:
        gen = torch.Generator().manual_seed(seed)
        step = kappa.probe(model.graph, base, 2, 4, READOUT_PROBE["data"], gen)
        distinct.append(len(torch.unique(step[1])))
    v = model.weight_std(model.graph.loss_inputs[0].producer) ** 2
    perp = torch.tensor([(READOUT_K - 1 - d) * v * base["hidden"] / (2 * READOUT_K) for d in distinct],
                        dtype=torch.float64)
    expected = torch.zeros_like(plain.replicas)
    expected[:, 0::2] = 2 * k * perp[:, None]
    expected[:, 1::2] = 2 * k * k * perp[:, None]
    moved = decayed.replicas - plain.replicas
    torch.testing.assert_close(moved, expected, rtol=1e-9, atol=1e-12)
    predicted, _, error = kappa._bounded(moved, 0, kappa._quantile(len(moved)), max(plain.reach, decayed.reach))
    runs = [executed(model, ADAM, "W_out", **READOUT_PROBE, weight_decay=wd, seeds=range(256)) for wd in (0.0, STRONG)]
    change = runs[1].seeded[:, 0] - runs[0].seeded[:, 0]
    run, band = change.mean().item(), Z * kappa._se(change)
    assert abs(run - predicted) <= band + error, (run, band, predicted, error)
    assert abs(run) > band + error, (run, band, predicted, error)
    sgd = first_steps(_model(mlp(), SGD, base, base_std=READOUT_STD), SGD, **READOUT_PROBE, weight_decay=STRONG,
                      replicas=2, virtual=4, groups={"W_out"})["W_out"]
    assert isinstance(sgd, Undetermined) and "integrated targets" in sgd.reason, sgd


def test_coupled_l2_and_decay_past_the_first_update_are_refused_saying_so():
    """L2 coupled into Adam's gradient puts theta0 inside the transform (no gradient factor the limit runs), and a
    later update would have to shrink the earlier ones: both refuse, before any run."""
    model = _model(mlp(), ADAM, MLP_BASE)
    rules = {**model.rules, "W_h": replace(model.rules["W_h"], gradient_coupled_l2=True)}
    coupled = _model(mlp(), ADAM, MLP_BASE, rules=rules)
    found = first_steps(coupled, ADAM, **PROBE, weight_decay=WD, replicas=2, virtual=4, groups={"W_h"})["W_h"]
    assert found == Undetermined(f"W_h: {COUPLED_DECAY}"), found
    limit = LimitModel(model.graph, model.derivation, model.rules, ADAM, MLP_BASE, base_weight_decay=WD)
    with pytest.raises(LimitRefusal, match=LATER_DECAY):
        limit.step(2)


def _zero_branch(factor: float | None) -> Graph:
    """A hidden layer read by a map W and a zero-initialised map Z, Z's output times a fixed ``factor``, summed into
    the readout R's input."""
    g = Graph()
    x, n = g.input("x", g.dim("in")), g.dim("hidden", width=1)
    h = g.act(g.linear(x, n, "W_in"), "tanh")
    z = g.linear(h, n, "Z", zero_init=True)
    s = g.add(g.linear(h, n, "W"), z if factor is None else g.scale(z, Mono.of(), base_factor=factor), "sum")
    g.loss(readout(g, s, g.dim("out"), "R"))
    return g


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_a_jacobian_only_rescale_scales_kappa_by_its_power(optimizer):
    """A fixed factor s on a tensor zero at init changes no value at init and scales Z's Jacobian by s: Z's step moves
    the logits s^(1+d) times as far per unit constant (d its update's gradient degree), so kappa_Z scales by s^(1+d)
    and every other group's by 1. Paired on shared draws (`tp.kappa.ratio`), the models differ only by s: each ratio
    is its power to rounding, and its kernels are proportional, so `fieller` at a large replica count holds that point
    within rounding and the particle and step terms are rounding."""
    base, s = {"in": 8, "hidden": 16, "out": 8}, 2.0
    target = _zero_branch(s)
    d = optimizer.noise_powers(target.params["Z"], param_geometry(target)["Z"])[0]
    part = architecture_part(_model(_zero_branch(None), optimizer, base), _model(target, optimizer, base), optimizer,
                             **PROBE, replicas=REPLICAS)
    for name, scale in (("Z", s), ("W", 1.0), ("W_in", 1.0), ("R", 1.0)):
        (match,) = part.groups[name].matches
        expected = scale ** -(1 + d)
        assert math.isclose(match.ratio.value, expected, rel_tol=1e-9), name
        low, high = kappa.fieller(match.ratio.moments, 10 ** 6)
        assert low <= expected * (1 + 1e-9) and high >= expected * (1 - 1e-9), name      # contains it, to rounding
        assert high - low < 1e-7 * expected and match.ratio.rest < 1e-6 * expected, name


def test_identical_models_give_ratio_one_for_every_group():
    """Two copies of one model on shared replicas (`LimitModel.stream`): every ratio is exactly 1, its kernels equal
    (the certified interval at a large replica count is the point) and no particle or step term (to rounding)."""
    part = architecture_part(_model(mlp(), ADAM, MLP_BASE), _model(mlp(), ADAM, MLP_BASE), ADAM, **PROBE,
                             replicas=REPLICAS)
    for name, group in part.groups.items():
        (match,) = group.matches
        assert match.ratio.value == pytest.approx(1, abs=1e-12) and match.ratio.rest == pytest.approx(0, abs=1e-12)
        assert kappa.fieller(match.ratio.moments, 10 ** 6) == pytest.approx((1, 1), abs=1e-9), name


def _estimate(replicas: torch.Tensor) -> FirstStep:
    """A `FirstStep` carrying only ``replicas`` (columns a, b at h, h/2, at V then 2V) and no controls."""
    n = len(replicas)
    return FirstStep(kappa=1.0, se=0.0, a=1.0, a_se=0.0, a_error=0.0, b=1.0, b_se=0.0, b_error=0.0, bias=0.0,
                     step_error=0.0, error=2.0, stated=(), reach=0.0, seeds=tuple(range(n)), virtual=8,
                     replicas=replicas, controls=torch.zeros(n, 3, dtype=torch.float64))


def test_a_ratio_pairs_kappas_unbounded_by_their_own_bounds():
    """Each side's b at V/2, V, 2V is 5/2, 3/2, 1 times a common value (a 1/V particle bias, b = b_inf (1 + 16 / V))
    on draws shared across the sides (a common factor per replica, sd 0.3) plus each side's own noise (sd 0.02, the
    same at h and h / 2: one sample path, no step term): the
    paired ratio of a target scaled by 2 is 1/2, its certified interval at 600 replicas under 0.15 wide (none at 32).
    Negative controls: the target without the shared particle bias (the ratio's own is then 3/2 to 1 of R: its interval
    over 5 times as wide), and a target whose kappa the Monte Carlo alone does not bound away from 0 (a's mean 0.6
    against its sd 6): undetermined."""
    gen = torch.Generator().manual_seed(0)
    shared = 1 + 0.3 * torch.randn(600, 1, generator=gen, dtype=torch.float64)

    def side(scale_b: float, widths=(2.5, 1.5, 1.0), noise_a: float = 0.02, mean_a: float = 1.0) -> torch.Tensor:
        blocks = []
        for factor in widths:
            noise = [torch.randn(600, 2, generator=gen, dtype=torch.float64)[:, 0] for _ in range(2)]
            a, b = mean_a + noise_a * noise[0], shared[:, 0] * scale_b * factor * (1 + 0.02 * noise[1])
            blocks.append(torch.stack((a, b, a, b), 1) * shared)
        return torch.cat(blocks, 1)
    source = kappa.Unbounded("own bound", _estimate(side(1.0)))
    paired = kappa.ratio(source, kappa.Unbounded("own bound", _estimate(side(2.0))))
    assert paired.value == pytest.approx(0.5, abs=0.02), paired
    assert paired.bounds[0] <= 0.5 <= paired.bounds[1] and paired.bounds[1] - paired.bounds[0] < 0.15, paired
    assert kappa.interval(paired.moments, paired.rest, 32) is None
    unshared = kappa.ratio(source, _estimate(side(2.0, widths=(1.0, 1.0, 1.0))))
    assert unshared.bounds[1] - unshared.bounds[0] > 5 * (paired.bounds[1] - paired.bounds[0]), unshared
    vanishing = _estimate(side(2.0, noise_a=6.0, mean_a=0.6))
    assert "not bounded away from 0" in kappa.ratio(source, vanishing).reason
    tailed = replace(source.estimate, doubling=2.0)    # its detector fired (`FIXED_EPS_PARTICLES`)
    assert "does not halve per doubling" in kappa.ratio(tailed, _estimate(side(2.0))).reason
    assert "does not halve per doubling" in kappa.ratio(source, kappa.Unbounded("detector", tailed)).reason


def _gaussian_kernels(replicas: int, ratio: float, sd: float, gen: torch.Generator) -> tuple:
    """`tp.kappa._kernels`' moments of replicas whose step-extrapolated a, b are 1 + sd N(0, 1) on the source and a,
    b / ratio on the target, shared draws times an own factor 1 + sd/3 N(0, 1): products of independent Gaussians,
    kernel kurtosis at most 9 (`KAPPA_SAMPLING_KURTOSIS`), true kappa ratio ``ratio``."""
    def draws():
        return 1 + sd * torch.randn(replicas, 1, generator=gen, dtype=torch.float64)
    a, b = draws(), draws()
    source = torch.cat((a, b, a, b), 1).repeat(1, 3)
    own = 1 + sd / 3 * torch.randn(replicas, 1, generator=gen, dtype=torch.float64)
    target = torch.cat((a * own, b * own / ratio, a * own, b * own / ratio), 1).repeat(1, 3)
    return kappa._kernels(source, target)


@pytest.mark.parametrize("sd", [0.1, 0.4])
def test_fieller_covers_the_true_ratio_at_its_level_and_excludes_a_wrong_one(sd):
    """Calibrated against its null: at 400 replicas on Gaussian-product kernels (within the kurtosis premise) the
    certified interval misses the true ratio in at most `MISS`'s share of 2000 draws (it is conservative: Maurer and
    Markov), so no draw at all is the expected count; and it can fire: it excludes a ratio 25% off in more than 90% of
    them (sd 0.1) and is undetermined below the variance bound's replica floor (n > (k + 3) ln(1 / MISS))."""
    gen = torch.Generator().manual_seed(1)
    found = [kappa.fieller(_gaussian_kernels(400, 2.0, sd, gen), 400) for _ in range(2000)]
    missed = sum(f is not None and not f[0] <= 2.0 <= f[1] for f in found)
    assert missed <= 2000 * kappa.MISS, missed
    if sd == 0.1:
        assert sum(f is not None and not f[0] <= 2.5 <= f[1] for f in found) > 0.9 * 2000
    floor = 4 * math.ceil((kappa.KURTOSIS + 3) * math.log(1 / kappa.MISS))
    assert kappa.fieller(_gaussian_kernels(floor - 4, 2.0, sd, gen), floor - 4) is None


def test_fieller_solves_its_inequality_and_refuses_where_it_is_unbounded():
    """With no W spread the set is U-bar / W-bar ± sqrt(K suu) / W-bar, K = sqrt((k + 3 (m - 1)) / (m^3 MISS)) /
    (1 - c), c = sqrt((k + 3) ln(1 / MISS) / n); None where W's spread swamps its mean (unbounded), where the set reaches
    0, and below the variance bound's floor: n = 71 differences (284 replicas) is the first with c < 1."""
    replicas, m, n = 1000, 500, 250
    c = math.sqrt((kappa.KURTOSIS + 3) * math.log(1 / kappa.MISS) / n)
    k = math.sqrt((kappa.KURTOSIS + 3 * (m - 1)) / (m ** 3 * kappa.MISS)) / (1 - c)
    half = math.sqrt(k * 0.5) / 4
    assert kappa.fieller((8.0, 4.0, 0.5, 0.0, 0.0), replicas) == pytest.approx((2 - half, 2 + half), rel=1e-12)
    assert kappa.fieller((8.0, 4.0, 0.5, 0.0, 16 / k), replicas) is None       # square = w^2 - K sww = 0
    assert kappa.fieller((8.0, 4.0, 64 / k, 0.0, 0.0), replicas) is None       # low = 2 - 2 = 0
    assert kappa.fieller((8.0, 4.0, 1e-20, 0.0, 0.0), 283) is None
    assert kappa.fieller((8.0, 4.0, 1e-20, 0.0, 0.0), 284) == pytest.approx((2, 2), rel=1e-6)


def test_fieller_misses_often_where_the_kurtosis_premise_fails():
    """The premise does work (Bahadur-Savage): a source b that is 1 but 51 with chance 1/200 (kurtosis ~200, true
    ratio 1.25) leaves no spike in about a third of 400-replica samples, whose interval is then the point 1. The miss
    rate is far above `MISS`."""
    gen = torch.Generator().manual_seed(2)
    missed = 0
    for _ in range(500):
        b = 1 + 50 * (torch.rand(400, 1, generator=gen, dtype=torch.float64) < 1 / 200)
        ones = torch.ones_like(b)
        source = torch.cat((ones, b, ones, b), 1).repeat(1, 3)
        found = kappa.fieller(kappa._kernels(source, torch.ones_like(source)), 400)
        missed += found is not None and not found[0] <= 1.25 <= found[1]
    assert missed > 0.25 * 500, missed


def _lookup_net() -> Graph:
    """Token ids -> embedding -> tanh -> W -> a readout onto classes of their own dim."""
    g = Graph()
    vocab, classes, d = g.dim("vocab"), g.dim("classes"), g.dim("d_model", width=1)
    h = g.act(g.linear(g.input("tokens", vocab), d, "embed"), "tanh", name="h")
    g.loss(g.linear(g.linear(h, d, "W"), classes, "unembed"))
    return g


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_a_lookup_dim_runs_at_its_present_ids_alone_exactly(optimizer):
    """`program.lookup_dims` admits the token dim read only by the embedding's lookup (entrywise steps): a run holding it
    at the batch's 3 ids is the run holding all 32 (each id's column its own stream), the logits equal to the bit at
    init and after two steps (every sum over the ids has one nonzero term here), the table 3 columns wide. Not
    admitted: a vocabulary the readout also writes, a step that is not entrywise (Muon), a parameter map that is not a
    pure axis permutation. Refused: a token outside the present ids, a dense input for the held dim."""
    g, base = _lookup_net(), {"vocab": 32, "classes": 8, "d_model": 8}
    d = derive_for(g, optimizer)
    rules = parameterize(d, optimizer)
    tokens, targets = torch.tensor([[3, 7], [7, 20]]), torch.tensor([[1, 2], [0, 5]])
    assert lookup_dims(split(g, base)[0], optimizer) == {"vocab"}
    models = [LimitModel(g, d, rules, optimizer, base, virtual=16, present_ids=ids)
              for ids in (torch.arange(32), torch.unique(tokens))]
    traces = [m.train(tokens, targets, 2) for m in models]
    assert models[1].params["embed__0"].shape[1] == 3
    for full, compacted in zip(*(t.values for t in traces)):
        a, b = full[("unembed", 0)].terms, compacted[("unembed", 0)].terms
        assert a.keys() == b.keys() and all(torch.equal(a[e].coef, b[e].coef) for e in a)
    written = attention_growing_heads_and_dim()
    assert lookup_dims(split(written, {"vocab": 8, "d_model": 4, "heads": 2, "head_dim": 2})[0], optimizer) == set()
    assert lookup_dims(split(g, base)[0], MUON) == set()
    embed = next(op for op in g.ops if op.param is not None and op.param.name == "embed")
    squared = SimpleNamespace(param=embed.param, attrs={"parameter_map": ParameterMap(1.0, 2.0, torch.square)})
    assert program._permutes(embed) and not program._permutes(squared)
    with pytest.raises(ValueError, match="outside present_ids"):
        LimitModel(g, d, rules, optimizer, base, virtual=16, present_ids=torch.tensor([3, 7])).forward(tokens)
    with pytest.raises(ValueError, match="pass its ids as tokens"):
        models[1].forward(tokens, inputs={"tokens": torch.zeros(2, 2, 32)})


def test_a_keyed_stream_draws_a_shared_parameter_alike_whatever_precedes_it():
    """Common random numbers: a parameter's init is drawn from its own stream at the run's seed, so a model with an
    extra parameter traced before it draws it identically; another seed does not."""
    def graph(extra: bool) -> Graph:
        g = Graph()
        x, n = g.input("x", g.dim("in")), g.dim("hidden", width=1)
        h = g.act(g.linear(x, n, "W_in"), "tanh")
        if extra:
            h = g.add(h, g.linear(x, n, "E"), "plus")
        g.loss(g.linear(h, g.dim("out"), "W_out"))
        return g

    def draws(extra: bool, seed: int) -> dict:
        m = _model(graph(extra), ADAM, MLP_BASE)
        limit = LimitModel(m.graph, m.derivation, m.rules, ADAM, MLP_BASE, seed=seed)
        return {k: v.coef(v.lead) for k, v in limit.param_init.items() if k.startswith(("W_in", "W_out"))}
    plain, extra, other = draws(False, 0), draws(True, 0), draws(False, 1)
    assert plain.keys() == extra.keys() and plain
    assert all(torch.equal(plain[k], extra[k]) for k in plain)
    assert not any(torch.equal(plain[k], other[k]) for k in plain)


@pytest.mark.parametrize("law", [DataLaw(), DataLaw(targets=(1 / 8,) * 8)], ids=["undeclared", "explicit"])
def test_uniform_targets_with_class_constant_init_logits_refuse_every_group_saying_why(law):
    """The zero readout makes the init logits class-constant: under uniform targets the population gradient vanishes at
    init, so every group is refused for that reason at its first run; `executed` refuses too."""
    model = _model(mlp_zero_readout(), SGD, MLP_BASE)
    probe = {**PROBE, "data": law}
    found = first_steps(model, SGD, **probe, replicas=2)
    assert set(found) == {"W_in", "W_h1", "W_out"}
    for group in found.values():
        assert isinstance(group, Undetermined)
        assert "targets' law is uniform and the init logits are class-constant" in group.reason
        assert "skewed target law" in group.reason
    with pytest.raises(UnsupportedMeasurementError, match="init logits are class-constant"):
        executed(model, SGD, "W_out", **probe, seeds=range(2))


def test_uniform_targets_with_an_input_dependent_init_prediction_reach_the_executed_probe(monkeypatch):
    """A frozen linear path gives input-dependent init logits. The executed probe passes the uniform-target guard;
    the reduced limit refuses the sum because its class contractions require a plain readout."""
    g = Graph()
    x, out = g.input("x", g.dim("in")), g.dim("out")
    h = g.act(g.linear(x, g.dim("hidden", width=1), "W_in"), "tanh")
    g.loss(g.add(g.linear(h, out, "Z", zero_init=True), g.linear(x, out, "F"), "sum"))
    g.freeze("F")
    model = _model(g, SGD, MLP_BASE)
    found = first_steps(model, SGD, **PROBE, replicas=2)
    assert set(found) == {"W_in", "Z"}
    assert all("not a plain linear readout's output" in group.reason for group in found.values()), found

    def stop_at_pilot(change):
        raise LimitRefusal("reached the pilot")

    monkeypatch.setattr(kappa, "_pilot", stop_at_pilot)
    with pytest.raises(UnsupportedMeasurementError, match="reached the pilot"):
        executed(model, SGD, "Z", **{**PROBE, "data": DataLaw()}, seeds=range(2))


def test_the_first_order_gain_matches_the_step_constants_across_groups(monkeypatch):
    """E[a] is exact to first order in the step constants (`StepConstants.function_space` gain, at width ratio 64 where
    its finite-width terms are small): the groups' ratios agree within their standard errors. The MLP has no norm
    before its readout (the step constants read a norm's statistic at its mean, `NORM_STATISTIC_AT_MEAN`), so its
    hidden groups' b_perp is underived; a does not read b_perp (it adds to b only), so `_perp` is stubbed to 0 and
    only a is asserted."""
    monkeypatch.setattr(kappa, "_perp", lambda *args: 0.0)
    model = _model(mlp(sphere=False), SGD, MLP_BASE)
    found = first_steps(model, SGD, **PROBE, replicas=REPLICAS)
    constants = step_constants(_model(mlp(sphere=False), SGD, MLP_BASE, width=64.0), SGD, **PROBE)
    gain = {name: constants.function_space({name})["gain"] for name in found}
    known, missed = listed("kappa first-order gain"), {}
    for name in ("W_in", "W_h"):
        ratio = found[name].a / found["W_out"].a
        se = ratio * math.hypot(found[name].a_se / found[name].a, found["W_out"].a_se / found["W_out"].a)
        predicted = gain[name] / gain["W_out"]
        if not abs(ratio - predicted) <= Z * se:
            missed[name] = (ratio, predicted, se)
    assert missed.keys() <= known.keys(), missed
    assert known.keys() <= missed.keys(), ("closed gaps", known.keys() - missed.keys())


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_the_limit_kappa_bounds_the_executed_one_at_width_16(optimizer):
    """Positive control: the executed first step (`tp.kappa.executed`, held-out loss) at width ratio 16 lies within the
    limit's error bound plus Z of its own standard errors."""
    graph = mlp()
    for group in ("W_h", "W_out"):
        found = limit(graph, optimizer, MLP_BASE, group, REPLICAS)
        kappa, se = finite_kappa(graph, optimizer, MLP_BASE, 16.0, group, range(64))
        assert abs(kappa - found.kappa) - Z * se <= found.error, (group, kappa, se, found)


@pytest.mark.parametrize("base_std, eps", [({"W_out": 0.125}, DEFAULT_EPS), (None, 0.3)], ids=["base-std", "eps"])
def test_the_limit_runs_the_models_base_stds_and_the_optimizers_base_eps(base_std, eps):
    """W_h's kappa with the readout's base std halved (a ~ sigma, b ~ sigma^2: kappa halves) and at a base eps damping
    Adam's first step: the limit bounds the executed kappa at width ratio 16 under the same, and not the executed
    kappa of the default model (base gains, `DEFAULT_EPS`)."""
    graph = mlp()
    (found,) = first_steps(_model(graph, ADAM, MLP_BASE, base_std=base_std), ADAM, **PROBE, eps=eps,
                           replicas=REPLICAS, groups={"W_h"}).values()
    assert isinstance(found, FirstStep), found
    run = executed(_model(graph, ADAM, MLP_BASE, 16.0, base_std=base_std), ADAM, "W_h", **PROBE, eps=eps,
                   seeds=range(64))
    default = executed(_model(graph, ADAM, MLP_BASE, 16.0), ADAM, "W_h", **PROBE, seeds=range(64))
    assert abs(run.kappa - found.kappa) - Z * run.se <= found.error, (run, found)
    assert abs(default.kappa - found.kappa) - Z * default.se > found.error, (default, found)


def test_a_traced_constant_start_runs_at_its_base_value_and_is_refused_without_one():
    """A bias whose traced module init is a constant (`Param.init_law`): the model and the limit start it at the base
    value given (``base_std``) times its rule's scale; without one the model draws it, which is not the module's
    start, so every kappa is refused saying so."""
    g = Graph()
    g.init_laws["b"] = "const"
    h = g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W_in"), "tanh")
    g.loss(readout(g, g.act(g.bias(h, "b", zero_init=False), "tanh"), g.dim("out"), "W_out"))
    drawn = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2, groups={"W_in"})["W_in"]
    assert drawn == Undetermined("the limit does not run this model: b starts at its traced module's init, not the "
                                 "model's draw"), drawn
    model = _model(g, ADAM, MLP_BASE, base_std={"b": -0.5})
    start = -0.5 * model.rules["b"].init_std.value(model.shape.ratios)
    assert torch.equal(model.params["b__0"], torch.full_like(model.params["b__0"], start))
    rules = {name: rule if name == "W_in" else replace(rule, lr=None) for name, rule in model.rules.items()}
    gen = torch.Generator().manual_seed(0)
    batches = [kappa.probe(g, MLP_BASE, BATCH, SEQ, PROBE["data"], gen) for _ in range(2)]
    line = kappa._stepped(model, "W_in", rules, ADAM, DEFAULT_BETAS, DEFAULT_EPS, 4, 0, PROBE["data"], *batches)
    value = line.limit.params["b__0"].value
    assert torch.equal(value.coef(value.lead), torch.full_like(value.coef(value.lead), -0.5))


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_a_layer_norm_after_a_nonzero_mean_activation_matches_the_executed_first_step(optimizer):
    """sigmoid -> LayerNorm (eps 0.3) -> readout, whose closed-form first step over-states the readout's 2.7x (Adam) /
    7x (SGD): the limit's E[a] and kappa lie within their bounds of the executed ones at width ratio 16."""
    g = Graph()
    s = g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W_in"), "sigmoid", name="sg")
    g.loss(readout(g, g.norm(s, "ln", gain=False, kind="layer", eps=0.3), g.dim("out"), "W"))
    found = limit(g, optimizer, MLP_BASE, "W", REPLICAS)
    model = _model(g, optimizer, MLP_BASE, 16.0)
    run = executed(model, optimizer, "W", **PROBE, seeds=range(64))
    assert abs(run.a - found.a) <= Z * math.hypot(run.a_se, found.a_se), (run, found)
    assert abs(run.kappa - found.kappa) - Z * run.se <= found.error, (run, found)


def test_a_planted_lr_factor_scales_kappa_and_fails_the_conformance():
    """A constant factor 4 on W_h's lr rule (carried by an axis the graph does not scale) makes its step 4 times as
    long per unit constant: kappa x 4 (b ~ m^2, a ~ m); the executed model's kappa, under the true rules, is then far
    outside the planted limit's band."""
    graph = mlp()
    rules = parameterize(derive_for(graph, SGD), SGD)
    planted = {**rules, "W_h": replace(rules["W_h"], lr=rules["W_h"].lr + Mono.of(plant=1))}
    true = limit(graph, SGD, MLP_BASE, "W_h", REPLICAS)
    wrong = limit(graph, SGD, MLP_BASE, "W_h", REPLICAS, rules=planted, ratios={"plant": 4.0})
    ratio = wrong.kappa / true.kappa
    assert abs(ratio - 4) <= Z * ratio * math.hypot(wrong.se / wrong.kappa, true.se / true.kappa)
    kappa, se = finite_kappa(graph, SGD, MLP_BASE, 16.0, "W_h", range(64))
    assert abs(kappa - wrong.kappa) > Z * math.hypot(se, wrong.se)


def test_a_step_that_does_not_move_the_logits_at_leading_order_is_refused():
    """muP's zero-init readout: the hidden layers get no gradient at the first step, so their steps leave the logits."""
    found = first_steps(_model(mlp_zero_readout(), SGD, MLP_BASE), SGD, **PROBE, replicas=2, groups={"W_in", "W_h1"})
    assert found == dict.fromkeys(("W_in", "W_h1"), Undetermined(
        "its first step does not move the logits at leading order (a -> 0 in the limit)"))


def test_a_normaliser_of_a_vanishing_input_is_refused():
    """An RMS norm after a zero-initialised map: its input is exactly zero at init, so the loss along the map's step
    is eps-dominated (b ~ 1 / eps), not quadratic at any step the logits resolve."""
    g = Graph()
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "tanh")
    g.loss(g.linear(g.norm(g.linear(h, n, "Z", zero_init=True), "nz"), d_out, "W_out"))
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, groups={"Z"})
    assert refused(found["Z"]) == ("nz@0: its mean square is zero at init (its input is exactly zero): along a step its "
                                   "singularity in c sits at the eps scale, below what the logits resolve, and the step "
                                   "moves it")


def _constant_layer_norm(control: float | None, level: float = 1.0) -> Graph:
    """LayerNorm (eps 1e-12) of e + Z h, e one value ``level`` S x copied into every hidden entry and Z
    zero-initialised: its input is nonzero at init, its centred mean square zero; ``control`` adds that multiple of h,
    making the statistic control^2 Theta(1), and the readout then reads the LayerNorm through an eps-free norm (b_perp
    exactly 0); without it the LayerNorm's own refusal comes first, and a norm of its eps-dominated output would not
    be neutral."""
    g = Graph()
    x, n, one = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("one")
    h = g.act(g.linear(x, n, "W_in"), "tanh", name="h")
    e = g.reshape(g.expand(g.linear(x, one, "S"), (n, one), "copies", new=(0,)), (n,), "e")
    e = e if level == 1 else g.scale(e, Mono.of(), base_factor=level)
    inner = g.add(e, g.linear(h, n, "Z", zero_init=True), "ez")
    if control is not None:
        inner = g.add(inner, h if control == 1 else g.scale(h, Mono.of(), base_factor=control), "ezh")
    ln = g.norm(inner, "ln", gain=False, kind="layer", eps=1e-12)
    g.loss(g.linear(ln, g.dim("out"), "W") if control is None else readout(g, ln, g.dim("out"), "W"))
    return g


CONSTANT_BASE = {**MLP_BASE, "one": 1}
CONSTANT_PROBE = {**PROBE, "batch": 32}


def test_a_layer_norm_of_a_constant_refuses_a_step_moving_it():
    """The exploit: the statistic, not the raw input, is zero at init, so the loss along Z's step is smooth only below
    c ~ sqrt(eps / m): refused as a cancellation."""
    found = first_steps(_model(_constant_layer_norm(None), ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE,
                        replicas=REPLICAS, groups={"Z"})
    assert refused(found["Z"]).startswith("ln@0: its centred mean "
                                        "square is zero at init (a cancellation"), found["Z"]


def test_a_layer_norm_of_a_large_constant_refuses_a_step_moving_its_statistic():
    """The constant at 1e6: Z's step at c = 1 moves the centred input by ~10, ~1e-5 of its ~1e6 entries (above
    rounding's 1e-12), taking the centred mean square off 0: movement is read in the statistic, so refused."""
    found = first_steps(_model(_constant_layer_norm(None, 1e6), ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE,
                        replicas=2, groups={"Z"})
    assert refused(found["Z"]).startswith("ln@0: its centred mean "
                                        "square is zero at init (a cancellation"), found["Z"]
    assert found["Z"].reason.endswith("below what the logits resolve, and the step moves it"), found["Z"]


def test_a_step_shifting_a_large_near_constant_equally_is_not_refused_for_moving_it():
    """LayerNorm of 1e6 S x copied over the hidden entries (a cancellation), S also read by R: S's Adam eps is
    n^(1/2) (the copy sum read as coherent), so its step leaves r^0 unmoved; S has no growing dim, so its Adam step on
    particle-averaged gradient entries is refused before any forward (`_averaged`), not for moving the statistic; the
    shift's rounding is tested at `_reach` (`test_a_uniform_shift_of_a_large_row_is_rounding_not_movement`)."""
    g = Graph()
    x, n, one, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("one"), g.dim("out")
    s = g.linear(x, one, "S")
    e = g.scale(g.reshape(g.expand(s, (n, one), "copies", new=(0,)), (n,), "e"), Mono.of(), base_factor=1e6)
    g.loss(readout(g, g.add(g.linear(g.norm(e, "ln", gain=False, kind="layer", eps=1e-12), n, "W"),
                            g.linear(s, n, "R"), "sum"), out, "W_out"))
    found = first_steps(_model(g, ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE, replicas=2, groups={"S"})["S"]
    assert isinstance(found, Undetermined) and found.reason.startswith("a step not linear in the gradient on a "
                                                                       "parameter of no growing dim"), found


def test_a_layer_norm_of_a_constant_plus_a_live_input_matches_the_executed_first_step():
    """The exploit's control: with h added the statistic is Theta(1), and the executed kappa at width ratio 16 lies
    within the limit's bound plus Z of its own standard errors."""
    graph = _constant_layer_norm(1)
    (found,) = first_steps(_model(graph, ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE, replicas=REPLICAS,
                           groups={"Z"}).values()
    assert isinstance(found, FirstStep), found
    run = executed(_model(graph, ADAM, CONSTANT_BASE, 16.0), ADAM, "Z", **CONSTANT_PROBE, seeds=range(64))
    assert abs(run.kappa - found.kappa) - Z * run.se <= found.error, (run, found)


def test_a_stencil_inside_the_smooth_region_widens_the_step_error_by_its_remainder(monkeypatch):
    """The control with h scaled by 1e-3: Z's stencil reaches rho ~ 0.5 of the way to the normaliser's singularity
    (within `kappa.REACH`), and the step term in E[a]'s and E[b]'s bounds (`_bounded`, in that order) is each one's
    removed h^2 term times 3 / (3 - 4 q), q = rho^2 / (1 - rho^2)."""
    seen = []

    def spy(term, reach):
        seen.append((term, reach, step_bound(term, reach)))
        return seen[-1][2]
    step_bound = kappa._step_bound
    monkeypatch.setattr(kappa, "_step_bound", spy)
    found = first_steps(_model(_constant_layer_norm(1e-3), ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE, replicas=8,
                        groups={"Z"})["Z"]
    assert isinstance(found, FirstStep), found
    assert len(seen) == 2, seen
    for term, reach, bound in seen:
        q = reach ** 2 / (1 - reach ** 2)
        assert reach == found.reach and 0.3 < reach <= kappa.REACH, found
        assert math.isclose(bound, 3 * term / (3 - 4 * q)) and bound > 1.2 * term
    assert found.a_error >= seen[0][2] and found.b_error >= seen[1][2]


STENCIL = 1e-2      # `executed`'s stencil scale beside a singularity the piloted one reaches (rho ~ 0.7 and ~ 5 below)


@pytest.mark.parametrize("control", [6e-4, 1e-4])
def test_a_stencil_reaching_past_its_bound_runs_at_a_smaller_step_and_bounds_the_executed_kappa(control, monkeypatch):
    """The control with h scaled by 6e-4 and 1e-4: the piloted stencil reaches rho ~ 0.7 (past rho^2 = 3/7, where the
    removed h^2 term stops bounding the remainder) and past the singularity sqrt((s + eps) / m) itself; rho is linear
    in c, so each replica halves its step under `kappa.REACH`, and the limit's kappa bounds the executed one at width
    ratio 16, its own stencil scaled by `STENCIL` to stay inside the finite model's smooth region."""
    found = first_steps(_model(_constant_layer_norm(control), ADAM, CONSTANT_BASE), ADAM, **CONSTANT_PROBE,
                        replicas=REPLICAS, groups={"Z"})["Z"]
    assert isinstance(found, FirstStep) and kappa.REACH / 2 < found.reach <= kappa.REACH, found
    monkeypatch.setattr(kappa, "MOVE", kappa.MOVE * STENCIL)
    run = executed(_model(_constant_layer_norm(control), ADAM, CONSTANT_BASE, 16.0), ADAM, "Z", **CONSTANT_PROBE,
                   seeds=range(64))
    assert abs(run.kappa - found.kappa) - Z * run.se <= found.error, (run, found)


def refused(found) -> str:
    """The refusals a group's stepped logits read (`kappa.REFUSES`), or "" where it is not refused for them."""
    return found.reason.partition(kappa.REFUSES)[2] if isinstance(found, Undetermined) else ""


def _not_crossing(found) -> bool:
    """Determined, or refused only by the estimate (too few replicas here, or a sign-like step on particle
    averages), not for a crossed backward."""
    return isinstance(found, FirstStep) or found.reason.startswith(("kappa ", "no quadratic optimum",
                                                                     "a step not linear in the gradient"))


def _delta_readout(eps: float = 1e-12) -> Graph:
    """Token embedding -> per-head delta rule (l2-normalised q, k) -> RMS norm over dv (``eps``) -> readout."""
    g = Graph()
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    h = g.linear(g.input("x", g.dim("in")), g.dim("d", width=1), "W_in")
    q, k = (g.norm(g.linear(h, (heads, dk), f"W_{n}"), n, gain=False, over=(dk,), kind="l2") for n in "qk")
    o = g.norm(g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), None, None, "o"), "on", gain=False, over=(dv,),
               eps=eps)
    g.loss(readout(g, g.reshape(o, (g.dim("hv", width=1),), "merge"), g.dim("out"), "W_out"))
    return g


DELTA_BASE = {"in": 8, "d": 16, "heads": 4, "dk": 8, "dv": 8, "hv": 32, "out": 8}


def test_a_group_whose_gradient_crosses_a_delta_rules_output_norm_off_its_radial_inputs_is_refused():
    """The delta rule's output vanishes with order t + 1 at position t: its per-head RMS norm at eps 0 (eps-free) has a
    backward reading E ||o||^-2 there, which the particles do not sample. Along v a change moves o by O(|o|)
    (`DeltaRule.radial_inputs`), so W_v's gradient is not refused; q, k and what feeds them are, naming the input; the
    readout is not. 16 particles per unit: at 8 the particle bound's smallest count (half of it) saturates W_q's, W_k's
    and W_v's Gaussian bases (`program.SATURATED`), refusals that would precede W_in's asserted one."""
    found = first_steps(_model(_delta_readout(0.0), ADAM, DELTA_BASE), ADAM, **PROBE, replicas=2, virtual=16)
    for name, via in (("W_in", "q"), ("W_q", "q"), ("W_k", "k")):
        why = refused(found[name])
        assert why.startswith("on@0: its input o: it vanishes with order 1: the gradient through it (via ") \
            and f"(via {via})" in why, (name, why)
    assert _not_crossing(found["W_v"]) and _not_crossing(found["W_out"]), (found["W_v"], found["W_out"])


def test_the_radial_value_path_matches_the_executed_step_and_the_refused_query_path_is_eps_dominated():
    """Positive control: W_v's limit kappa bounds the executed one at width ratios 1 and 4, which does not move with
    the norm's eps (1e-12, 1e-3). Negative control: W_q's executed kappa, refused in the limit, scatters over 10 times
    as widely at eps 1e-12 as at 1e-3 (its b reads the eps-scale rows: 1250 +- 1180 against 13 +- 52)."""
    found = limit(_delta_readout(), ADAM, DELTA_BASE, "W_v", 16)
    for width in (1.0, 4.0):
        runs = [executed(_model(_delta_readout(eps), ADAM, DELTA_BASE, width), ADAM, "W_v", **PROBE, seeds=range(64))
                for eps in (1e-12, 1e-3)]
        for run in runs:
            assert abs(run.kappa - found.kappa) - Z * run.se <= found.error, (width, run, found)
        assert abs(runs[0].kappa - runs[1].kappa) <= Z * math.hypot(runs[0].se, runs[1].se), (width, runs)
    tail, smooth = (executed(_model(_delta_readout(eps), ADAM, DELTA_BASE), ADAM, "W_q", **PROBE, seeds=range(64))
                    for eps in (1e-12, 1e-3))
    assert tail.se > 10 * smooth.se, (tail, smooth)


def test_under_a_step_linear_in_the_gradient_the_value_path_is_refused_too():
    """SGD's b reads the gradient through the eps-free norm twice: the threshold doubles to 8 = min(dk, dv), past which
    the delta rule's positions have no derived order, so W_v's gradient is refused as well."""
    found = first_steps(_model(_delta_readout(0.0), SGD, DELTA_BASE), SGD, **PROBE, replicas=2, virtual=8,
                        groups={"W_v"})
    why = refused(found["W_v"])
    assert why.startswith("on@0: its input o: it vanishes with order 1: the gradient through it reads"), why
    assert "at order 8 or below" in why


def test_sampled_rows_below_eps_are_draws_at_order_0_and_tail_draws_above_it():
    """Rows over 16 particles (axis 1) of an RMS statistic over 4 features, one slice with one particle below eps and
    one with two: at order 0 neither is marked (eps is in the limit, a sub-eps particle a draw of its law); at order
    r^1 the one is a tail draw and the two read a sub-population at eps (negative control, marked on those rows);
    without particles every row below eps is (negative control, on each of a row's 4 entries)."""
    op = _over_rows({"norm_kind": "rms"})
    a = torch.ones(2, 16, 4, dtype=torch.float64)
    a[0, 3] = 1e-5
    a[1, 5:7] = 1e-5
    assert _degenerate(op, Series.of(a), a.shape, 1.0, 0, 1e-6, None, (1,)) is None
    found = _degenerate(op, Series.of(a, Fraction(1, 2)), a.shape, 1.0, 0, 1e-6, None, (1,))
    assert found[1] and found[2][0].sum() == 0 and found[2][1].sum() == 2 * 4
    assert _degenerate(op, Series.of(a), a.shape, 1.0, 0, 1e-6, None)[2].sum() == 3 * 4


SUB_EPS = 1e-2     # P(mean(o_0^2) <= eps) ~ 0.13 at the delta readout's first position (executed, 4000 rows)


@pytest.mark.parametrize("virtual", [2, 8, 32])
def test_a_step_moving_sub_eps_particles_at_order_0_is_not_refused_for_them(virtual):
    """The delta readout at eps `SUB_EPS`: ~13% of the first position's heads sit below eps, so a slice of 4 V heads
    has two or more of them with probability -> 1 in V; at order 0 they are draws of the eps-regularised law, so
    W_v's radial step is not refused for moving them."""
    found = first_steps(_model(_delta_readout(SUB_EPS), ADAM, DELTA_BASE), ADAM, **PROBE, replicas=2, virtual=virtual,
                        groups={"W_v"})["W_v"]
    assert _not_crossing(found), found


def test_the_value_path_over_sub_eps_particles_matches_the_executed_step():
    """At eps `SUB_EPS` (order 0: the limit keeps it) W_v's limit kappa is determined under `FIXED_EPS_PARTICLES`, passes
    the doubling screen and bounds the executed one at width ratios 1 and 4. W_q is no longer refused by the tail guard,
    nor for its stencil's reach (halved under `kappa.REACH`), but its kappa stays undetermined by its own bound (error
    153 against kappa 13 at 16 replicas, executed 8.1 +- 2.9 at width ratio 16)."""
    found = limit(_delta_readout(SUB_EPS), ADAM, DELTA_BASE, "W_v", 16)
    assert FIXED_EPS_PARTICLES in found.stated and found.doubling <= 1, found
    for width in (1.0, 4.0):
        run = executed(_model(_delta_readout(SUB_EPS), ADAM, DELTA_BASE, width), ADAM, "W_v", **PROBE, seeds=range(64))
        assert abs(run.kappa - found.kappa) - Z * run.se <= found.error, (width, run, found)
    query = first_steps(_model(_delta_readout(SUB_EPS), ADAM, DELTA_BASE), ADAM, **PROBE, replicas=2, virtual=16,
                        groups={"W_q"})["W_q"]
    assert not isinstance(query, FirstStep) and "E ||x||^-2" not in query.reason, query


def test_the_fixed_eps_premise_is_stated_only_of_a_group_whose_step_moves_the_normalisers_input():
    """The delta readout at eps `SUB_EPS`: W_v's step moves the output norm's input, so its kappa rests on
    `FIXED_EPS_PARTICLES` and is screened; the readout's a and b read no derivative of that norm (its step leaves the
    norm's input), so its kappa states no such premise and runs no screen."""
    found = first_steps(_model(_delta_readout(SUB_EPS), ADAM, DELTA_BASE), ADAM, **PROBE, replicas=8, virtual=16,
                        groups={"W_v", "W_out"})
    through, after = (getattr(found[name], "estimate", found[name]) for name in ("W_v", "W_out"))
    assert FIXED_EPS_PARTICLES in through.stated and through.doubling is not None, through
    assert FIXED_EPS_PARTICLES not in after.stated and after.doubling is None, after


def _doubling_replicas(draw, trials: int, nested: bool, rng, bias: float = 0.0, spread: float = 0.0) -> torch.Tensor:
    """``trials`` sets of `kappa.REPLICAS` replicas laid out as `FirstStep.replicas` (a, b at h and h / 2 equal, per
    V/2, V, 2V): per replica and quantity a data draw shared across the widths, plus its particle scale
    exp(``spread`` N(0, 1)) times the mean of ``draw``'s particles (32, 64, 128 of them: nested, or drawn afresh per
    width) and a particle bias ``bias`` c / n, c standard normal (`KAPPA_PARTICLE_BIAS`'s series varying with the
    data)."""
    shape, sizes = (trials, kappa.REPLICAS, 2), (32, 64, 128)
    data, c, scale = rng.standard_normal(shape), rng.standard_normal(shape), np.exp(spread * rng.standard_normal(shape))
    z = draw(rng, (*shape, 128))
    means = [z[..., :n].mean(-1) if nested else draw(rng, (*shape, n)).mean(-1) for n in sizes]
    widths = [data + scale * m + bias * c / n for m, n in zip(means, sizes)]
    return torch.from_numpy(np.stack([np.stack([w[..., j] for j in (0, 1, 0, 1)], -1) for w in widths], -2)
                            ).flatten(-2)


def _eps_free_order_1(rng, shape):
    """1 / u^2, u = q . k of independent unit vectors in R^8 (2 Beta(7/2, 7/2) - 1, a density at 0): an eps-free
    order-1 normaliser's E ||x||^-2, infinite."""
    return (rng.beta(3.5, 3.5, shape) * 2 - 1) ** -2


@pytest.mark.parametrize("nested", [True, False], ids=["nested", "fresh"])
def test_the_particle_doubling_detector_is_calibrated_and_fires_on_eps_free_tails(nested):
    """`kappa._doubling` on 2000 null sets each (Gaussian particles; alone, with a dominant particle bias, with
    replica scales spread by a factor e) fires at most at its nominal rate (two-sided `TAIL` on a and b: 0.54%, plus
    3 binomial sds); on 400 sets of an eps-free order-1 tail it fires on at least 20% (observed ~29% nested, ~33%
    fresh)."""
    rng = np.random.default_rng(1)
    nominal = 4 * kappa.TAIL
    for null in ({}, {"bias": 30.0}, {"spread": 1.0}):
        x = _doubling_replicas(lambda r, shape: r.standard_normal(shape), 2000, nested, rng, **null)
        rate = sum(kappa._doubling(r) > 1 for r in x) / len(x)
        assert rate <= nominal + 3 * math.sqrt(nominal / len(x)), (null, rate)
    x = _doubling_replicas(_eps_free_order_1, 400, nested, rng)
    assert sum(kappa._doubling(r) > 1 for r in x) / len(x) >= 0.2


@pytest.mark.parametrize("decay, beta, erase, threshold, radial", [
    ("head", True, True, 4, {"v", "decay", "beta"}),
    ("channel", True, True, 4, {"v", "beta"}),
    ("head", True, False, 4, {"v", "decay", "beta"}),
    ("head", True, True, 8, set()),
], ids=["head-decay", "channel-decay", "no-erase", "threshold-at-dv"])
def test_the_delta_rules_radial_inputs(decay, beta, erase, threshold, radial):
    """v, a per-head decay and beta (erasing or not) scale o_t's coefficients on the degenerate positions
    t < threshold; a per-channel decay does not; nothing once the threshold reaches min(dk, dv) = 8, where those
    positions' orders are not derived."""
    g = Graph()
    heads, dk, dv = g.dim("heads", width=1), g.dim("dk"), g.dim("dv")
    h = g.linear(g.input("x", g.dim("in")), g.dim("d", width=1), "W_in")
    q, k, v = (g.linear(h, (heads, d), f"W_{n}") for n, d in (("q", dk), ("k", dk), ("v", dv)))
    rates = g.act(g.linear(h, (heads, dk) if decay == "channel" else (heads,), "W_a"), "sigmoid", name="a")
    b = g.act(g.linear(h, (heads,), "W_b"), "sigmoid", name="b") if beta else None
    o = g.delta_rule(q, k, v, rates, b, "o", erase=erase)
    op = o.producer
    orders = SimpleNamespace(numel=lambda dims: {"dk": 8, "dv": 8}[dims[0].name])
    slots = op.attrs["slots"]
    assert {slots[i] for i in of(op).radial_inputs(op, orders, threshold)} == radial


def test_in_a_repeated_block_a_parameter_after_the_refused_norm_is_refused_too():
    """Two layers of one block: W_m sits after the delta rule's output norm in its layer, but feeds the next layer's
    copy of it through the stream, so its gradient crosses it; the readout after the blocks does not. 16 particles per
    unit, as `test_a_group_whose_gradient_crosses_a_delta_rules_output_norm_off_its_radial_inputs_is_refused`."""
    g = Graph()
    heads, dk, dv, d = g.dim("heads", width=1), g.dim("dk"), g.dim("dv"), g.dim("d", width=1)
    h = g.stream(g.linear(g.input("x", g.dim("in"), encoding="dense"), d, "W_in"), "stream", depth=Mono.of(depth=1))
    q, k = (g.norm(g.linear(h, (heads, dk), f"W_{n}"), n, gain=False, over=(dk,), kind="l2") for n in "qk")
    o = g.norm(g.delta_rule(q, k, g.linear(h, (heads, dv), "W_v"), None, None, "o"), "on", gain=False, over=(dv,),
               eps=0.0)
    h = g.residual(h, g.linear(g.reshape(o, (g.dim("hv", width=1),), "merge"), d, "W_m"), "res",
                   scale=Mono.of(depth=-1))
    g.loss(readout(g, h, g.dim("out"), "W_out"))
    base = {"in": 8, "d": 16, "heads": 4, "dk": 8, "dv": 8, "hv": 32, "out": 8}
    derivation = derive_for(g, ADAM)
    model = GraphModel(g, derivation, parameterize(derivation, ADAM), Shape(base, _ratios_of({"width": 1.0}),
                                                                             {"stream": 2}))
    found = first_steps(model, ADAM, **PROBE, replicas=2, virtual=16, groups={"W_m", "W_out"})
    assert "the gradient through it " in refused(found["W_m"]) and "E ||x||^-2" in refused(found["W_m"]), found["W_m"]
    assert _not_crossing(found["W_out"]), found["W_out"]


def test_a_width_coordinate_on_a_kink_at_init_is_refused_and_a_relu_hidden_layer_is_not():
    """hardswish(3 + Z h), Z zero-initialised: every width coordinate sits on the kink at 3 (an atom of their law, which
    averaging does not smooth: b ~ 1 / h), so Z's step is refused; a relu MLP's hidden kinks are averaged."""
    g = Graph()
    x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(x, n, "W_in"), "tanh", name="h")
    y = g.act(g.offset(g.linear(h, n, "Z", zero_init=True), "z3", value=3.0), "hardswish", name="y")
    g.loss(readout(g, g.add(g.linear(y, n, "W"), g.linear(h, n, "W_h"), "sum"), out, "W_out"))
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2, groups={"Z"})
    assert found["Z"].reason.startswith("no admissible step: at c = "), found["Z"]
    assert "the smooth region of y@0 (reach inf)" in found["Z"].reason, found["Z"]
    relu = Graph()
    d_in, n, d_out = relu.dim("in"), relu.dim("hidden", width=1), relu.dim("out")
    h = relu.act(relu.linear(relu.input("x", d_in), n, "W_in"), "relu", name="h0")
    relu.loss(readout(relu, relu.act(relu.linear(h, n, "W_h"), "relu", name="h1"), d_out, "W_out"))
    found = first_steps(_model(relu, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2, groups={"W_in", "W_h"})
    assert all(_not_crossing(f) for f in found.values()), found


def test_a_top_k_selection_the_step_moves_is_refused_and_a_step_leaving_the_scores_is_not():
    """Top-2 of 4 sigmoid(A h) scores per token routing V x into the readout's input: A's step makes the selector's noise
    untracked (`select.UNTRACKED`: a stepped weight's sampled moments), so the selection along it is refused; V's step
    leaves the scores."""
    g = Graph()
    x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
    experts, top = g.dim("experts", base_size=4), g.dim("topk", base_size=2)
    h = g.act(g.linear(x, n, "W_in"), "tanh")
    scores = g.act(g.linear(h, experts, "A"), "sigmoid", name="s")
    routed = g.route(scores, g.linear(x, (experts, n), "V"), experts, top, "routed")
    routed = g.scale(routed, Mono.of(), base_factor=0.01)
    g.loss(readout(g, g.add(h, routed, "sum"), out, "W_out"))
    found = first_steps(_model(g, ADAM, {**MLP_BASE, "experts": 4, "topk": 2}), ADAM, **CONSTANT_PROBE, replicas=2,
                        groups={"A", "V"})
    assert refused(found["A"]).startswith(f"routed: {UNTRACKED} A__0 (updated)"), found["A"]
    assert _not_crossing(found["V"]), found["V"]


def _tanh_norm(kind: str, eps: float, factor: float = 1.0, clamp: bool = False) -> Graph:
    """A ``kind`` norm (eps ``eps``) over the hidden features of ``factor`` tanh(W_in x), read by W."""
    g = Graph()
    h = g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W_in"), "tanh")
    h = h if factor == 1 else g.scale(h, Mono.of(), base_factor=factor)
    g.loss(readout(g, g.norm(h, "n", gain=False, kind=kind, eps=eps, clamp=clamp), g.dim("out"), "W"))
    return g


def test_an_rms_norm_whose_statistic_sits_below_eps_refuses_a_step_moving_it():
    """tanh's mean square (below 1) against eps 10: nonzero but eps-dominated at init, so W_in's step is refused."""
    found = first_steps(_model(_tanh_norm("rms", 10.0), ADAM, MLP_BASE), ADAM, **PROBE, replicas=2,
                        groups={"W_in"})
    assert refused(found["W_in"]).startswith("n@0: its mean square is "
                                           "eps-dominated at init (order r^0"), found["W_in"]
    assert found["W_in"].reason.endswith("the loss along a step is eps-dominated, and the step moves it"), found["W_in"]


@pytest.mark.parametrize("eps, clamp, what", [(1e-12, False, "sum of squares"), (1e-7, True, "norm")],
                         ids=["l2", "clamp"])
def test_an_l2_norm_eps_dominated_at_the_base_shape_refuses_even_a_group_not_moving_it(eps, clamp, what):
    """1e-10 tanh's sum of squares over the growing hidden features (~1e-19 at the base shape) against eps 1e-12 (a
    clamp's eps^2 1e-14): the limit drops eps (the sum grows like r), the base shape's output is set by it, so even
    the readout, whose step leaves the norm's input, is refused."""
    found = first_steps(_model(_tanh_norm("l2", eps, 1e-10, clamp), ADAM, MLP_BASE), ADAM, **PROBE, replicas=2,
                        groups={"W"})
    assert refused(found["W"]).startswith(f"n@0: its {what} is eps-dominated at init (order r^1, "
                                        "smallest value at the base shape "), found["W"]
    assert found["W"].reason.endswith("which the limit (where the statistic outgrows eps) does not describe"), found


def test_an_l2_norm_with_a_zero_row_no_step_moves_refuses_no_group_for_it():
    """An l2 norm over the growing hidden features of rope(h) - h, exactly zero at position 0 for every step: its
    statistic is zero there at init and its order is r^1, but it is not eps-dominated, so no group is refused for it:
    W and W_h leave the norm's input, and W_in moves only the other rows."""
    g = Graph()
    x, n, out = g.input("x", g.dim("in")), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(x, n, "W_in"), "tanh", name="h")
    d = g.add(g.rope(h, "r", over=n), g.scale(h, Mono.of(), base_factor=-1.0), "d")
    g.loss(readout(g, g.add(g.linear(g.norm(d, "n", gain=False, kind="l2"), n, "W"), g.linear(h, n, "W_h"), "sum"),
                   out, "W_out"))
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2)
    assert all(_not_crossing(f) for f in found.values()), found


def test_a_clamped_l2_norm_above_its_clamp_at_the_base_shape_is_not_refused_for_eps():
    """The clamp at eps 1e-12 (eps^2 1e-24, below the ~1e-19 sum): the limit's dropped eps is negligible already."""
    found = first_steps(_model(_tanh_norm("l2", 1e-12, 1e-10, True), ADAM, MLP_BASE), ADAM, **PROBE, replicas=2,
                        groups={"W"})
    assert _not_crossing(found["W"]), found["W"]


def _over_rows(attrs: dict) -> SimpleNamespace:
    """A stand-in norm op with ``attrs``, its statistic over the trailing dim."""
    return SimpleNamespace(attrs={**attrs, "over": Reduction((Dim("d", Mono.of()),))})


def test_a_uniform_shift_of_a_large_row_is_rounding_not_movement(monkeypatch):
    """A LayerNorm row of entries ~1e6 across binades, shifted equally by 0.3: the centred change is float64 rounding
    (~1e-11, within `MOVED_TOL` of the row's largest entry) and reaches 0; with no tolerance the rounding reads as
    movement; a non-uniform change of 1e-3 is movement."""
    x0 = Series.of(torch.tensor([[1e6 + 0.1, -1e6 + 0.7, 5e5 + 1.3, 2e6 - 0.37]], dtype=torch.float64))
    layer = _over_rows({"norm_kind": "layer"})
    shifted = Series.of(x0.coef(0) + 0.3)
    assert not _reach(layer, shifted, x0, (1, 4), 1.0, 0, 1e-12).any()
    moved = Series.of(x0.coef(0) + torch.tensor([[1e-3, 0.0, -1e-3, 0.0]], dtype=torch.float64))
    assert _reach(layer, moved, x0, (1, 4), 1.0, 0, 1e-12).gt(0).all()
    monkeypatch.setattr(norm_module, "MOVED_TOL", 0.0)
    assert _reach(layer, shifted, x0, (1, 4), 1.0, 0, 1e-12).gt(0).any()


def test_the_reach_is_the_distance_ratio_to_the_nearest_singularity():
    """Rows x0 of norms 5 and 2, a change of norm 0.5 on each, eps 1, per row: a clamp's rho = |dx| / (|x0| - eps),
    0.5 / 4 and 0.5 / 1; an l2 norm's sqrt(s(dx) / (s(x0) + eps)), sqrt(0.25 / 26) and sqrt(0.25 / 5); no change
    reaches 0."""
    x0 = Series.of(torch.tensor([[3.0, 4.0], [0.0, 2.0]], dtype=torch.float64))
    x = Series.of(x0.coef(0) + torch.tensor([[0.3, 0.4], [0.0, 0.5]], dtype=torch.float64))
    clamp, l2 = (_over_rows({"norm_kind": "l2", "clamp": c}) for c in (True, False))
    assert torch.allclose(_reach(clamp, x, x0, (2, 2), 1.0, 0, 1.0),
                          torch.tensor([[0.125] * 2, [0.5] * 2], dtype=torch.float64))
    assert torch.allclose(_reach(l2, x, x0, (2, 2), 1.0, 0, 1.0),
                          torch.tensor([[0.25 / 26] * 2, [0.25 / 5] * 2], dtype=torch.float64).sqrt())
    assert not _reach(clamp, x0, x0, (2, 2), 1.0, 0, 1.0).any()


def test_a_zero_row_does_not_hide_an_eps_dominated_one():
    """RMS rows over 4 entries at eps 1e-2: one exactly zero (a cancellation), one of mean square 1e-8
    (eps-dominated), one O(1): both degenerate rows are marked, the O(1) one is not."""
    x = Series.of(torch.tensor([[0.0] * 4, [1e-4] * 4, [1.0, -1.0, 2.0, 0.5]], dtype=torch.float64))
    why, dominated, rows = _degenerate(_over_rows({"norm_kind": "rms"}), x, (3, 4), 1.0, 0, 1e-2, None)
    assert "a cancellation" in why and "eps-dominated" in why and dominated, why
    assert rows.tolist() == [[True] * 4, [True] * 4, [False] * 4]


def _growing(*names: str) -> SimpleNamespace:
    """A stand-in `LimitModel` carrying `crossing_reach`: the dims named grow."""
    model = SimpleNamespace(layout=SimpleNamespace(grows=lambda d: d.name in names))
    model.crossing_reach = lambda *args, **kwargs: LimitModel.crossing_reach(model, *args, **kwargs)
    return model


def test_a_kink_on_fixed_dims_reads_its_reach_under_the_ops_output():
    """The stencil gate reads the activation's reach on a fixed-size row, linear in c: past abs's kink at c = 2 (which
    `_replica` halves under `kappa.REACH`), a quarter of the way at 0.25, and 0 for a step leaving the row fixed (as a
    readout step does)."""
    g = Graph()
    d = g.dim("d")
    op = g.act(g.input("x", d, encoding="dense"), "abs", name="k").producer
    init = Series.of(torch.tensor([1.0, -2.0], dtype=torch.float64))
    model = _growing()
    model.at_init = False
    model.init_input = lambda *_: init
    model.smooth_reach = {}
    model._degenerate = {}
    model.record_reach = lambda name, reach: LimitModel.record_reach(model, name, reach)
    model.fn = lambda _: torch.abs
    model.act_axes = lambda _: (d,)
    model.smooth = lambda fn, op, x, axes, name: fn(x.value.coef(0))

    def forward(c):
        value = Series.of((1 - c) * init.coef(0))
        x = SimpleNamespace(axes=(d,), shape=(2,), value=value)
        return of(op).limit(op, model, [x], 0, "k@0")

    line = SimpleNamespace(limit=model, forward=forward)
    assert kappa._admissible(line, 2.0)[1] == {"k": 2.0} and kappa._admissible(line, 0.25)[1] == {"k": 0.25}
    unchanged = SimpleNamespace(limit=model, forward=lambda _: forward(0))
    logits, reach = kappa._admissible(unchanged, 2.0)
    assert torch.equal(logits, init.coef(0).abs()) and reach == {"k": 0.0}


def test_a_crossing_entry_is_averaged_only_where_its_deciding_order_varies_along_a_growing_dim():
    """Rows over a fixed axis, columns a growing dim: row 0's leading gap is constant along it, row 1's varies; a
    subleading term varies on both. Row 0 keeps its finite rho, row 1 is averaged to 0."""
    hidden = Graph().dim("hidden", width=1)
    lead0 = torch.tensor([[2.0, 2.0, 2.0], [1.0, 2.0, 3.0]], dtype=torch.float64)
    sub = torch.tensor([[0.1, 0.2, 0.3], [0.3, 0.2, 0.1]], dtype=torch.float64)
    gap0 = Series({Fraction(0): Term(lead0, {}), Fraction(-1, 2): Term(sub, {})})
    gap = Series({Fraction(0): Term(lead0 - 0.5, {}), Fraction(-1, 2): Term(sub, {})})
    reach = _growing("hidden").crossing_reach(("row", hidden), (2, 3), gap0, gap)
    assert reach.tolist() == [[0.25, 0.25, 0.25], [0.0, 0.0, 0.0]]


def test_the_ratio_bias_is_the_ratio_of_means_second_order_bias():
    """Independent a, b ~ N(1, 0.2^2) over R = 8 replicas: E[b-bar / a-bar] - 1 ~ Var a / R = 0.005; the mean of
    `_delta`'s second-order bias of b / a over 20000 replica sets matches the mean of the realised b-bar / a-bar - 1
    within z standard errors plus the third-order term."""
    gen = torch.Generator().manual_seed(0)
    a, b = (1 + 0.2 * torch.randn(20000, 8, generator=gen, dtype=torch.float64) for _ in range(2))
    realised = b.mean(1) / a.mean(1) - 1
    estimated = torch.tensor([kappa._delta(lambda m: m[1] / m[0], torch.stack((x, y), 1))[2] for x, y in zip(a, b)])
    tolerance = Z * realised.std().item() / math.sqrt(len(realised)) + 3 * (0.04 / 8) ** 2
    assert abs(realised.mean().item() - estimated.mean().item()) <= tolerance
    assert abs(estimated.mean().item() - 0.005) <= 0.001


def test_the_particle_bias_from_three_widths_is_exact_to_second_order_and_bounded():
    """kappa_V = 2 + 3 / V + 5 / V^2 exactly (no noise) at V = 4, 8, 16: `_particle` gives the 2V value's bias
    3 / 16 + 5 / 256 exactly and bounds it by the c2 term 5 / 256 more; with a third-order term 400 / V^3 (twenty times
    the second's at 2V: outside the premise, negative control) its estimate misses by over 1.1 times that remainder
    (the remainder grows with the cubic too, so the miss is never large)."""
    def at(m, i, cubic=0.0):
        v = 4 * 2 ** i
        return 2 + 3 / v + 5 / v ** 2 + cubic / v ** 3 + 0 * m.sum()
    y = torch.zeros(4, 1, dtype=torch.float64)
    bias, bound = kappa._particle(y, at, 3.0)
    assert bias == pytest.approx(3 / 16 + 5 / 256) and bound - abs(bias) == pytest.approx(5 / 256)
    bias, bound = kappa._particle(y, lambda m, i: at(m, i, 400.0), 3.0)
    assert abs(bias - (3 / 16 + 5 / 256 + 400 / 16 ** 3)) > 1.1 * (bound - abs(bias))


def test_a_nonlinear_step_on_particle_averaged_gradient_entries_is_refused():
    """A gain over a fixed dim read through a growing hidden layer: each of its gradient entries is a particle average,
    whose sign has a V^-1/2 bias. Flagged and refused under Adam (before any run), not under SGD (linear) nor for
    W_in (a growing dim), nor where no growing dim lies on its way to the loss (its entries not averaged)."""
    def graph(width: int) -> Graph:
        g = Graph()
        d_in = g.dim("in")
        hidden = g.dim("hidden", width=width)
        h = g.act(g.linear(g.gain(g.input("x", d_in), "A", (d_in,)), hidden, "W_in"), "tanh")
        g.loss(readout(g, h, g.dim("out"), "W_out"))
        return g
    g = graph(1)
    assert kappa._averaged(_model(g, ADAM, MLP_BASE), "A", ADAM)
    assert not kappa._averaged(_model(g, SGD, MLP_BASE), "A", SGD)
    assert not kappa._averaged(_model(g, ADAM, MLP_BASE), "W_in", ADAM)
    assert not kappa._averaged(_model(graph(0), ADAM, MLP_BASE), "A", ADAM)
    found = first_steps(_model(g, ADAM, MLP_BASE), ADAM, **PROBE, replicas=2, virtual=4, groups={"A"})["A"]
    assert "particle averages" in found.reason, found


def test_leave_one_out_controls_keep_the_mean_unbiased_and_cut_its_variance():
    """x = 2 + 3 c + noise (sd 1), c of mean exactly 0 and sd 1, R = 16, 4000 replica sets: the adjusted mean is
    unbiased (within z standard errors of 2) and its variance near the noise's (1 / R, not 10 / R); a control
    uncorrelated with x (negative control) inflates the variance by at most the leave-one-out fit's p / (R - p - 2)."""
    gen = torch.Generator().manual_seed(0)
    c, noise = (torch.randn(4000, 16, 1, generator=gen, dtype=torch.float64) for _ in range(2))
    x = 2 + 3 * c + noise
    adjusted = torch.stack([kappa._adjusted(xs, cs).mean() for xs, cs in zip(x, c)])
    raw = x.mean((1, 2))
    assert abs(adjusted.mean().item() - 2) <= Z * adjusted.std().item() / math.sqrt(len(adjusted))
    assert adjusted.var().item() <= 1.25 / 16 < raw.var().item() / 4
    unrelated = torch.stack([kappa._adjusted(xs, cs).mean() for xs, cs in zip(noise, c)])
    assert unrelated.var().item() <= noise.mean((1, 2)).var().item() * (1 + 1 / 13) * 1.1


def test_the_held_out_loss_integrates_its_target_exactly():
    """`validate.expected_loss` is the target law's mixture of `mean_loss` over every constant target, for a class
    loss, and the uniform mixture over the visible keys for a pairwise one."""
    gen = torch.Generator().manual_seed(0)
    g = mlp()
    logits = [torch.randn(3, 4, 8, generator=gen, dtype=torch.float64)]
    law = torch.softmax(torch.randn(5, generator=gen, dtype=torch.float64), 0)
    mixture = sum(p * mean_loss(g, logits, torch.full((3, 4), k), 3) for k, p in enumerate(law))
    assert torch.allclose(expected_loss(g, logits, law, 3), mixture)
    scores = Graph()
    pair = scores.input("s", scores.dim("keys"), encoding="dense")
    scores.loss(pair)
    y = torch.randn(2, 3, 4, generator=gen, dtype=torch.float64).unsqueeze(-1)
    y[0, 1, 2] = -math.inf
    rows = y.squeeze(-1).reshape(-1, 4)
    visible = [torch.isfinite(r) for r in rows]
    exact = sum(-(torch.log_softmax(r, 0)[v]).mean() for r, v in zip(rows, visible)) / (2 * 3)
    assert torch.allclose(expected_loss(scores, [y], law, 2), exact)


@pytest.mark.parametrize("doubling_score", [None, 0.5, 2.0], ids=["no-premise", "passes-screen", "fires"])
def test_a_group_bounds_kappa_by_its_extrapolated_means_from_the_same_seeds_at_every_width(monkeypatch, doubling_score):
    """`kappa._run` replaced by replicas of known a_h = a + 3 h^2, b_h = b + 5 h^2 (a, b by seed and width): the seeds
    run at V/2, V and 2V are the same; E[a] and E[b] are the 2V replicas' means Richardson-extrapolated in h (exact
    here), kappa their ratio, its error P115 (92)'s (e_b + kappa e_a) / (E[a] - e_a) of their error bounds; the limit
    readout, step-expansion, particle-bias and sampling assumptions are stated. The fixed-eps screen reads the raw
    replicas only under its premise and vetoes the estimate when it fires."""
    seen, screened = [], []
    stated = () if doubling_score is None else (FIXED_EPS_PARTICLES,)

    def run(model, group, rules, optimizer, betas, eps, virtual, seed, data, batches, step, weight_decay):
        seen.append((virtual, seed))
        u, w = torch.rand(2, generator=torch.Generator().manual_seed(seed + virtual), dtype=torch.float64).tolist()
        a, b, h = 1 + 0.3 * u, 2 + 0.5 * w, 0.3
        return kappa._Replica([a + 3 * h * h, b + 5 * h * h, a + 0.75 * h * h, b + 1.25 * h * h], stated, h, 0.0,
                              (0.0, 0.0), (0.0, 0.0), 0.0, h)

    def screen(x):
        screened.append(x)
        return doubling_score

    monkeypatch.setattr(kappa, "_run", run)
    monkeypatch.setattr(kappa, "_controls", lambda *args: torch.zeros(3, dtype=torch.float64))
    monkeypatch.setattr(kappa, "_doubling", screen)
    found = kappa._group(_model(mlp(), SGD, MLP_BASE), "W_h", SGD, DEFAULT_BETAS, DEFAULT_EPS, BATCH, SEQ,
                         PROBE["data"], 6, 8, 3)
    assert seen == [(v, s) for v in (4, 8, 16) for s in range(3, 9)]
    if doubling_score == 2.0:
        assert isinstance(found, kappa.Unbounded) and "does not halve per doubling" in found.reason, found
    found = found.estimate if isinstance(found, kappa.Unbounded) else found
    assert found.doubling == doubling_score
    if doubling_score is None:
        assert not screened
    else:
        (raw,) = screened
        assert raw is found.replicas and FIXED_EPS_PARTICLES in found.stated
    ab = [torch.rand(2, generator=torch.Generator().manual_seed(s + 16), dtype=torch.float64) for s in range(3, 9)]
    a = math.fsum(1 + 0.3 * x[0].item() for x in ab) / 6
    b = math.fsum(2 + 0.5 * x[1].item() for x in ab) / 6
    assert (found.a, found.b) == (pytest.approx(a), pytest.approx(b)) and found.kappa == pytest.approx(b / a)
    assert found.error == pytest.approx((found.b_error + found.kappa * found.a_error) / (found.a - found.a_error))
    assert {KAPPA_LIMIT_READOUT, KAPPA_STEP_EXPANSION, KAPPA_PARTICLE_BIAS, KAPPA_SAMPLING_NORMAL} <= set(found.stated)


def test_the_limit_readout_reduces_classes_across_the_old_particle_cutoff():
    """At V/2 = 2 the old K/N was 1/4 at K = 8 and 1/2 at K = 16. Both plain readouts reduce to two rows under
    SGD. A scaled output or a fixed fan-in falls outside the reduced readout's structural premise."""
    def graph(scaled=False, width=1):
        g = Graph()
        h = g.act(g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=width), "W_in"), "tanh")
        logits = readout(g, h, g.dim("out"), "W_out")
        g.loss(g.scale(logits, Mono.of(), base_factor=2.0) if scaled else logits)
        return g

    for classes in (8, 16):
        model = _model(graph(), SGD, {**MLP_BASE, "out": classes})
        data = DataLaw.zipf(classes)
        gen = torch.Generator().manual_seed(0)
        batches = [kappa.probe(model.graph, model.shape.base, 2, 2, data, gen) for _ in range(2)]
        rules = {n: r if n == "W_out" else replace(r, lr=None) for n, r in model.rules.items()}
        line = kappa._stepped(model, "W_out", rules, SGD, DEFAULT_BETAS, DEFAULT_EPS, 2, 0, data, *batches)
        assert line.readout.classes.classes == classes
        assert line.forward(0.0).shape == (2, 4, 2)
    with pytest.raises(LimitRefusal, match="not a plain linear readout's output"):
        kappa._readout(graph(scaled=True))
    with pytest.raises(LimitRefusal, match="not an untied map from growing to fixed dims"):
        kappa._readout(graph(width=0))


@pytest.mark.parametrize("optimizer", [SGD, ADAM], ids=["sgd", "adam"])
def test_a_run_at_a_full_vocabulary_holds_no_class_sized_array(optimizer):
    """K = 50304 classes on the MLP: a stepped run's readout writes the reduced class space (2 rows integrated under
    SGD, the step's D <= 32 target classes plus the rest under Adam), so no parameter, activation or reduced logit has
    an axis of K entries."""
    k = 50304
    model = _model(mlp(), optimizer, {**MLP_BASE, "out": k})
    data = DataLaw.zipf(k)
    gen = torch.Generator().manual_seed(0)
    batches = [kappa.probe(model.graph, model.shape.base, BATCH, SEQ, data, gen) for _ in range(2)]
    rules = {n: r if n == "W_h" else replace(r, lr=None) for n, r in model.rules.items()}
    line = kappa._stepped(model, "W_h", rules, optimizer, DEFAULT_BETAS, DEFAULT_EPS, 4, 0, data, *batches)
    classes = 2 if optimizer is SGD else len(torch.unique(batches[0][1])) + 1
    shapes = [n.shape for n in line.limit.params.values() if hasattr(n, "shape")]
    shapes += [n.shape for n in line.limit.values.values()]
    assert shapes and max(max(s, default=0) for s in shapes) < k
    assert line.forward(0.0).shape == (2, BATCH * SEQ, classes)


def test_the_integrated_curvature_matches_the_exact_kernels_over_replicas():
    """SGD on W_out (targets integrated): per replica the per-row kernel k is read off a run seeding each step row on
    its own reduced class (`kappa.kernel_step` then gives B exactly); the integrated run's b, whose Rademacher signs must
    be independent of the probe batch, matches the mean of those B within z standard errors (a sign stream shared with
    the batch's tokens gave 3.5 B)."""
    model = _model(mlp(), SGD, MLP_BASE)
    rules = {n: r if n == "W_out" else replace(r, lr=None) for n, r in model.rules.items()}
    law = torch.tensor(PROBE["data"].targets, dtype=torch.float64)
    rows = BATCH * SEQ
    weights = torch.full((rows,), 1 / rows, dtype=torch.float64)
    exact, found = [], []
    for seed in range(24):
        gen = torch.Generator().manual_seed(seed)
        batches = [kappa.probe(model.graph, model.shape.base, BATCH, SEQ, PROBE["data"], gen) for _ in range(2)]
        lines = []
        for unit in (True, False):
            classes = kappa._classes

            def reduced(*args, unit=unit, classes=classes):
                c = classes(*args)
                return replace(c, seeds=torch.eye(rows, dtype=torch.float64) / rows,
                               scales=torch.ones(rows, dtype=torch.float64)) if unit else c
            kappa._classes = reduced
            try:
                lines.append(kappa._stepped(model, "W_out", rules, SGD, DEFAULT_BETAS, DEFAULT_EPS, 64, seed,
                                            PROBE["data"], *batches))
            finally:
                kappa._classes = classes
        f_unit, f = ((line.forward(1e-3) - line.forward(-1e-3)) / 2e-3 for line in lines)
        exact.append(kappa.kernel_step(-f_unit.mean(0) * rows, 1.0, weights, weights, law)[1])
        found.append(lines[1].readout.classes.curvature(f[0], f[1], 0, 0).item())
    gap = torch.tensor(found) - torch.tensor(exact)
    assert abs(gap.mean().item()) <= Z * gap.std().item() / math.sqrt(len(gap)), (found, exact)
