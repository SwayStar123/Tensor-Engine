"""`Norm.first_step` reads its statistic m by its derived row law (`Stat.row`): over i.i.d. Gaussian rows of one variance it
averages 1/(m + eps) over chi^2_dof (`step_constants.chi2_mean`; E 1/m = dof/(dof - 2) / E m, a third more at QK-norm's
head_dim 8, findings 2026-11-12), over a normalised row m is fixed, over a growing group of other rows free of atoms at 0
and per-use factors m is read at its mean (stated with its Jensen gap), else it refuses. A norm's signal has no radial
part left for the norm before it (the projection applies once). Checked on the executed op and on the shipped first
step, each against a mutant: the concentration step (m at its mean), the projection applied twice, an atom read at
its mean."""
from tensor_engine.objectives import CROSS_ENTROPY
import math
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import special

from tensor_engine import ADAM, SGD, Graph, derive_for, torch_ops
from tensor_engine import step_constants
from tensor_engine.assumptions import NORMALISATION_ROUNDING, DataLaw
from tensor_engine.errors import DerivationError, FirstStepRefused
from tensor_engine.exponents import ONE, Mono
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives import norm as norm_module
from tensor_engine.primitives.norm import NORM_STATISTIC_AT_MEAN, Norm
from tensor_engine.step_constants import GAUSSIAN_ROWS, PointMass, Stat, chi2_mean
from tensor_engine.validate import measure_first_step
from tests import bands
from tests.step_constants_cases import hashed_seeds, predict, sampling_sds

SEED_BLOCK = 13                     # `hashed_seeds` block of this file
BASE = {"feats": 32, "heads": 4, "head": 8, "d": 32, "out": 16}
BATCH, SEQ, SEEDS = 4, 8, 48
# model error budgets, set from measurement (48 seeds): W's gain through the head norm is within 0.6% (Adam) and 2.3%
# (SGD); without the norm 3% and 9% low (the readout's signals are coherent across the K = 32 uses, read as
# independent), which the paired ratio does not cancel
GAIN_BUDGET, RATIO_BUDGET = 0.05, 0.10
# the first-step readings' model error elsewhere (`tests/first_step_mhc_cases.py` BUDGET): a graph's gains without the
# norm under test (W at most 8% (Adam), 18% (SGD) low with dropout, measured), and a norm of a relu MLP's output
CONTROL_BUDGET = {ADAM: 0.15, SGD: 0.25}


def concentrated(monkeypatch):
    """Mutant: the statistic at its mean (the rule before findings 2026-11-12)."""
    monkeypatch.setattr(step_constants, "chi2_mean", lambda h, ms, dof, eps: h(ms))


def projected_twice(monkeypatch):
    """Mutant: a norm's signal forgets that the norm after it removed its radial part."""
    monkeypatch.setattr(norm_module, "already_removed", lambda g, tensor, dims: frozenset())
    monkeypatch.setattr(Norm, "_radial_share", lambda self, op, g, whole: 1.0)


def backward_factor(kind, n, stated, row=GAUSSIAN_ROWS, eps=0.0):
    """The rule's ms(dx) / ms(u) for unit-RMS input entries."""
    graph = Graph()
    op = graph.norm(graph.input("x", graph.dim("d", width=1)), "norm", gain=False, kind=kind, eps=eps).producer
    sc = SimpleNamespace(ctx=SimpleNamespace(dtype=torch.float64, numel=lambda dims: n), state=stated.append)
    return Norm().first_step(op, [Stat(1.0, row=row)], None, sc).backward(Stat(1.0))[0].rms ** 2


@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_the_backward_averages_the_inverse_statistic_over_the_chi2_law(kind, monkeypatch):
    """Exact for Gaussian entries and an independent isotropic cotangent: E ms(dx) / ms(u) = (1 - removed) E 1/m,
    m ~ chi^2_dof / n (dof n, LayerNorm n - 1); the mutant misses it by dof / (dof - 2)."""
    n, rows = 8, 400_000
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(rows, n, dtype=torch.float64, generator=generator, requires_grad=True)
    u = torch.randn(rows, n, dtype=torch.float64, generator=generator)
    out = F.rms_norm(x, (n,), eps=0.0) if kind == "rms" else F.layer_norm(x, (n,), eps=0.0)
    out.backward(u)
    per_row = x.grad.square().mean(-1).numpy()
    margin = sampling_sds(rows, 2) * per_row.std() / np.sqrt(rows)
    stated = []
    assert abs(backward_factor(kind, n, stated) - per_row.mean()) <= margin
    assert stated == [NORMALISATION_ROUNDING]
    concentrated(monkeypatch)
    assert abs(backward_factor(kind, n, []) - per_row.mean()) > margin


def test_rows_without_a_derived_law_read_the_statistic_at_its_mean_and_say_so():
    stated = []
    assert backward_factor("rms", 8, stated, row=None) == pytest.approx(7 / 8)
    assert stated == [NORMALISATION_ROUNDING, NORM_STATISTIC_AT_MEAN]


def test_gaussian_pair_vjp_leaves_the_radial_share_unknown():
    graph = Graph()
    x = graph.input("x", graph.dim("d", base_size=2), encoding="dense")
    op = graph.norm(x, "norm", gain=False, eps=1).producer
    sc = SimpleNamespace(ctx=SimpleNamespace(dtype=torch.float64, numel=lambda dims: 2), state=lambda premise: None)
    rule = Norm().first_step(op, [Stat(1.0, row=GAUSSIAN_ROWS)], None, sc)

    generator = torch.Generator().manual_seed(5)
    rows = torch.randn(16384, 2, dtype=torch.float64, generator=generator, requires_grad=True)
    cotangent = torch.randn(rows.shape, dtype=rows.dtype, generator=generator)
    (dx,) = torch.autograd.grad(torch_ops.norm(rows, (-1,), eps=1), rows, cotangent)
    unit = F.normalize(rows.detach(), dim=-1)
    radial = (2 * (dx * unit).sum(-1).square()).numpy()
    energy = dx.square().sum(-1).numpy()
    measured = radial.mean() / energy.mean()
    assert measured == pytest.approx(2 / 3, abs=bands.ratio(radial, energy, 2 / 3, tests=2))
    assert abs(measured - 1 / 4) > bands.ratio(radial, energy, 1 / 4, tests=2)
    predicted = rule.backward(Stat(1.0))[0]
    assert predicted.radial is None and predicted.projected


def _radial_share_and_kept(rows, eps, cotangent):
    """(n E(u . x^)^2 / E|u|^2, n E(dx . x^)^2 / E|dx|^2, E|dx|^2 / E|u|^2) of the executed RMS norm's VJP."""
    rows = rows.detach().requires_grad_()
    (dx,) = torch.autograd.grad(torch_ops.norm(rows, (-1,), eps=eps), rows, cotangent)
    unit, n = F.normalize(rows.detach(), dim=-1), rows.shape[-1]

    def share(t):
        return (n * (t * unit).sum(-1).square().mean() / t.square().sum(-1).mean()).item()
    return share(cotangent), share(dx), (dx.square().sum(-1).mean() / cotangent.square().sum(-1).mean()).item()


@pytest.mark.parametrize("eps", [1e-3, 1e-6])
def test_the_radial_floor_bounds_the_share_the_backward_leaves(eps):
    """`norm.radial_floor_ratio`'s bound g.radial / ((1 + rho)^3 eps kept) holds on every sample whose groups keep
    m >= rho eps (a deterministic inequality); one group below that floor breaks it."""
    generator = torch.Generator().manual_seed(7)
    rows = torch.randn(4096, 32, dtype=torch.float64, generator=generator)
    cotangent = torch.randn(rows.shape, dtype=rows.dtype, generator=generator) + rows   # a radial part
    rho = (rows.square().mean(-1).min() / eps).item()
    radial, left, kept = _radial_share_and_kept(rows, eps, cotangent)
    assert 0 < left <= radial / ((1 + rho) ** 3 * eps * kept)
    # the engine's at-mean kept (convex in m, so at most the sampled one by Jensen) keeps the bound
    graph = Graph()
    x = graph.input("x", graph.dim("d", width=1, base_size=32), encoding="dense")
    sc = SimpleNamespace(ctx=SimpleNamespace(dtype=torch.float64, numel=lambda dims: 32), state=lambda premise: None)
    rule = Norm().first_step(graph.norm(x, "norm", gain=False, eps=eps).producer, [Stat(1.0)], None, sc)
    g = Stat(cotangent.square().mean().sqrt().item(), radial=radial, projected=True)
    at_mean = (rule.backward(g)[0].rms / g.rms) ** 2
    assert at_mean <= kept and left <= radial / ((1 + rho) ** 3 * eps * at_mean)
    rows[0] *= 1e-6
    radial, left, kept = _radial_share_and_kept(rows, eps, cotangent)
    assert left > radial / ((1 + rho) ** 3 * eps * kept)



@pytest.mark.parametrize("eps, kept", [(1e-3, 0.5), (1e-12, 4.0), (1e7, 1.0)])
def test_the_radial_floor_ratio_sets_the_bound_to_the_negligible_share(eps, kept):
    """At the returned floor the bound's factor 1 / ((1 + rho)^3 eps kept) is FIXED_EPS^2, or below it when no floor
    is needed (rho = 0)."""
    rho = norm_module.radial_floor_ratio(eps, kept)
    bound = 1 / ((1 + rho) ** 3 * eps * kept)
    if rho > 0:
        assert bound == pytest.approx(norm_module.FIXED_EPS ** 2, rel=1e-12)
    else:
        assert bound <= norm_module.FIXED_EPS ** 2
    assert norm_module.radial_floor_ratio(eps, 0.0) is None

def test_a_fluctuating_divisor_reads_the_radial_share_at_its_mean_under_the_stated_floor():
    graph = Graph()
    x = graph.input("x", graph.dim("d", width=1, base_size=32), encoding="dense")
    op = graph.norm(x, "norm", gain=False, eps=1e-12).producer
    stated = []
    sc = SimpleNamespace(ctx=SimpleNamespace(dtype=torch.float64, numel=lambda dims: 32), state=stated.append)
    rule = Norm().first_step(op, [Stat(0.5)], None, sc)
    (out,) = rule.backward(Stat(1.0, radial=1.0, projected=True))
    r = 0.25 / (0.25 + 1e-12)
    assert out.radial == pytest.approx((1 - r) ** 2)
    (floor,) = [premise for premise in stated if premise.name == "normalisation radial floor"]
    rho = norm_module.radial_floor_ratio(1e-12, (out.rms / 1.0) ** 2)
    assert f"{rho:.3g} times its epsilon" in floor.statement and rho * 1e-12 < 0.25
    # an epsilon not negligible against the moment leaves the share unknown
    rule = Norm().first_step(graph.norm(x, "wide", gain=False, eps=0.1).producer, [Stat(0.5)], None, sc)
    assert rule.backward(Stat(1.0, radial=1.0, projected=True))[0].radial is None
    assert [premise.name for premise in stated].count("normalisation radial floor") == 1


def test_first_step_gaussian_forward_and_gain_input_average_the_attenuation():
    from tensor_engine.objectives import MSE
    from tensor_engine.step_constants import step_constants as report
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph()
    d = graph.dim("features", base_size=2)
    x = graph.input("x", d, encoding="dense")
    y = graph.norm(x, "norm", gain=False, eps=1)
    consumer = graph.stop_gradient(y, "consumer")
    graph.loss(consumer, objective=MSE)
    model = GraphModel(graph, None, {}, Shape({"features": 2}, {}, {})).double()
    rows = torch.randn(16384, 1, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(17))
    (out,), _ = model(None, inputs={"x": rows})
    measured = out.square().mean(-1).flatten().numpy()
    exact = 1 - math.e * special.exp1(1)       # the statistic is exponential with mean one
    margin = exact * bands.mean_rel(measured, exact)
    assert measured.mean() == pytest.approx(exact, abs=margin)
    assert measured.mean() + margin < 0.5
    point = model.predicted_rms(1, inputs={x.name: 1.0})
    assert NORM_STATISTIC_AT_MEAN in point.stated
    assert point[y.name][0] ** 2 == pytest.approx(0.5)

    stat = Stat(1.0, row=GAUSSIAN_ROWS)
    first = report(model, SGD, betas=(0.0, 0.0), data=DataLaw(gaussian_target_rms=1.0), input_stats={x.name: stat})
    assert first.forward[consumer.name][0].rms ** 2 == pytest.approx(exact)
    assert NORM_STATISTIC_AT_MEAN not in first.stated
    gain_op = graph.norm(x, "gained", eps=1).producer
    ctx = replace(model.ctx, init_scale=lambda op: 1.0, multiplier=lambda op: 1.0)
    sc = SimpleNamespace(ctx=ctx, uses=lambda op, x: 1.0, pair_correlation=lambda x: 0.0,
                         coherence=lambda op, x, g: None, state=lambda assumption: None)
    law = Norm().first_step(gain_op, [stat], None, sc).gradient(Stat(1.0))
    assert law.x.rms ** 2 == pytest.approx(exact)


def test_point_norm_prediction_refuses_a_zero_divisor():
    from tensor_engine.objectives import MSE
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph()
    x = graph.input("x", graph.dim("d", base_size=2), encoding="dense")
    y = graph.norm(x, "norm", gain=False, eps=0)
    graph.loss(y, objective=MSE)
    model = GraphModel(graph, None, {}, Shape({"d": 2}, {}, {})).double()
    (out,), _ = model(None, inputs={x.name: torch.zeros(1, 1, 2, dtype=torch.float64)})
    assert out.isnan().all()
    with pytest.raises(DerivationError, match="no positive finite divisor moment"):
        model.predicted_rms(1, inputs={x.name: 0.0})


@pytest.mark.parametrize("dof", [1, 2])
@pytest.mark.parametrize("eps", [1e-16, 1.19e-7, 1e-6, 0.25])
def test_the_chi2_mean_matches_its_closed_form_at_few_entries(dof, eps):
    """E 1/(m + eps), m ~ chi^2_dof / dof: one entry sqrt(pi / 2c) erfcx(sqrt(c / 2)), c = eps; two (exponential m)
    e^eps E1(eps)."""
    exact = (math.sqrt(math.pi / (2 * eps)) * special.erfcx(math.sqrt(eps / 2)) if dof == 1
             else math.exp(eps) * special.exp1(eps))
    assert chi2_mean(lambda m: 1 / (m + eps), 1.0, dof, eps) == pytest.approx(exact, rel=1e-8)


@pytest.mark.parametrize("dof", [3, 8, 64, 768, 4096, 1e5, 1e6, 1e9])
@pytest.mark.parametrize("ms", [1e-12, 4e-4, 1.0, 1e3])
def test_the_chi2_mean_holds_at_small_mean_squares_and_many_entries(dof, ms):
    """Without eps E 1/m = dof / (dof - 2) / ms exactly; with eps, at dof >= 1e5, the second-order delta method
    (1 + 2 ms^2 / (dof (ms + eps)^2)) / (ms + eps), whose next term is O(dof^-2)."""
    assert chi2_mean(lambda m: 1 / m, ms, dof, 0.0) * ms == pytest.approx(dof / (dof - 2), rel=1e-10)
    if dof >= 1e5:
        for eps in (1e-6, 1e-5 * ms, ms):
            expected = (1 + 2 * ms ** 2 / (dof * (ms + eps) ** 2)) / (ms + eps)
            assert chi2_mean(lambda m: 1 / (m + eps), ms, dof, eps) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("eps", [0.0, 1e-12])
@pytest.mark.parametrize("n", [1, 2])
def test_an_inverse_moment_finite_only_through_eps_is_refused(n, eps):
    """At most two Gaussian entries: m ~ chi^2_n / n has E 1/m infinite, finite only through eps < E m."""
    with pytest.raises(FirstStepRefused, match="Gaussian entries.*infinite without eps"):
        backward_factor("rms", n, [], eps=eps)


def per_head(norm, twice=False, eps=1e-12):
    """x -> RMSNorm -> W (heads x head) -> [RMSNorm over each head [twice]] -> merged -> readout. The input norm fixes
    W's input statistic, so W's outputs are i.i.d. Gaussian rows (as a Q / K projection after the block's norm)."""
    g = Graph()
    feats, heads, head, d, out = g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1), g.dim("out")
    q = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (heads, head), "W")
    if norm:
        q = g.norm(q, "head_norm", over=(head,), gain=False, eps=eps)
    if twice:
        q = g.norm(q, "again", over=(head,), gain=False)
    g.loss(g.linear(g.reshape(q, (d,), "merge"), out, "readout"), CROSS_ENTROPY)
    return g


def measured_gains(g, optimizer, base=BASE):
    derivation = derive_for(g, optimizer, init_independent_of=("depth",))
    return np.array([measure_first_step(g, optimizer, base, {}, batch=BATCH, seq=SEQ, seed=s,
                                        derivation=derivation).gain[("W", 0)]
                     for s in hashed_seeds(SEEDS, SEED_BLOCK)])


def test_a_norm_with_eps_near_its_mean_square_does_not_fix_its_output_statistic():
    """Its output's statistic t = m / (m + eps) varies with m, so it carries no row law (a next norm reads it at its
    mean); with a negligible eps it is fixed and the signal carries the removed radial part."""
    graph = Graph()
    d = graph.dim("d", width=1)
    stated, rows, removed = [], {}, {}
    sc = SimpleNamespace(ctx=SimpleNamespace(dtype=torch.float64, numel=lambda dims: 8), state=stated.append)
    for eps in (1.0, 1e-6):
        op = graph.norm(graph.input(f"x{eps}", d), f"n{eps}", gain=False, eps=eps).producer
        rule = Norm().first_step(op, [Stat(1.0, row=GAUSSIAN_ROWS)], None, sc)
        rows[eps], removed[eps] = rule.row, rule.backward(Stat(1.0))[0].removed
    assert rows == {1.0: None, 1e-6: frozenset({d})}
    assert removed[1.0] is None and removed[1e-6] == ("x1e-06", frozenset({d}), frozenset({"radial"}))
    assert stated == [NORMALISATION_ROUNDING, NORMALISATION_ROUNDING]


def beyond(predicted, values, budget, comparisons):
    k = sampling_sds(SEEDS, comparisons)
    return abs(predicted / values.mean() - 1) > budget + k * values.std() / np.sqrt(SEEDS) / values.mean()


def predicted_gain(g, optimizer, base=BASE):
    return predict(g, optimizer, base, {"width": 1.0}, BATCH, SEQ).params[("W", 0)].gain


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
@pytest.mark.parametrize("head", [1, 2])
def test_at_most_two_entries_at_the_eps_boundary_are_averaged(head, optimizer, monkeypatch):
    """eps = E m (the boundary of `inverse_bounded`) over one or two Gaussian entries: the chi^2 average of
    1/(m + eps) predicts W's gain; at eps 1e-12, past the guard, it misses."""
    base = {**BASE, "head": head, "d": BASE["heads"] * head}
    ms = predict(per_head(False), optimizer, base, {"width": 1.0}, BATCH, SEQ).forward["W"][0].rms ** 2
    g = per_head(True, eps=ms)
    assert not beyond(predicted_gain(g, optimizer, base), measured_gains(g, optimizer, base), GAIN_BUDGET, 2)
    g = per_head(True)
    monkeypatch.setattr(norm_module, "inverse_bounded", lambda dof, eps, ms: True)
    assert beyond(predicted_gain(g, optimizer, base), measured_gains(g, optimizer, base), GAIN_BUDGET, 2)


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_per_head_norm_raises_the_gain_of_the_map_before_it(optimizer, monkeypatch):
    """W's first-step gain with the per-head norm, absolutely and over the gain without it, paired by seed: the norm
    raises it (QK-norm's sign flip, findings 2026-11-12), measured beyond its sampling margin and predicted; the
    concentration mutant predicts the ratio below 1 and the gain 13-27% low."""
    graphs = {norm: per_head(norm) for norm in (True, False)}
    measured = {norm: measured_gains(g, optimizer) for norm, g in graphs.items()}
    paired = measured[True] / measured[False]
    k = sampling_sds(SEEDS, 3)
    assert paired.mean() - 1 > k * paired.std() / np.sqrt(SEEDS)

    def checks():
        gains = {norm: predicted_gain(g, optimizer) for norm, g in graphs.items()}
        ratio = gains[True] / gains[False]
        return ratio > 1, not beyond(ratio, paired, RATIO_BUDGET, 3), not beyond(gains[True], measured[True],
                                                                               GAIN_BUDGET, 3)
    assert checks() == (True, True, True)
    concentrated(monkeypatch)
    raises, _, gain = checks()
    assert not raises and not gain


def test_a_norm_of_a_norm_removes_the_radial_share_once(monkeypatch):
    """Two head norms in a row: the second's input has a fixed statistic (no chi^2 average) and its signal no radial
    part, so the first passes all of it. SGD reads the signal's mean square; the projection applied twice reads it
    (7/8) lower, 14% in the gain."""
    g = per_head(True, twice=True)
    measured = measured_gains(g, SGD)
    assert not beyond(predicted_gain(g, SGD), measured, GAIN_BUDGET, 2)
    projected_twice(monkeypatch)
    assert beyond(predicted_gain(g, SGD), measured, GAIN_BUDGET, 2)


def norm_into_damped_norm():
    """x -> RMSNorm -> W (head) -> RMSNorm -> RMSNorm of eps 1e-2 of its fixed statistic 1 -> readout: the second
    norm's input gradient keeps (1 - t)^2 = 1e-4 of its radial share (`Stat.radial`), short of `FIXED_EPS`."""
    g = Graph()
    feats, head, out = g.dim("feats"), g.dim("head", width=1), g.dim("out")
    q = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (head,), "W")
    q = g.norm(g.norm(q, "first", gain=False), "damped", gain=False, eps=1e-2)
    g.loss(g.linear(q, out, "readout"), CROSS_ENTROPY)
    return g


def test_a_norm_reads_its_output_gradients_radial_share(monkeypatch):
    """The first norm removes only the radial share its signal still has (1e-4, not 1): SGD's gain on W; reading the
    share as 1 (an independent signal) removes 1/8 of its mean square more."""
    g = norm_into_damped_norm()
    measured = measured_gains(g, SGD)
    assert not beyond(predicted_gain(g, SGD), measured, GAIN_BUDGET, 2)
    projected_twice(monkeypatch)
    assert beyond(predicted_gain(g, SGD), measured, GAIN_BUDGET, 2)


def dropped_heads(p, norm=True, eps=1e-12, after=None, kind="rms"):
    """`per_head` with dropout before the head norm: each entry has an atom at 0 (`Stat.atom`). ``after(g, q, a)``: an op
    between the dropout and the norm (``a``: the normalised input)."""
    g = Graph()
    feats, heads, head, d, out = g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1), g.dim("out")
    a = g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False)
    q = g.dropout(g.linear(a, (heads, head), "W"), p, "drop")
    if after is not None:
        q = after(g, q, a)
    if norm:
        q = g.norm(q, "head_norm", over=(head,), gain=False, eps=eps, kind=kind)
    g.loss(g.linear(g.reshape(q, (d,), "merge"), out, "readout"), CROSS_ENTROPY)
    return g


DROPPED = [(2, 4, 0.3), (4, 8, 0.5), (8, 4, 0.3)]      # (head, heads, p): head grows with width


def dropped_base(head, heads):
    return {**BASE, "heads": heads, "head": head, "d": heads * head}


def atoms_at_mean(monkeypatch):
    """Mutant: the norm reads its statistic's atom at 0 at its mean (the rule before the refusal)."""
    rule = Norm.first_step
    monkeypatch.setattr(Norm, "first_step", lambda self, op, xs, y, sc: rule(
        self, op, [replace(x, atom=None) for x in xs], y, sc))


ATOM_REFUSAL = r"\}: head_norm: its entries have an atom \(`Stat.atom`\)"
# ops after the dropout that raise the atom's floor short of E m - eps: a random bias (its init mean square), a small
# shift (0.01^2), a small independent summand (its mean square)
FLOORED = {
    "bias": lambda g, q, a: g.bias(q, "b", zero_init=False),
    "offset": lambda g, q, a: g.offset(q, "shift", value=0.01),
    "summand": lambda g, q, a: g.add(q, g.scale(g.linear(g.norm(g.input("x_t", g.dims["feats"], encoding="dense"),
                                                                "t_norm", gain=False), q.dims, "W_t"),
                                                ONE, name="small", base_factor=0.01), "sum"),
}


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
@pytest.mark.parametrize(("head", "heads", "p"), DROPPED)
def test_a_norm_of_dropped_entries_is_refused(head, heads, p, optimizer):
    """Dropout's mask leaves m = 0 with positive probability at every group size: E 1/m is infinite without eps and,
    with eps < E m, set by rare uses whose backward shares the mask's draw. Without the norm the graph is predicted
    within the first-step budget."""
    base = dropped_base(head, heads)
    with pytest.raises(UnsupportedFirstStepError, match=ATOM_REFUSAL):
        predicted_gain(dropped_heads(p), optimizer, base)
    g = dropped_heads(p, norm=False)
    assert not beyond(predicted_gain(g, optimizer, base), measured_gains(g, optimizer, base),
                      CONTROL_BUDGET[optimizer], 2)


@pytest.mark.parametrize("after", sorted(FLOORED))
@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_floor_below_the_mean_square_does_not_clear_an_atom(after, optimizer):
    """A random bias, a shift or an independent summand after the dropout floors the statistic only by their mean
    square, below E m - eps here: still refused."""
    with pytest.raises(UnsupportedFirstStepError, match=ATOM_REFUSAL):
        predicted_gain(dropped_heads(0.5, after=FLOORED[after]), optimizer, dropped_base(4, 8))


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
@pytest.mark.parametrize(("config", "after"), [(DROPPED[2], None), ((4, 8, 0.5), "bias")])
def test_dropped_entries_read_at_their_mean_miss_the_step(config, after, optimizer, monkeypatch):
    """Negative control: read at its mean, W's gain at (head 8, heads 4, p 0.3) is 0.83 (Adam), 0.65 (SGD) of measured;
    with a random bias after the dropout (head 4, heads 8, p 0.5) 0.75, 0.50."""
    head, heads, p = config
    base = dropped_base(head, heads)
    g = dropped_heads(p, after=None if after is None else FLOORED[after])
    atoms_at_mean(monkeypatch)
    assert beyond(predicted_gain(g, optimizer, base), measured_gains(g, optimizer, base), GAIN_BUDGET, 2)


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
@pytest.mark.parametrize(("head", "heads", "p"), DROPPED)
def test_an_eps_above_the_mean_square_bounds_a_dropped_statistic(head, heads, p, optimizer):
    """eps >= E m bounds 1/(m + eps) within 2x of its at-mean value at every use (`inverse_bounded`): read at its
    mean (stated), W's gain matches."""
    base = dropped_base(head, heads)
    g = dropped_heads(p, eps=10.0)
    predicted = predict(g, optimizer, base, {"width": 1.0}, BATCH, SEQ)
    assert NORM_STATISTIC_AT_MEAN in predicted.stated
    assert not beyond(predicted.params[("W", 0)].gain, measured_gains(g, optimizer, base), GAIN_BUDGET, 2)


def activated_heads(head_grows):
    """x -> RMSNorm -> W (heads x head) -> tanh -> RMSNorm over each head -> readout: non-Gaussian rows free of atoms
    and per-use factors."""
    g = Graph()
    feats, heads, out = g.dim("feats"), g.dim("heads"), g.dim("out")
    head = g.dim("head", width=1) if head_grows else g.dim("head")
    d = g.dim("d", width=1) if head_grows else g.dim("d")
    q = g.act(g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (heads, head), "W"),
              "tanh", name="a")
    g.loss(g.linear(g.reshape(g.norm(q, "head_norm", over=(head,), gain=False), (d,), "merge"), out, "readout"),
           CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_growing_group_of_non_gaussian_rows_is_read_at_its_mean(optimizer):
    """The statistic of a growing head concentrates (error O(1/n), stated): W's gain is off by more at 8 entries
    (Adam 0.89, SGD 0.76) than at 64, where it matches. Over a fixed head the gap stays Theta(1) at every width:
    refused."""
    g = activated_heads(True)
    misses = []
    for head, heads in ((8, 4), (64, 1)):
        base = {**BASE, "heads": heads, "head": head, "d": heads * head}
        predicted = predict(g, optimizer, base, {"width": 1.0}, BATCH, SEQ)
        assert NORM_STATISTIC_AT_MEAN in predicted.stated
        measured = measured_gains(g, optimizer, base)
        misses.append((abs(predicted.params[("W", 0)].gain / measured.mean() - 1),
                       sampling_sds(SEEDS, 3) * measured.std() / np.sqrt(SEEDS) / measured.mean()))
    (few, few_se), (many, many_se) = misses
    assert few - many > few_se + many_se
    assert many <= GAIN_BUDGET + many_se
    with pytest.raises(UnsupportedFirstStepError, match=r"\}: head_norm: its statistic over a fixed-size group"):
        predicted_gain(activated_heads(False), optimizer)


def relu_mlp(fan_in_grows=True, norm=True, p=0.0):
    """x -> RMSNorm -> W -> relu [-> dropout p] -> W2 -> RMSNorm -> readout: the atom at 0 reaches W2's output row
    only where all of its fan-in's entries are 0."""
    g = Graph()
    feats, d, out = g.dim("feats"), g.dim("d", width=1), g.dim("out")
    hidden = g.dim("hidden", width=1) if fan_in_grows else g.dim("narrow")
    a = g.act(g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), hidden, "W"), "relu",
              name="a")
    if p:
        a = g.dropout(a, p, "drop")
    y = g.linear(a, d, "W2")
    g.loss(g.linear(g.norm(y, "out_norm", gain=False) if norm else y, out, "readout"), CROSS_ENTROPY)
    return g


MLP_BASE = {**BASE, "hidden": 64, "narrow": 4}
ROW_ATOM_REFUSAL = r"\}: out_norm: its rows sit at an atom \(`Stat.row_atom`\)"


def norm_as_identity(monkeypatch):
    """Mutant: every norm's backward passes its gradient through unchanged."""
    rule = Norm.first_step
    monkeypatch.setattr(Norm, "first_step", lambda self, op, xs, y, sc: replace(rule(self, op, xs, y, sc),
                                                                                backward=lambda g: (g,)))


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_linear_map_of_a_wide_fan_in_bounds_its_row_atom(optimizer, monkeypatch):
    """W2's row is at 0 with probability 2^-64, within the at-mean reading's Jensen gap: read at its mean, W's gain is
    within budget (measured 0.96 Adam, 0.87 SGD; without the norm 1.00, 0.94: the extra SGD miss is not explained); a
    norm read as the identity misses it."""
    g = relu_mlp()
    predicted = predict(g, optimizer, MLP_BASE, {"width": 1.0}, BATCH, SEQ)
    assert NORM_STATISTIC_AT_MEAN in predicted.stated
    measured = measured_gains(g, optimizer, MLP_BASE)
    assert not beyond(predicted.params[("W", 0)].gain, measured, CONTROL_BUDGET[optimizer], 2)
    norm_as_identity(monkeypatch)
    assert beyond(predicted_gain(g, optimizer, MLP_BASE), measured, CONTROL_BUDGET[optimizer], 2)


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_row_atom_is_read_only_within_the_jensen_gap(optimizer):
    """W2's row is at 0 with probability q^fan_in after relu and dropout. Dropout 0.9 over 8 hidden units: 0.95^8 = 0.66,
    refused (read at its mean it was 0.40 of W's measured SGD gain); dropout 0.5 over 64: 0.75^64 = 1e-8, times
    E m / eps = 1e12 beyond the gap, refused; over 128: 1e-16 times 1e12, within it, read at its mean and in budget."""
    with pytest.raises(UnsupportedFirstStepError, match=ROW_ATOM_REFUSAL + " with probability 0.663"):
        predicted_gain(relu_mlp(p=0.9), optimizer, {**MLP_BASE, "hidden": 8})
    with pytest.raises(UnsupportedFirstStepError, match=ROW_ATOM_REFUSAL + " with probability 1.01e-08"):
        predicted_gain(relu_mlp(p=0.5), optimizer, MLP_BASE)
    base, g = {**MLP_BASE, "hidden": 128}, relu_mlp(p=0.5)
    assert not beyond(predicted_gain(g, optimizer, base), measured_gains(g, optimizer, base),
                      CONTROL_BUDGET[optimizer], 2)


def copied_rows():
    """A growing tensor copied along a second growing axis and normalised over the copies: each group's entries are
    one value repeated, m = x^2, which no growing group concentrates."""
    g = Graph()
    feats, d, h, out = g.dim("feats"), g.dim("d", width=1), g.dim("h", width=1), g.dim("out")
    x = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), d, "W")
    y = g.norm(g.expand(x, (d, h), "copies", new=(1,)), "copy_norm", over=(h,), gain=False)
    g.loss(g.linear(g.linear(y, out, "W_out"), g.dim("classes"), "readout"), CROSS_ENTROPY)
    return g


COPY_BASE = {**BASE, "d": 16, "h": 16, "classes": 8}


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_copies_along_a_growing_axis_are_refused_at_a_norm_over_them(optimizer, monkeypatch):
    """Refused (`Stat.gated`); read at its mean, W's gain misses the executed step."""
    with pytest.raises(UnsupportedFirstStepError, match=r"\}: copy_norm: its rows' mean square carries per-use"):
        predicted_gain(copied_rows(), optimizer, COPY_BASE)
    rule = Norm.first_step
    monkeypatch.setattr(Norm, "first_step", lambda self, op, xs, y, sc: rule(
        self, op, [replace(x, gated=False) for x in xs], y, sc))
    g = copied_rows()
    assert beyond(predicted_gain(g, optimizer, COPY_BASE), measured_gains(g, optimizer, COPY_BASE), GAIN_BUDGET, 2)


def test_sums_and_scalings_carry_the_flags():
    """`sum_flags`: gated where a nonzero part is, a random Gram where a nonzero part's is whose init scale does not
    vanish against another nonzero part's; each kind of atom where a part has one (any part at it), its floor the parts' floors (a part without
    one: its other atom's, else its mean square; zero parts ignored). `scaled` scales both floors by the factor squared.
    `varies` reads a mean ratio within rounding of 1 as fixed."""
    from tensor_engine.along import Along
    atom, plain, gated = Stat(1.0, atom=PointMass(0.5, 0.25)), Stat(2.0), Stat(1.0, gated=True)
    row = Stat(3.0, atom=PointMass(0.5, 0.5), row_atom=PointMass(0.1, 0.2))
    assert step_constants.sum_flags([atom, plain]) == {"gated": False, "random_gram": False,
                                                       "atom": PointMass(0.5, 4.25), "row_atom": None}
    assert step_constants.sum_flags([atom, row]) == {"gated": False, "random_gram": False, "atom": PointMass(0.75, 0.75),
                                                     "row_atom": PointMass(pytest.approx(0.1), pytest.approx(0.45))}
    assert step_constants.sum_flags([plain, gated, Stat(0.0, atom=PointMass(1.0))]) == {
        "gated": True, "random_gram": False, "atom": None, "row_atom": None}
    drawn, ctx = Stat(1.0, random_gram=True), SimpleNamespace(ratios={"width": 1.0})
    shrinking, kept = Mono.of(width=Fraction(-1, 2)), Mono.of(depth=-1)
    assert step_constants.sum_flags([plain, drawn])["random_gram"]
    assert not step_constants.sum_flags([plain, drawn], [ONE, shrinking], ctx)["random_gram"]
    assert step_constants.sum_flags([plain, drawn], [ONE, kept], ctx)["random_gram"]     # constant along width
    assert step_constants.sum_flags([plain, drawn], [None, shrinking], ctx)["random_gram"]   # no scale to outweigh it
    # a zero part's (grown) scale outweighs nothing
    assert step_constants.sum_flags([Stat(0.0), drawn], [ONE, shrinking], ctx)["random_gram"]
    assert not step_constants.sum_flags([plain, Stat(0.0, random_gram=True)])["random_gram"]
    assert (step_constants.scaled(row, 3.0).atom, step_constants.scaled(row, 3.0).row_atom) == (
        PointMass(0.5, 4.5), PointMass(0.1, pytest.approx(1.8)))
    assert not step_constants.varies(Stat(1.0, along=Along(1.0 - 1e-16)))
    assert step_constants.varies(Stat(1.0, along=Along(1.0 - 1e-6)))
    assert step_constants.varies(Stat(1.0, along=None)) and not step_constants.varies(Stat(0.0))


def test_floors_masses_and_fan_ins_set_the_forward_atoms():
    """Read off the forward statistics (no norm): dropout p over relu (mass 1/2) leaves mass 1 - (1 - p) / 2 at floor 0;
    a shift c raises the floor by c^2, a random bias by its init mean square, an independent summand by its mean
    square; a sigmoid moves a floor-0 atom to 1/4; a linear map makes it a row atom of mass q^fan_in; a linear map of a
    varying dense row over a fixed fan-in is gated."""
    base = dropped_base(4, 8)
    forward = {name: predict(dropped_heads(0.5, norm=False, after=after), SGD, base, {"width": 1.0}, BATCH,
                             SEQ).forward for name, after in {**FLOORED, "sigmoid": TO_CONSTANT["sigmoid"]}.items()}
    drop = forward["offset"]["drop"][0]
    assert drop.atom == PointMass(0.5, zero=True)
    assert forward["offset"]["shift"][0].atom == PointMass(0.5, pytest.approx(1e-4))
    assert forward["bias"]["b"][0].atom == PointMass(0.5, pytest.approx(forward["bias"]["b"][0].rms ** 2 - drop.rms ** 2))
    assert forward["summand"]["sum"][0].atom == PointMass(0.5, pytest.approx(forward["summand"]["small"][0].rms ** 2))
    assert forward["sigmoid"]["sg"][0].atom == PointMass(0.5, 0.25)
    wide = predict(relu_mlp(norm=False, p=0.5), SGD, MLP_BASE, {"width": 1.0}, BATCH, SEQ).forward
    narrow = predict(relu_mlp(False, norm=False), SGD, MLP_BASE, {"width": 1.0}, BATCH, SEQ).forward
    assert wide["a"][0].atom == PointMass(0.5, zero=True) and wide["drop"][0].atom == PointMass(0.75, zero=True)
    assert (wide["W2"][0].atom, wide["W2"][0].row_atom) == (None, PointMass(pytest.approx(0.75 ** 64), zero=True))
    assert (narrow["W2"][0].atom, narrow["W2"][0].row_atom) == (None, PointMass(0.5 ** 4, zero=True))
    assert not wide["W"][0].gated and not wide["W2"][0].gated
    dense = Graph()
    x = dense.input("x", dense.dim("feats"), encoding="dense")
    dense.loss(dense.linear(dense.linear(x, dense.dim("d", width=1), "W"), dense.dim("out"), "readout"), CROSS_ENTROPY)
    assert predict(dense, SGD, BASE, {"width": 1.0}, BATCH, SEQ).forward["W"][0].gated


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
@pytest.mark.parametrize(("after", "floor"), [("shifted", "0.09"), ("sigmoid", "0.25")])
def test_a_layer_norm_centres_away_an_atoms_floor(after, floor, optimizer):
    """A dropped row shifted by 0.3 (after a 1e-3 scale) or through a sigmoid is a constant at its atom: a LayerNorm
    centres it to m = 0 and refuses at floor 0 (it had predicted 2.5e-8 / 0.008 of W's measured SGD gain); an RMSNorm
    reads the floor 0.3^2 / sigmoid(0)^2, here just below E m - eps."""
    with pytest.raises(UnsupportedFirstStepError, match=ATOM_REFUSAL + " of floor 0 below"):
        predicted_gain(dropped_heads(0.5, after=TO_CONSTANT[after], kind="layer"), optimizer, dropped_base(4, 8))
    with pytest.raises(UnsupportedFirstStepError, match=ATOM_REFUSAL + f" of floor {floor} below"):
        predicted_gain(dropped_heads(0.5, after=TO_CONSTANT[after]), optimizer, dropped_base(4, 8))


TO_CONSTANT = {
    "shifted": lambda g, q, a: g.offset(g.scale(q, ONE, name="s", base_factor=1e-3), "sh", value=0.3),
    "sigmoid": lambda g, q, a: g.act(q, "sigmoid", name="sg"),
}


def row_atom_after(hidden, after, eps):
    """x -> RMSNorm -> W -> relu [-> dropout 0.5] -> W2 (a row atom of mass q^hidden) -> ``after`` -> RMSNorm -> readout."""
    g = Graph()
    feats, h, d, out = g.dim("feats"), g.dim("hidden", width=1), g.dim("d", width=1), g.dim("out")
    a = g.act(g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), h, "W"), "relu", name="a")
    if after == "dropout":
        a = g.dropout(a, 0.5, "d1")
    y = g.linear(a, d, "W2")
    y = g.dropout(y, 0.02, "d2") if after == "dropout" else g.act(y, "relu", name="r2")
    g.loss(g.linear(g.norm(y, "out_norm", gain=False, eps=eps), out, "readout"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
@pytest.mark.parametrize(("after", "eps", "mass"), [("dropout", 1.5, "0.562"), ("dropout", 4.0, "0.562"),
                                                    ("relu", 3.0, "0.25")])
def test_an_entrywise_op_keeps_a_row_atom(after, eps, mass, optimizer):
    """W2's row atom over 2 hidden units (relu, and dropout 0.5: mass 0.75^2; relu alone: 0.5^2) survives a dropout or
    a relu after it, beside the per-entry atom they add (read as per-entry only, the norm had predicted W2 and the
    readout 1.3-1.7x measured): refused; over 32 hidden units the row atom is within the Jensen gap and read."""
    with pytest.raises(UnsupportedFirstStepError, match=ROW_ATOM_REFUSAL + f" with probability {mass}"):
        predicted_gain(row_atom_after(2, after, eps), optimizer, {**MLP_BASE, "hidden": 2})
    assert predicted_gain(row_atom_after(32, after, eps), optimizer, {**MLP_BASE, "hidden": 32}) > 0
