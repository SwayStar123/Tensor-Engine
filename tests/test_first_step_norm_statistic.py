"""`Norm.first_step` reads its statistic m by its derived row law (`Stat.row`): over i.i.d. Gaussian rows of one variance it
averages 1/(m + eps) over chi^2_dof (`step_constants.chi2_mean`; E 1/m = dof/(dof - 2) / E m, a third more at QK-norm's
head_dim 8, findings 2026-11-12), over a normalised row m is fixed, over a growing group of other rows free of atoms at 0
and per-use factors m is read at its mean (stated with its Jensen gap), else it refuses. A norm's signal has no radial
part left for the norm before it (the projection applies once). Checked on the executed op and on the shipped first
step, each against a mutant: the concentration step (m at its mean), the projection applied twice, an atom read at
its mean."""
import math
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import special

from tensor_engine import ADAM, SGD, Graph, derive_for
from tensor_engine.assumptions import DataLaw
from tensor_engine import step_constants, validate
from tensor_engine.errors import FirstStepRefused
from tensor_engine.exponents import ONE, Mono
from tensor_engine.lost import Projection
from tensor_engine.objectives import CROSS_ENTROPY, MSE
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives import norm as norm_module
from tensor_engine.primitives.norm import NORM_STATISTIC_AT_MEAN, Norm
from tensor_engine.step_constants import (GAUSSIAN_ROWS, POPULATION_CROSS_PATHS, POPULATION_GRADIENT_MSE,
                                          POPULATION_LINEARISED, PointMass, PopulationPath, Stat, StepRule, Unavailable,
                                          chi2_mean)
from tensor_engine.validate import measure_first_step
from tests.known_misses import listed
from tests.step_constants_cases import check, hashed_seeds, predict, sampling_sds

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
    def shares(projection):
        sigma = projection.lost.covariance(projection.sigma)
        base = sigma @ projection.unit.reshape(-1, *projection.gram.shape)
        return np.einsum("gi,gi->g", projection.z, base.reshape(projection.z.shape))
    monkeypatch.setattr(Projection, "shares", shares)


def backward_factor(kind, n, stated, row=GAUSSIAN_ROWS, eps=0.0):
    """The rule's ms(dx) / ms(u) for unit-RMS input entries."""
    graph = Graph()
    op = graph.norm(graph.input("x", graph.dim("d", width=1)), "norm", gain=False, kind=kind, eps=eps).producer
    sc = SimpleNamespace(ctx=SimpleNamespace(numel=lambda dims: n), state=stated.append, layer=0)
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
    assert stated == []                                 # the chi^2 law is derived, not assumed
    concentrated(monkeypatch)
    assert abs(backward_factor(kind, n, []) - per_row.mean()) > margin


def test_rows_without_a_derived_law_read_the_statistic_at_its_mean_and_say_so():
    stated = []
    assert backward_factor("rms", 8, stated, row=None) == pytest.approx(7 / 8)
    assert stated == [NORM_STATISTIC_AT_MEAN]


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
    sc = SimpleNamespace(ctx=SimpleNamespace(numel=lambda dims: 8), state=stated.append, layer=0)
    for eps in (1.0, 1e-6):
        op = graph.norm(graph.input(f"x{eps}", d), f"n{eps}", gain=False, eps=eps).producer
        rule = Norm().first_step(op, [Stat(1.0, row=GAUSSIAN_ROWS)], None, sc)
        rows[eps], removed[eps] = rule.row, rule.backward(Stat(1.0))[0].removed
    assert rows == {1.0: None, 1e-6: frozenset({d})}
    assert removed[1.0] is None and removed[1e-6] == ("x1e-06", frozenset({d}), frozenset({"radial"}))
    assert stated == []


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
    w = predict(g, SGD, BASE, {"width": 1.0}, BATCH, SEQ).params[("W", 0)]
    assert not beyond(w.gain, measured, GAIN_BUDGET, 2)
    delta = w.law.delta
    heads = BASE["heads"]
    assert delta.lost is not None
    projection = Projection(delta.lost, delta.base_ms * delta.along.second(heads), np.eye(heads), np.eye(heads))
    np.testing.assert_array_equal(projection.shares(), np.zeros(heads))
    projected_twice(monkeypatch)
    assert beyond(predicted_gain(g, SGD), measured, GAIN_BUDGET, 2)


def norm_into_damped_norm():
    """x -> RMSNorm -> W (head) -> RMSNorm -> RMSNorm of eps 1e-2 of its fixed statistic 1 -> readout: the second
    norm leaves about 1e-4 of the variance along its row direction, above the `FIXED_EPS` shortcut."""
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


POP_BASE = {"vocab": 64, "d": 32, "hidden": 64}
POP_RATIOS = {"width": 1.0}
POP_SEEDS = tuple(seed for block in range(SEED_BLOCK, SEED_BLOCK + 3) for seed in hashed_seeds(SEEDS, block))
FINAL_GAIN = ("ln_f", 0)


def population_graph(upstream="plain", *, tied=False, eps=1e-12, tail_eps=None, scale=1.0):
    g = Graph()
    vocab, d, hidden = g.dim("vocab"), g.dim("d", width=1), g.dim("hidden", width=1)
    x = g.linear(g.input("tokens", vocab), d, "embed")
    if upstream != "plain":
        h = g.norm(x, "inner", gain=upstream == "residual", eps=0.0)
        h = g.linear(g.act(g.linear(h, hidden, "up"), "relu", name="act"), d, "down")
        x = g.add(x, h, "skip") if upstream == "residual" else h
    h = g.norm(x, "ln_f", eps=eps)
    if tail_eps is not None:
        h = g.norm(h, "tail", gain=False, eps=tail_eps)
    if scale != 1.0:
        h = g.scale(h, ONE, name="scale", base_factor=scale)
    g.loss(g.linear(h, vocab, "head", shared="embed" if tied else None), CROSS_ENTROPY)
    return g


def population_measure(g, optimizer, batch, seq, monkeypatch, *, name="ln_f", sample_targets=False):
    recorded = []
    original = validate._record_pass

    def record(graph, model, inputs, *, batch, seq, data):
        conditional_f2 = 0.0
        if sample_targets:
            (logits,), rec = model(None, record=True, retain_grad=True, inputs=inputs)
            (out,) = graph.loss_inputs
            p = logits.detach().softmax(-1)
            targets = torch.multinomial(p.flatten(0, 1), 1).reshape(batch, seq)
            validate.mean_loss(graph, [logits], targets, batch).backward()
            w = model.used_parameter(out.producer, 0).detach()
            y = rec[name][0].detach()
            conditional_f2 = float((y.square() * (p @ w.square() - (p @ w).square())).sum()) / (batch * seq) ** 2
        else:
            logits, rec, out = original(graph, model, inputs, batch=batch, seq=seq, data=data)
            p = logits.detach().softmax(-1)
        recorded.append((float(model.params[f"{name}__0"].grad.sum()), float(p.square().sum(-1).mean()),
                         conditional_f2))
        return logits, rec, out

    derivation = derive_for(g, optimizer, init_independent_of=("depth",))
    with monkeypatch.context() as patch:
        patch.setattr(validate, "_record_pass", record)
        measured = [measure_first_step(g, optimizer, POP_BASE, POP_RATIOS, batch=batch, seq=seq, seed=seed,
                                       derivation=derivation) for seed in POP_SEEDS]
    return measured, np.array(recorded).T


def within_sampling(predicted, measured):
    # Split the sampling error rate across the population controls' 23 mean comparisons.
    margin = sampling_sds(len(measured), 23) * measured.std(ddof=1) / math.sqrt(len(measured))
    return abs(predicted - measured.mean()) <= margin


@pytest.mark.slow
@pytest.mark.parametrize("upstream, optimizer, batch, seq", [
    ("plain", SGD, 8, 16),
    *[("mlp", opt, b, t) for opt in (ADAM, SGD) for b, t in ((8, 16), (2, 32), (2, 4))],
])
def test_final_rms_norm_gain_includes_the_population_gradient(upstream, optimizer, batch, seq, monkeypatch):
    g = population_graph(upstream)
    predicted = predict(g, optimizer, POP_BASE, POP_RATIOS, batch, seq)
    step = predicted.params[FINAL_GAIN]
    measured, (grad_sum, p_sq, _) = population_measure(g, optimizer, batch, seq, monkeypatch)
    s2 = predicted.forward["head"][0].rms ** 2
    expected = s2 * (1 - p_sq)
    assert step.law.rows * step.law.mean == pytest.approx(s2 * (1 - predicted.p_sq))
    assert within_sampling(0, grad_sum - expected)
    assert within_sampling(step.law.rows * step.law.mean, expected)
    assert step.law.mean_sd > 0.0
    if upstream == "plain":
        n, v, k = step.law.rows, predicted.classes, batch * seq
        hit = 1 / POP_BASE["vocab"]
        angle2 = (1 + (k - 1) * (hit + (1 - hit) / n)) / k
        entry_var = n * (1 + 2 * angle2) / (n + 2) - 1
        assert (step.law.mean_sd / step.law.mean) ** 2 == pytest.approx(
            entry_var + (1 + entry_var + n * angle2) / (v - 1))
    elif batch == 8 and optimizer == SGD:
        plain = predict(population_graph(), SGD, POP_BASE, POP_RATIOS, batch, seq).params[FINAL_GAIN].law
        assert step.law.mean_sd / step.law.mean > plain.mean_sd / plain.mean
    check(predicted, measured, {"ln_f"}, CONTROL_BUDGET[optimizer])
    if batch == 8:
        assert not within_sampling(0, grad_sum)
        read = step_constants.gain_population

        def mean_free(*args, **kwargs):
            _, spread, noise = read(*args, **kwargs)
            return 0.0, spread, noise

        monkeypatch.setattr(step_constants, "gain_population", mean_free)
        mutant = predict(g, optimizer, POP_BASE, POP_RATIOS, batch, seq)
        check(mutant, measured, {"ln_f"}, CONTROL_BUDGET[optimizer], gaps={FINAL_GAIN})


@pytest.mark.slow
def test_model_sampled_targets_cancel_the_population_gradient(monkeypatch):
    g = population_graph()
    batch, seq = 8, 16
    predicted = predict(g, SGD, POP_BASE, POP_RATIOS, batch, seq)
    law = predicted.params[FINAL_GAIN].law
    measured, (grad_sum, _, conditional_f2) = population_measure(g, SGD, batch, seq, monkeypatch, sample_targets=True)
    assert within_sampling(0, grad_sum)
    assert not within_sampling(law.rows * law.mean, grad_sum)
    centred = math.sqrt((1 - predicted.p_sq) / (1 - 1 / predicted.classes))
    noise = replace(law, mean=0.0, mean_sd=0.0, delta=step_constants.scaled(law.delta, centred))
    assert within_sampling(noise.grad_f2(), conditional_f2)
    assert within_sampling(0, np.array([m.grad_f2[FINAL_GAIN] for m in measured]) - conditional_f2)
    assert not within_sampling(law.grad_f2(), conditional_f2)


@pytest.mark.slow
@pytest.mark.parametrize("upstream, tail, name", [("residual", False, "inner"), ("plain", True, "ln_f")])
def test_a_later_eps_free_norm_cuts_the_population_mean(upstream, tail, name, monkeypatch):
    g = population_graph(upstream, eps=0.0, tail_eps=0.0 if tail else None)
    batch, seq = 8, 16
    predicted = predict(g, SGD, POP_BASE, POP_RATIOS, batch, seq)
    law = predicted.params[(name, 0)].law
    _, (grad_sum, _, _) = population_measure(g, SGD, batch, seq, monkeypatch, name=name)
    assert law.mean == 0.0
    if not tail:
        assert within_sampling(0, grad_sum)
    else:
        assert np.max(np.abs(grad_sum)) < 1e-14

    # The isotropic mutant infers a mean from the backward variance at the gain output.
    ms = predicted.backward[name][0]
    monkeypatch.setattr(step_constants, "population_gradient", lambda sc, op, g, energy, multiplier:
                        ms * sc.loss_rows * energy * multiplier / sc.loss_energy)
    mutant = predict(g, SGD, POP_BASE, POP_RATIOS, batch, seq).params[(name, 0)].law
    assert not within_sampling(mutant.rows * mutant.mean, grad_sum)


@pytest.mark.slow
def test_population_mean_pulls_back_the_head_inputs_radial_share(monkeypatch):
    g = population_graph(eps=0.0, tail_eps=1.0, scale=2.0)
    batch, seq = 8, 16
    predicted = predict(g, SGD, POP_BASE, POP_RATIOS, batch, seq)
    _, (grad_sum, p_sq, _) = population_measure(g, SGD, batch, seq, monkeypatch)
    law = predicted.params[FINAL_GAIN].law
    expected = predicted.forward["head"][0].rms ** 2 * (1 - p_sq)
    assert within_sampling(law.rows * law.mean, expected / 2)
    assert within_sampling(0, grad_sum - expected / 2)
    assert not within_sampling(0, grad_sum - expected)


def test_a_tied_head_refuses_population_gradient():
    g = population_graph(tied=True)
    measured = measure_first_step(g, SGD, POP_BASE, POP_RATIOS, batch=2, seq=4)
    assert measured.grad_f2[FINAL_GAIN] > 0.0
    with pytest.raises(FirstStepRefused, match="tied|untie"):
        predict(g, SGD, POP_BASE, POP_RATIOS, 2, 4)
    assert predict(population_graph(), SGD, POP_BASE, POP_RATIOS, 2, 4).params[FINAL_GAIN].law.mean > 0.0


def test_a_nonindependent_head_reads_the_population_term_linearised_and_states_it(monkeypatch):
    from tensor_engine import provenance

    g = population_graph()
    private = provenance.private_draw
    head = g.tensors["head"].producer
    monkeypatch.setattr(provenance, "private_draw", lambda op, prov: op is not head and private(op, prov))
    predicted = predict(g, SGD, POP_BASE, POP_RATIOS, 2, 4)
    assert POPULATION_LINEARISED in predicted.stated
    assert predicted.params[FINAL_GAIN].law.mean > 0


BRANCH_BASE = {"vocab": 16, "d": 32}
BRANCH_SEEDS = hashed_seeds(96, SEED_BLOCK + 3)
BRANCH_BUDGET = {"adam": 0.15, "sgd": 0.25}


def branch_graph(final_norm: bool, loss, zero_branch: bool = False) -> Graph:
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    branch = g.linear(g.act(g.linear(g.norm(h, "ln1"), d, "W_up"), "relu", name="r"), d, "W_down",
                      zero_init=zero_branch)
    h = g.add(h, branch, "res")
    g.loss(g.linear(g.norm(h, "ln_f") if final_norm else h, vocab, "head"), loss)
    return g


def branch_check(g, optimizer, data, gaps=()):
    """Every parameter's gain against the executed step at `BRANCH_SEEDS`."""
    predicted = predict(g, optimizer, BRANCH_BASE, POP_RATIOS, 2, 4, data=data)
    derivation = derive_for(g, optimizer, init_independent_of=("depth",))
    measured = [measure_first_step(g, optimizer, BRANCH_BASE, POP_RATIOS, batch=2, seq=4, seed=seed, data=data,
                                   derivation=derivation) for seed in BRANCH_SEEDS]
    check(predicted, measured, {name for name, _ in predicted.params}, BRANCH_BUDGET[optimizer.name], gaps)
    return predicted


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_residual_stack_without_a_final_norm_reads_ln1s_population_mean_linearised(optimizer):
    """No final norm: the head input's energy pulls back through the residual add (fresh summands) but not through
    the branch's linear maps, so ln1's population mean is read through the logits' Jacobian (stated): every gain within
    budget at 2 x 4, and ln1's at 64 x 32, where that mean dominates."""
    g = branch_graph(False, CROSS_ENTROPY)
    predicted = branch_check(g, optimizer, None)
    assert POPULATION_LINEARISED in predicted.stated
    assert predicted.params["ln1", 0].law.mean > 0
    batch, seq = 64, 32
    predicted = predict(g, optimizer, BRANCH_BASE, POP_RATIOS, batch, seq)
    derivation = derive_for(g, optimizer, init_independent_of=("depth",))
    measured = [measure_first_step(g, optimizer, BRANCH_BASE, POP_RATIOS, batch=batch, seq=seq, seed=seed,
                                   derivation=derivation) for seed in BRANCH_SEEDS]
    check(predicted, measured, {"ln1"}, BRANCH_BUDGET[optimizer.name])


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_squared_error_reads_the_final_gains_population_mean_by_stein(optimizer, monkeypatch):
    """A squared error on a linear head: Stein's divergence 2 V gives ln_f's population mean; every gain within budget,
    and ln_f's misses without it under Adam."""
    data = DataLaw(gaussian_target_rms=1.0)
    g = branch_graph(True, MSE)
    predicted = branch_check(g, optimizer, data)
    assert POPULATION_GRADIENT_MSE in predicted.stated
    assert predicted.params[FINAL_GAIN].law.mean != 0
    if optimizer is ADAM:
        monkeypatch.setattr(step_constants, "population_gradient", lambda *args: 0.0)
        branch_check(g, optimizer, data, gaps={FINAL_GAIN})


SPREAD_GAPS = listed("first-step population spread gaps")


def test_the_gains_behind_a_final_norm_at_64_by_32_are_listed_misses():
    """Behind ln_f the population term's Stein mean is 0, but its value given the head draw is coherent over the 2048
    uses: every gain but ln_f's is under-predicted (listed); the test fails once a gap closes or ln_f's opens."""
    g = branch_graph(True, CROSS_ENTROPY)
    predicted = predict(g, ADAM, BRANCH_BASE, POP_RATIOS, 64, 32)
    derivation = derive_for(g, ADAM, init_independent_of=("depth",))
    measured = [measure_first_step(g, ADAM, BRANCH_BASE, POP_RATIOS, batch=64, seq=32, seed=seed,
                                   derivation=derivation) for seed in BRANCH_SEEDS]
    gaps = {(name, 0) for name, _ in predicted.params
            if ("branch_graph final norm", "cross_entropy", "adam", 64, 32, name) in SPREAD_GAPS}
    check(predicted, measured, {name for name, _ in predicted.params}, BRANCH_BUDGET["adam"], gaps)


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_zero_init_residual_branch_derives_and_matches_the_executed_step(optimizer):
    """A zero-init branch output is a zero summand of the residual add: its probe component is zero, the stream's
    lost directions pass to the other summand, and every gain is within budget."""
    predicted = branch_check(branch_graph(True, CROSS_ENTROPY, zero_branch=True), optimizer, None)
    assert predicted.params["W_down", 0].gain > 0


@pytest.mark.parametrize("underived", [None, 1, 2])
def test_population_energy_adds_fanout_contributions_and_preserves_refusals(underived):
    inputs = ((), (0,), (0,), (1, 2), (3,))
    instances = [(SimpleNamespace(kind="map", output=SimpleNamespace(name=f"x{i}")), 0, ins)
                 for i, ins in enumerate(inputs)]
    rules = [StepRule(None, energy_scale=None if i == underived else scale)
             for i, scale in enumerate((None, 2.0, 3.0))]
    rules += [StepRule(None, input_energy_scales=(4.0, 5.0)), StepRule(None, head_variance=0.5)]
    path = step_constants._population_paths(instances, rules, 4, 0.25, 8, POPULATION_GRADIENT_MSE)[0]
    if underived is None:
        assert path == PopulationPath(0.25 * 0.5 * (4.0 * 2.0 + 5.0 * 3.0), 8,
                                      stated=frozenset({POPULATION_GRADIENT_MSE, POPULATION_CROSS_PATHS}))
    else:
        assert path == Unavailable(f"the head input's energy pullback through map at x{underived} is underived", 0.25)


def test_lerp_population_terms_follow_the_head_input_energy():
    def law(cut):
        g = Graph()
        d, vocab = g.dim("d", width=1), g.dim("vocab")
        a, b = (g.input(name, d, encoding="dense") for name in ("a", "b"))
        y = g.lerp(a, b, "lerp", "weight", dims=(d,))
        g.loss(g.linear(g.norm(y, "cut", gain=False, eps=0.0) if cut else y, vocab, "head"), CROSS_ENTROPY)
        return predict(g, SGD, POP_BASE, POP_RATIOS, 2, 4).params["weight", 0].law

    direct, after_norm = law(False), law(True)
    assert direct.mean < 0.0 < direct.mean_sd
    assert after_norm.mean == after_norm.mean_sd == 0.0 < after_norm.grad_f2()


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
    """The statistic varies per use, and bypassing that guard still leaves the copy adjoint underived."""
    g = copied_rows()
    with pytest.raises(UnsupportedFirstStepError,
                       match=r"op kind 'norm'.*\}: copy_norm: its rows' mean square carries per-use factors"):
        predicted_gain(g, optimizer, COPY_BASE)
    rule = Norm.first_step
    monkeypatch.setattr(Norm, "first_step", lambda self, op, xs, y, sc: rule(
        self, op, [replace(x, gated=False) for x in xs], y, sc))
    with pytest.raises(UnsupportedFirstStepError, match=r"op kind 'expand'.*lost directions are not derived "
                       r"\(the copy sum does not transport these lost directions\)$"):
        predicted_gain(g, optimizer, COPY_BASE)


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
