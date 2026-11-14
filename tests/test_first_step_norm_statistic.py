"""`Norm.first_step` reads its statistic m by its derived row law (`Stat.row`): over i.i.d. Gaussian rows of one variance it
averages 1/(m + eps) over chi^2_dof (`step_constants.chi2_mean`; E 1/m = dof/(dof - 2) / E m, a third more at QK-norm's
head_dim 8, findings 2026-11-12), over a normalised row m is fixed, else m is read at its mean (stated). A norm's signal
has no radial part left for the norm before it (the projection applies once). Checked on the executed op and on the
shipped first step, each against a mutant: the concentration step (m at its mean) and the projection applied twice."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import special

from tensor_engine import ADAM, SGD, Graph, derive_for, parameterize
from tensor_engine import step_constants
from tensor_engine.errors import FirstStepRefused
from tensor_engine.primitives import norm as norm_module
from tensor_engine.primitives.norm import NORM_STATISTIC_AT_MEAN, Norm
from tensor_engine.step_constants import GAUSSIAN_ROWS, Stat, chi2_mean
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import _ratios_of, measure_first_step
from tests.step_constants_cases import hashed_seeds, predict, sampling_sds

SEED_BLOCK = 13                     # `hashed_seeds` block of this file
BASE = {"feats": 32, "heads": 4, "head": 8, "d": 32, "out": 16}
BATCH, SEQ, SEEDS = 4, 8, 48
# model error budgets, set from measurement (48 seeds): W's gain through the head norm is within 0.6% (Adam) and 2.3%
# (SGD); without the norm 3% and 9% low (the readout's signals are coherent across the K = 32 uses, read as
# independent), which the paired ratio does not cancel
GAIN_BUDGET, RATIO_BUDGET = 0.05, 0.10


def concentrated(monkeypatch):
    """Mutant: the statistic at its mean (the rule before findings 2026-11-12)."""
    monkeypatch.setattr(step_constants, "chi2_mean", lambda h, ms, dof, eps: h(ms))


def projected_twice(monkeypatch):
    """Mutant: a norm's signal forgets that the norm after it removed its radial part."""
    monkeypatch.setattr(norm_module, "already_removed", lambda g, tensor, dims: frozenset())


def backward_factor(kind, n, stated, row=GAUSSIAN_ROWS):
    """The rule's ms(dx) / ms(u) for unit-RMS input entries and eps = 0."""
    graph = Graph()
    op = graph.norm(graph.input("x", graph.dim("d", width=1)), "norm", gain=False, kind=kind, eps=0.0).producer
    sc = SimpleNamespace(ctx=SimpleNamespace(numel=lambda dims: n), state=stated.append)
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


def test_an_infinite_inverse_moment_is_refused():
    """Two Gaussian entries without eps: m ~ chi^2_2 / 2 is exponential, E 1/m diverges."""
    with pytest.raises(FirstStepRefused, match="infinite under the chi"):
        backward_factor("rms", 2, [])


def per_head(norm, twice=False):
    """x -> RMSNorm -> W (heads x head) -> [RMSNorm over each head [twice]] -> merged -> readout. The input norm fixes
    W's input statistic, so W's outputs are i.i.d. Gaussian rows (as a Q / K projection after the block's norm)."""
    g = Graph()
    feats, heads, head, d, out = g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1), g.dim("out")
    q = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (heads, head), "W")
    if norm:
        q = g.norm(q, "head_norm", over=(head,), gain=False)
    if twice:
        q = g.norm(q, "again", over=(head,), gain=False)
    g.loss(g.linear(g.reshape(q, (d,), "merge"), out, "readout"))
    return g


def measured_gains(g, optimizer):
    derivation = derive_for(g, optimizer, init_independent_of=("depth",))
    return np.array([measure_first_step(g, optimizer, BASE, {}, batch=BATCH, seq=SEQ, seed=s,
                                        derivation=derivation).gain[("W", 0)]
                     for s in hashed_seeds(SEEDS, SEED_BLOCK)])


def test_a_norm_with_eps_near_its_mean_square_does_not_fix_its_output_statistic():
    """Its output's statistic t = m / (m + eps) varies with m, so it carries no row law (a next norm reads it at its
    mean); with a negligible eps it is fixed and the signal carries the removed radial part."""
    graph = Graph()
    d = graph.dim("d", width=1)
    stated, rows, removed = [], {}, {}
    sc = SimpleNamespace(ctx=SimpleNamespace(numel=lambda dims: 8), state=stated.append)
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


def predicted_gain(g, optimizer):
    return predict(g, optimizer, BASE, {"width": 1.0}, BATCH, SEQ).params[("W", 0)].gain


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


def with_frozen_map():
    """`per_head` with the norm, plus an untrained map of the same input behind a stop_gradient added to the merged
    heads: `derive` then solves on a copy of the graph without it (`solve.unstepped_graph`)."""
    g = Graph()
    feats, heads, head, d, out = g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1), g.dim("out")
    x = g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False)
    q = g.norm(g.linear(x, (heads, head), "W"), "head_norm", over=(head,), gain=False)
    frozen = g.stop_gradient(g.reshape(g.linear(x, (heads, head), "W_frozen"), (d,), "frozen_merge"), "sg")
    g.loss(g.linear(g.add(g.reshape(q, (d,), "merge"), frozen, "sum"), out, "readout"))
    return g


@pytest.mark.parametrize("strip", [False, True], ids=["derived", "marks stripped"])
def test_an_untrained_map_leaves_the_row_law_of_every_map_on_the_callers_graph(strip):
    """`derive` marks every use's `input_reads_weight` on the caller's graph, which the first step reads, though it
    solves on a copy: W's outputs keep their Gaussian row law and the head norm states nothing. Control: with the marks
    stripped (the copy-only marking before the fix) the norm reads its statistic at its mean."""
    g = with_frozen_map()
    derivation = derive_for(g, SGD, init_independent_of=("depth",))
    linears = [op for op in g.ops if op.kind == "linear"]
    assert all(op.attrs.get("input_reads_weight") is False for op in linears)
    if strip:
        for op in linears:
            del op.attrs["input_reads_weight"]
    model = GraphModel(g, derivation, parameterize(derivation, SGD), Shape(BASE, _ratios_of({}), {}))
    sc = step_constants.step_constants(model, SGD, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS)
    assert (NORM_STATISTIC_AT_MEAN in sc.rules_stated) == strip
