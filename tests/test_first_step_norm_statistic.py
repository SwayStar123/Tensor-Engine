"""`Norm.first_step` reads its statistic m by its derived row law (`Stat.row`): over i.i.d. Gaussian rows of one variance it
averages 1/(m + eps) over chi^2_dof (`step_constants.chi2_mean`; E 1/m = dof/(dof - 2) / E m, a third more at QK-norm's
head_dim 8), over a normalised row m is fixed, over a growing group of other rows free of atoms at 0
and per-use factors m is read at its mean (stated with its Jensen gap), else it refuses. An L2 norm is an RMS norm at
eps / n times 1 / sqrt(n), a clamped one unclamped where its clamped rows are negligible. A norm's signal has no radial
part left for the norm before it (the projection applies once). Checked on the executed op and on the shipped first
step, each against a mutant: the concentration step (m at its mean), the projection applied twice, an atom read at its
mean, an L2 norm's eps undivided by n, its gain gradient's input unscaled by 1 / sqrt(n)."""
from tensor_engine.objectives import CROSS_ENTROPY
import copy
import math
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy import integrate, special, stats

from tensor_engine import ADAM, SGD, Graph, constants, derive_for, parameterize, validate
from tensor_engine.along import Along
from tensor_engine import step_constants
from tensor_engine.errors import FirstStepRefused
from tensor_engine.exponents import ONE, Mono
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.primitives import norm as norm_module
from tensor_engine.primitives.norm import NORM_STATISTIC_AT_MEAN, Norm
from tensor_engine.step_constants import GAUSSIAN_ROWS, PointMass, Stat, chi2_mean
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_optim import DEFAULT_BETAS
from tensor_engine.validate import measure_first_step
from tests.cached import cache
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
    """Mutant: the statistic at its mean (the earlier rule)."""
    def at_mean(c, ms, dof, eps):
        return np.polynomial.polynomial.polyval(ms / (ms + eps), c) / (ms + eps)

    monkeypatch.setattr(step_constants, "chi2_mean", at_mean)


def projected_twice(monkeypatch):
    """Mutant: a norm's signal forgets that the norm after it removed its radial part."""
    monkeypatch.setattr(norm_module, "already_removed", lambda g, tensor, dims: frozenset())
    monkeypatch.setattr(Norm, "_radial_share", lambda self, op, g, whole: 1.0)


def backward_factor(kind, n, stated, row=GAUSSIAN_ROWS, eps=0.0, clamp=False, rms=1.0, along=None):
    """The rule's ms(dx) / ms(u) for input entries of RMS ``rms``."""
    graph = Graph()
    op = graph.norm(graph.input("x", graph.dim("d", width=1)), "norm", gain=False, kind=kind, eps=eps,
                    clamp=clamp).producer
    sc = SimpleNamespace(ctx=SimpleNamespace(numel=lambda dims: n), state=stated.append)
    return Norm().first_step(op, [Stat(rms, row=row, along=along)], None, sc).backward(Stat(1.0))[0].rms ** 2


@pytest.mark.parametrize("kind", ["rms", "layer"])
def test_the_backward_averages_the_inverse_statistic_over_the_chi2_law(kind, monkeypatch):
    """For an independent isotropic cotangent E ms(dx) = ||J||_F^2 / n. At m=1, J projects onto dof-1
    directions for every row. Gaussian radii multiply the square by E 1/m = n/(dof-2). This integrates
    both draws exactly and resolves the concentration mutant's factor dof/(dof-2) down to roundoff."""
    n = 8
    dof = n if kind == "rms" else n - 1
    norm = F.rms_norm if kind == "rms" else F.layer_norm
    x = torch.arange(n, dtype=torch.float64)
    numerator = x if kind == "rms" else x - x.mean()
    jacobian = torch.autograd.functional.jacobian(lambda u: norm(u, (n,), eps=0.0), x / numerator.square().mean().sqrt())
    exact = jacobian.square().sum().item() / (dof - 2)
    assert exact == pytest.approx((dof - 1) / (dof - 2), rel=1e-12)
    stated = []
    assert backward_factor(kind, n, stated) == pytest.approx(exact, rel=1e-12)
    assert stated == []                                 # the chi^2 law is derived, not assumed
    concentrated(monkeypatch)
    assert backward_factor(kind, n, []) == pytest.approx(exact * (dof - 2) / dof, rel=1e-12)


@pytest.mark.parametrize("fn", ["sigmoid", "gelu"])
def test_a_layer_norm_divides_entries_with_a_mean_by_their_fluctuations(fn, monkeypatch):
    """Entries with mean m of their RMS (an activation's output, `Along.mean`): a LayerNorm's statistic is their
    fluctuations' rms^2 (1 - m^2)(1 - 1/n), so its backward keeps 1 / (1 - m^2) more than the full mean square gives
    (sigmoid 6.8x, gelu 1.23x; measured through the shipped first step: W's gradient RMS 0.38 / 0.90 of torch's
    before). Against torch's layer_norm backward on sigmoid / gelu rows of 512 entries, and the full-mean-square mutant."""
    n, rows = 512, 4000
    generator = torch.Generator().manual_seed(7)
    x = getattr(torch.nn.functional, fn)(torch.randn(rows, n, dtype=torch.float64, generator=generator))
    x.requires_grad_(True)
    u = torch.randn(rows, n, dtype=torch.float64, generator=generator)
    F.layer_norm(x, (n,), eps=0.0).backward(u)
    measured = (x.grad.square().mean() * x.detach().square().mean()).item()     # per unit input mean square
    along = Along(constants.act_mean(fn))
    stated = []
    assert backward_factor("layer", n, stated, row=None, along=along) == pytest.approx(measured, rel=0.02)
    assert stated == [NORM_STATISTIC_AT_MEAN]           # the mean is derived: no uncorrelated-coordinates premise
    monkeypatch.setattr(norm_module, "expected_statistic", lambda centred, rms, mean, n: rms ** 2 * (1 - 1 / n))
    assert backward_factor("layer", n, [], row=None, along=along) != pytest.approx(measured, rel=0.1)


@pytest.mark.parametrize("shift", [None, 1.0])
def test_a_layer_norm_of_independent_positions_with_a_mean_is_uncorrelated(shift):
    """The shared mean an activation's output (sigmoid's, shifted by 1 or not) carries across independent positions is
    what a LayerNorm removes: the first step's forward statistics, from the activation's derived `Along.mean`, give its
    output uncorrelated positions (read by its readout's gradient: over-stated 1.5x at 8 positions before, measured).
    A shift's correlation keeps its cross term 2 c E x (without it the centred correlation read -0.74)."""
    g = Graph()
    h = g.act(g.linear(g.norm(g.input("x", g.dim("feats"), encoding="dense"), "in_norm", gain=False),
                       g.dim("d", width=1), "W"), "sigmoid", name="a")
    h = h if shift is None else g.offset(h, "shifted", value=shift)
    g.loss(g.linear(g.norm(h, "ln", gain=False, kind="layer", eps=0.0), g.dim("out"), "readout"), CROSS_ENTROPY)
    forward = predict(g, ADAM, BASE, {"width": 1.0}, BATCH, SEQ).forward
    # two certified readings of m^2 (the correlation map at 0, the moments), each within `MOMENT_TOLERANCE`
    assert forward["a"][0].rho == pytest.approx(constants.act_mean("sigmoid") ** 2, rel=constants.MOMENT_TOLERANCE)
    assert forward["ln"][0].rho == pytest.approx(0.0, abs=constants.MOMENT_TOLERANCE)


def test_rows_without_a_derived_law_read_the_statistic_at_its_mean_and_say_so():
    stated = []
    assert backward_factor("rms", 8, stated, row=None) == pytest.approx(7 / 8)
    assert stated == [NORM_STATISTIC_AT_MEAN]


def test_chi2_laplace_encloses_the_exponential_law():
    """For two entries m is exponential: E 1/(m+eps) = exp(eps) E1(eps)."""
    eps = 1e-6
    low, high = step_constants._chi2_entry(Fraction(1), Fraction(eps), 0, 0)
    assert low <= math.exp(eps) * special.exp1(eps) <= high
    assert chi2_mean((1,), 1.0, 2.0, eps) == float((low + high) / 2)


@pytest.mark.parametrize("eps", [0.0, 1e-12])
@pytest.mark.parametrize("n", [1, 2])
def test_an_inverse_moment_finite_only_through_eps_is_refused(n, eps):
    """At most two Gaussian entries: m ~ chi^2_n / n has E 1/m infinite, finite only through eps < E m."""
    with pytest.raises(FirstStepRefused, match="Gaussian entries.*infinite without eps"):
        backward_factor("rms", n, [], eps=eps)


def per_head(norm, twice=False, eps=1e-12, kind="rms", gain=False, clamp=False):
    """x -> RMSNorm -> W (heads x head) -> [RMSNorm over each head [twice]] -> merged -> readout. The input norm fixes
    W's input statistic, so W's outputs are i.i.d. Gaussian rows (as a Q / K projection after the block's norm)."""
    g = Graph()
    feats, heads, head, d, out = g.dim("feats"), g.dim("heads"), g.dim("head", width=1), g.dim("d", width=1), g.dim("out")
    q = g.linear(g.norm(g.input("x", feats, encoding="dense"), "in_norm", gain=False), (heads, head), "W")
    if norm:
        q = g.norm(q, "head_norm", over=(head,), gain=gain, eps=eps, kind=kind, clamp=clamp)
    if twice:
        q = g.norm(q, "again", over=(head,), gain=False)
    g.loss(g.linear(g.reshape(q, (d,), "merge"), out, "readout"), CROSS_ENTROPY)
    return g


@cache
def _setup(g, optimizer):
    """The same coefficients for every seed and the clean and mutated first-step predictions."""
    derivation = derive_for(g, optimizer, init_independent_of=("depth",))
    return derivation, parameterize(derivation, optimizer)


def measured_gains(g, optimizer, base=BASE, key=("W", 0)):
    derivation, rules = _setup(g, optimizer)

    def rendered(d, opt):
        assert d is derivation and opt is optimizer
        return rules  # validate._unrefused copies every rule for each new model

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(validate, "parameterize", rendered)
        return np.array([measure_first_step(g, optimizer, base, {}, batch=BATCH, seq=SEQ, seed=s,
                                            derivation=derivation).gain[key]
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
    k = sampling_sds(len(values), comparisons)
    return abs(predicted / values.mean() - 1) > budget + k * values.std(ddof=1) / np.sqrt(len(values)) / values.mean()


def predicted_gain(g, optimizer, base=BASE, key=("W", 0)):
    d, rules = _setup(g, optimizer)
    model = GraphModel(g, d, rules, Shape(base, validate._ratios_of({"width": 1.0}), {}))
    return step_constants.step_constants(model, optimizer, batch=BATCH, seq_len=SEQ, betas=DEFAULT_BETAS).params[key].gain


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
    measured = measured_gains(g, optimizer, base)
    monkeypatch.setattr(norm_module, "inverse_bounded", lambda dof, eps, ms: True)
    assert beyond(predicted_gain(g, optimizer, base), measured, GAIN_BUDGET, 2)


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_a_per_head_norm_raises_the_gain_of_the_map_before_it(optimizer, monkeypatch):
    """W's first-step gain with the per-head norm, absolutely and over the gain without it, paired by seed: the norm
    raises it (QK-norm's sign flip), measured beyond its sampling margin and predicted; the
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


def eps_undivided(monkeypatch):
    """Mutant: an L2 norm's eps added to the mean square m as is, not as eps / n (sqrt(n m + eps) = sqrt(n) sqrt(m + eps / n))."""
    rule = Norm.first_step

    def first_step(self, op, xs, y, sc):
        scaled_op = copy.copy(op)
        scaled_op.attrs = {**op.attrs, "eps": op.attrs["eps"] * norm_module.reduction_count(op, sc.ctx)}
        return rule(self, scaled_op, xs, y, sc)
    monkeypatch.setattr(Norm, "first_step", first_step)


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_an_l2_norm_is_an_rms_norm_at_eps_over_n_scaled_by_one_over_sqrt_n(optimizer, monkeypatch):
    """Over 8 Gaussian entries of mean square about 1, eps 8 puts t = m / (m + eps / n) at 1/2: W's gain through the
    head norm matches the executed step; eps added to m undivided predicts it 2x (Adam) and 4x (SGD) low."""
    g = per_head(True, eps=8.0, kind="l2")
    measured = measured_gains(g, optimizer)
    assert not beyond(predicted_gain(g, optimizer), measured, GAIN_BUDGET, 2)
    eps_undivided(monkeypatch)
    assert beyond(predicted_gain(g, optimizer), measured, GAIN_BUDGET, 2)


def xhat_unscaled(monkeypatch):
    """Mutant: an L2 norm's gain gradient reads its input (the normalised rows) at RMS 1 per entry, not 1 / sqrt(n)."""
    rule = Norm.first_step

    def first_step(self, op, xs, y, sc):
        out = rule(self, op, xs, y, sc)
        n = norm_module.reduction_count(op, sc.ctx)

        def gradient(g):
            law = out.gradient(g)
            x = replace(law.x, rms=law.x.rms * math.sqrt(n))
            return replace(law, x=x, columns=step_constants.dense_columns(1, law.uses, x))
        return out if out.gradient is None else replace(out, gradient=gradient)
    monkeypatch.setattr(Norm, "first_step", first_step)


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_an_l2_norms_gain_reads_its_normalised_input_at_one_over_sqrt_n(optimizer, monkeypatch):
    """The gain parameter's own first-step gain: its input y has mean square t / n; read at t the prediction misses."""
    g, key = per_head(True, eps=8.0, kind="l2", gain=True), ("head_norm", 0)
    measured = measured_gains(g, optimizer, key=key)
    assert not beyond(predicted_gain(g, optimizer, key=key), measured, GAIN_BUDGET, 2)
    xhat_unscaled(monkeypatch)
    assert beyond(predicted_gain(g, optimizer, key=key), measured, GAIN_BUDGET, 2)


def test_a_clamped_l2_norm_with_a_negligible_clamp_has_the_unclamped_rules_coefficients():
    """F.normalize's clamp at 1e-12 binds on rows of probability below 1e-26 over 8 Gaussian entries: the rule is the
    clamp-free one (eps 0), and says it left the clamped rows out."""
    stated = []
    assert backward_factor("l2", 8, stated, eps=1e-12, clamp=True) == backward_factor("l2", 8, [], eps=0.0)
    assert stated == [norm_module.NORM_CLAMP_NEGLIGIBLE]


def test_the_clamp_tail_bounds_are_the_chi2_ones_at_n_8_and_t_1():
    """P(chi^2_8 < 1) <= (1/2)^4 / 4! and E[1/u; u < 1] <= 1 / (3 2^4 3!) (the density's e^(-u/2) <= 1), each above the
    exact value; at ms 1, floor 1 the relative error is (8 P + 8 E[1/u; u < 1]) 6."""
    log_p, log_relative = norm_module.clamp_error(8, 1.0, 1.0)
    bound_p, bound_inverse = 0.5 ** 4 / 24, 1 / (3 * 2 ** 4 * 6)
    assert log_p == pytest.approx(math.log(bound_p))
    assert math.exp(log_relative) == pytest.approx((8 * bound_p + 8 * bound_inverse) * 6)
    assert stats.chi2.cdf(1, 8) <= bound_p
    assert integrate.quad(lambda u: stats.chi2.pdf(u, 8) / u, 0, 1)[0] <= bound_inverse


@pytest.mark.parametrize(("n", "rms", "eps", "match"), [
    (8, 1.0, 1.0, r"clamped rows \(probability at most 0\.\d+\) change the step by up to .* beyond 0\.0001"),
    (1000, 0.01, 1.0, "beyond 0.0001"),             # floor^2 / ms large: no overflow
    (8, 1e-3, 1e-200, None),                        # floor^2 underflows: no log(0), within tolerance
    (8, 0.0, 1e-12, "zero input"),
    (2, 1.0, 1e-12, "law of its clamped rows"),
])
def test_a_clamp_that_is_not_negligible_is_refused(n, rms, eps, match):
    if match is None:
        backward_factor("l2", n, [], eps=eps, clamp=True, rms=rms)
        return
    with pytest.raises(FirstStepRefused, match=match):
        backward_factor("l2", n, [], eps=eps, clamp=True, rms=rms)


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
    measured = measured_gains(g, optimizer, base)
    atoms_at_mean(monkeypatch)
    assert beyond(predicted_gain(g, optimizer, base), measured, GAIN_BUDGET, 2)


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
    g = copied_rows()
    with pytest.raises(UnsupportedFirstStepError, match=r"\}: copy_norm: its rows' mean square carries per-use"):
        predicted_gain(g, optimizer, COPY_BASE)
    measured = measured_gains(g, optimizer, COPY_BASE)
    rule = Norm.first_step
    monkeypatch.setattr(Norm, "first_step", lambda self, op, xs, y, sc: rule(
        self, op, [replace(x, gated=False) for x in xs], y, sc))
    assert beyond(predicted_gain(g, optimizer, COPY_BASE), measured, GAIN_BUDGET, 2)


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


@pytest.mark.parametrize("dof", [1, 100000000])
@pytest.mark.parametrize("j", [1, 2])
def test_chi2_powers_enclose_independent_log_density(dof, j):
    """The one-entry singularity and a density peak narrower than the Laplace quadrature mesh."""
    import mpmath as mp
    k = Fraction(dof, 2)
    low, high = step_constants._chi2_entry(k, k, j, 0)
    with mp.workdps(40):
        shape = mp.mpf(dof) / 2

        def density(x):
            w = x / mp.sqrt(shape)
            return mp.exp(shape * (w - mp.expm1(w)))

        def integrand(x):
            m = mp.exp(x / mp.sqrt(shape))
            return density(x) * m ** j / (1 + m) ** (j + 1)

        grid = [-160, -12, -3, 0, 3, 12, 24]
        reference = mp.quad(integrand, grid) / mp.quad(density, grid)
        assert mp.mpf(low.numerator) / low.denominator <= reference <= mp.mpf(high.numerator) / high.denominator
    assert chi2_mean([0.] * j + [1.], 1., dof, 1.) == float((low + high) / 2)
