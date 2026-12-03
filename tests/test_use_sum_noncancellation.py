"""Exact rational brackets of the sign-flip tails against the full orbit (both tails, ties, scaled floats, block
subgroups), the exact level of the shipped p-value, its level at the operating point, alignment, cancellation
(refutation) in both layouts, data pooling and explicit refusals of `validate.use_sum_noncancellation`."""
import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize, validate
from tensor_engine.assumptions import (USE_SUM_NONCANCELLATION, USE_SUM_NONCANCELLATION_BEYOND_SAMPLE, DataLaw,
                                       Rung)
from tensor_engine.exponents import Mono
from tensor_engine.frontend import trace
from tensor_engine.graph import Graph
from tensor_engine.objectives import CROSS_ENTROPY, Objective
from tensor_engine.param_geometry import sequence_uses
from tensor_engine.solve import _grows_per_example, _use_counts
from tensor_engine.validate import (ERROR_RATE, NO_LAW, SIGN_BLOCKS, PValue, ShippedModel, UserModule,
                                    _sign_flip_bounds, _unit_axes, _unit_cotangents, coherence_p_values,
                                    use_sum_noncancellation)
from tests import bands

TRIALS = 1000
EXAMPLES, UNITS, ENTRIES = 12, 16, 32       # the operating point: batch 4 x 3 seeds, 16 positions
MLP = {"in": 16, "hidden": 32, "out": 8}


def _grams(rng, shared: float = 0.0) -> list[np.ndarray]:
    """Per example, the Gram matrix of its units: independent Gaussian vectors at unequal scales plus ``shared``
    times one common unit vector (0: sign-symmetric, the null)."""
    common = rng.standard_normal(ENTRIES)
    common /= np.linalg.norm(common)
    out = []
    for _ in range(EXAMPLES):
        v = rng.standard_normal((UNITS, ENTRIES)) / math.sqrt(ENTRIES) * rng.uniform(0.2, 2.0, (UNITS, 1))
        v += shared * common
        out.append(v @ v.T)
    return out


def test_the_assumption_is_checked_and_its_remainder_stated_beside_it():
    assert USE_SUM_NONCANCELLATION.rung is Rung.CHECKABLE
    assert use_sum_noncancellation.checks == (USE_SUM_NONCANCELLATION.name,)
    assert USE_SUM_NONCANCELLATION_BEYOND_SAMPLE.rung is Rung.STATED
    d = derive_for(_dense_mlp("relu"), ADAM)
    assert USE_SUM_NONCANCELLATION.remainder is USE_SUM_NONCANCELLATION_BEYOND_SAMPLE
    for name in ("W_in", "W_out"):
        stated = d.param_stated[name]
        assert stated[stated.index(USE_SUM_NONCANCELLATION) + 1] is USE_SUM_NONCANCELLATION_BEYOND_SAMPLE
    assert {USE_SUM_NONCANCELLATION, USE_SUM_NONCANCELLATION_BEYOND_SAMPLE} <= set(d.stated)


def _orbit(grams, blocks: int) -> list[Fraction]:
    """sum_b s_b' G_b s_b in exact rationals for every s of the flips of contiguous blocks of ceil(units / ``blocks``)
    units per example; the identity's first."""
    per = []
    for g in grams:
        size, exact = max(math.ceil(len(g) / blocks), 1), [[Fraction(float(x)) for x in row] for row in g]
        per.append([sum(exact[i][j] * signs[i // size] * signs[j // size] for i in range(len(g)) for j in range(len(g)))
                    for signs in itertools.product((1, -1), repeat=math.ceil(len(g) / size))])
    return [sum(values) for values in itertools.product(*per)]


def _tails(values: list[Fraction]) -> tuple[Fraction, Fraction]:
    return (Fraction(sum(v >= values[0] for v in values), len(values)),
            Fraction(sum(v <= values[0] for v in values), len(values)))


def _vectors(rng, kind: str, units: int) -> np.ndarray:
    """Integer vectors rich in ties, floats scaled by 2**+-40, or floats each scaled by up to 2**+-500."""
    if kind == "integer":
        return rng.integers(-2, 3, (units, 2)).astype(float)
    if kind == "scaled":
        return rng.standard_normal((units, 2)) * 2.0 ** int(rng.integers(-40, 40))
    return rng.standard_normal((units, 2)) * 2.0 ** rng.integers(-500, 500, (units, 1)).astype(float)


def test_the_halves_enumerate_the_sign_group_modulo_the_global_flip_identity_first():
    for n in range(1, 9):
        signs = validate._signs(n)
        codes = (signs < 0) @ (1 << np.arange(n))
        assert (abs(signs) == 1).all() and (signs[:, 0] == 1).all() and codes[0] == 0
        assert len(set(codes.tolist())) == len(signs) == 2 ** (n - 1)


@pytest.mark.parametrize("budget", [validate.SIGN_LAW_BITS, 0])
@pytest.mark.parametrize("blocks", [SIGN_BLOCKS, 2, 3])
@pytest.mark.parametrize("kind", ["integer", "scaled", "wild"])
def test_the_bounds_enclose_the_subgroup_tails_of_the_full_orbit(blocks, kind, budget, monkeypatch):
    """Up to 3 examples of up to 5 units, 12 in all: both brackets contain the exact tails over the block subgroup,
    computed in Fraction over every flip, and both Chernoff bounds are above them, unrefined and refined at the tails
    themselves and at the error rate; with no law (``budget`` 0) the brackets are the Chernoff bounds' complements."""
    monkeypatch.setattr(validate, "SIGN_BLOCKS", blocks)
    monkeypatch.setattr(validate, "SIGN_LAW_BITS", budget)
    rng = np.random.default_rng(blocks)
    for _ in range(25):
        grams = [v @ v.T for v in (_vectors(rng, kind, int(rng.integers(1, 6))) for _ in range(rng.integers(1, 4)))]
        if sum(map(len, grams)) > 12:
            continue
        exact = _tails(_orbit(grams, blocks))
        for level in (None, ERROR_RATE, *map(float, exact)):
            for (lo, hi, chernoff), tail in zip(_sign_flip_bounds(grams, level), exact):
                assert lo <= tail <= min(hi, chernoff)


@pytest.mark.parametrize("budget", [validate.SIGN_LAW_BITS, 0])
@pytest.mark.parametrize("blocks", [SIGN_BLOCKS, 2])
@pytest.mark.parametrize("vectors", [[[[1, 2], [3, -1], [-2, 1], [1, 1]], [[1], [-2], [3], [0.5]]],
                                     [[[1.5, 0.1], [-0.3, 2.0], [0.7, -1.1]], [[0.2], [1.3], [-0.9]], [[1.0], [2.0]]]])
def test_the_shipped_p_values_have_exact_level_over_the_full_sign_orbit(vectors, blocks, budget, monkeypatch):
    """The data's every sign flip (the null's law: invariant under all of them): P(p <= a) <= a, exactly, at every
    attained a, for both tails, though the test reads only a subgroup when ``blocks`` is 2 and only Chernoff's bound
    when ``budget`` is 0; halving p breaks it, and Chernoff's least p lies below the subgroup's second-least tail."""
    monkeypatch.setattr(validate, "SIGN_BLOCKS", blocks)
    monkeypatch.setattr(validate, "SIGN_LAW_BITS", budget)
    grams = [np.asarray(v, dtype=float) @ np.asarray(v, dtype=float).T for v in vectors]
    orbit = [[g * np.outer(s, s) for g, s in zip(grams, np.split(np.array(flat), np.cumsum(list(map(len, grams)))))]
             for flat in itertools.product((-1, 1), repeat=sum(map(len, grams)))]
    found = [coherence_p_values(transformed) for transformed in orbit]
    for tail in range(2):
        p_values = [pair[tail] for pair in found]
        for alpha in {*p_values, ERROR_RATE, 0.5}:
            assert Fraction(sum(p <= alpha for p in p_values), len(orbit)) <= Fraction(alpha)
        alpha = min(p_values) / 2
        if budget:
            assert Fraction(sum(p / 2 <= alpha for p in p_values), len(orbit)) > Fraction(alpha)
        else:
            exact = sorted({_tails(_orbit(g, blocks))[tail] for g in orbit})
            assert exact[0] <= min(p_values) < exact[1], "Chernoff's least p separates the least tail from the next"


def test_the_sign_flip_null_fires_at_the_level_at_the_operating_point():
    """12 examples of 16 units under the null, refined at the level: the false confirmation (aligned tail) and false
    refutation (cancelling tail) rates are each within their binomial band (`bands.z`) of the level, the exact level
    of the full sign-flip test there (no ties: its orbit has 2**180 values) up to a bracket still straddling it at the
    finest bins, which only lowers the rate."""
    rng = np.random.default_rng(1)
    found = [coherence_p_values(_grams(rng), ERROR_RATE) for _ in range(TRIALS)]
    kinds = ("exact", "binned bound on the", "Chernoff bound on the")
    assert {p.method for pair in found for p in pair} <= {f"{kind} sign-flip tail over every unit sign"
                                                          for kind in kinds}
    rates = np.sum(np.array(found) <= ERROR_RATE, axis=0) / TRIALS
    assert all(abs(rate - ERROR_RATE) <= bands.z(2) * math.sqrt(ERROR_RATE * (1 - ERROR_RATE) / TRIALS)
               for rate in rates), rates


def test_a_shared_part_a_fraction_of_one_units_is_detected():
    p = coherence_p_values(_grams(np.random.default_rng(2), shared=0.5))[0]
    assert p < ERROR_RATE / 100 and p.method.endswith("bound on the sign-flip tail over every unit sign")


def test_aligned_units_have_the_exact_extreme_tail_over_their_group():
    """8 aligned units: 1 / 2**7; 40 in blocks of 3 (14 blocks): 1 / 2**13, the block subgroup's."""
    assert coherence_p_values([np.ones((8, 8))]) == (1 / 128, 1.0)
    upper, lower = coherence_p_values([np.ones((40, 40))])
    assert (upper, lower) == (2.0 ** -13, 1.0) and upper.method == "exact sign-flip tail over a block subgroup"
    assert coherence_p_values([np.eye(8)]) == (1.0, 1.0)


@pytest.mark.parametrize("off_diagonal", [1.0, np.nextafter(0.0, 1.0), 2.0 ** -500])
def test_dyadic_ties_survive_a_large_invariant_diagonal(off_diagonal):
    g = np.array([[2.0 ** 54, off_diagonal], [off_diagonal, 2.0 ** 54]])
    (lo, hi, above), lower, _ = _sign_flip_bounds([g], None)
    assert lo == hi == Fraction(1, 2) <= above and lower == (1, 1, 1)


def test_aligned_units_reject_at_any_scale():
    aligned = [np.ones((40, 40)) * c for c in (0.5, 1.0, 2.0, 1.5, 0.75, 1.25)]
    for scale in (1e-300, 1.0, 1e300):
        assert coherence_p_values([g * scale for g in aligned], ERROR_RATE)[0] < ERROR_RATE / 100
    assert min(coherence_p_values([np.eye(40)] * 6, ERROR_RATE)) > ERROR_RATE


def test_past_the_law_budget_chernoff_s_bound_decides():
    """4000 examples of two aligned units: the pooled law's counts would take 4000 bits, so none is formed; Chernoff's
    bound holds the exact tails 2**-4000 and 1 (its own complement the other tail's lower end), and confirms 1000
    examples of 32 aligned units (16 blocks) at once."""
    upper, lower, formed = _sign_flip_bounds([np.ones((2, 2))] * 4000, ERROR_RATE)
    assert not formed
    assert upper[0] == 0 and Fraction(1, 2 ** 4000) <= upper[2] < Fraction(1, 2 ** 3900) and upper[1] == lower[1] == 1
    assert lower[0] == 1 - upper[2] and lower[2] == 1
    p, low = coherence_p_values([np.ones((32, 32))] * 1000, ERROR_RATE)
    assert p < ERROR_RATE and p.method == f"Chernoff bound on the sign-flip tail over a block subgroup, {NO_LAW}"
    assert low == 1


def test_a_weak_shared_part_past_the_law_budget_is_decided_or_unmeasured():
    """300 examples of 32 units sharing a weak part (0.15 of each unit's spread): its binned law too coarse to
    decide within the budget, Chernoff's bound confirms it; under its null (below its median here) the cancelling
    tail's Chernoff bound puts the aligned p above the level: not shown, decided. Above its median nothing bounds p
    from below: undecided."""
    rng = np.random.default_rng(0)
    shared, null = ([v @ v.T for v in (rng.standard_normal((32, 8)) + c for _ in range(300))] for c in (0.15, 0.0))
    p = coherence_p_values(shared, ERROR_RATE)[0]
    assert p < ERROR_RATE and p.method == "Chernoff bound on the sign-flip tail over a block subgroup"
    p, low = coherence_p_values(null, ERROR_RATE)
    assert ERROR_RATE < p.least and low.method == "Chernoff bound on the sign-flip tail over a block subgroup"
    p, low = coherence_p_values([-g for g in null], ERROR_RATE)
    assert p.least == 0 < ERROR_RATE < p and low.least > ERROR_RATE


def test_a_shift_below_the_float_range_bounds_by_one():
    """Two 18-unit examples spanning 2**600 to 2**-560, their floored remainders just short of the data: the shift
    data - rest is a positive rational below the floats, so Chernoff's rate is none (its bound 1); the brackets still
    hold the exact subgroup tails."""
    g, h = np.zeros((18, 18)), np.zeros((18, 18))
    g[0, 2], g[0, 4], g[1, 4], g[0, 6] = 2.0 ** 600, 2.0 ** 551, 2.0 ** -560, 2.0 ** 551
    h[0, 2] = -(2.0 ** 600 - 2.0 ** 552)
    upper, lower, formed = _sign_flip_bounds([g, h], ERROR_RATE)
    assert formed and upper[2] == 1
    for (lo, hi, chernoff), exact in zip((upper, lower), _tails(_orbit([g, h], SIGN_BLOCKS))):
        assert lo <= exact <= min(hi, chernoff)


def test_the_chernoff_bound_holds_whatever_libm_returns(monkeypatch):
    """With no binned law, Chernoff's bound decides alone: it holds 64 aligned two-unit examples' exact tail 2**-64,
    and keeps 4 of them (exact tail 1/16) above the level, though libm's exp returns half and its log one less: libm
    only picks the rate."""
    monkeypatch.setattr(validate, "SIGN_LAW_BITS", 0)
    for module, name, wrong in ((np, "exp", lambda f: lambda x: f(x) / 2), (math, "exp", lambda f: lambda x: f(x) / 2),
                                (np, "log", lambda f: lambda x: f(x) - 1), (math, "log", lambda f: lambda x: f(x) - 1)):
        monkeypatch.setattr(module, name, wrong(getattr(module, name)))
    upper, lower, formed = _sign_flip_bounds([np.ones((2, 2))] * 64, ERROR_RATE)
    assert not formed and Fraction(1, 2 ** 64) <= upper[2] and lower == (1 - upper[2], 1, 1)
    assert coherence_p_values([np.ones((2, 2))] * 4, ERROR_RATE)[0] >= 1 / 16 > ERROR_RATE


@pytest.mark.parametrize("gram", [np.ones(3), np.ones((2, 3)), np.array([[np.nan]]), np.array([[np.inf]])])
def test_sign_flip_null_requires_finite_square_matrices(gram):
    with pytest.raises(ValueError, match="finite square Gram matrices"):
        coherence_p_values([gram])
    assert coherence_p_values([np.ones((1, 1))]) == (1.0, 1.0)


def _dense_mlp(act: str) -> Graph:
    """Dense x -> W_in -> act -> W_out, every use counted per position (a count growing along seq)."""
    g = Graph(uses=Mono.of(seq=1))
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    g.loss(g.linear(g.act(g.linear(g.input("x", d_in, encoding="dense"), n, "W_in"), act, name="h"), d_out, "W_out"),
           CROSS_ENTROPY)
    return g


def _shipped(act: str, declared=True) -> ShippedModel:
    """Positions of i.i.d. symmetric inputs, every target one class: each position's cross-entropy gradient shares
    the mean part 1/V - e_0."""
    return ShippedModel(derive_for(_dense_mlp(act), ADAM), ADAM, MLP, inputs_are_data=declared,
                        data=DataLaw(targets=(1.0,) + (0.0,) * (MLP["out"] - 1)))


def test_a_realistic_size_is_measured_and_its_methods_noted():
    """12 examples of 16 units: every unit its own block; a confirmation notes both p-values' methods."""
    relu = use_sum_noncancellation(_shipped("relu"))
    assert relu.confirmed and not relu.unmeasured and set(relu.margins) == set(relu.notes) == {"W_in", "W_out"}
    assert all(note.startswith("aligned p ") and note.count("sign-flip tail over every unit sign") == 2
               for note in relu.notes.values())
    tanh = use_sum_noncancellation(_shipped("tanh"))
    assert not tanh.unmeasured and set(tanh.partial) == {"W_in", "W_out"}
    assert all(margin == (1.0,) for margin in tanh.margins.values()), "odd output: nothing shown through tanh"
    assert all(p.startswith("alignment not shown on 12 examples of 3 seeds") and "sign-flip tail over every unit" in p
               for p in tanh.partial.values())


def test_undeclared_data_is_unmeasured_and_seeds_are_required():
    found = use_sum_noncancellation(_shipped("relu", declared=False))
    assert not found.margins and dict(found.unmeasured) == {
        name: "inputs and targets are not declared data" for name in ("W_in", "W_out")}
    with pytest.raises(ValueError):
        use_sum_noncancellation(_shipped("relu"), seeds=0)


class Net(nn.Module):
    """A tanh MLP returning its per-position loss, the sum of its outputs (``logits``: the outputs themselves)."""
    def __init__(self, width, seq, logits=False):
        super().__init__()
        self.seq, self.logits = seq, logits
        self.up = nn.Linear(16, width, bias=False)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        y = self.down(torch.tanh(self.up(x)))
        return y if self.logits else y.sum(-1)


def _module(positions: str, layout: str = "BTF", fixed: bool = False, logits: bool = False,
            objective: Objective = CROSS_ENTROPY, seq: int = 8, batch: int = 1) -> UserModule:
    """``positions``: "repeated" (one input at every position: aligned), "alternating" (it times (-1)^t: the loss's
    constant output gradient makes each position's contribution cancel its neighbour's) or "independent". ``fixed``:
    the same examples at every seed (a fixed tracing tensor). ``objective``: the logits' (``logits``)."""
    def build(width, seq):
        return Net(width, seq, logits)

    def example(model):
        generator = torch.Generator().manual_seed(0) if fixed else None
        x = torch.randn(batch, 1 if positions != "independent" else model.seq, 16, generator=generator)
        x = x.expand(batch, model.seq, 16)
        if positions == "alternating":
            x = x * torch.tensor([(-1.0) ** t for t in range(model.seq)]).view(1, -1, 1)
        return ((x.transpose(0, 1) if layout == "TBF" else x).contiguous(),)
    # outputs, or their per-position losses: both meaned over the growing positions
    objective = objective if logits else Objective("value", None, "mean", "mean")
    traced = trace(build, example, None, {"x": layout}, axes={"width": (16, 32), "seq": (seq, 2 * seq)},
                   objective=objective)
    d = derive_for(traced.graph, ADAM)
    return UserModule(build, example, traced, d, parameterize(d, ADAM), inputs_are_data=True)


PARAMS = {"up.weight", "down.weight"}


@pytest.mark.parametrize("layout", ["BTF", "TBF"])
def test_a_module_confirms_repeated_positions_in_its_layout(layout):
    """Units are positions, the example axis read from the recorded layout (TBF: axis 1), not batch entries."""
    model = _module("repeated", layout)
    found = use_sum_noncancellation(model, seeds=1)
    assert found.confirmed and set(found.margins) == PARAMS
    level = Fraction(str(ERROR_RATE)) / len(PARAMS)
    assert all(margin == (pytest.approx(float(level / Fraction(1, 128))),) for margin in found.margins.values())
    assert not use_sum_noncancellation(_module("alternating", layout), seeds=1).confirmed
    ops = [op for op in model.derivation.graph.ops if op.param is not None]
    use = model.gradients(ops, [], 0).uses[ops[0]][0]
    assert _unit_axes(ops[0], use.grad)[0] == layout.index("B")


def test_alternating_positions_refute():
    """Each position's contribution cancels its neighbour's: the coherence sits far in the null's lower tail."""
    found = use_sum_noncancellation(_module("alternating", batch=8))
    assert set(found.refuted) == PARAMS and not found.unmeasured and not found.partial
    assert all(why.startswith("the uses cancel on 24 examples of 3 seeds") for why in found.failures.values())
    assert use_sum_noncancellation(_module("repeated"), seeds=1).confirmed


def test_a_module_returning_its_logits_reads_its_declared_objective():
    """Logits under a declared cross-entropy: the backward reads it, on uniform random targets, whose residuals cancel
    the repeated inputs' alignment (not shown, never refuted); an undeclared law reads no loss: unmeasured."""
    found = use_sum_noncancellation(_module("repeated", logits=True, batch=8))
    assert not found.unmeasured and not found.refuted and set(found.partial) == PARAMS
    model = _module("repeated", logits=True, batch=8, objective=Objective(None, "sum", "mean", "mean"))
    undeclared, (boundary,) = use_sum_noncancellation(model), model.derivation.graph.return_inputs
    assert not undeclared.margins and dict(undeclared.unmeasured) == {
        name: f"{boundary.name}: its objective's law is undeclared: the backward reads no loss" for name in PARAMS}


def test_bounds_straddling_the_level_leave_the_parameter_unmeasured(monkeypatch):
    """Independent positions: within the law budget, alignment not shown (each p's lower end above the level); with
    no law, Chernoff's bounds straddle the level: undecided, unmeasured, the budget named."""
    shown = use_sum_noncancellation(_module("independent"))
    assert set(shown.partial) == PARAMS and not shown.unmeasured
    monkeypatch.setattr(validate, "SIGN_LAW_BITS", 0)
    undecided = use_sum_noncancellation(_module("independent"))
    assert not undecided.margins and set(undecided.unmeasured) == PARAMS
    assert all(why.startswith("undecided on 3 examples of 3 seeds") and why.endswith("SIGN_LAW_BITS = 0 bits")
               for why in undecided.unmeasured.values())


@pytest.mark.parametrize("formed", [True, False])
@pytest.mark.parametrize("tail", ["aligned", "cancelling"])
def test_the_undecided_reason_names_the_straddling_tail_and_its_cause(tail, formed, monkeypatch):
    """The tail whose bounds straddle the level, and whether its binned law was not formed or at its finest bins."""
    suffix = "" if formed else f", {NO_LAW}"
    open_ = PValue(0.5, f"binned bound on the sign-flip tail over every unit sign{suffix}", 0.0)
    shut = PValue(0.9, "exact sign-flip tail over every unit sign", 0.9)
    pair = (open_, shut) if tail == "aligned" else (shut, open_)
    monkeypatch.setattr(validate, "coherence_p_values", lambda grams, level: pair)
    found = use_sum_noncancellation(_module("independent"))
    cause = "its binned law at the finest bins" if formed else "no binned law formed"
    assert dict(found.unmeasured) == {name: (
        f"undecided on 3 examples of 3 seeds with distinct data: the {tail} p in [0, 0.5] ({open_.method}) about the "
        f"level 0.025; {cause} within SIGN_LAW_BITS = {validate.SIGN_LAW_BITS} bits") for name in PARAMS}


def test_seeds_repeating_the_examples_pool_them_once():
    """A fixed example of 8 aligned positions at every seed: seeds 1 and 2 add no independent examples, so three seeds
    read as one (p 2**-7); fresh examples at three seeds pool three (p 2**-21)."""
    once, thrice = (use_sum_noncancellation(_module("repeated", fixed=True), seeds=n) for n in (1, 3))
    assert once.confirmed and thrice.confirmed and once.margins == thrice.margins and once.notes == thrice.notes
    fresh = use_sum_noncancellation(_module("repeated"), seeds=3)
    assert all(fresh.margins[name][0] == 2 ** 14 * once.margins[name][0] for name in PARAMS)


def test_the_units_partition_each_use_and_their_contributions_sum_to_the_gradient():
    model = _module("independent", "TBF", batch=2)
    ops = [op for op in model.derivation.graph.ops if op.param is not None]
    found = model.gradients(ops, sorted(PARAMS), 0)
    for op in ops:
        (use,) = found.uses[op]
        axes = _unit_axes(op, use.grad)
        units = [list(_unit_cotangents(use.grad, axes, b)) for b in range(use.grad.shape[axes[0]])]
        assert [len(u) for u in units] == [model.traced.bases["seq"]] * 2
        torch.testing.assert_close(sum(c for u in units for c in u), use.grad, rtol=0, atol=0)
        assert not torch.equal(sum(units[0]), use.grad), "negative control: one example omits the other's cotangents"
        total = sum(g for u in units for c in u for g in found.contribution(op.param.name, use, c))
        ((_, leaf),) = found.stored[op.param.name]
        torch.testing.assert_close(total, leaf.grad)


def test_a_projected_use_counted_once_per_example_states_no_growing_sum():
    """Along batch, `Graph.along` maps a use counted once per example to t: its count per example (`sequence_uses`, on
    the batch factor `Graph.along` records) stays fixed, so no growing per-example sum is read (`solve._use_counts`)."""
    g = Graph(uses=Mono.of(batch=1))
    d = g.dim("d", width=1)
    g.loss(g.linear(g.input("x", d, encoding="dense"), d, "W"))
    projected = g.along({"batch": Fraction(1)})
    (op,) = projected.ops
    assert op.attrs["uses"] == Mono.of(t=1) and sequence_uses(op) == Mono()
    assert not any(_grows_per_example(count) for count in _use_counts(op, projected))


@pytest.mark.parametrize("layout", ["BTF", "TBF"])
def test_a_module_at_a_realistic_size_is_read(layout):
    found = use_sum_noncancellation(_module("repeated", layout, batch=8))
    assert found.confirmed and not found.unmeasured
    assert not use_sum_noncancellation(_module("alternating", layout, batch=8)).confirmed
