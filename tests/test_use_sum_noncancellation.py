"""Exact sign-flip calibration in both tails, alignment, cancellation (refutation) in both layouts, data pooling and
explicit refusals of `validate.use_sum_noncancellation`."""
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
from tensor_engine.validate import (ERROR_RATE, ShippedModel, UserModule, _exact_coherence_tails, _TooLarge, _unit_axes,
                                    _unit_cotangents, coherence_p_values, use_sum_noncancellation)
from tests.null_level import level_excess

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


def _sign_orbit(grams):
    for flat in itertools.product((-1, 1), repeat=sum(len(g) for g in grams)):
        at, transformed, energy = 0, [], Fraction(0)
        for g in grams:
            signs = flat[at:at + len(g)]
            at += len(g)
            transformed.append(g * np.outer(signs, signs))
            energy += sum(Fraction(float(g[i, j])) * signs[i] * signs[j]
                          for i in range(len(g)) for j in range(len(g)))
        yield transformed, energy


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


VECTORS = [[], [[[2]]], [[[0], [0]]], [[[1]] * 8], [[[1], [0.5], [2], [-1]]],
           [[[1, 2], [3, -1], [-2, 1]], [[1], [-2], [3]]]]


@pytest.mark.parametrize("vectors", VECTORS)
def test_exact_sign_flip_tails_and_calibration_against_the_full_orbit(vectors):
    grams = [np.asarray(v, dtype=float) @ np.asarray(v, dtype=float).T for v in vectors]
    orbit = list(_sign_orbit(grams))
    values = [value for _, value in orbit]
    tails = [_exact_coherence_tails(transformed) for transformed, _ in orbit]
    for tail, (compare, p_values) in enumerate(((lambda a, b: a >= b, [t[0] for t in tails]),
                                                (lambda a, b: a <= b, [t[1] for t in tails]))):
        expected = [Fraction(sum(compare(other, value) for other in values), len(values)) for value in values]
        assert p_values == expected
        for alpha in {*expected, Fraction(str(ERROR_RATE)), Fraction(1, 2)}:
            assert Fraction(sum(p <= alpha for p in p_values), len(orbit)) <= alpha
        wrong = [p / 2 for p in p_values]
        alpha = min(p_values) / 2
        assert Fraction(sum(p <= alpha for p in wrong), len(orbit)) > alpha


def _tails(vectors, lower=False):
    grams = [np.asarray(v, dtype=float) @ np.asarray(v, dtype=float).T for v in vectors]
    values = [value for _, value in _sign_orbit(grams)]
    law = {v: Fraction(values.count(v), len(values)) for v in set(values)}
    return [(sum(m for w, m in law.items() if (w <= v if lower else w >= v)), m) for v, m in law.items()]


@pytest.mark.parametrize("lower", [False, True])
@pytest.mark.parametrize("vectors,draws", [([[[1], [0.5], [2], [-1]]], 9), ([[[1, 2], [3, -1], [-2, 1]], [[1], [-2], [3]]], 9),
                                           ([[[1, 2], [3, -1], [-2, 1]], [[1], [-2], [3]]], 40)])
def test_the_drawn_p_value_has_exact_level(vectors, draws, lower):
    assert level_excess(_tails(vectors, lower), draws) <= 0


def test_the_uncorrected_drawn_p_value_breaks_the_level():
    assert level_excess(_tails([[[1, 2], [3, -1], [-2, 1]], [[1], [-2], [3]]]), 9, corrected=False) > 0


def test_beyond_the_exact_budget_the_drawn_p_values_match_the_exact_tails(monkeypatch):
    vectors = [[[1, 2], [3, -1], [-2, 1], [1, 1]], [[1], [-2], [3], [2]]]
    grams = [np.asarray(v, dtype=float) @ np.asarray(v, dtype=float).T for v in vectors]
    orbit = list(_sign_orbit(grams))
    values = [value for _, value in orbit]
    monkeypatch.setattr(validate, "EXACT_NULL_STATES", 1)
    draws = 20000
    for transformed, value in orbit[:: len(orbit) // 8]:
        exact = (sum(other >= value for other in values) / len(values), sum(other <= value for other in values) / len(values))
        with pytest.raises(_TooLarge):
            _exact_coherence_tails(transformed)
        for drawn, q in zip(coherence_p_values(transformed, draws), exact):
            assert abs(drawn - q) <= 4 * math.sqrt(q * (1 - q) / draws) + 1 / draws


@pytest.mark.slow
def test_the_drawn_sign_flip_null_fires_at_the_level_at_the_operating_point():
    """12 examples of 16 units, past the exact budget (seed-0 draws of 999): the false confirmation (aligned tail) and
    false refutation (cancelling tail) rates under the null are each within three binomial sds of the level (or below
    it: a randomisation test is conservative)."""
    rng = np.random.default_rng(1)
    found = [coherence_p_values(_grams(rng), draws=999) for _ in range(TRIALS)]
    assert {p.method for pair in found for p in pair} == {"seed-0 draw of 999"}
    fired = np.sum(np.array(found) <= ERROR_RATE, axis=0)
    sd = math.sqrt(ERROR_RATE * (1 - ERROR_RATE) / TRIALS)
    assert all(ERROR_RATE / 2 <= rate <= ERROR_RATE + 3 * sd for rate in fired / TRIALS), fired


def test_a_shared_part_a_fraction_of_one_units_is_detected_by_the_drawn_path():
    p = coherence_p_values(_grams(np.random.default_rng(2), shared=0.5))[0]
    assert p < ERROR_RATE / 100 and p.method == f"seed-0 draw of {validate.NULL_DRAWS}"


def test_aligned_units_have_the_exact_extreme_tail_and_reject():
    upper, lower = _exact_coherence_tails([np.ones((8, 8))])
    assert upper == Fraction(1, 128) < Fraction(str(ERROR_RATE)) and lower == 1
    assert coherence_p_values([np.ones((8, 8))]) == (float(upper), 1.0)
    assert coherence_p_values([np.eye(8)]) == (1.0, 1.0)


@pytest.mark.parametrize("off_diagonal", [1.0, np.nextafter(0.0, 1.0), 2.0 ** -500])
def test_dyadic_ties_survive_a_large_invariant_diagonal(off_diagonal):
    g = np.array([[2.0 ** 54, off_diagonal], [off_diagonal, 2.0 ** 54]])
    assert _exact_coherence_tails([g]) == (Fraction(1, 2), 1)


def test_the_exact_budget_is_charged_in_total():
    with pytest.raises(_TooLarge):      # tied energies: the convolution terms add up across examples
        _exact_coherence_tails([np.ones((2, 2))] * 4000)
    with pytest.raises(_TooLarge):
        _exact_coherence_tails([np.ones((40, 40))])


def test_drawn_aligned_units_reject_at_any_scale():
    aligned = [np.ones((40, 40)) * c for c in (0.5, 1.0, 2.0, 1.5, 0.75, 1.25)]
    for scale in (1e-300, 1.0, 1e300):
        assert coherence_p_values([g * scale for g in aligned], 999)[0] == 1 / 1000
    assert min(coherence_p_values([np.eye(40)] * 6, 999)) > ERROR_RATE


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


def test_a_realistic_size_is_measured_by_draws_not_refused():
    """12 examples of 16 units: far past `EXACT_NULL_STATES`, drawn."""
    relu = use_sum_noncancellation(_shipped("relu"))
    assert relu.confirmed and not relu.unmeasured and set(relu.margins) == {"W_in", "W_out"}
    tanh = use_sum_noncancellation(_shipped("tanh"))
    assert not tanh.unmeasured and set(tanh.partial) == {"W_in", "W_out"}
    assert all(margin == (1.0,) for margin in tanh.margins.values()), "odd output: nothing shown through tanh"
    assert all(p.startswith("alignment not shown on 12 examples of 3 seeds") and "(seed-0 draw of " in p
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


def test_seeds_repeating_the_examples_pool_them_once():
    """A fixed example at every seed: seeds 1 and 2 add no independent examples, so three seeds read as one."""
    once, thrice = (use_sum_noncancellation(_module("independent", fixed=True, seq=2), seeds=n) for n in (1, 3))
    assert set(thrice.partial) == PARAMS and dict(once.partial) == dict(thrice.partial)
    assert all(p.startswith("alignment not shown on 1 examples of 1 seeds") for p in thrice.partial.values())
    fresh = use_sum_noncancellation(_module("independent", seq=2), seeds=3)
    assert set(fresh.partial) == PARAMS
    assert all(p.startswith("alignment not shown on 3 examples of 3 seeds") for p in fresh.partial.values())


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
def test_a_module_at_a_realistic_size_reads_through_draws(layout):
    found = use_sum_noncancellation(_module("repeated", layout, batch=8))
    assert found.confirmed and not found.unmeasured
    assert not use_sum_noncancellation(_module("alternating", layout, batch=8)).confirmed
