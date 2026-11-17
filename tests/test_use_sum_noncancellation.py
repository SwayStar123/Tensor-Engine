"""Exact sign-flip calibration, alignment and cancellation in both layouts, data pooling and explicit refusals."""
import itertools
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
from tensor_engine.validate import (ERROR_RATE, ShippedModel, UserModule, _coherence_bound, _exact_coherence_tail,
                                    _TooLarge, _unit_axes, _unit_cotangents, coherence_p_value,
                                    use_sum_noncancellation)

MLP = {"in": 16, "hidden": 32, "out": 8}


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
    p_values = [_exact_coherence_tail(transformed) for transformed, _ in orbit]
    expected = [Fraction(sum(other >= value for other in values), len(values)) for value in values]
    assert p_values == expected
    strict = [Fraction(sum(other > value for other in values), len(values)) for value in values]
    assert p_values != strict, "negative control: strict tails lose the probability of ties"
    for alpha in {*expected, Fraction(str(ERROR_RATE)), Fraction(1, 2)}:
        assert Fraction(sum(p <= alpha for p in p_values), len(orbit)) <= alpha
    wrong = [p / 2 for p in p_values]
    alpha = min(p_values) / 2
    assert Fraction(sum(p <= alpha for p in wrong), len(orbit)) > alpha


@pytest.mark.parametrize("vectors", VECTORS)
def test_the_bound_covers_the_exact_tail_on_every_outcome(vectors):
    grams = [np.asarray(v, dtype=float) @ np.asarray(v, dtype=float).T for v in vectors]
    pairs = [(float(_exact_coherence_tail(transformed)), _coherence_bound(transformed))
             for transformed, _ in _sign_orbit(grams)]
    assert all(exact <= bound <= 1 for exact, bound in pairs)
    if len(grams) and any(exact < 1 for exact, _ in pairs):
        assert any(bound < 1 for _, bound in pairs), "the bound must not be vacuous"
        assert any(bound / 2 < exact for exact, bound in pairs), "negative control: half the bound is invalid"


def test_aligned_units_have_the_exact_extreme_tail_and_reject():
    p = _exact_coherence_tail([np.ones((8, 8))])
    assert p == Fraction(1, 128) < Fraction(str(ERROR_RATE))
    assert p != Fraction(1, 256), "negative control: both global signs attain the maximum"
    assert coherence_p_value([np.ones((8, 8))]) == float(p)
    assert coherence_p_value([np.eye(8)]) == 1


@pytest.mark.parametrize("off_diagonal", [1.0, np.nextafter(0.0, 1.0), 2.0 ** -500])
def test_dyadic_ties_survive_a_large_invariant_diagonal(off_diagonal):
    g = np.array([[2.0 ** 54, off_diagonal], [off_diagonal, 2.0 ** 54]])
    assert _exact_coherence_tail([g]) == Fraction(1, 2)
    assert _exact_coherence_tail([g]) != 1, "negative control: floating summation loses the off-diagonal signal"


def test_beyond_the_exact_budget_the_bound_stands_in_and_scales(monkeypatch):
    gram = np.ones((20, 20))
    monkeypatch.setattr(validate, "EXACT_NULL_STATES", 1)
    with pytest.raises(_TooLarge):
        _exact_coherence_tail([np.ones((2, 2))])
    monkeypatch.setattr(validate, "EXACT_NULL_STATES", 2)
    assert _exact_coherence_tail([np.ones((2, 2))]) == Fraction(1, 2)
    with pytest.raises(_TooLarge):
        _exact_coherence_tail([np.ones((2, 2)), np.ones((2, 2))])
    assert coherence_p_value([gram]) == _coherence_bound([gram]) < ERROR_RATE
    assert coherence_p_value([np.eye(20)]) == 1
    assert coherence_p_value([gram] * 64) < 1e-100, "pooled examples keep the bound's power"
    assert coherence_p_value([np.ones((2, 2))] * 3) == _coherence_bound([np.ones((2, 2))] * 3)
    monkeypatch.setattr(validate, "EXACT_NULL_STATES", 65536)
    assert coherence_p_value([np.ones((2, 2))] * 4000) > 0, "the exact path refuses at its total, not per example"


def test_the_bound_rejects_aligned_units_at_any_scale():
    rng = np.random.default_rng(0)
    aligned = [np.ones((40, 40)) * rng.uniform(0.5, 2) for _ in range(6)]
    assert _coherence_bound(aligned) < ERROR_RATE / 100
    for scale in (1e-310, 1e306):
        assert _coherence_bound([g * scale for g in aligned]) == pytest.approx(_coherence_bound(aligned))
    assert coherence_p_value([np.ones((2, 2))] * 1200) > 0, "a p-value of 0 does not bound its tail"


@pytest.mark.parametrize("gram", [np.ones(3), np.ones((2, 3)), np.array([[np.nan]]), np.array([[np.inf]])])
def test_sign_flip_null_requires_finite_square_matrices(gram):
    with pytest.raises(ValueError, match="finite square Gram matrices"):
        coherence_p_value([gram])
    assert coherence_p_value([np.ones((1, 1))]) == 1


def _dense_mlp(act: str) -> Graph:
    """Dense x -> W_in -> act -> W_out, every use counted per position (a count growing along seq)."""
    g = Graph(uses=Mono.of(seq=1))
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    g.loss(g.linear(g.act(g.linear(g.input("x", d_in, encoding="dense"), n, "W_in"), act, name="h"), d_out, "W_out"))
    return g


def _shipped(act: str, declared=True) -> ShippedModel:
    """Positions of i.i.d. symmetric inputs, every target one class: each position's cross-entropy gradient shares
    the mean part 1/V - e_0."""
    return ShippedModel(derive_for(_dense_mlp(act), ADAM), ADAM, MLP, inputs_are_data=declared,
                        data=DataLaw(targets=(1.0,) + (0.0,) * (MLP["out"] - 1)))


def test_a_realistic_size_is_measured_by_the_bound_not_refused():
    """12 examples of 16 units: far past `EXACT_NULL_STATES`, read through the conservative bound."""
    relu = use_sum_noncancellation(_shipped("relu"))
    assert not relu.unmeasured and not relu.confirmed and set(relu.margins) == {"W_in", "W_out"}
    assert relu.margins["W_out"][0] > 1e6, "the shared mean part aligns W_out's units through ReLU"
    assert set(relu.partial) == {"W_in"}, "W_in's aligned part is below the bound's power (the exact tail confirmed it)"
    tanh = use_sum_noncancellation(_shipped("tanh"))
    assert not tanh.unmeasured and set(tanh.partial) == {"W_in", "W_out"}
    assert all(margin == (1.0,) for margin in tanh.margins.values()), "odd output: nothing shown through tanh"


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
            seq: int = 8, batch: int = 1) -> UserModule:
    """``positions``: "repeated" (one input at every position: aligned), "alternating" (it times (-1)^t: the loss's
    constant output gradient makes each position's contribution cancel its neighbour's) or "independent". ``fixed``:
    the same examples at every seed (a fixed tracing tensor)."""
    def build(width, seq):
        return Net(width, seq, logits)

    def example(model):
        generator = torch.Generator().manual_seed(0) if fixed else None
        x = torch.randn(batch, 1 if positions != "independent" else model.seq, 16, generator=generator)
        x = x.expand(batch, model.seq, 16)
        if positions == "alternating":
            x = x * torch.tensor([(-1.0) ** t for t in range(model.seq)]).view(1, -1, 1)
        return ((x.transpose(0, 1) if layout == "TBF" else x).contiguous(),)
    traced = trace(build, example, None, {"x": layout}, axes={"width": (16, 32), "seq": (seq, 2 * seq)})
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


def test_alternating_positions_are_not_shown_aligned():
    found = use_sum_noncancellation(_module("alternating"), seeds=1)
    assert not found.refuted and not found.unmeasured and set(found.partial) == PARAMS
    assert all(margin == (1.0,) for margin in found.margins.values())
    assert use_sum_noncancellation(_module("repeated"), seeds=1).confirmed


def test_a_module_returning_its_outputs_reads_a_surrogate_loss():
    found = use_sum_noncancellation(_module("repeated", logits=True))
    assert not found.margins and all("surrogate" in why for why in found.unmeasured.values())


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


@pytest.mark.parametrize("layout", ["BTF", "TBF"])
def test_a_module_at_a_realistic_size_reads_through_the_bound(layout):
    found = use_sum_noncancellation(_module("repeated", layout, batch=8))
    assert found.confirmed and not found.unmeasured
    assert not use_sum_noncancellation(_module("alternating", layout, batch=8)).confirmed
