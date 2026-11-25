"""`premise_checks.nonnegative_terms` checks a fixed-size mix's terms for a non-negative sum of raw cross moments at
init: its mean test fires at most at its level, also on a skewed zero-mean cross moment, on a negative summed cross
moment and not on a positive one, also where unequal terms cancel with positive summed correlations; its power is high
at its alternative on many rows per seed and low on one; mHC's mixes state it in place of orthogonal terms and do
not reject it (and have no predicted init RMS); a mix over a growing dim, or over dims whose powers only cancel in
their product, keeps orthogonal terms."""
import math

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.assumptions import Rung
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo.models import multi_stream
from tensor_engine.primitives import of
from tensor_engine.exponents import ONE
from tensor_engine.primitives.mix import (FIXED_OVER, NONNEGATIVE_TERMS, ORTHOGONAL_TERMS, OVER, TERM_MOMENTS,
                                          _conformance_graph)
from tensor_engine.rulelang import semantics
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.premise_checks import (CHECKS, NONNEGATIVE_SEEDS, POWER, nonnegative_mean_test,
                                          nonnegative_terms)
from tensor_engine.validate import ERROR_RATE, ShippedModel
from tests.first_step_mhc_cases import BASE as MHC_BASE

TRIALS = 200
MIX_BASE = {"vocab": 64, "d": 32, "n": 2, "m": 32}


def test_the_statement_is_checked_and_its_remainder_stated_beside_it():
    assert CHECKS[NONNEGATIVE_TERMS.check] is nonnegative_terms
    assert NONNEGATIVE_TERMS.rung is Rung.CHECKABLE and NONNEGATIVE_TERMS.remainder.rung is Rung.STATED
    d = derive_for(_conformance_graph(), ADAM)
    assert d.stated[d.stated.index(NONNEGATIVE_TERMS) + 1] == NONNEGATIVE_TERMS.remainder


def _moments(rng, sign=0):
    """Raw second-moment matrices (`NONNEGATIVE_SEEDS` seeds, 16 blocks of 32 rows, 4 terms) of standard normal terms,
    the second ``sign`` times the first plus its own noise."""
    x = rng.standard_normal((NONNEGATIVE_SEEDS, 16, 32, 4))
    x[..., 1] += sign * 2 * x[..., 0]
    return np.einsum("sbri,sbrj->sbij", x, x) / 32


def _refutes(moments) -> bool:
    return nonnegative_mean_test(moments).p_value(ERROR_RATE) < ERROR_RATE


def _rate(draw) -> float:
    return sum(_refutes(draw()) for _ in range(TRIALS)) / TRIALS


def test_the_null_fires_at_most_at_the_level_and_only_on_a_negative_cross_moment():
    """Independent terms: refuted at most at the level, three binomial sds over it; a term anti-correlated with another
    refutes every trial, a positively correlated one none."""
    rng = np.random.default_rng(0)
    assert _rate(lambda: _moments(rng)) <= ERROR_RATE + 3 * math.sqrt(ERROR_RATE * (1 - ERROR_RATE) / TRIALS)
    assert all(_refutes(_moments(rng, -1)) for _ in range(20))
    assert not any(_refutes(_moments(rng, 1)) for _ in range(20))


def test_a_skewed_zero_mean_cross_moment_is_not_refuted_beyond_the_level():
    """Per seed one row u = (1, v), v = -1 with probability 0.9 else +9: E[u1 u2] = 0 though most seeds read -1 (the
    sign-flip null refuted it at p = 1/256)."""
    rng = np.random.default_rng(1)

    def skewed():
        v = np.where(rng.random(NONNEGATIVE_SEEDS) < 0.9, -1.0, 9.0)
        return np.stack([np.stack([np.ones_like(v), v], -1), np.stack([v, v * v], -1)], -2)[:, None]
    assert _rate(skewed) <= ERROR_RATE + 3 * math.sqrt(ERROR_RATE * (1 - ERROR_RATE) / TRIALS)


def test_the_power_is_high_on_many_rows_and_low_on_one_row():
    """Four equal terms at pairwise correlation -1/9 (E y^2 = sum_i E u_i^2 / 1.5, the alternative): 16 blocks of 32
    rows per seed read it; one row per seed is all spread."""
    rng = np.random.default_rng(5)
    mix = np.linalg.cholesky(np.full((4, 4), -1 / 9) + 10 / 9 * np.eye(4))
    x = rng.standard_normal((NONNEGATIVE_SEEDS, 16, 32, 4)) @ mix.T
    assert nonnegative_mean_test(np.einsum("sbri,sbrj->sbij", x, x) / 32).power(ERROR_RATE) >= POWER
    one = x[:, :1, :1]
    assert nonnegative_mean_test(np.einsum("sbri,sbrj->sbij", one, one)).power(ERROR_RATE) < POWER


def _streams(coefficients, monkeypatch) -> tuple:
    """(the check's reading of a mix of value streams c_i x, one per coefficient, with sigmoid weights, the mix)."""
    d = derive_for(_conformance_graph(), ADAM)
    linear = type(of(next(op for op in d.graph.ops if op.param is not None and op.param.name == "W_v")))
    init = linear.init

    def scaled(self, op, shape, scale, ctx):
        found = init(self, op, shape, scale, ctx)
        return torch.stack([c * found[0] for c in coefficients]) if op.param.name == "W_v" else found
    monkeypatch.setattr(linear, "init", scaled)
    base = {**MIX_BASE, "n": len(coefficients)}
    return nonnegative_terms(ShippedModel(d, ADAM, base, {}, inputs_are_data=True)), {"mix"}


def opposed_streams(monkeypatch) -> tuple:
    return _streams((1.0, -1.0), monkeypatch)


def cancelling_streams(monkeypatch) -> tuple:
    """(Z, Z, Z, Z, -4Z): summed correlations 12 - 8 > 0, summed raw cross moments (12 - 32) E[w w] Z^2 < 0."""
    return _streams((1.0, 1.0, 1.0, 1.0, -4.0), monkeypatch)


def copied_streams(monkeypatch) -> tuple:
    return _streams((1.0, 1.0), monkeypatch)


@pytest.mark.parametrize("violation", [opposed_streams, cancelling_streams])
def test_cancelling_streams_refute_and_copies_confirm(violation, monkeypatch):
    found, sites = violation(monkeypatch)
    assert set(found.refuted) == sites and not found.unmeasured
    found, sites = copied_streams(monkeypatch)
    assert found.consistent and set(found.margins) == sites


def test_mhc_mixes_state_nonnegative_terms_and_confirm_on_declared_data():
    """mHC's streams start as copies of the embedding, read with positive weights: every mix (over the fixed n) states
    non-negative cross moments, not orthogonal terms, and the check confirms each."""
    d = derive_for(multi_stream(blocks=2), ADAM)
    mixes = [op for op in d.graph.ops if op.kind == "mix"]
    for op in mixes:
        stated = of(op).stated(op, d.assumptions)
        assert NONNEGATIVE_TERMS in stated and ORTHOGONAL_TERMS not in stated
    assert NONNEGATIVE_TERMS in d.stated and ORTHOGONAL_TERMS not in d.stated
    found = nonnegative_terms(ShippedModel(d, ADAM, MHC_BASE, {}, inputs_are_data=True))
    assert found.consistent and set(found.margins) == {op.output.name for op in mixes}


def _over(fixed: bool, growing: bool, shrinking: bool = False) -> Graph:
    """Sigmoid weights times a fresh map's values, mixed over a fixed h and / or a growing c (and a shrinking s)."""
    g = Graph()
    x = g.linear(g.input("tokens", g.dim("vocab")), g.dim("d", width=1), "embed")
    over = (g.dim("h"),) * fixed + (g.dim("c", width=1),) * growing + (g.dim("s", width=-1),) * shrinking
    w = g.act(g.linear(x, over, "W_w"), "sigmoid", name="w")
    g.loss(g.linear(g.mix(w, g.linear(x, (*over, g.dim("m", width=1)), "W_v"), over, "mix"), g.dim("out"), "head"))
    return g


@pytest.mark.parametrize("fixed", [False, True])
def test_a_mix_over_a_growing_dim_states_orthogonal_terms(fixed):
    """A growing summed dim, alone or beside a fixed one, keeps the CLT reading's premise; a fixed one alone states
    non-negative cross moments."""
    for graph, premise, other in ((_over(fixed, True), ORTHOGONAL_TERMS, NONNEGATIVE_TERMS),
                                  (_over(True, False), NONNEGATIVE_TERMS, ORTHOGONAL_TERMS)):
        d = derive_for(graph, ADAM)
        (op,) = (op for op in d.graph.ops if op.kind == "mix")
        stated = of(op).stated(op, d.assumptions)
        assert premise in stated and other not in stated
        assert premise in d.stated and other not in d.stated


def test_summed_dims_whose_powers_cancel_in_their_product_state_orthogonal_terms():
    """Powers +1 and -1: their product's exponent is 0, but each extent is clamped to at least 1 when executed, so the
    term count grows with width: not the bounded branch (`primitives.mix.FIXED_OVER`)."""
    d = derive_for(_over(False, True, shrinking=True), ADAM)
    (op,) = (op for op in d.graph.ops if op.kind == "mix")
    assert semantics.quantity(OVER, op) == ONE and not semantics.condition(FIXED_OVER, op)
    stated = of(op).stated(op, d.assumptions)
    assert ORTHOGONAL_TERMS in stated and NONNEGATIVE_TERMS not in stated and TERM_MOMENTS not in stated


def test_a_fixed_size_mix_of_copies_has_no_predicted_init_rms():
    """mHC's reads of copies are refused by `GraphModel.unpredicted`, so `Mix.predict`'s orthogonal sqrt(n) never
    stands for them."""
    d = derive_for(multi_stream(blocks=2), ADAM)
    model = GraphModel(d.graph, d, parameterize(d, ADAM), Shape(MHC_BASE, {"width": 1.0}, {}))
    mixes = {op.output.name for op in d.graph.ops if op.kind == "mix"}
    assert mixes <= set(model.unpredicted) and "read0" in model.unpredicted["read0"]
    with pytest.raises(DerivationError, match="correlated operands"):
        model.predicted_rms(4, batch=2)


def test_one_seed_is_refused():
    with pytest.raises(ValueError, match="at least 2"):
        nonnegative_terms(ShippedModel(derive_for(_conformance_graph(), ADAM), ADAM, MIX_BASE, {}), seeds=1)
