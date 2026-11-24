"""`premise_checks.nonnegative_terms` checks a fixed-size mix's terms for non-negative cross moments at init: its
one-sided null fires at most at its level, on negatively correlated terms and not on positive ones; mHC's mixes state
it in place of orthogonal terms and confirm; a mix over a growing dim keeps orthogonal terms."""
import math

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, derive_for
from tensor_engine.assumptions import Rung
from tensor_engine.model_zoo.models import multi_stream
from tensor_engine.primitives import of
from tensor_engine.primitives.mix import NONNEGATIVE_TERMS, ORTHOGONAL_TERMS, _conformance_graph
from tensor_engine.premise_checks import CHECKS, negative_term_p_value, nonnegative_terms
from tensor_engine.validate import ERROR_RATE, ShippedModel
from tests.first_step_mhc_cases import BASE as MHC_BASE
from tests.test_lineage import _over_two

TRIALS = 200
MIX_BASE = {"vocab": 64, "d": 32, "n": 2, "m": 32}


def _correlations(rng, sign=0):
    """Off-diagonal correlations (8 seeds, 16 blocks of 32 rows, 4 terms) of standard normal terms, the second
    ``sign`` times the first plus its own noise."""
    x = rng.standard_normal((8, 16, 32, 4))
    x[..., 1] += sign * 2 * x[..., 0]
    gram = np.einsum("sbri,sbrj->sbij", x, x)
    scale = np.sqrt(np.einsum("sbii->sbi", gram))
    c = gram / (scale[..., :, None] * scale[..., None, :])
    c[..., range(4), range(4)] = 0
    return c


def test_the_statement_is_checked_and_has_a_stated_remainder():
    assert CHECKS[NONNEGATIVE_TERMS.check] is nonnegative_terms
    assert NONNEGATIVE_TERMS.rung is Rung.CHECKABLE and NONNEGATIVE_TERMS.remainder.rung is Rung.STATED


def test_the_null_fires_at_most_at_the_level_and_only_on_negative_correlation():
    """Independent terms: refuted at most at the level, three binomial sds over it; a term anti-correlated with another
    refutes every trial, a positively correlated one none."""
    rng = np.random.default_rng(0)
    refuted = sum(negative_term_p_value(_correlations(rng), 999) < ERROR_RATE for _ in range(TRIALS))
    assert refuted / TRIALS <= ERROR_RATE + 3 * math.sqrt(ERROR_RATE * (1 - ERROR_RATE) / TRIALS)
    assert all(negative_term_p_value(_correlations(rng, -1), 999) < ERROR_RATE for _ in range(20))
    assert not any(negative_term_p_value(_correlations(rng, 1), 999) < ERROR_RATE for _ in range(20))


def _streams(sign, monkeypatch) -> tuple:
    """(the check's reading of a mix of two value streams x and ``sign`` x with sigmoid weights, the mix)."""
    d = derive_for(_conformance_graph(), ADAM)
    linear = type(of(next(op for op in d.graph.ops if op.param is not None and op.param.name == "W_v")))
    init = linear.init

    def paired(self, op, shape, scale, ctx):
        found = init(self, op, shape, scale, ctx)
        return torch.stack([found[0], sign * found[0]]) if op.param.name == "W_v" else found
    monkeypatch.setattr(linear, "init", paired)
    return nonnegative_terms(ShippedModel(d, ADAM, MIX_BASE, {}, inputs_are_data=True)), {"mix"}


def opposed_streams(monkeypatch) -> tuple:
    return _streams(-1.0, monkeypatch)


def copied_streams(monkeypatch) -> tuple:
    return _streams(1.0, monkeypatch)


def test_opposed_streams_refute_and_copies_confirm(monkeypatch):
    found, sites = opposed_streams(monkeypatch)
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


def test_a_mix_over_a_growing_dim_states_orthogonal_terms():
    d = derive_for(_over_two("mix", "centred"), ADAM)
    (op,) = (op for op in d.graph.ops if op.kind == "mix")
    stated = of(op).stated(op, d.assumptions)
    assert ORTHOGONAL_TERMS in stated and NONNEGATIVE_TERMS not in stated
    assert ORTHOGONAL_TERMS in d.stated and NONNEGATIVE_TERMS not in d.stated


def test_no_seed_is_refused():
    with pytest.raises(ValueError, match="at least 1"):
        nonnegative_terms(ShippedModel(derive_for(_conformance_graph(), ADAM), ADAM, MIX_BASE, {}), seeds=0)
