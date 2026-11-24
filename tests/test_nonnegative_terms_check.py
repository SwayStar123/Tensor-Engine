"""`validate.nonnegative_terms` checks a fixed-size mix's terms for non-negative cross moments at init: its one-sided
null fires at most at its level, on negatively correlated terms and not on positive ones; mHC's mixes state it in
place of orthogonal terms and confirm (and have no predicted init RMS); a mix over a growing dim keeps orthogonal
terms."""
import math

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, Graph, derive_for, parameterize
from tensor_engine.assumptions import CHECKS, Rung
from tensor_engine.errors import DerivationError
from tensor_engine.model_zoo.models import multi_stream
from tensor_engine.primitives import of
from tensor_engine.primitives.mix import NONNEGATIVE_TERMS, ORTHOGONAL_TERMS, _conformance_graph
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.validate import ERROR_RATE, ShippedModel, negative_term_p_value, nonnegative_terms
from tests.first_step_mhc_cases import BASE as MHC_BASE

TRIALS = 200
MIX_BASE = {"vocab": 64, "d": 32, "n": 2, "m": 32}


def test_the_statement_is_its_checks_only_assumption_and_its_remainder_stated_beside_it():
    assert CHECKS["nonnegative_terms"] == (NONNEGATIVE_TERMS.name,) == nonnegative_terms.checks
    assert NONNEGATIVE_TERMS.rung is Rung.CHECKABLE and NONNEGATIVE_TERMS.remainder.rung is Rung.STATED
    d = derive_for(_conformance_graph(), ADAM)
    (op,) = (op for op in d.graph.ops if op.kind == "mix")
    names = [s.name for s in of(op).stated(op, d.assumptions)]
    assert names.index(NONNEGATIVE_TERMS.remainder.name) == names.index(NONNEGATIVE_TERMS.name) + 1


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
    assert found.confirmed and set(found.margins) == sites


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
    assert found.confirmed and set(found.margins) == {op.output.name for op in mixes}


def _over(fixed: bool, growing: bool) -> Graph:
    """Sigmoid weights times a fresh map's values, mixed over a fixed h and / or a growing c."""
    g = Graph()
    x = g.linear(g.input("tokens", g.dim("vocab")), g.dim("d", width=1), "embed")
    over = (g.dim("h"),) * fixed + (g.dim("c", width=1),) * growing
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


def test_a_fixed_size_mix_of_copies_has_no_predicted_init_rms():
    """mHC's reads of copies are refused by `GraphModel.unpredicted`, so `Mix.predict`'s orthogonal sqrt(n) never
    stands for them."""
    d = derive_for(multi_stream(blocks=2), ADAM)
    model = GraphModel(d.graph, d, parameterize(d, ADAM), Shape(MHC_BASE, {"width": 1.0}, {}))
    mixes = {op.output.name for op in d.graph.ops if op.kind == "mix"}
    assert mixes <= set(model.unpredicted) and "read0" in model.unpredicted["read0"]
    with pytest.raises(DerivationError, match="correlated operands"):
        model.predicted_rms(4, batch=2)


def test_no_seed_is_refused():
    with pytest.raises(ValueError, match="at least 1"):
        nonnegative_terms(ShippedModel(derive_for(_conformance_graph(), ADAM), ADAM, MIX_BASE, {}), seeds=0)
