"""`premise_checks.uncorrelated_terms` checks the init orthogonality of a sum's terms at the base build: its null fires
at most at its level, the default models stating it confirm on declared data, members drawn alike refute exactly their
route, and what it cannot read is unmeasured."""
import math

import numpy as np
import pytest

from tensor_engine import ADAM, Graph, derive_for
from tensor_engine.assumptions import UNCORRELATED_TERMS, Rung
from tensor_engine.primitives import of
from tensor_engine.primitives.depth_push import UNCORRELATED
from tensor_engine.primitives.depth_read import ATTNRES_BASE, attnres_graph
from tensor_engine.primitives.mix import ORTHOGONAL_TERMS
from tensor_engine.primitives.position_reduce import INDEPENDENT_POSITIONS
from tensor_engine.primitives.route import MOE_BASE, UNCORRELATED_MEMBERS, moe_block
from tensor_engine.primitives.shortconv import TAP_INDEPENDENCE, conformance_graph as shortconv_graph
from tensor_engine.premise_checks import CHECKS, pair_tests, term_sites, uncorrelated_terms
from tensor_engine.validate import ERROR_RATE, NO_COPY, ShippedModel
from tests.premise_fixtures import shipped

TRIALS = 200
SHORTCONV = {"in": 8, "d": 16, "kernel": 4, "out": 8}
POOLED = {"feature": 8, "out": 4}


def _pooled() -> Graph:
    """Dense data averaged over its positions into a readout: the reduction reads its positions orthogonal."""
    g = Graph()
    x = g.input("x", g.dim("feature"), encoding="dense")
    g.loss(g.linear(g.position_reduce(x, "mean", keepdim=True), g.dim("out"), "head"))
    return g


# kind -> (graph, base, depth, batch): the pooled readout correlates its positions over the batch's rows, so it reads
# 32 of them (at 4 its test has too little power against its alternative: inconclusive)
DEFAULTS = {"route": (moe_block, dict(MOE_BASE), {}, 4), "shortconv": (shortconv_graph, SHORTCONV, {}, 4),
            "depth_push": (lambda: attnres_graph(branch_scale=None), dict(ATTNRES_BASE), {"stack": 2}, 4),
            "position_reduce": (_pooled, POOLED, {}, 32)}


def _shipped(kind, declared=True):
    build, base, depth, batch = DEFAULTS[kind]
    return shipped(build(), base, depth, inputs_are_data=declared, batch=batch)


def test_each_statement_is_checked_and_its_remainder_stated_beside_it():
    stated = (UNCORRELATED, UNCORRELATED_MEMBERS, TAP_INDEPENDENCE, ORTHOGONAL_TERMS, INDEPENDENT_POSITIONS)
    assert CHECKS[UNCORRELATED_TERMS] is uncorrelated_terms
    for s in stated:
        assert s.check == UNCORRELATED_TERMS and s.rung is Rung.CHECKABLE and s.remainder.rung is Rung.STATED
    d = derive_for(moe_block(), ADAM)
    assert d.stated[d.stated.index(UNCORRELATED_MEMBERS) + 1] == UNCORRELATED_MEMBERS.remainder


def test_the_null_fires_at_most_at_the_level():
    """Independent standard normal terms (the check's seeds, 4 terms, 16 blocks of 32 rows), each pair tested at the
    level split over the 6 pairs: refuted at most at the level, three binomial sds over it; a term copying another
    refutes every trial."""
    rng = np.random.default_rng(0)
    seeds = uncorrelated_terms.__kwdefaults__["seeds"]
    level = ERROR_RATE / 6

    def refuted(copied):
        x = rng.standard_normal((seeds, 16, 32, 4))
        if copied:
            x[..., 1] = x[..., 0]
        gram = np.einsum("sbri,sbrj->sbij", x, x)
        scale = np.sqrt(np.einsum("sbii->sbi", gram))
        c = gram / (scale[..., :, None] * scale[..., None, :])
        c[..., range(4), range(4)] = 0
        return any(test.p_value(level) < level for test in pair_tests(c, scale > 0).values())
    fired = sum(refuted(False) for _ in range(TRIALS))
    assert fired / TRIALS <= ERROR_RATE + 3 * math.sqrt(ERROR_RATE * (1 - ERROR_RATE) / TRIALS)
    assert all(refuted(True) for _ in range(20))


@pytest.mark.parametrize("kind", sorted(DEFAULTS))
def test_the_default_models_confirm_on_declared_data(kind):
    model = _shipped(kind)
    found = uncorrelated_terms(model)
    sites = term_sites(model.derivation, UNCORRELATED_TERMS)
    assert found.consistent and set(found.margins) == {op.output.name for op in sites}


def tied_members_model(monkeypatch) -> ShippedModel:
    """The MoE block with every expert drawn as the first: the selected members' outputs equal given the input."""
    model = _shipped("route")
    grouped = type(of(next(op for op in model.derivation.graph.ops if op.output.name == "W_down")))
    init = grouped.init

    def tied(self, op, shape, scale, ctx):
        found = init(self, op, shape, scale, ctx)
        assert shape[0] == MOE_BASE["experts"]          # stored (experts, out, in)
        return found.narrow(0, 0, 1).expand_as(found).clone()
    monkeypatch.setattr(grouped, "init", tied)
    return model


def tied_members(monkeypatch) -> tuple:
    """(the check's reading of `tied_members_model`, the planted sites)."""
    return uncorrelated_terms(tied_members_model(monkeypatch)), {"routed"}


def test_members_drawn_alike_refute_exactly_their_route(monkeypatch):
    found, sites = tied_members(monkeypatch)
    assert set(found.refuted) == sites and not found.unmeasured


def test_undeclared_inputs_and_too_few_seeds_are_unmeasured_or_inconclusive():
    found = uncorrelated_terms(_shipped("position_reduce", declared=False))
    assert not found.margins and set(found.unmeasured) == {"mean"}
    with pytest.raises(ValueError, match="at least 1 seed"):
        uncorrelated_terms(_shipped("route"), seeds=0)
    two = uncorrelated_terms(_shipped("route"), seeds=2)
    assert set(two.inconclusive) == {"routed"} and not two.refuted


def test_a_parameter_slot_with_no_stored_copy_is_unmeasured(monkeypatch):
    monkeypatch.setattr(ShippedModel, "_stored", staticmethod(lambda model, params: dict.fromkeys(params, [])))
    found = uncorrelated_terms(_shipped("shortconv"))
    assert not found.margins and found.unmeasured == {"conv": NO_COPY}


def test_a_table_reduction_locates_no_terms():
    """A table's fixed weights over a fixed axis are no growing count's positions (`INDEPENDENT_POSITIONS`); a mean's
    positions are its terms."""
    from tests.test_frontend_gather import _table_op
    table = _table_op([[0.0, 2.0, 0.0], [0.5, 0.0, 1.0]])
    assert of(table).summed_terms(table) is None
    (mean,) = (op for op in _shipped("position_reduce").derivation.graph.ops if op.output.name == "mean")
    assert of(mean).summed_terms(mean) == (0, (-2,))
