"""`validate.uncorrelated_terms` checks the init orthogonality of a sum's terms at the base build: its null fires at
most at its level, the default models stating it confirm on declared data, members drawn alike refute exactly their
route, and what it cannot read is unmeasured."""
import math

import numpy as np
import pytest

from tensor_engine import ADAM, Graph, derive_for
from tensor_engine.assumptions import CHECKS, Rung
from tensor_engine.primitives import of
from tensor_engine.primitives.depth_push import UNCORRELATED
from tensor_engine.primitives.depth_read import ATTNRES_BASE, attnres_graph
from tensor_engine.primitives.mix import ORTHOGONAL_TERMS
from tensor_engine.primitives.position_reduce import INDEPENDENT_POSITIONS
from tensor_engine.primitives.route import MOE_BASE, UNCORRELATED_MEMBERS, moe_block
from tensor_engine.primitives.shortconv import TAP_INDEPENDENCE, conformance_graph as shortconv_graph
from tensor_engine.validate import (ERROR_RATE, NO_COPY, ShippedModel, reading_of, stating, term_p_value,
                                    uncorrelated_terms)

TRIALS = 200
CALIBRATION_TRIALS = 60
SHORTCONV = {"in": 8, "d": 16, "kernel": 4, "out": 8}
POOLED = {"feature": 8, "out": 4}


def _pooled() -> Graph:
    """Dense data averaged over its positions into a readout: the reduction reads its positions orthogonal."""
    g = Graph()
    x = g.input("x", g.dim("feature"), encoding="dense")
    g.loss(g.linear(g.position_reduce(x, "mean", keepdim=True), g.dim("out"), "head"))
    return g


DEFAULTS = {"route": (moe_block, dict(MOE_BASE), {}), "shortconv": (shortconv_graph, SHORTCONV, {}),
            "depth_push": (lambda: attnres_graph(branch_scale=None), dict(ATTNRES_BASE), {"stack": 2}),
            "position_reduce": (_pooled, POOLED, {})}


def _shipped(kind, declared=True):
    build, base, depth = DEFAULTS[kind]
    return ShippedModel(derive_for(build(), ADAM), ADAM, base, depth, inputs_are_data=declared)


def test_each_statement_is_checked_and_its_remainder_stated_beside_it():
    stated = (UNCORRELATED, UNCORRELATED_MEMBERS, TAP_INDEPENDENCE, ORTHOGONAL_TERMS, INDEPENDENT_POSITIONS)
    assert CHECKS["uncorrelated_terms"] == tuple(s.name for s in stated)
    for s in stated:
        assert s.rung is Rung.CHECKABLE and s.remainder.rung is Rung.STATED
    d = derive_for(moe_block(), ADAM)
    (routed,) = (op for op in d.graph.ops if op.output.name == "routed")
    names = [s.name for s in of(routed).stated(routed, d.assumptions)]
    assert names.index(UNCORRELATED_MEMBERS.remainder.name) == names.index(UNCORRELATED_MEMBERS.name) + 1


def test_the_null_fires_at_most_at_the_level():
    """Independent standard normal terms (8 seeds, 4 terms, 16 blocks of 32 rows): refuted at most at the level, three
    binomial sds over it; a term copying another refutes every trial."""
    rng = np.random.default_rng(0)

    def correlations(copied):
        x = rng.standard_normal((8, 16, 32, 4))
        if copied:
            x[..., 1] = x[..., 0]
        gram = np.einsum("sbri,sbrj->sbij", x, x)
        scale = np.sqrt(np.einsum("sbii->sbi", gram))
        c = gram / (scale[..., :, None] * scale[..., None, :])
        c[..., range(4), range(4)] = 0
        return c
    refuted = sum(term_p_value(correlations(False), 999) < ERROR_RATE for _ in range(TRIALS))
    assert refuted / TRIALS <= ERROR_RATE + 3 * math.sqrt(ERROR_RATE * (1 - ERROR_RATE) / TRIALS)
    assert all(term_p_value(correlations(True), 999) < ERROR_RATE for _ in range(20))


@pytest.mark.parametrize("kind", sorted(DEFAULTS))
def test_the_default_models_confirm_on_declared_data(kind):
    model = _shipped(kind)
    found = uncorrelated_terms(model)
    sites = {op.output.name for op in stating(model.derivation, CHECKS["uncorrelated_terms"])}
    assert found.confirmed and set(found.margins) == sites


@pytest.mark.parametrize("kind", sorted(DEFAULTS))
def test_the_default_models_refute_at_most_at_the_level(kind):
    """The false-refutation rate at the operating point, where a depth stack's terms read earlier ones and the null is
    approximate: 60 trials over disjoint seeds refute at most at the level, three binomial sds over it."""
    model, seeds = _shipped(kind), uncorrelated_terms.__kwdefaults__["seeds"]
    trials = CALIBRATION_TRIALS
    refuted = sum(bool(uncorrelated_terms(model, first_seed=seeds * t).refuted) for t in range(trials))
    assert refuted / trials <= ERROR_RATE + 3 * math.sqrt(ERROR_RATE * (1 - ERROR_RATE) / trials)


def tied_members(monkeypatch) -> tuple:
    """(the check's reading of the MoE block with every expert drawn as the first: the selected members' outputs
    equal given the input, the planted sites)."""
    model = _shipped("route")
    grouped = type(of(next(op for op in model.derivation.graph.ops if op.output.name == "W_down")))
    init = grouped.init

    def tied(self, op, shape, scale, ctx):
        found = init(self, op, shape, scale, ctx)
        assert shape[0] == MOE_BASE["experts"]          # stored (experts, out, in)
        return found.narrow(0, 0, 1).expand_as(found).clone()
    monkeypatch.setattr(grouped, "init", tied)
    return uncorrelated_terms(model), {"routed"}


def test_members_drawn_alike_refute_exactly_their_route(monkeypatch):
    found, sites = tied_members(monkeypatch)
    assert set(found.refuted) == sites and not found.unmeasured


def test_each_assumption_reads_only_the_ops_stating_it(monkeypatch):
    """The planted route refutes `uncorrelated selected members` alone: the check's other assumptions read only their
    own ops (`reading_of`), so none inherits the route's verdict."""
    _, sites = tied_members(monkeypatch)
    model = _shipped("route")
    assert set(reading_of(uncorrelated_terms, model, UNCORRELATED_MEMBERS.name).refuted) == sites
    for name in set(CHECKS["uncorrelated_terms"]) - {UNCORRELATED_MEMBERS.name}:
        found = reading_of(uncorrelated_terms, model, name)
        assert not set(found.margins) & sites and not found.refuted and not found.unmeasured.keys() & sites


def test_undeclared_inputs_and_too_few_seeds_are_unmeasured():
    found = uncorrelated_terms(_shipped("position_reduce", declared=False))
    assert not found.margins and set(found.unmeasured) == {"mean"}
    with pytest.raises(ValueError, match="at least 2"):
        uncorrelated_terms(_shipped("route"), seeds=1)
    two = uncorrelated_terms(_shipped("route"), seeds=2)
    assert not two.margins and all("cannot reject" in why for why in two.unmeasured.values())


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
