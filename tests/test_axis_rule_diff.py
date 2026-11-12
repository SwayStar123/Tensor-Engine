"""tools/axis_rule_diff.py: its rows are the derivation's exponents; SP and muP are flagged against them."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from axis_rule_diff import diff, format_diff
from tensor_engine import ADAM, MultiplierFree, derive_for, parameterize
from tensor_engine.graph import Graph
from tensor_engine.primitives.route import moe_block

VALUES = (2, 4, 8)


@pytest.fixture(scope="module")
def derived():
    derivation = derive_for(moe_block(), ADAM)
    return derivation, parameterize(derivation, ADAM, MultiplierFree())


def rows_of(derivation, rules, axes, mup_axes):
    return {(r.param, r.coefficient, r.axis): r for r in diff(derivation, rules, axes, VALUES, mup_axes)}


def test_rows_are_the_derivations(derived):
    derivation, rules = derived
    rows = rows_of(derivation, rules, ("granularity",), ("width",))
    for name, scales in derivation.params.items():
        row = rows[name, "init_std", "granularity"]
        assert row.engine == scales.sigma.get("granularity")
        assert row.ratios == tuple((v / VALUES[0]) ** float(row.engine) for v in VALUES)
        assert row.contradicts_sp == (row.engine != 0)
        assert row.contradicts_mup == (row.engine != 0)   # muP keeps nothing along granularity


def test_down_projection_contradicts_sp_and_mup_along_granularity(derived):
    derivation, rules = derived
    rows = rows_of(derivation, rules, ("granularity",), ("width",))
    for coefficient in ("init_std", "lr"):
        row = rows["W_down", coefficient, "granularity"]
        assert row.engine == getattr(rules["W_down"], coefficient).get("granularity") != 0
        assert row.contradicts_sp and row.contradicts_mup
    assert "SP, muP" in format_diff([rows["W_down", "lr", "granularity"]], VALUES)


def test_axis_the_engine_moves_nothing_along_has_no_contradiction():
    g = Graph()
    d = g.dim("d_model", width=1)
    g.dim("unused", extra=1)
    g.loss(g.linear(g.norm(g.linear(g.input("x", g.dim("vocab")), d, "embed"), "ln"), g.dim("out"), "readout"))
    derivation = derive_for(g, ADAM)
    rules = parameterize(derivation, ADAM, MultiplierFree())
    assert all(p.sigma.get("extra") == 0 for p in derivation.params.values())
    rows = diff(derivation, rules, ("extra",), VALUES, ("extra",))
    assert rows
    assert not any(r.contradicts_sp or r.contradicts_mup for r in rows)


def test_axis_the_graph_does_not_carry_is_rejected(derived):
    derivation, rules = derived
    with pytest.raises(ValueError, match="grnaularity"):
        diff(derivation, rules, ("grnaularity",), VALUES, ())
    with pytest.raises(ValueError, match="widht"):
        diff(derivation, rules, ("width",), VALUES, ("widht",))
