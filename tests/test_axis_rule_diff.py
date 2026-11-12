"""tools/axis_rule_diff.py: its rows are the derivation's exponents; SP and the release muP arm are flagged against them."""
import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

from axis_rule_diff import diff, format_diff
from experiments.release import arms
from tensor_engine import ADAM, MultiplierFree, derive_for, parameterize
from tensor_engine.graph import Graph
from tensor_engine.primitives.route import moe_block

VALUES = (2, 4, 8)


@pytest.fixture(scope="module")
def derived():
    derivation = derive_for(moe_block(), ADAM)
    return derivation, parameterize(derivation, ADAM, MultiplierFree(),
                                    training=arms.engine_training(derivation.graph, derivation))


def rows_of(derivation, rules, axes):
    return {(r.param, r.coefficient, r.axis): r for r in diff(derivation, rules, axes, VALUES)}


def test_rows_are_the_derivations(derived):
    derivation, rules = derived
    rows = rows_of(derivation, rules, ("granularity",))
    for name, scales in derivation.params.items():
        row = rows[name, "init_std", "granularity"]
        assert row.engine == scales.sigma.get("granularity")
        assert row.ratios == tuple((v / VALUES[0]) ** float(row.engine) for v in VALUES)
        assert row.contradicts_sp == (row.engine != 0)
        assert row.contradicts_mup == (row.engine != 0)   # the muP arm scales width only


def test_down_projection_contradicts_sp_and_mup_along_granularity(derived):
    derivation, rules = derived
    rows = rows_of(derivation, rules, ("granularity",))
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
    rows = diff(derivation, rules, ("extra",), VALUES)
    assert rows
    assert not any(r.contradicts_sp or r.contradicts_mup for r in rows)


def test_mup_column_is_the_release_arm_applied_to_the_graphs_fans(derived):
    """Along width the arm's Table 3 (hidden init ñ^-1/2, hidden and output lr 1/ñ, output init 1/ñ) agrees with the
    engine on init and lr; eps and weight decay, which the arm holds, are where muP truly differs and is flagged."""
    derivation, rules = derived
    rows = rows_of(derivation, rules, ("width",))
    for name, init in (("W_shared_up", Fraction(-1, 2)), ("unembed", Fraction(-1))):
        assert rows[name, "init_std", "width"].mup == init
        assert rows[name, "lr", "width"].mup == -1
        for coefficient in ("init_std", "lr"):
            assert not rows[name, coefficient, "width"].contradicts_mup
    for coefficient in ("eps", "weight_decay"):
        row = rows["W_shared_up", coefficient, "width"]
        assert row.mup == 0 != row.engine
        assert row.contradicts_mup
        assert "muP" in format_diff([row], VALUES)
    assert {r.coefficient for r in rows.values()} >= {"eps", "weight_decay", "one_minus_beta1", "one_minus_beta2"}


def test_axis_the_graph_does_not_carry_is_rejected(derived):
    derivation, rules = derived
    with pytest.raises(ValueError, match="grnaularity"):
        diff(derivation, rules, ("grnaularity",), VALUES)
