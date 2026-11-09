"""Rank-one bounds come from update gain declarations, independently of named assumptions."""
import pytest

from tensor_engine import ADAM, derive_for
from tensor_engine.bounds import LOWER, UPPER, bounds, rank_one_lifts
from tensor_engine.calculus import SHAMPOO2, MUON, Chain, Orthogonal
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo.models import mlp
from tensor_engine.rules import update_gains
from tensor_engine.update_norms import ADAMUON


def _gain(d, name):
    r = d.params[name]
    entry = r.mu - d.row_steps[0].lr(r, ONE)
    return entry.get("width") + max(g.get("width") for g in update_gains(
        r.geometry.read_fan_in, r.geometry.fan_out, dict(d.assumptions.structures)[name],
        positions=d.graph.positions, rank=dict(d.assumptions.update_ranks).get(name)))


@pytest.mark.parametrize("optimizer", [SHAMPOO2, ADAMUON])
def test_first_one_use_lift_is_the_control_rules_gain_difference(optimizer):
    graph = mlp(biases=False)
    resolved = derive_for(graph, optimizer)
    one = derive_for(graph, optimizer.with_settings(rank="one"))
    expected = _gain(one, "W_h1") - _gain(resolved, "W_h1")
    assert expected != 0
    assert rank_one_lifts(resolved, "width")["W_h1"] == expected
    found = bounds(resolved, resolved, "width", True)
    assert found["delta", "h1"].side == (LOWER if expected > 0 else UPPER)
    assert ("delta", "h1") not in bounds(resolved, resolved, "width", False)


def test_adams_one_use_sign_gain_has_no_lift():
    d = derive_for(mlp(biases=False), ADAM)
    assert dict(d.assumptions.structures)["W_h1"] == ADAM.transform.structure
    assert _gain(d, "W_h1") == max(g.get("width") for g in update_gains(
        d.params["W_h1"].geometry.read_fan_in, d.params["W_h1"].geometry.fan_out,
        ADAM.transform.structure, positions=ONE, rank=ONE))
    assert rank_one_lifts(d, "width") == {}
    assert bounds(d, d, "width", True) == bounds(d, d, "width", False)


@pytest.mark.parametrize("optimizer", [MUON, Chain(Orthogonal(orthogonaliser="exact_polar"))])
def test_polar_entry_scale_cancels_the_rank_action_gain(optimizer):
    graph = mlp(biases=False)
    resolved = derive_for(graph, optimizer)
    one = derive_for(graph, optimizer.with_settings(rank="one"))
    assert _gain(one, "W_h1") == _gain(resolved, "W_h1")
    assert rank_one_lifts(resolved, "width") == {}
