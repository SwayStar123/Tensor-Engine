"""Rank-one bounds come from update gain declarations, independently of named assumptions."""
import numpy as np
import pytest

from tensor_engine import ADAM, derive_for
from tensor_engine.bounds import LOWER, UPPER, bounds, rank_one_lifts
from tensor_engine.calculus import SHAMPOO2, MUON, Chain, Orthogonal, Sphere
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo.models import mlp
from tensor_engine.rules import update_gains
from tensor_engine.update_norms import ADAMUON
from tests.tp_models import dense_tanh_mlp


def _gain(d, name):
    r = d.params[name]
    entry = r.mu - d.row_steps[0].lr(r, ONE)
    return entry.get("width") + max(g.get("width") for g in update_gains(
        r.geometry.read_fan_in, r.geometry.fan_out, dict(d.assumptions.structures)[name],
        positions=d.graph.positions, rank=dict(d.assumptions.update_ranks).get(name)))


@pytest.mark.parametrize("graph, optimizer", [
    (mlp(biases=False), SHAMPOO2), (mlp(biases=False), ADAMUON),
    # a normalised sphere sizes the step by its radius, a raw one by the transform's entry
    (mlp(biases=False), Sphere(SHAMPOO2)), (mlp(biases=False), Sphere(MUON)),
    (mlp(biases=False), Sphere(SHAMPOO2, step="raw")),
    # the rank-one control is polar (`Orthogonal.at_rank`)
    (dense_tanh_mlp(), Chain(Orthogonal(branch="linear")))], ids=lambda x: getattr(x, "name", ""))
def test_first_one_use_lift_is_the_control_rules_gain_difference(graph, optimizer):
    resolved = derive_for(graph, optimizer)
    one = derive_for(graph, optimizer.with_settings(moving=True, rank="one"))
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
    one = derive_for(graph, optimizer.with_settings(moving=True, rank="one"))
    assert _gain(one, "W_h1") == _gain(resolved, "W_h1")
    assert rank_one_lifts(resolved, "width") == {}


def _action(optimizer, r, n: int, uses: int, seed: int) -> float:
    """Mean ||u x|| / ||x|| over the step's own inputs x, for the executed first step u (lr 1) on the gradient of
    ``uses`` Gaussian outer products, of an n x n Gaussian init."""
    import torch
    from tensor_engine.torch_optim import EngineOptimizer, update_config
    gen = torch.Generator().manual_seed(seed)
    weight = torch.nn.Parameter(torch.randn(n, n, generator=gen, dtype=torch.float64) / n ** 0.5)
    x, delta = (torch.randn(uses, n, generator=gen, dtype=torch.float64) for _ in range(2))
    weight.grad = delta.T @ x
    step = EngineOptimizer([{**update_config(optimizer, r.param, r.geometry), "params": [weight], "lr": 1.0,
                             "betas": (0.9, 0.95), "eps": 1e-8}])
    group = step.param_groups[0]
    u = step._direction(group, {"t": 1, "radius": step._norms(weight.detach(), group["per"], group["side"])},
                        weight.grad, weight)
    return float((torch.linalg.norm(x @ u.T, dim=1) / torch.linalg.norm(x, dim=1)).mean())


@pytest.mark.parametrize("optimizer", [Sphere(SHAMPOO2), Sphere(MUON)], ids=lambda o: o.name)
def test_normalised_sphere_lift_matches_the_executed_action_ratio(optimizer):
    """The rank-one / full-rank (4n well-conditioned uses) action ratio's width slope is the derived lift. Measured
    per-seed slopes 0.43-0.57 (Sphere(Shampoo2)) and 0.50-0.51 (Sphere(Muon)), 4-seed mean SD ~0.03: the 0.2
    tolerance is over 6 SD and under half the gap to the nearest other half-integer."""
    d = derive_for(mlp(biases=False), optimizer)
    r = d.params["W_h1"]
    widths = (32, 128)
    ratios = [np.mean([_action(optimizer, r, n, 1, seed) / _action(optimizer, r, n, 4 * n, seed) for seed in range(4)])
              for n in widths]
    slope = np.log(ratios[1] / ratios[0]) / np.log(widths[1] / widths[0])
    assert abs(slope - float(rank_one_lifts(d, "width")["W_h1"])) < 0.2


def test_a_users_rank_one_linear_muon_is_refused():
    """Only the rank-one control moves the branch (`moving`); a user's setting keeps the constructor's refusal."""
    with pytest.raises(ValueError, match="only the polar branch applies"):
        Chain(Orthogonal(branch="linear")).with_settings(rank="one")
    assert Chain(Orthogonal(branch="linear")).with_settings(moving=True, rank="one").transform.branch == "polar"
