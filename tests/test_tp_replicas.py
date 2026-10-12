"""Operating points, presets and longer depth horizons for TP replica validation."""
import pytest
import torch

from experiments.tp_depth import depth_exp, run, slopes
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.tp.compare import compare
from tensor_engine.tp.program import LimitModel

from .models import mlp

MLP_BASE = {"in": 8, "hidden": 16, "out": 8}
@pytest.mark.slow
def test_low_particle_adam_updates_agree_across_three_seeds():
    """Exercise the update null test at the shipped low-particle operating point."""
    graph = mlp(depth=3, act="tanh")
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    tokens = torch.tensor([[1, 2, 3, 4]])
    targets = torch.tensor([[2, 3, 4, 5]])
    expected = {(name, step) for name in graph.params for step in (1, 2)}

    for seed in range(3):
        rows = compare(graph, derivation, rules, ADAM, MLP_BASE, tokens, targets, 2,
                       virtual=8, sample=1024, seed=seed, test_updates=True)
        updates = [row for row in rows if row.quantity == "update"]
        assert {(row.name, row.step) for row in updates} == expected
        assert all(row.verdict == "agree" and row.tp == row.engine for row in updates)


def test_hyperp_limit_names_the_unsupported_sphere_parameter():
    """Preset dispatch rejects manifold dynamics instead of silently running an unconstrained transform."""
    graph = mlp(depth=2)
    preset = PRESETS["hyperp"]
    derivation = derive_for(graph, preset.optimizer)
    rules = parameterize(derivation, preset.optimizer, preset.gauge)
    with pytest.raises(NotImplementedError, match=r"limit of hyperp: parameter 'W_h1'.*matrix sphere.*normalized"):
        LimitModel(graph, derivation, rules, preset.optimizer, MLP_BASE)


@pytest.mark.slow
def test_four_step_depth_slopes_match_engine_through_sixteen_layers():
    """Fit actual L=1..16 four-update residual slopes and compare them with the derivation."""
    depths = [1, 2, 4, 8, 16]
    derivation, data = run("adam", None, depths, steps=4, virtual=8, sample=32, seed=0)
    measured = slopes(data, depths)
    for name in ("res_attn", "res_mlp"):
        expected = depth_exp(derivation.delta[name])
        assert expected is not None
        assert measured[name] == pytest.approx(expected, abs=0.35)
