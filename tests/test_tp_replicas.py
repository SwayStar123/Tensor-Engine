"""Operating points, presets and longer depth horizons for TP replica validation."""
import inspect

import pytest
import torch

from experiments.tp_frontier_check import limit_rows
from tensor_engine import SGD, derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.tp.program import LimitModel

from .models import deep_transformer, mlp

MLP_BASE = {"in": 8, "hidden": 16, "out": 8}
TF_BASE = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}


def test_frontier_limit_defaults_resolve_large_replica_runs():
    """The standard run uses at least P=64, V=8, two updates and enough samples for update-sum null tests."""
    defaults = inspect.signature(limit_rows).parameters
    assert defaults["steps"].default >= 2
    assert defaults["positions"].default >= 64
    assert defaults["virtual"].default >= 8
    assert defaults["sample"].default >= 1024


def test_hyperp_limit_names_the_unsupported_sphere_parameter():
    """Preset dispatch rejects manifold dynamics instead of silently running an unconstrained transform."""
    graph = mlp(depth=2)
    preset = PRESETS["hyperp"]
    derivation = derive_for(graph, preset.optimizer)
    rules = parameterize(derivation, preset.optimizer, preset.gauge)
    with pytest.raises(NotImplementedError, match=r"limit of hyperp: parameter 'W_h1'.*matrix sphere.*normalized"):
        LimitModel(graph, derivation, rules, preset.optimizer, MLP_BASE)


def test_limit_runs_multiple_updates_through_a_deeper_stack():
    """Depth-expanded blocks retain per-layer values and updates beyond the two-step smoke horizon."""
    graph = deep_transformer()
    derivation = derive_for(graph, SGD, init_independent_of=("depth",))
    rules = parameterize(derivation, SGD)
    gen = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, 16, (2, 4), generator=gen)
    targets = torch.randint(0, 16, (2, 4), generator=gen)
    trace = LimitModel(graph, derivation, rules, SGD, TF_BASE, {"stream": 1}, {"depth": 4}, base_lr=0.5,
                       virtual=16, sample=64).train(tokens, targets, 4)
    assert len(trace.values) == 5
    assert len(trace.grads) == len(trace.updates) == 4
    assert {("res_attn", layer) for layer in range(4)} <= trace.values[-1].keys()
