"""Preset validation for TP replicas."""
import pytest

from tensor_engine import derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.tp.program import LimitModel

from tensor_engine.model_zoo.models import mlp
from tensor_engine.tp.compare import Row
from experiments.tp_frontier_check import require_unsaturated

MLP_BASE = {"in": 8, "hidden": 16, "out": 8}


def test_frontier_runner_refuses_saturated_fill_with_required_virtual_size():
    rows = [Row("limit", "fill", 0, None, None, 0.75)]
    with pytest.raises(RuntimeError, match=r"Trace.fill=0.750.*V=8.*at least 12"):
        require_unsaturated(rows, "replica", "adam", 8)


def test_hyperp_limit_names_the_unsupported_sphere_parameter():
    """Preset dispatch rejects manifold dynamics instead of silently running an unconstrained transform."""
    graph = mlp(depth=2)
    preset = PRESETS["hyperp"]
    derivation = derive_for(graph, preset.optimizer)
    rules = parameterize(derivation, preset.optimizer, preset.gauge)
    with pytest.raises(NotImplementedError, match=r"limit of hyperp: parameter 'W_h1'.*matrix sphere.*normalized"):
        LimitModel(graph, derivation, rules, preset.optimizer, MLP_BASE)
