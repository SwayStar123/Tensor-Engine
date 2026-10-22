"""Preset validation for TP replicas."""
import pytest

from tensor_engine import derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.tp.program import LimitModel

from tensor_engine.model_zoo.models import mlp

MLP_BASE = {"in": 8, "hidden": 16, "out": 8}


def test_hyperp_limit_names_an_unsupported_implicit_sphere_parameter():
    """An implicit grown matrix still fails explicitly instead of silently losing its manifold."""
    graph = mlp(depth=2)
    preset = PRESETS["hyperp"]
    derivation = derive_for(graph, preset.optimizer)
    rules = parameterize(derivation, preset.optimizer, preset.gauge)
    with pytest.raises(NotImplementedError, match=r"limit of hyperp: parameter 'W_h1'.*matrix sphere.*normalized"):
        LimitModel(graph, derivation, rules, preset.optimizer, MLP_BASE)
