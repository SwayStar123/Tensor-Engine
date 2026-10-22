"""Preset validation for TP replicas."""
import pytest

from tensor_engine import ADAM, Sphere, derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.tp.program import LimitModel

from tensor_engine.model_zoo.models import mlp
from .tp_models import lora_block

MLP_BASE = {"in": 8, "hidden": 16, "out": 8}


def test_hyperp_limit_names_an_unsupported_implicit_sphere_parameter():
    """An implicit grown matrix still fails explicitly instead of silently losing its manifold."""
    graph = mlp(depth=2)
    preset = PRESETS["hyperp"]
    derivation = derive_for(graph, preset.optimizer)
    rules = parameterize(derivation, preset.optimizer, preset.gauge)
    with pytest.raises(NotImplementedError, match=r"limit of hyperp: parameter 'W_h1'.*matrix sphere.*normalized"):
        LimitModel(graph, derivation, rules, preset.optimizer, MLP_BASE)


@pytest.mark.parametrize(
    ("optimizer", "mode"),
    [(Sphere(ADAM, per="row"), "row sphere with normalized steps"),
     (Sphere(ADAM, step="raw"), "matrix sphere with raw steps")],
)
def test_limit_rejects_unsupported_explicit_sphere_modes_at_construction(optimizer, mode):
    """Unsupported explicit sphere modes fail before training, naming the parameter and mode."""
    graph = lora_block()
    derivation = derive_for(graph, optimizer)
    rules = parameterize(derivation, optimizer)
    with pytest.raises(NotImplementedError, match=rf"parameter 'A'.*{mode}"):
        LimitModel(graph, derivation, rules, optimizer, {"in": 8, "hidden": 16, "rank": 8, "out": 8})
