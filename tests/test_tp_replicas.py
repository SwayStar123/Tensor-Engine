"""Preset validation for TP replicas."""
import pytest

from tensor_engine import ADAM, Sphere, derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.tp.program import LimitModel

from tensor_engine.model_zoo.models import mlp
from .tp_models import lora_block

MLP_BASE = {"in": 8, "hidden": 16, "out": 8}
LORA_BASE = {"in": 8, "hidden": 16, "rank": 8, "out": 8}


def test_hyperp_limit_names_the_unsupported_sphere_parameter():
    """Preset dispatch rejects manifold dynamics instead of silently running an unconstrained transform."""
    graph = mlp(depth=2)
    preset = PRESETS["hyperp"]
    derivation = derive_for(graph, preset.optimizer)
    rules = parameterize(derivation, preset.optimizer, preset.gauge)
    with pytest.raises(NotImplementedError, match=r"limit of hyperp: parameter 'W_h1'.*matrix sphere.*normalized"):
        LimitModel(graph, derivation, rules, preset.optimizer, MLP_BASE)


@pytest.mark.parametrize(
    ("optimizer", "mode"),
    [(Sphere(ADAM), "matrix sphere with normalized steps"),
     (Sphere(ADAM, per="row"), "row sphere with normalized steps"),
     (Sphere(ADAM, step="raw"), "matrix sphere with raw steps")],
)
def test_lora_limit_rejects_every_sphere_mode(optimizer, mode):
    """Explicit parameter series do not bypass rejection, which names the parameter and sphere mode."""
    graph = lora_block()
    derivation = derive_for(graph, optimizer)
    rules = parameterize(derivation, optimizer)
    with pytest.raises(NotImplementedError, match=rf"parameter 'A'.*{mode}"):
        LimitModel(graph, derivation, rules, optimizer, LORA_BASE)
