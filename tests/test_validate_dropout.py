"""Validation holds the random ops' masks (dropout) fixed across the optimizer step, so a change is the update's."""
import pytest
import torch

from tensor_engine import validate
from tensor_engine.calculus import ADAM
from tensor_engine.model_zoo.models import dropout_mlp, mlp

BASE = {"in": 16, "hidden": 16, "out": 16}


def _measure(graph, base_lr, **kwargs):
    return validate.measure(graph, ADAM, "width", (1, 2, 4), BASE, {}, base_lr=base_lr, seeds=2, **kwargs)[2]


@pytest.mark.parametrize("step", [1, 3])
def test_delta_is_zero_without_an_update_on_a_dropout_graph(step, monkeypatch):
    monkeypatch.setattr(validate.EngineOptimizer, "step", lambda self: None)     # no update (onset refuses a zero lr)
    out = _measure(dropout_mlp(), 1e-3, step=step)
    deltas = {(r, n): v for r, o in out.items() for (q, n), v in o.items() if q == "delta"}
    assert {n for _, n in deltas} >= {"drop0", "drop1"}
    assert all(v == 0.0 for seeds in deltas.values() for v in seeds), deltas


def test_delta_is_nonzero_with_an_update_on_a_dropout_graph():
    out = _measure(dropout_mlp(), 1e-3)
    assert all(v > 0 for o in out.values() for v in o["delta", "drop1"])


def test_measure_is_bitwise_unchanged_on_a_graph_without_random_ops(monkeypatch):
    held = _measure(mlp(), 1e-3)
    monkeypatch.setattr(torch, "set_rng_state", lambda state: None)
    assert _measure(mlp(), 1e-3) == held


def test_first_step_function_change_is_zero_without_an_update_on_a_dropout_graph(monkeypatch):
    monkeypatch.setattr(validate.EngineOptimizer, "step", lambda self: None)
    out = validate.measure_first_step(dropout_mlp(), ADAM, BASE, {}, batch=4, seq=4, groups={"readout": ["W_out"]},
                                      eta=1.0)
    assert out.rms["readout"] == 0.0 and out.aligned["readout"] == 0.0
