"""A first-step rule refuses, by name, a non-finite value where it guards an exact number."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tensor_engine import Graph, Mono
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.along import Along
from tensor_engine.errors import FirstStepRefused
from tensor_engine.primitives.base import UnsupportedFirstStepError
from tensor_engine.step_constants import PointMass, Stat, StepContext, pointwise_rule
from tensor_engine.step_transport import summed_rule
from tests.patching import register_activation


def _op():
    g = Graph()
    return g.scale(g.input("x", g.dim("d"), encoding="dense"), Mono(), "y").producer


def _context():
    return StepContext(SimpleNamespace(notes={}), 1, 1, tracked=frozenset())


def test_a_scalar_function_infinite_at_zero_refuses_the_atom_it_would_move(monkeypatch):
    sigmoid = ACTIVATIONS["sigmoid"]
    register_activation(monkeypatch, "pole_at_zero",
                        replace(sigmoid, numpy=lambda x: np.where(x == 0, np.inf, sigmoid.numpy(x))), "sigmoid")
    with pytest.raises(FirstStepRefused, match=r"y: pole_at_zero\(0\) is not finite"):
        pointwise_rule(_context(), _op(), Stat(1.0, atom=PointMass(0.5, 0.0, zero=True)), "pole_at_zero")


@pytest.mark.parametrize("source, match", [
    (Stat(1.0, along=Along(float("nan"))), "mean zero"),
    (Stat(1.0, along=Along(float("inf"))), "mean zero"),
    (Stat(1.0, kurt=float("inf"), along=Along(0.0)), "not Gaussian"),
    (Stat(1.0, kurt=float("nan"), along=Along(0.0)), "not Gaussian")])
def test_a_sum_refuses_a_non_finite_mean_or_kurtosis(source, match):
    op = _op()
    with pytest.raises(UnsupportedFirstStepError, match=match):
        summed_rule(_context(), op, source, (0,))
