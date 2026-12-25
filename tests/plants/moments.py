"""Refusals of radial integrals and their numerical candidates."""
from unittest.mock import patch

from tensor_engine import core
from tensor_engine.errors import DerivationError, FirstStepRefused
from tensor_engine.radial import _midpoint, chi2_interval
from tensor_engine.sphere import enclosed
from tensor_engine.selected import energy

from . import Plant, guards


def _sphere():
    return enclosed("identity", 1.0, 3, (0.0, 1.0))


def _bad_program():
    with patch.object(core, "ask", side_effect=core.CoreError("grid too fine")):
        return enclosed("identity", 1.0, 7, (0.0, 1.0))


PLANTS = {
    "tensor_engine.selected:energy": (
        *guards(energy.__wrapped__, ("sigmoid", 1, 3, 2, 0), [("sigmoid", 5, 3, 2, 0)], DerivationError),
        *guards(energy.__wrapped__, ("sigmoid", 1, 3, 1, 0), [("relu", 1, 3, 1, 0)], DerivationError),
        # in the domain, the bracket wider than `WIDTH` at every depth
        *guards(energy.__wrapped__, ("bounded_decay", 1, 2, 1, 1000.0), [("bounded_decay", 0.001, 2, 1, 1000.0)],
                DerivationError)),
    "tensor_engine.radial:chi2_interval": guards(chi2_interval.__wrapped__, (1.0, 8, 0, 0, 1),
                                                [(1.0, 2, 0, 0, 1), (1.0, 0, 1, 0, 1)], FirstStepRefused),
    "tensor_engine.radial:_midpoint": guards(_midpoint, (1, 1), [(1, 2)], FirstStepRefused),
    "tensor_engine.sphere:enclosed": (
        Plant(lambda: enclosed("identity", 1.0, 3, (0.0, 2.0)), _sphere, raises=DerivationError, core=True),
        Plant(_bad_program, _sphere, raises=DerivationError, core=True)),
}
