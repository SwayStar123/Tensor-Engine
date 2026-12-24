"""Refusals of radial integrals and their numerical candidates."""
from unittest.mock import patch

from tensor_engine import core
from tensor_engine.errors import DerivationError, FirstStepRefused
from tensor_engine.radial import _midpoint, chi2_interval
from tensor_engine.sphere import enclosed
from tensor_engine.selected import energy

from tests.plants import Refusal, refusals


def _bad_program():
    with patch.object(core, "ask", side_effect=core.CoreError("grid too fine")):
        return enclosed("identity", 1.0, 7, (0.0, 1.0))


CASES = {
    "tensor_engine.selected:energy": (
        *refusals(energy.__wrapped__, [("sigmoid", 5, 3, 2, 0)], DerivationError),
        *refusals(energy.__wrapped__, [("relu", 1, 3, 1, 0)], DerivationError)),
    "tensor_engine.radial:chi2_interval": refusals(chi2_interval.__wrapped__,
                                                [(1.0, 2, 0, 0, 1), (1.0, 0, 1, 0, 1)], FirstStepRefused),
    "tensor_engine.radial:_midpoint": refusals(_midpoint, [(1, 2)], FirstStepRefused),
    "tensor_engine.sphere:enclosed": (
        Refusal(lambda: enclosed("identity", 1.0, 3, (0.0, 2.0)), raises=DerivationError, core=True),
        Refusal(_bad_program, raises=DerivationError, core=True)),
}
