"""Every derivation checks the exact certificate of the LP result it returns."""
from fractions import Fraction

import pytest

from tensor_engine import derive
from tensor_engine.errors import DerivationError
from tensor_engine.lp import verify
import tensor_engine.solve as solver

from .models import mlp


def test_derivation_exposes_exact_certificates():
    derivation = derive(mlp(depth=1))

    assert derivation.certificates
    assert all(verify(certificate) == [] for certificate in derivation.certificates)
    assert all(isinstance(value, Fraction)
               for certificate in derivation.certificates for value in certificate.point)
    assert "coupling rays" in derivation.certification[0]


def test_corrupted_solver_exponent_is_rejected(monkeypatch):
    original = solver._lexicographic_max

    def corrupted(*args, **kwargs):
        solution = original(*args, **kwargs)
        target = next(variable for variable in args[2] if variable in solution and variable not in args[4])
        solution[target] += Fraction(1, 4)
        return solution

    monkeypatch.setattr(solver, "_lexicographic_max", corrupted)
    with pytest.raises(DerivationError, match="solver result differs from certified primal"):
        derive(mlp(depth=1))
