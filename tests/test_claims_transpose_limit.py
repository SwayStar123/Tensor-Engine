"""`transpose_sandwich_limit` on the claim's executable recursion (`claims/vardim_recursion.py`, the transcription of
`VardimReal.Spec.stage` that `test_claims_vardim_real` checks against the TP calculator's `LimitModel`).

Ordered programs: V (a -> a) forward on 1; W (a -> b) forward on tanh(1 + Z_0) and on a second input (1, or the same
tanh(1 + Z_0): a zero pivot); then W^T on sin(Z_1) + Z_2. At both aspect ratios r = rho_b / rho_a = 2 and 1/2 the
transposed use's E Z^2 is r E X^2 + r^2 P, P = b G^+ b the squared projection of X on W's forward hats (b their cross
moments with X, G their Gram matrix), inside [r E X^2, r (1 + r) E X^2], and the claim's evaluator reads that value.
Quadrature: the hat covariance is block diagonal across oriented classes, so its eigen-factor draws uncorrelated
blocks from disjoint grid coordinates and the product rule keeps them independent; the identity is then exact up to
round-off (rel 1e-12), whatever the quadrature error of each moment.

Negative control (the guard's hypothesis fails): square W used transposed on 1, forward on Z_0, then transposed on
Z_1 - 2 (P39's cancellation, transposed). Its E Z^2 / E X^2 is 1/2, below the ordered lower end r = 1 (the
integrands are polynomials in the hats, integrated exactly)."""
import math

import numpy as np
import pytest

from tensor_engine.claims import TRANSPOSE_SANDWICH_LIMIT
from tensor_engine.claims.vardim_recursion import Instruction, Program, Recursion

NODES = 16
ROUNDOFF = 1e-12


def _const(u):
    return np.ones(len(u))


def _tanh(u):
    return np.tanh(1 + u[:, 0])


def _ordered(repeat: bool) -> Program:
    return Program(source={0: "a", 1: "a"}, target={0: "a", 1: "b"}, instructions=(
        Instruction(0, False, 1.0, _const),
        Instruction(1, False, 1.0, _tanh),
        Instruction(1, False, 1.0, _tanh if repeat else _const),
        Instruction(1, True, 1.0, lambda u: np.sin(u[:, 1]) + u[:, 2])))


def _hat_scale(program: Program, rho: dict, k: int) -> float:
    """`Spec.hatScale`: rho of the input class over rho of the matrix's column class (fan_out / fan_in transposed)."""
    return rho[program.input_class(k)] / rho[program.source[program.instructions[k].mat]]


def _energies(program: Program, rho: dict, k: int) -> tuple[float, float, float, np.ndarray]:
    """E Z_k^2, E X_k^2, P = b G^+ b and G over the forward uses of k's matrix before k, by the recursion's
    quadrature."""
    rec = Recursion(program, rho, NODES)
    ins = program.instructions
    x_k = lambda row: ins[k].phi(row[:, :k])                    # noqa: E731
    z2 = rec.limit(program.output_class(k), lambda row: row[:, k] ** 2)
    x2 = rec.limit(program.input_class(k), lambda row: x_k(row) ** 2)
    forward = [i for i in range(k) if ins[i].mat == ins[k].mat and not ins[i].tr]
    assert not rec.coef[forward].any()       # no earlier transposed use: each forward row is its hat
    source = program.input_class(forward[0])
    gram = np.array([[rec.limit(source, lambda row, i=i, j=j: ins[i].phi(row[:, :i]) * ins[j].phi(row[:, :j]))
                      for j in forward] for i in forward])
    cross = np.array([rec.limit(program.input_class(k), lambda row, i=i: row[:, i] * x_k(row)) for i in forward])
    return z2, x2, float(cross @ np.linalg.pinv(gram, rcond=1e-12) @ cross), gram


@pytest.mark.parametrize("repeat", [False, True], ids=["distinct inputs", "zero pivot"])
@pytest.mark.parametrize("rho_b", [2.0, 0.5])
def test_an_ordered_rectangular_transposed_use_is_the_sandwich_identity(repeat, rho_b):
    program, rho = _ordered(repeat), {"a": 1.0, "b": rho_b}
    r = _hat_scale(program, rho, 3)
    z2, x2, projected, gram = _energies(program, rho, 3)
    assert np.linalg.matrix_rank(gram, rtol=1e-9) == (1 if repeat else 2)
    assert 0 < projected <= x2
    assert math.isclose(z2, r * x2 + r ** 2 * projected, rel_tol=ROUNDOFF)
    assert math.isclose(z2, TRANSPOSE_SANDWICH_LIMIT.evaluate(rho=r, projected=projected / x2) * x2,
                        rel_tol=ROUNDOFF)
    assert r * x2 < z2 <= r * (1 + r) * x2


def test_a_transposed_use_after_a_forward_reuse_of_a_transposed_matrix_leaves_the_sandwich():
    program = Program(source={0: "a"}, target={0: "a"}, instructions=(
        Instruction(0, True, 1.0, _const),
        Instruction(0, False, 1.0, lambda u: u[:, 0]),
        Instruction(0, True, 1.0, lambda u: u[:, 1] - 2.0)))
    rho = {"a": 1.0}
    r = _hat_scale(program, rho, 2)
    rec = Recursion(program, rho, NODES)
    z2 = rec.limit("a", lambda row: row[:, 2] ** 2)
    x2 = rec.limit("a", lambda row: (row[:, 1] - 2.0) ** 2)
    assert math.isclose(z2 / x2, 0.5, rel_tol=ROUNDOFF)
    assert z2 < TRANSPOSE_SANDWICH_LIMIT.evaluate(rho=r, projected=0.0) * x2
