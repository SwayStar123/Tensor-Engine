"""First-step entry laws: fixed rows read once as copies, products' and mixes' row laws, rotated directions and the
normalised product's quadrature."""
from __future__ import annotations

import math
from unittest import mock

import numpy as np
from scipy import integrate

from tensor_engine import Graph
from tensor_engine.along import Along
from tensor_engine.errors import FirstStepRefused
from tensor_engine.init_law import InitLaw
from tensor_engine.primitives import linear, mix, mul, norm, rope
from tensor_engine.step_constants import GAUSSIAN_ROWS, GaussianProduct, Stat
from tests.first_step_mhc_cases import _local
from tests.plants import Plant, guards

PAIRS = np.kron(np.eye(2), np.ones((2, 2)))       # rows (0, 1) and (2, 3) copies of two independent values
ONE_GROUP = np.ones((4, 1), dtype=bool)
SCALES = np.sqrt([1.0, 1.0, 2.0, 2.0])


def _not_copies(cov=PAIRS, groups=ONE_GROUP, factors=1, mean=0.0):
    """`norm._not_copies` of four fixed rows of covariance ``cov``, entries products of ``factors`` Gaussians (one: a
    mix of copies of Gaussian rows, `mix.mixed_stream`; two: a product of independent maps)."""
    return norm._not_copies(Stat(1.0, along=Along(mean, cov), row=GaussianProduct(factors)), groups, len(cov))


def _quad(result):
    """`norm._quad` of a Gaussian bump, quad's (value, error, info, *message) ``result`` planted (None: quad's own)."""
    if result is None:
        return norm._quad(lambda u: math.exp(-u * u), -5.0, 5.0)
    with mock.patch.object(integrate, "quad", lambda *args, **kwargs: result):
        return norm._quad(lambda u: math.exp(-u * u), -5.0, 5.0)


def _mix_copies(x_cov=np.ones((2, 2)), w=Along(1.0), gated=False):
    """`mix._not_copies` of two sources of covariance ``x_cov`` read by two targets' weights ``w`` (``gated``: by
    per-use factors)."""
    graph = Graph()
    n = graph.dim("n")
    w2 = w.second(4).reshape(2, 2, 2, 2)
    return mix._not_copies(Stat(1.0, along=w, gated=gated), Stat(1.0, along=Along(0.0, x_cov)), (n,), w2,
                           _local({n: 2}).ctx)


def _rotated(init_law=InitLaw.ORTHOGONAL, rows=3, direction=4):
    """`linear._not_rotated` of ``rows`` outputs of a direction over ``direction`` of a fan-in of 4."""
    graph = Graph()
    head = graph.dim("head")
    op = graph.linear(graph.input("x", head, encoding="dense"), graph.dim("e"), "P").producer
    x = Stat(1.0, direction=direction, row=frozenset(linear.summed_side(op)))
    return linear._not_rotated(op, init_law, x, rows, 4)


def _uniform(direction=4):
    """`rope._not_uniform` of a direction over ``direction`` of a 4-entry head holding the rotated dim."""
    graph = Graph()
    head = graph.dim("head")
    op = graph.rope(graph.input("x", head, encoding="dense"), "rot", over=head).producer
    return rope._not_uniform(op, Stat(1.0, direction=direction, row=frozenset({head})), _local({head: 4}).ctx)


PLANTS = {
    "tensor_engine.primitives.norm:_not_copies": tuple(Plant(fault=fault, clean=_not_copies) for fault in (
        lambda: _not_copies(mean=0.5),
        lambda: _not_copies(groups=None),
        lambda: _not_copies(np.diag([1.0, 1.0, 1.0, 0.0])),
        lambda: _not_copies(np.eye(4) + 0.5 * (PAIRS - np.eye(4))),             # correlation 1/2
        lambda: _not_copies(factors=2),                                           # a b and a c share a
        lambda: _not_copies(PAIRS * np.outer(SCALES, SCALES)),                   # classes of mean square 2 and 4
        lambda: _not_copies(np.block([[np.ones((2, 2)), np.zeros((2, 3))],
                                      [np.zeros((3, 2)), np.diag([2.0, 1.0, 1.0])]]),
                            np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1]], dtype=bool)))),    # 2 of 3, 2 of 2
    "tensor_engine.primitives.norm:_quad": guards(_quad, (None,), [
        ((math.nan, 0.0, {}),), ((1.0, 1e-6, {}),), ((1.0, 0.0, {}, "the maximum number of subdivisions"),)],
        raises=FirstStepRefused),
    "tensor_engine.primitives.mix:_not_copies": tuple(Plant(fault=fault, clean=_mix_copies) for fault in (
        lambda: _mix_copies(np.eye(2)),
        lambda: _mix_copies(w=Along(0.0)),
        lambda: _mix_copies(gated=True),
        lambda: _mix_copies(w=Along(1.0, np.diag([0.0, 0.0, 0.0, 1.0]))))),
    "tensor_engine.primitives.mul:_no_row_law": Plant(
        fault=lambda: mul._no_row_law(Stat(1.0, row=GAUSSIAN_ROWS), Stat(1.0)),
        clean=lambda: mul._no_row_law(Stat(1.0, row=GAUSSIAN_ROWS), Stat(1.0, row=GAUSSIAN_ROWS))),
    "tensor_engine.primitives.linear:_not_rotated": tuple(Plant(fault=fault, clean=_rotated) for fault in (
        lambda: _rotated(InitLaw.GAUSSIAN), lambda: _rotated(rows=5), lambda: _rotated(direction=2))),
    "tensor_engine.primitives.rope:_not_uniform": tuple(Plant(fault=fault, clean=_uniform) for fault in (
        lambda: _uniform(None), lambda: _uniform(2))),
}
