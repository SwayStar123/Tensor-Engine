"""Planted faults of the exact arithmetic's, the claims', the LP certificates', the counts' and some rules' refusals."""
from __future__ import annotations

import functools
from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

from tensor_engine import SGD, Graph, Mono, derive_for
from tensor_engine import graph as graph_module
from tensor_engine.certified import Arithmetic, _nearest_float
from tensor_engine.claims.core import BetaRange, Enclosure
from tensor_engine.claims.updates import SIGN_UPDATE_COHERENCE
from tensor_engine.compounding import _regularized_gamma
from tensor_engine.errors import CertificateValidationError, DerivationError
from tensor_engine.index_maps import extents
from tensor_engine.graph import DENSE, Dim, _Unfixed, batch_factor, exact_count
from tensor_engine.lp import Inexact, NoAlternatives, carriers, recession
from tensor_engine.max_norm import Log
from tensor_engine.primitives.bias import AddedParameter, Bias
from tensor_engine.rules_data import _load_rational_data
from tensor_engine.solve import _certify_infeasible
from tensor_engine.step_constants import gamma_ratio
from tensor_engine.uniqueness import _direction
from tests.plants import Plant, calls, guards
from tests.test_float_decisions_lp import TINY

F = Fraction
FIXED, GROWING = Dim("v", Mono(), 4), Dim("h", Mono.of(width=1), 4)
POSITIONS, BOUND = ("input", "x", 1), {("x", 1): (4, Mono())}       # an input's positions, bound to 4 at scale one


def _leaf(**bound):
    """`exact_count`'s leaf (`count_value`'s second argument), given ``bound``'s keywords."""
    return calls(graph_module, "count_value", lambda: exact_count(FIXED, **bound))[0][0][1]


def _counted(layout, building: bool = False):
    """An input of 4 positions and a relu of it whose recorded layout is ``layout``'s: its extent (a rule's count and
    a recorded one must agree, unless the graph is still ``building``)."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding=DENSE)
    x.layout = ("batch", 4, d)
    h = g.act(x, "relu", name="h")
    h.layout = ("batch", layout, d)
    return extents(g, building)[h]


@functools.cache
def _bias_lineage() -> tuple:
    """`Primitive.lineage`'s arguments for a drawn bias over two dims (`derive_for`'s own call)."""
    g = Graph()
    a, b = g.dim("a", base_size=2), g.dim("b", width=1, base_size=2)
    y = g.bias(g.linear(g.input("x", g.dim("in", base_size=2), encoding="dense"), (a, b), "W"), "y", zero_init=False)
    g.loss(g.linear(y, g.dim("out", base_size=2), "W_out"))
    return calls(AddedParameter, "lineage", lambda: derive_for(g, SGD))[0][0]


def _lineage(unlinked: bool):
    """`Primitive.lineage` of a bias, its second stored axis linked to no output axis if ``unlinked``."""
    bias, op, *rest = _bias_lineage()
    links = Bias.axis_links(bias, op)
    kept = [group for group in links if ("param", "out_dims", 1) not in group] if unlinked else links
    with mock.patch.object(Bias, "axis_links", lambda self, op: kept):
        return bias.lineage(op, *rest)


def _gauge_direction(coupling: Fraction):
    """`_direction` moving variable 0 against 1, tied to 2 by d1 = ``coupling`` d2 (HiGHS drops a TINY one)."""
    return _moved([({1: F(1), 2: -coupling}, F(0))], 3)


def _moved(rows: list, n: int):
    """`_direction` moving variable 0 of ``n`` against the others, tied by ``rows``."""
    cert = SimpleNamespace(rows=rows, disjunctions=[], frozen=(), pins=[], loss=[], order=[*range(n)],
                           names=[f"x{k}" for k in range(n)])
    return _direction(SimpleNamespace(n=n, cert=cert, x=[F(0)] * n), [0], 0, [])


def _feasible(rows: list, n: int):
    """`carriers` choosing x0 <= 2 against ``rows`` (its nested `feasible` decides each piece)."""
    return carriers(rows, n, {}, [[({0: F(1)}, F(2))]])


def _exhausted() -> NoAlternatives:
    """`carriers` on infeasible rows: `feasible` proves the piece infeasible exactly, so no alternative remains."""
    try:
        _feasible(INFEASIBLE, 1)
    except NoAlternatives as error:
        return error
    raise AssertionError("infeasible rows found a carrier")


HALF = F(1, 2)
ABOVE_ONE = [({0: F(-1)}, -(1 + F(1, 2 ** 54))), ({0: F(1)}, 1 + F(1, 2 ** 53))]  # feasible; HiGHS reads both as 1
INFEASIBLE = [({0: F(1)}, F(-1)), ({0: F(-1)}, F(-1))]
PLANTS = {
    "tensor_engine.certified:_nearest_float": guards(_nearest_float, (F(1, 3),), [(F(10 ** 400),)]),
    "tensor_engine.claims.core:Claim._fill.<locals>.sub": (
        Plant(lambda: SIGN_UPDATE_COHERENCE._fill("{c9_none}"), lambda: SIGN_UPDATE_COHERENCE._fill("{t1}"),
              raises=KeyError),
        Plant(lambda: SIGN_UPDATE_COHERENCE._fill("{t0}"), lambda: SIGN_UPDATE_COHERENCE._fill("{t1}"),
              raises=ValueError)),
    "tensor_engine.claims.core:Enclosure.__post_init__": guards(Enclosure, (F(1), F(2)), [(F(2), F(1)), (1, F(2))]),
    "tensor_engine.claims.core:BetaRange.__post_init__": guards(
        BetaRange, (1, F(0), True, None, False), [(1, F(0), True, None, True)]),
    "tensor_engine.lp:carriers.<locals>.feasible": Plant(
        lambda: _feasible(ABOVE_ONE, 1), _exhausted, raises=CertificateValidationError),
    "tensor_engine.compounding:_regularized_gamma": guards(
        _regularized_gamma, (HALF, F(1), Arithmetic(20)), [(F(1), F(1), Arithmetic(20))]),
    "tensor_engine.index_maps:_transfer": (
        Plant(lambda: _counted(Mono.of(width=1)), lambda: _counted(Mono.of(width=1), True), raises=ValueError),
        Plant(lambda: _counted(Mono.of(width=1), True), lambda: _counted(4, True),
              fired=lambda e: e.count is None, silent=lambda e: e.count is not None)),
    "tensor_engine.graph:batch_factor": guards(batch_factor, (Mono.of(batch=1), None, "W"),
                                               [(Mono.of(batch=2), None, "W")], DerivationError),
    "tensor_engine.graph:exact_count.<locals>.leaf": Plant(
        lambda: _leaf()(GROWING), lambda: _leaf(positions=BOUND)(POSITIONS), raises=_Unfixed),
    # x0 <= 1: -x0 is unbounded above; no point of the infeasible rows, no ray of the bounded x0
    "tensor_engine.lp:recession": guards(recession, ([({0: F(1)}, F(1))], 1, {}, {0: F(-1)}),
                                         [(INFEASIBLE, 1, {}, {0: F(-1)}), ([({0: F(1)}, F(1))], 1, {}, {0: F(1)})],
                                         Inexact),
    "tensor_engine.max_norm:Log.of": guards(Log.of, (2,), [(0,)]),
    "tensor_engine.defn.stochastic:_shift": guards(_lineage, (False,), [(True,)], DerivationError),
    "tensor_engine.rules_data:_load_rational_data": guards(_load_rational_data, ({"numerator": 1, "denominator": 2},
                                                                                 "q"), [
        ({"numerator": 1}, "q"), ({"numerator": 1.0, "denominator": 2}, "q"),
        ({"numerator": 1, "denominator": 0}, "q")]),
    "tensor_engine.solve:_certify_infeasible": guards(
        _certify_infeasible, (INFEASIBLE, 1, {}, "width", 0, "infeasible"),
        [([({0: F(1)}, F(1))], 1, {}, "width", 0, "infeasible")], CertificateValidationError),
    "tensor_engine.step_constants:gamma_ratio": guards(gamma_ratio, (1.0,), [(0.0,)]),
    # d1 = d0 with d0 = -1: no move raises x1, proved exactly
    "tensor_engine.uniqueness:_direction": Plant(
        lambda: _gauge_direction(TINY), lambda: _moved([({0: F(-1), 1: F(1)}, F(0))], 2),
        raises=CertificateValidationError),
}
