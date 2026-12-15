"""Planted faults of the premise lint (`tests/premise_audit.py`): a hand site attaching route margin, a second `Stated(`
building it, route margin stated though no row's read logged it (on a derivation reading no route, or at an op whose
rows log none)."""
from __future__ import annotations

from dataclasses import replace
from functools import cache

from tensor_engine.assumptions import ROUTE_MARGIN
from tests import premise_audit as audit
from tests.plants import Plant

ROUTE = "tensor_engine.primitives.route"
BOUND = {ROUTE: {"ROUTE_MARGIN": ROUTE_MARGIN.name}}
# a claim resting on route margin, as `claims.route_flips` declares it
DECLARED = "X = Claim(regime=ROUTE_MARGIN, rests=(ROUTE_MARGIN,))\n"


def _hand_sites(text: str) -> list[str]:
    return audit.check_hand_sites({ROUTE: text}, BOUND)


def _built(extra: str) -> list[str]:
    sources = audit.engine_sources()
    return audit.check_built_once({**sources, ROUTE: sources[ROUTE] + extra})


@cache
def _derived(graph: str):
    from tensor_engine import derive_for
    from tests.derivation_grid import GRAPHS, OPTIMIZERS
    return derive_for(GRAPHS[graph](), OPTIMIZERS["sgd"])


def _leaked():
    """Route margin, logged at the route's rows, also stated at the first op's."""
    d = _derived("moe")
    route = next(op for op in d.graph.ops if op.kind == "route").output.name
    other = next(op.output.name for op in d.graph.ops if op.output.name != route)
    return replace(d, op_stated={**d.op_stated, other: d.op_stated[route]})


PLANTS = {
    # an op's own premises listing route margin by hand
    "tests.premise_audit:check_hand_sites": Plant(
        lambda: _hand_sites(DECLARED + "\ndef own_stated(self, op):\n    return (ROUTE_MARGIN,)\n"),
        lambda: _hand_sites(DECLARED)),
    # route margin built twice: two statements under one name
    "tests.premise_audit:check_built_once": Plant(
        lambda: _built('\nAGAIN = Stated("route margin", "the same premise, stated again")\n'), lambda: _built("")),
    # route margin on a derivation no route reaches, attached by hand; and one op's logged premise leaked into another's
    "tests.premise_audit:check_unlogged": (
        Plant(lambda: audit.check_unlogged(replace(_derived("mlp2_relu"), stated=_derived("mlp2_relu").stated
                                                    + (ROUTE_MARGIN,))),
              lambda: audit.check_unlogged(_derived("moe"))),
        Plant(lambda: audit.check_unlogged(_leaked()), lambda: audit.check_unlogged(_derived("moe")))),
}
