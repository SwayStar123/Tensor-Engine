"""Planted faults of the premise lint (`tests/premise_audit.py`): a hand site attaching route margin (by a module name or
a local import), a second `Stated(` building it, route margin stated where no row's read logged it, and a premise
without a disposition."""
from __future__ import annotations

from dataclasses import replace
from functools import cache

from tensor_engine.assumptions import ROUTE_MARGIN
from tests import premise_audit as audit
from tests.plants import Plant

ROUTE, ASSUMPTIONS = "tensor_engine.primitives.route", "tensor_engine.assumptions"
BOUND = {ASSUMPTIONS: {"ROUTE_MARGIN": ROUTE_MARGIN.name}, ROUTE: {"ROUTE_MARGIN": ROUTE_MARGIN.name}}
# what a tree holds that is no attachment: the definition, a claim's declaration, a `.name` read
OK = ('ROUTE_MARGIN = Stated("route margin", "x")\n'
      "X = Claim(regime=ROUTE_MARGIN, rests=(ROUTE_MARGIN,))\n"
      "NAME = ROUTE_MARGIN.name\n")


def _hand_sites(text: str, module: str = ROUTE) -> list[str]:
    return audit.check_hand_sites({module: OK + text}, BOUND)


def _built(extra: str) -> list[str]:
    sources = audit.engine_sources()
    return audit.check_built_once({**sources, ROUTE: sources[ROUTE] + extra})


@cache
def _derived(graph: str):
    from tensor_engine import derive_for
    from tests.derivation_grid import GRAPHS, OPTIMIZERS
    return derive_for(GRAPHS[graph](), OPTIMIZERS["sgd"])


def _route(d) -> str:
    return next(op for op in d.graph.ops if op.kind == "route").output.name


@cache
def _moe():
    d = _derived("moe")
    assert ROUTE_MARGIN in d.op_stated[_route(d)], "the clean case must state route margin where its rows log it"
    return d


@cache
def _selecting_all():
    """A route with k = N: no flip, so no row logs route margin."""
    from tensor_engine import derive_for
    from tests.derivation_grid import OPTIMIZERS
    from tests.rulecheck_differential_shared import route_graph
    d = derive_for(route_graph(every=True), OPTIMIZERS["sgd"])
    assert ROUTE_MARGIN not in d.op_stated.get(_route(d), ()), "k = N must log no route margin"
    return d


def _leaked():
    """Route margin, logged at the route's rows, also stated at another op's."""
    d = _moe()
    route = _route(d)
    other = next((op.output.name for op in d.graph.ops if op.output.name != route), None)
    assert other is not None, "the leak plant needs an op besides the route"
    return replace(d, op_stated={**d.op_stated, other: d.op_stated[route]})


PLANTS = {
    # an op's own premises listing route margin by hand, by a module name and by a function's local import
    "tests.premise_audit:check_hand_sites": (
        Plant(lambda: _hand_sites("def own_stated(self, op):\n    return (ROUTE_MARGIN,)\n"), lambda: _hand_sites("")),
        Plant(lambda: _hand_sites("def own_stated(self, op):\n"
                                  "    from ..assumptions import ROUTE_MARGIN as MARGIN\n    return (MARGIN,)\n",
                                  "tensor_engine.primitives.other"),
              lambda: _hand_sites("def own_stated(self, op):\n    from ..assumptions import BALANCED_EXPOSURE\n"
                                  "    return (BALANCED_EXPOSURE,)\n", "tensor_engine.primitives.other"))),
    # route margin built twice: two statements under one name
    "tests.premise_audit:check_built_once": Plant(
        lambda: _built('\nAGAIN = Stated("route margin", "the same premise, stated again")\n'), lambda: _built("")),
    # a stated premise without a disposition, and a disposition naming no premise
    "tests.premise_audit:check_dispositions": (
        Plant(lambda: audit.check_dispositions({"route margin"}, {}),
              lambda: audit.check_dispositions({"route margin"}, {"route margin": "x"})),
        Plant(lambda: audit.check_dispositions(set(), {"route margin": "x"}),
              lambda: audit.check_dispositions(set(), {}))),
    # route margin stated where no row logged it: on a route selecting every member, and at an op beside the route
    "tests.premise_audit:check_unlogged": (
        Plant(lambda: audit.check_unlogged(replace(_selecting_all(), stated=_selecting_all().stated + (ROUTE_MARGIN,))),
              lambda: audit.check_unlogged(_selecting_all())),
        Plant(lambda: audit.check_unlogged(_leaked()), lambda: audit.check_unlogged(_moe()))),
}
