"""Planted faults of the declared id growth's and the alignment decomposition's guards."""
from __future__ import annotations

import copy
from dataclasses import replace
from fractions import Fraction
from functools import cache
from types import SimpleNamespace

from tensor_engine import ADAM, derive_for, finite_width
from tensor_engine import effective_positions as ep
from tensor_engine.assumptions import DataLaw
from tensor_engine.errors import DerivationError
from tensor_engine.graph import Graph
from tensor_engine.id_growth import IdGrowth
from tensor_engine.param_geometry import lookup_growth
from tests.plants import Plant, guards
from tests.test_crossovers import head

ZIPF = IdGrowth(Fraction(1, 2))


@cache
def _derivation():
    return derive_for(head(), ADAM)


def _ids(growth: IdGrowth) -> Graph:
    """A graph whose one lookup input declares ``growth``."""
    g = Graph()
    g.input("ids", g.dim("vocab", vocab=1), data=DataLaw(tokens=growth.law(4), id_growth=growth))
    return g


def _tied_terms():
    """The derivation with every sign crossover's two terms made one: no pair of readings."""
    d = copy.copy(_derivation())
    d.crossovers = {key: tuple(replace(c, dropped=c.leading) for c in cs) for key, cs in d.crossovers.items()}
    return d


PLANTS = {
    "tensor_engine.id_growth:IdGrowth.__post_init__": guards(IdGrowth, (Fraction(1, 2),), [("s",), (Fraction(-1, 2),)]),
    "tensor_engine.id_growth:IdGrowth.tau": guards(ZIPF.tau, (1,), [(-1,)]),
    "tensor_engine.assumptions:DataLaw.meets": Plant(
        lambda: DataLaw(tokens=ZIPF.law(4), id_growth=ZIPF).meets(_ids(IdGrowth())),
        lambda: DataLaw(tokens=ZIPF.law(4), id_growth=ZIPF).meets(_ids(ZIPF)), raises=ValueError),
    "tensor_engine.param_geometry:lookup_growth": guards(
        lambda ids, growth: lookup_growth(SimpleNamespace(name="ids", ids=ids, growth=growth)), (None, ZIPF),
        [(object(), ZIPF)], raises=DerivationError),
    "tensor_engine.effective_positions:decomposed": guards(ep.decomposed, (0.5, 2, 2), [(1.5, 2, 2), (0.5, 0.5, 2)]),
    "tensor_engine.effective_positions:participation_rank": guards(ep.participation_rank, ([1.0, 2.0],),
                                                                   [([],), ([0.0],), ([-1.0, 2.0],)]),
    "tensor_engine.effective_positions:signal_share": guards(ep.signal_share, (8, 1), [(0, 1), (8, 1, 1.0)]),
    "tensor_engine.finite_width:readings": Plant(
        lambda: finite_width.readings(_tied_terms(), ADAM, "width"),
        lambda: finite_width.readings(_derivation(), ADAM, "width"), raises=DerivationError),
}
