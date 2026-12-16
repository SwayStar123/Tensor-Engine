"""Premise lint (`tests/premise_audit.py`): a premise a read derives (`claims.rests.DERIVED`) is built once, attached by no
hand site and stated only where a row's read logged it."""
from __future__ import annotations

import pytest

from tests.derivation_grid import GRAPHS, OPTIMIZERS
from tests.premise_audit import check_built_once, check_hand_sites, derived_names, engine_sources


def test_every_derived_premise_is_built_by_one_stated_call():
    assert not check_built_once(engine_sources())


def test_no_hand_site_attaches_a_derived_premise():
    sources = engine_sources()
    assert not check_hand_sites(sources, derived_names(sources))


@pytest.mark.parametrize("graph", GRAPHS)
def test_a_derived_premise_is_stated_only_where_a_row_read_logged_it(graph, default_derivation_case):
    """The default case under every optimizer (`DefaultCase.unlogged`)."""
    for optimizer in OPTIMIZERS:
        assert not default_derivation_case(graph, optimizer).unlogged, optimizer
