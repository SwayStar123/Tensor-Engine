"""Premise lint (`tests/premise_audit.py`): a premise a read derives (`claims.rests.DERIVED`) is built once, attached by no
hand site and stated only where a row's read logged it; every stated premise has an audited disposition."""
from __future__ import annotations

import pytest

from tests.derivation_grid import GRAPHS, OPTIMIZERS
from tests.premise_audit import check_built_once, check_dispositions, check_hand_sites, derived_names, engine_sources


def test_every_derived_premise_is_built_by_one_stated_call():
    assert not check_built_once(engine_sources())


def test_no_hand_site_attaches_a_derived_premise():
    sources = engine_sources()
    assert not check_hand_sites(sources, derived_names(sources))


def test_every_stated_premise_has_a_disposition():
    from tools import formalization_map as fm
    sites, _ = fm.stated_sites()
    problems = check_dispositions(sites, fm.ASSUMPTION_DISPOSITIONS)
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("graph", GRAPHS)
def test_a_derived_premise_is_stated_only_where_a_row_read_logged_it(graph, default_derivation_case):
    """The default case under every optimizer (`DefaultCase.unlogged`)."""
    for optimizer in OPTIMIZERS:
        assert not default_derivation_case(graph, optimizer).unlogged, optimizer
