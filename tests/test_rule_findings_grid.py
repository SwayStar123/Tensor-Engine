"""Rule findings, item 4 on the derivation grid: where the gain / lerp grown terms bind."""

import pickle

import pytest

from tests.derivation_grid import GRAPHS, OPTIMIZERS
from tests.disk_cache import payload


NOT_DOMINATED = {"deep_normalized_logit"}     # the grid graph whose carried terms bind (its logit scale)


@pytest.mark.parametrize("name", list(GRAPHS))
def test_grid_carried_terms_dominate_except_where_the_logit_scale_changes(name):
    """`carried_terms_dominated` holds on every grid graph and optimizer except deep_normalized_logit
    (findings_log: dropping the terms changes its logit scale's lr and decay)."""
    # The shared entry behind derivation_grid.default_case contains every optimizer. Decode the read-only batch once.
    cases = pickle.loads(payload("derivation-grid-default", "tests.derivation_grid:build_default_cases", (name,)))
    assert cases.keys() == OPTIMIZERS.keys()
    for opt, case in cases.items():
        assert case.carried_terms_dominated == (name not in NOT_DOMINATED), opt
