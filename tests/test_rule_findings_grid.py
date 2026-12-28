"""Rule findings, item 4 on the derivation grid: where the gain / lerp grown terms bind."""

import pytest

from tests.derivation_grid import GRAPHS, OPTIMIZERS


NOT_DOMINATED = {"deep_normalized_logit"}     # the grid graph whose carried terms bind (its logit scale)


@pytest.mark.parametrize("name", list(GRAPHS))
def test_grid_carried_terms_dominate_except_where_the_logit_scale_changes(name, default_derivation_case):
    """`carried_terms_dominated` holds on every grid graph and optimizer except deep_normalized_logit
    (findings_log: dropping the terms changes its logit scale's lr and decay)."""
    for opt in OPTIMIZERS:
        assert default_derivation_case(name, opt).carried_terms_dominated == (name not in NOT_DOMINATED), opt
