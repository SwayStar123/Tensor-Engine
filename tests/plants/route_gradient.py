"""Planted faults of the routed router's gradient audit (`experiments/route_selection_gradient.py`): the law without
its order statistic, and a measured router whose logits are not at the law's scale."""
from __future__ import annotations

from unittest import mock

from experiments import route_selection_gradient as audit
from tests.plants import Plant

_ENERGIES, _MEASURED = audit._energies, audit.measured


def _without_order_statistic():
    """`law_misses` with the law's logits vanishing (the selected members any k of N: the support factor alone), the
    law recomputed."""
    audit.law_groups.cache_clear()
    try:
        with mock.patch.object(audit, "_energies", lambda scores, k, normalize, eps, sigma, members: _ENERGIES(
                scores, k, normalize, eps, 1e-3 * sigma, members)):
            return audit.law_misses("sqrt_softplus")
    finally:
        audit.law_groups.cache_clear()


def _mis_scaled_logits():
    """`law_misses` with the measured router's weight at a tenth of the scale the law reads."""
    with mock.patch.object(audit, "measured", lambda router, normalize, axis, init: _MEASURED(
            router, normalize, axis, 0.1 * init)):
        return audit.law_misses("sqrt_softplus")


PLANTS = {
    "experiments.route_selection_gradient:law_misses": (
        Plant(_without_order_statistic, lambda: audit.law_misses("sqrt_softplus"), slow=True),
        Plant(_mis_scaled_logits, lambda: audit.law_misses("sqrt_softplus"), slow=True)),
}
