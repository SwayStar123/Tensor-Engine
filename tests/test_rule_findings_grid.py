"""Rule findings, item 4 on the derivation grid: which emitted rules the gain / lerp grown terms change
(`test_rule_findings.py` holds the item's numeric checks)."""
import dataclasses
from fractions import Fraction

import pytest

from tensor_engine import Mono, derive_for, parameterize
from tensor_engine.solve import Infeasible
from tests.derivation_grid import ASSUMPTIONS, GRAPHS, OPTIMIZERS, RULE_SETTINGS
from tests.test_rule_findings import _first_order


def _grid(make) -> dict:
    """Per grid optimizer, the shared cases' rules derived on one graph, or the infeasibility the derivation raised."""
    graph, out = make(), {}
    for name, optimizer in OPTIMIZERS.items():
        try:
            out[name] = parameterize(derive_for(graph, optimizer, ASSUMPTIONS["default"]), optimizer,
                                     *RULE_SETTINGS[0])
        except Infeasible as error:
            out[name] = error
    return out


HALF = Mono.of(width=Fraction(1, 2))
INFEASIBLE = {"pretrained_ngpt"}
CHANGES = {  # graph -> the rule fields dropping the second-order terms changes (old, new as a function of old)
    "deep_normalized_logit": {("logit_scale", "lr"): lambda old: old + HALF,
                              ("logit_scale", "weight_decay"): lambda old: old - HALF},     # lr * wd fixed
}


@pytest.mark.parametrize("name", list(GRAPHS))
def test_grid_carried_terms_dominate_except_where_the_logit_scale_changes(name, default_derivation_case):
    """`carried_terms_dominated` holds on every grid graph and optimizer except deep_normalized_logit and
    pretrained_ngpt, the two the ablation below shows the dropped terms change."""
    for opt in OPTIMIZERS:
        assert default_derivation_case(name, opt).carried_terms_dominated == (name not in CHANGES), opt


@pytest.mark.parametrize("name", sorted(CHANGES) + sorted(INFEASIBLE))
def test_grid_second_order_terms_change_only_the_logit_scale(monkeypatch, name, default_derivation_case):
    """The ablation on the positive case (deep_normalized_logit) and the Infeasible control (pretrained_ngpt) of the
    derivation grid (tests/derivation_grid.py graphs x optimizers, default assumptions, MultiplierFree) with
    the gain and lerp grown terms dropped: every emitted Rule field is unchanged except deep_normalized_logit's logit
    scale lr (n^1/2) and decay (n^-1/2, lr * wd fixed), and pretrained_ngpt is infeasible: its frozen logit scale's
    grown part comes from pretraining that same graph, which without the term grows it to n^1/2 against "O(1) at
    init" (its own frozen derivation reads x = dx = 1, dominated). In every other grid graph each gain / lerp input
    changes by at most its init scale (dx <= x), so the term is covered by mu + x and never binds: hdit's lerp skip
    mixes two O(1) streams (da <= a, db <= b); its per-head gains scale l2-normalised q / k. The unpatched rules are
    the run's clean shared build (`test_derivation_grid.py` checks it against one-graph derivations)."""
    engine = {opt: default_derivation_case(name, opt) for opt in OPTIMIZERS}
    _first_order(monkeypatch)
    first_order = _grid(GRAPHS[name])
    expected = CHANGES.get(name, {})
    for opt in OPTIMIZERS:
        case, dropped = engine[opt], first_order[opt]
        if name in INFEASIBLE:
            assert isinstance(dropped, Infeasible), opt
            continue
        kept = case.rules
        assert kept.keys() == dropped.keys()
        changed = {(p, f.name) for p in kept for f in dataclasses.fields(kept[p])
                   if getattr(kept[p], f.name) != getattr(dropped[p], f.name)}
        assert changed == set(expected), (opt, changed)
        for (p, field), new in expected.items():
            assert getattr(dropped[p], field) == new(getattr(kept[p], field)), (opt, p, field)
