"""Rule findings, item 4 on the derivation grid: which emitted rules the gain / lerp grown terms change
(`test_rule_findings.py` holds the item's numeric checks)."""
import dataclasses
from fractions import Fraction

import pytest

from tensor_engine import Mono, derive_for, parameterize
from tensor_engine.solve import Infeasible
from tests.derivation_grid import GRAPHS, OPTIMIZERS
from tests.prebuild import default_derivation_case
from tests.test_rule_findings import _first_order


def _rules(graph, optimizer):
    """Default-gauge rules or the infeasibility the patched derivation raised."""
    try:
        return parameterize(derive_for(graph, optimizer), optimizer)
    except Infeasible as error:
        return error


HALF = Mono.of(width=Fraction(1, 2))
INFEASIBLE = {"pretrained_ngpt"}
CHANGES = {  # graph -> the rule fields dropping the second-order terms changes (old, new as a function of old)
    "deep_normalized_logit": {("logit_scale", "lr"): lambda old: old + HALF,
                              ("logit_scale", "weight_decay"): lambda old: old - HALF},     # lr * wd fixed
}


@pytest.mark.parametrize("name", list(GRAPHS))
def test_grid_second_order_terms_change_only_the_logit_scale(monkeypatch, name, default_derivation_case):
    """The derivation grid (tests/derivation_grid.py graphs x optimizers, default assumptions, MultiplierFree) with
    the gain and lerp grown terms dropped: every emitted Rule field is unchanged except deep_normalized_logit's logit
    scale lr (n^1/2) and decay (n^-1/2, lr * wd fixed), and pretrained_ngpt is infeasible: its frozen logit scale's
    grown part comes from pretraining that same graph, which without the term grows it to n^1/2 against "O(1) at
    init" (its own frozen derivation reads x = dx = 1, dominated). In every other grid graph each gain / lerp input
    changes by at most its init scale (dx <= x), so the term is covered by mu + x and never binds: hdit's lerp skip
    mixes two O(1) streams (da <= a, db <= b); its per-head gains scale l2-normalised q / k. A clean case that never
    calls either patched method, including during pretraining, has the same result under the patch."""
    engine = {opt: default_derivation_case(name, opt) for opt in OPTIMIZERS}
    _first_order(monkeypatch)
    graph = GRAPHS[name]() if any(case.called_delta for case in engine.values()) else None
    expected = CHANGES.get(name, {})
    for opt, optimizer in OPTIMIZERS.items():
        case = engine[opt]
        kept = case.rules
        dropped = _rules(graph, optimizer) if case.called_delta else kept
        assert case.carried_terms_dominated == (name not in CHANGES), opt
        if name in INFEASIBLE:
            assert isinstance(dropped, Infeasible), opt
            continue
        assert kept.keys() == dropped.keys()
        changed = {(p, f.name) for p in kept for f in dataclasses.fields(kept[p])
                   if getattr(kept[p], f.name) != getattr(dropped[p], f.name)}
        assert changed == set(expected), (opt, changed)
        for (p, field), new in expected.items():
            assert getattr(dropped[p], field) == new(getattr(kept[p], field)), (opt, p, field)
