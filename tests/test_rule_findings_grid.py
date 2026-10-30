"""Rule findings, item 4 on the derivation grid: which emitted rules the gain / lerp grown terms change
(`test_rule_findings.py` holds the item's numeric checks)."""
import dataclasses
from fractions import Fraction

import pytest

from tensor_engine import Mono, derive_for, parameterize
from tensor_engine.solve import Infeasible
from tests.derivation_grid import GRAPHS, OPTIMIZERS
from tests.test_rule_findings import _first_order


def _grid(make) -> tuple:
    """The graph and, per grid optimizer, (derivation, rules) or the exception the derivation raised."""
    graph, out = make(), {}
    for name, optimizer in OPTIMIZERS.items():
        try:
            d = derive_for(graph, optimizer)
            out[name] = (d, parameterize(d, optimizer))
        except Infeasible as e:
            out[name] = e
    return graph, out


def _carried_term_dominated(graph, d) -> bool:
    """Every gain / lerp input changes by at most its init scale (dx <= x): GAIN_DELTA's grown + dx is then covered by
    mu + x (LERP_DELTA's grown + da / db by mu + a / b), so the second-order term cannot bind."""
    return all(d.delta[t.name] is None or d.forward[t.name].max(d.delta[t.name]) == d.forward[t.name]
               for op in graph.ops if op.kind in ("gain", "lerp") for t in op.inputs)


HALF = Mono.of(width=Fraction(1, 2))
INFEASIBLE = {"pretrained_ngpt"}
CHANGES = {  # graph -> the rule fields dropping the second-order terms changes (old, new as a function of old)
    "deep_normalized_logit": {("logit_scale", "lr"): lambda old: old + HALF,
                              ("logit_scale", "weight_decay"): lambda old: old - HALF},     # lr * wd fixed
}


@pytest.mark.parametrize("name", list(GRAPHS))
def test_grid_second_order_terms_change_only_the_logit_scale(monkeypatch, name):
    """The derivation grid (tests/derivation_grid.py graphs x optimizers, default assumptions, MultiplierFree) with
    the gain and lerp grown terms dropped: every emitted Rule field is unchanged except deep_normalized_logit's logit
    scale lr (n^1/2) and decay (n^-1/2, lr * wd fixed), and pretrained_ngpt is infeasible: its frozen logit scale's
    grown part comes from pretraining that same graph, which without the term grows it to n^1/2 against "O(1) at
    init" (its own frozen derivation reads x = dx = 1, dominated). In every other grid graph each gain / lerp input
    changes by at most its init scale (dx <= x), so the term is covered by mu + x and never binds: hdit's lerp skip
    mixes two O(1) streams (da <= a, db <= b); its per-head gains scale l2-normalised q / k."""
    graph, engine = _grid(GRAPHS[name])
    _first_order(monkeypatch)
    _, first_order = _grid(GRAPHS[name])
    expected = CHANGES.get(name, {})
    for opt in OPTIMIZERS:
        d, kept = engine[opt]
        assert _carried_term_dominated(graph, d) == (name not in CHANGES), opt
        if name in INFEASIBLE:
            assert isinstance(first_order[opt], Infeasible), opt
            continue
        _, dropped = first_order[opt]
        assert kept.keys() == dropped.keys()
        changed = {(p, f.name) for p in kept for f in dataclasses.fields(kept[p])
                   if getattr(kept[p], f.name) != getattr(dropped[p], f.name)}
        assert changed == set(expected), (opt, changed)
        for (p, field), new in expected.items():
            assert getattr(dropped[p], field) == new(getattr(kept[p], field)), (opt, p, field)
