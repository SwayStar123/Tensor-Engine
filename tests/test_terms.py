"""Same-draw terms (`tensor_engine.terms`, P442): which rows have several sources, what the whole-row decision says with
the verified core and without it, the measured mixed term's identity, and the MLP run's rows read by structure."""
import math
from fractions import Fraction
from functools import cache, partial
from unittest import mock

import torch

from tensor_engine import core, terms
from tensor_engine.onset import changed_alone
from tensor_engine.validate import Check, _class_uses, _mixed
from tests.plants.validate import _fitted, _mlp_measured

CHANGED = {"A": frozenset({"a", "b", "c"}), "B": frozenset({"b", "c"}), "C": frozenset({"c"})}.get


def test_sources_are_the_parameters_whose_step_alone_changes_the_tensor():
    assert terms.change_sources("b", ["A", "B", "C"], CHANGED) == ["A", "B"]
    assert terms.several_sources({"A": ["a"], "B": ["b"], "C": ["c"]}, CHANGED) == {"B", "C"}


def test_without_the_core_the_sides_are_open_and_the_terms_named():
    with mock.patch.object(core, "_LIB", None):
        assert core.certify([Fraction(0)], True) == (core.Open("unavailable"), core.Open("unavailable"))
        why = terms.open_row(["A", "B"], "B", Fraction(-1, 2), "")
    assert why.startswith(terms.HEAD) and core.UNAVAILABLE in why
    assert "exponent -1/2" in why and terms.OPEN[terms.INHERITED] in why and terms.OPEN[terms.MIXED] in why


def test_the_core_names_the_first_term_without_a_law():
    sent = []

    def reply(text):
        sent.append(text)
        return "ok missing 1 missing 1"
    with mock.patch.object(core, "_LIB", object()), mock.patch.object(core, "request", reply):
        why = terms.open_row(["A", "B"], "B", Fraction(-1, 2), "")
        unread = terms.open_row(["A", "B"], None, None, "")
    assert sent[0] == "certify 3 -1 2 none none 0"
    assert why.endswith(f"{terms.INHERITED}: {terms.OPEN[terms.INHERITED]}")
    assert sent[1] == "certify 3 none none none 0" and "B's step alone" in unread


def test_the_mixed_term_completes_the_joint_change():
    torch.manual_seed(0)
    before, own, inherited, mixed = (torch.randn(5, 7) for _ in range(4))
    joint = before + (own - before) + (inherited - before) + mixed
    assert torch.allclose(_mixed(joint, own, inherited, before), mixed.double(), atol=1e-6)
    masked = before.clone()
    masked[0, 0] = -math.inf
    assert math.isinf(_mixed(joint, own, inherited, masked)[0, 0])


def test_the_mlp_run_reads_term_rows_and_opens_whole_rows_by_structure():
    d, rules, data, _ = _mlp_measured()
    changed = cache(partial(changed_alone, d.graph))
    uses = _class_uses(d, rules)
    several = terms.several_sources(uses, changed)
    assert several, "the MLP's output layer reads a hidden change"
    measured = {name for quantity, name in next(iter(data.values())) if quantity in terms.TERM_QUANTITIES}
    assert measured == several
    stepped = [name for name, s in d.scales.items() if s.mu is not None and name not in d.unstepped]
    checks = _fitted()
    for c in checks:
        if isinstance(c, Check) and c.quantity == "delta":
            opened = len(terms.change_sources(c.name, stepped, changed)) > 1
            assert (c.undetermined or "").startswith(terms.HEAD) == opened, c
        if isinstance(c, Check) and c.quantity in terms.TERM_QUANTITIES:
            assert c.undetermined == terms.OPEN[c.quantity] and c.name in several
    # the lr-sensitive own term of a class with several sources is still checked against its derived law
    assert any(isinstance(c, Check) and c.quantity == "own" and c.name in several and c.undetermined is None
               for c in checks)
