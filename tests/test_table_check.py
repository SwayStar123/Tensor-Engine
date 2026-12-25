"""`Derivation.check`: a given exponent table against the derivation's own rows, by how much each missed row misses,
with its premises and source line."""
import os
from dataclasses import replace
from fractions import Fraction

import pytest
import torch
from torch import nn

from tensor_engine import (ADAM, MSE, SGD, Assumptions, DerivationError, Graph, Mono, Propagation, derive_for,
                           parameterize, trace)
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.sde import Undetermined

X = torch.randn(32, 8)


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        hidden = torch.tanh(self.fc2(torch.tanh(self.fc1(x))))
        return self.head(hidden)


HEAD_LINE = MLP.forward.__code__.co_firstlineno + 2


@pytest.fixture(scope="module")
def derived():
    traced = trace(MLP, lambda model: (X,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
    return {opt.name: derive_for(traced.graph, opt) for opt in (ADAM, SGD)}


def _table(d, opt) -> dict:
    """The derivation's own rendered table, every cell along width."""
    def at(m):
        return m.get("width")
    return {name: {"init": at(r.init_std), "multiplier": at(r.multiplier), "lr": at(r.lr)}
            | ({"eps": at(r.eps)} if r.eps is not None else {}) | {"wd": at(r.weight_decay)}
            for name, r in parameterize(d, opt).items()}


@pytest.mark.parametrize("opt", [ADAM, SGD], ids=lambda o: o.name)
def test_the_derived_table_and_its_gauge_moves_meet_every_row(derived, opt):
    """The rendered table meets every row with nothing below its maximum; under Adam, moving a hidden matrix's scale
    into its multiplier (init n^-3/2, multiplier n, lr n^-2: the same effective init and update) does too."""
    d = derived[opt.name]
    full = d.check(_table(d, opt), opt)
    assert full.meets and not full.below and full.axis == "width"
    if opt is ADAM:
        assert d.check({"fc2.weight": {"init": "-3/2", "multiplier": 1, "lr": -2}}, ADAM).meets


def test_an_oversized_lr_misses_its_rows_by_the_excess(derived):
    """A hidden Adam lr one power above the derived one misses its update's O(1) row by exactly that power, naming the
    premises the row rests on and the forward's source line."""
    result = derived["adam"].check({"fc2.weight": {"lr": 0}}, ADAM)
    rows = {(f.kind, f.quantity, f.tensor): f for f in result.findings}
    missed = rows["stability", "delta", "fc2.weight"]
    assert missed.excess == 1 and not result.meets
    here = os.path.relpath(__file__).replace(os.sep, "/")       # as `sites.text` names this file
    assert missed.premises and missed.site == f" (at {here}:{HEAD_LINE - 1} (forward))"
    assert missed.issue.endswith(missed.site) and str(missed) in str(result)


def test_an_oversized_sgd_lr_has_no_settled_update(derived):
    """Under SGD every step is its lr times a gradient its own update grows: a hidden lr one power above the derived
    one leaves no update settled at the table, so no row is checked and every stepped lr is reported unchecked."""
    result = derived["sgd"].check({"fc2.weight": {"lr": 1}}, SGD)
    assert not result.findings and not result.meets
    assert sorted(why.split(" lr: ")[0] for why in result.unchecked) == ["fc1.weight", "fc2.weight", "head.weight"]
    assert all("does not settle" in why for why in result.unchecked)


def test_eps_and_decay_above_their_rules_are_missed_and_below_them_are_not(derived):
    """An eps or a weight decay one power above its rule's reading at the table misses by one (an eps damps the step,
    a decay holds the weight below its scale); below them, nothing is missed."""
    d = derived["adam"]
    rules = parameterize(d, ADAM)
    eps, wd = rules["fc1.weight"].eps.get("width"), rules["fc2.weight"].weight_decay.get("width")
    above = d.check({"fc1.weight": {"eps": eps + 1}, "fc2.weight": {"wd": wd + 1}}, ADAM)
    assert sorted((f.kind, f.tensor, f.excess) for f in above.findings) == [
        ("eps", "fc1.weight", 1), ("weight decay", "fc2.weight", 1)]
    assert d.check({"fc1.weight": {"eps": eps - 1}, "fc2.weight": {"wd": wd - 1}}, ADAM).meets


def test_a_larger_lr_moves_the_decay_its_rule_reads(derived):
    """The decay rule holds lr * wd: raising an lr by one power lowers the decay it allows by one, so the rendered
    decay then misses by one."""
    d = derived["adam"]
    rules = parameterize(d, ADAM)
    lr, wd = rules["head.weight"].lr.get("width"), rules["head.weight"].weight_decay.get("width")
    for cells in ({"lr": lr + Fraction(1, 2)}, {"lr": lr + Fraction(1, 2), "wd": wd}):     # an omitted cell is the rendered
        result = d.check({"head.weight": cells}, ADAM)
        assert [(f.kind, f.excess) for f in result.findings if f.tensor == "head.weight" and f.quantity == "wd"] == [
            ("weight decay", Fraction(1, 2))]


@pytest.mark.parametrize("opt", [ADAM, SGD], ids=lambda o: o.name)
def test_a_cell_written_at_its_rendered_value_changes_nothing(derived, opt):
    """Writing out every rendered cell beside a changed one gives the same answer as omitting them: every step's lr
    is read again at the table's gradient, listed or not."""
    d = derived[opt.name]
    init = parameterize(d, opt)["head.weight"].init_std.get("width") + 1
    alone = d.check({"head.weight": {"init": init}}, opt)
    full = d.check(_table(d, opt) | {"head.weight": _table(d, opt)["head.weight"] | {"init": init}}, opt)
    assert not alone.meets and (alone.findings, alone.unchecked) == (full.findings, full.unchecked)


def test_an_undersized_update_meets_its_rows_and_is_named_below_the_maximum(derived):
    """A hidden lr one power below the derived one misses no row (the upstream updates still move every output by
    Theta(1)) but is below the derivation's maximum by one, and its rendered decay below the larger decay its rule
    (lr * wd) now allows by one."""
    result = derived["adam"].check({"fc2.weight": {"lr": -2}}, ADAM)
    assert not result.findings and result.below == ("fc2.weight mu by 1", "fc2.weight wd by 1")


def test_the_rows_keep_the_assumptions_the_derivation_was_given():
    """Shares the caller gave are the rows' at the table too: the derivation's own table meets every row under them
    (shares derived again at the table would miss the head's update by 1/2)."""
    given = Assumptions(propagation=Propagation(default=Mono.of(width=Fraction(-1, 2))))
    traced = trace(MLP, lambda model: (X,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
    assert derive_for(traced.graph, ADAM, given).check({}, ADAM).meets


def test_a_decay_below_its_rule_is_named_below_it(derived):
    """A weight decay one power below its rule's reading misses no row but no longer matches its update: named."""
    d = derived["adam"]
    wd = parameterize(d, ADAM)["fc2.weight"].weight_decay.get("width")
    assert d.check({"fc2.weight": {"wd": wd - 1}}, ADAM).below == ("fc2.weight wd by 1",)


def test_a_refused_rule_is_unchecked_not_judged():
    """A rule the derivation refuses (the routed readout whose selected mass vanishes) is reported unchecked and no
    finding is its, whatever the table writes for it; an unreached parameter is unchecked too."""
    g = Graph()
    members = g.dim("members", base_size=4, experts=1)
    scores = g.feature_softmax(g.input("logits", members, encoding="dense"), members, "scores")
    values = g.input("values", (members, g.dim("hidden", width=1)), encoding="dense")
    g.loss(g.linear(g.route(scores, values, members, g.dim("top", base_size=2), "routed", eps=0.5),
                    g.dim("classes"), "W_out"), CROSS_ENTROPY)
    d = derive_for(g, ADAM)
    assert parameterize(d, ADAM)["W_out"].refused
    result = d.check({"W_out": {"lr": 5, "wd": 5}}, ADAM, axis="width")
    assert result.unchecked[0] == "W_out: refused, its rule is not derived" and not result.meets
    assert all(f.tensor != "W_out" for f in result.findings)


def test_a_parameter_in_no_row_is_unchecked():
    """A parameter with a rule but no rows (the key bias, which the softmax's shift cancels: not stepped) is
    accepted in the table and reported unchecked."""
    g = Graph()
    vocab, d, heads, hd = g.dim("vocab"), g.dim("d_model", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    k = g.bias(g.linear(h, (heads, hd), "W_k"), "b_k")
    scores = g.contract(g.linear(h, (heads, hd), "W_q"), k, over=hd, name="scores", scale=None, free_axes=("width",))
    att = g.attend(g.softmax(scores, "probs"), g.linear(h, (heads, hd), "W_v"), "att")
    g.loss(g.linear(g.reshape(att, (d,), "merge"), vocab, "unembed"))
    derivation = derive_for(g, ADAM)
    assert "b_k" not in derivation.params
    assert "b_k: unstepped, in no row" in derivation.check({"b_k": {"init": 0}}, ADAM).unchecked


def test_a_derivation_outside_its_domain_gives_its_refusal(derived):
    refused = replace(derived["adam"], outside_domain=Undetermined("a test refusal"), params={})
    with pytest.raises(DerivationError, match="a test refusal"):
        refused.check({}, ADAM)


def test_a_table_the_rows_cannot_read_is_refused(derived):
    d = derived["adam"]
    with pytest.raises(ValueError, match="not one of the derivation's parameters"):
        d.check({"fc9.weight": {"lr": 0}}, ADAM)
    with pytest.raises(ValueError, match="unknown columns"):
        d.check({"fc2.weight": {"momentum": 0}}, ADAM)
    with pytest.raises(ValueError, match="not one of the derivation's axes"):
        d.check({}, ADAM, axis="depth")
