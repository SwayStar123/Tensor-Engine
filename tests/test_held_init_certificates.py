"""The inits a multi-axis derivation holds at their per-axis products on joint rays (`Derivation.held_inits`), floated
over the whole cone (`solve._float_held`): where the certified lexicographic maximum takes every returned rule, the
held inits are maximal on every joint ray and not stated; where it moves past them, a `NotMaximal` gives the exact gap
and the statement stays."""
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from tensor_engine import ADAM, SGD, Graph, Mono, derive, derive_for, solve
from tensor_engine.assumptions import NotMaximal
from tensor_engine.graph import along_scale
from tensor_engine.model_zoo.models import deep_transformer, hourglass
from tensor_engine.validate import measure

HELD = "inits held on joint rays"
RAYS = ((1, 1), (1, 2), (2, 1), (1, 3))


def held_stated(d) -> set[str]:
    """The parameters whose rules rest on the held-inits statement."""
    return {name for name, items in d.param_stated.items() if any(s.name == HELD for s in items)}


def rules(d) -> dict:
    return {name: (p.sigma, p.mu) for name, p in d.params.items()}, dict(d.factors)


def unchecked(monkeypatch, make, optimizer, **kwargs):
    """The derivation with the held inits not floated (the engine before the check)."""
    monkeypatch.setattr(solve, "_float_held", lambda rows, branches, variables, order, axes, pins, inits, *rest:
                        solve.HeldCheck(tuple(axes), tuple(inits), unchecked="disabled"))
    return derive_for(make(), optimizer, **kwargs)


@pytest.mark.parametrize("make", [hourglass, deep_transformer])
def test_held_inits_proved_maximal_are_not_stated(monkeypatch, make):
    """The floated atlas takes every returned rule: the statement is gone at every held init, no rule changes."""
    d = derive_for(make(), ADAM)
    check = d.held_check
    assert d.held_inits and d.held_maximal == d.held_inits and not check.unchecked and check.held is None
    assert not [s for s in d.stated if s.name == HELD] and not held_stated(d)
    assert {f"sigma[{name}]" for name in check.inits} <= set(check.floated)
    assert all(solve._same(rule, solve._returned(d, label)) for label, rule in check.floated.items())
    before = unchecked(monkeypatch, make, ADAM)
    assert rules(before) == rules(d)
    assert held_stated(before) == set(d.held_inits) and not before.held_maximal
    for ray in RAYS:            # independently, on sampled joint rays: the single-axis derivation along each
        rates = dict(zip(check.axes, map(Fraction, ray)))
        along = derive_for(make().along(rates), ADAM)
        assert all(along.params[name].sigma.get("t") == d.params[name].sigma.at(rates) for name in d.held_inits)


def two_branch() -> Graph:
    """W reads z = A x + B y, frozen branches whose given inits make them vanish along a and along b: z is
    max(a^-1/2, b^-1/2), so W's largest stable init is min(a, b)^1/2 where the per-axis product is 1."""
    g = Graph()
    x = g.input("x", g.dim("a", a=1, base_size=64), encoding="dense")
    y = g.input("y", g.dim("b", b=1, base_size=64), encoding="dense")
    d = g.dim("d", base_size=16)
    z = g.add(g.linear(x, d, "A"), g.linear(y, d, "B"), "z")
    g.loss(g.linear(z, g.dim("out", base_size=8), "W"))
    g.freeze("A", "B")
    return g


INIT = {"A": Mono.of(a=-1), "B": Mono.of(b=-1)}


@pytest.mark.parametrize("optimizer", [None, SGD, ADAM])
def test_a_held_init_below_the_joint_maximum_stays_stated_with_its_gap(optimizer):
    d = derive(two_branch(), init=INIT) if optimizer is None else derive_for(two_branch(), optimizer, init=INIT)
    check = d.held_check
    assert check.inits == ("W",) and check.held is not None and not d.held_maximal
    assert held_stated(d) == {"A", "B", "W"}
    returned, floated = d.params["W"].sigma, check.floated["sigma[W]"]
    assert returned.le(floated) and not floated.le(returned)
    gaps = [issue for issue in d.issues if isinstance(issue, NotMaximal) and "held on the joint rays" in issue]
    assert len(gaps) == 1 and gaps[0].params == ("W",)
    assert f"sigma[W] to {floated} (returned {returned})" in gaps[0]
    for ray in RAYS:            # the gap through the exact single-axis LP on each sampled joint ray
        rates = dict(zip(check.axes, map(Fraction, ray)))
        init = {name: along_scale(m, rates) for name, m in INIT.items()}
        along = derive(two_branch().along(rates), init=init)
        assert along.params["W"].sigma.get("t") == floated.at(rates) > returned.at(rates)


def test_the_gap_executes():
    """Through the shipped ops on the diagonal: W's output is Theta(1) at the floated init and vanishes by the gap at
    the held one (W's init moved by it, every other rule the diagonal's own)."""
    d = derive_for(two_branch(), SGD, init=INIT)
    rates = dict.fromkeys(d.held_check.axes, Fraction(1))
    gap = d.params["W"].sigma.at(rates) - d.held_check.floated["sigma[W]"].at(rates)
    graph = two_branch().along(rates)
    diagonal = derive_for(graph, SGD, init={name: along_scale(m, rates) for name, m in INIT.items()})
    assert diagonal.params["W"].sigma.get("t") == d.held_check.floated["sigma[W]"].at(rates)

    def held(rendered):
        rendered["W"] = replace(rendered["W"], init_std=rendered["W"].init_std + Mono.of(t=gap))
        return rendered

    ratios = (1, 4, 16)
    for edit, slope in ((None, 0), (held, gap)):
        _, _, data, _ = measure(graph, SGD, "t", ratios, {"a": 64, "b": 64, "d": 16, "out": 8}, {},
                                derivation=diagonal, edit_rules=edit)
        rms = [np.mean(data[r]["forward", "W"]) for r in ratios]
        assert abs(np.polyfit(np.log(ratios), np.log(rms), 1)[0] - float(slope)) < 0.05
