"""Properties of the bounded built shares, on operands and graphs their own tests do not use: `provenance._relative`
on random scales (an upper bound of the exact ratio on every ray, exact on the axis rays its note claims) and the
owners of a pinned share: the parameters around every use of its weight, through a stop-gradient or a tied weight, and
not a branch apart from them."""
import random
from fractions import Fraction

import pytest

from tensor_engine import ADAM, SGD, Assumptions, Graph, derive_for, exponents, parameterize, provenance, solve
from tensor_engine.exponents import ONE, Envelope, Mono, ScaleTooComplex, mono_max, mono_min
from tensor_engine.model_zoo import models as M
from tensor_engine.provenance import BuiltPart

F = Fraction
AXES = ("n", "depth", "g")


def random_scale(r: random.Random, groups: int, size: int):
    def mono():
        return Mono.from_dict({a: F(r.randint(-4, 4), r.choice([1, 2])) for a in AXES if r.random() < 0.8})
    with exponents.budget(10 ** 6):
        return mono_max([mono_min([mono() for _ in range(r.randint(1, size))]) for _ in range(r.randint(1, groups))])


def rays(r: random.Random, count: int):
    axis_rays = [{a: F(a == b) for a in AXES} for b in AXES]
    return axis_rays + [{a: F(r.randint(0, 6), r.randint(1, 3)) for a in AXES} for _ in range(count)]


def relative_violations(monkeypatch, seeds: int = 150, stop_when=None) -> tuple[int, list]:
    """(the readings past their budget, every (seed, budget, what) where `_relative` is below the exact ratio on a ray,
    exceeds its budget, or is not exact on an axis ray its note does not except), up to the requested witnesses."""
    truncated, bad = 0, []
    for seed in range(seeds):
        r = random.Random(seed)
        part, whole = random_scale(r, 3, 2), random_scale(r, 4, 3)
        with monkeypatch.context() as m:
            m.setattr(exponents, "MAX_MONOMIALS", 10 ** 6)
            exact = (part - whole).min(ONE)
        for budget in (1, 2, 3, 4, 6, 8):
            notes = []
            bound = provenance._relative(part, whole, notes, budget)
            truncated += bool(notes)
            if sum(map(len, exponents._groups(bound))) > budget:
                bad.append((seed, budget, "over budget"))
            under = next((ray for ray in rays(r, 25) if bound.at(ray) < exact.at(ray)), None)
            if under is not None:
                bad.append((seed, budget, f"{bound} below {exact} at {under}"))
            tail = notes[0].rsplit("exact on every axis ray", 1)[1] if notes else ""
            off = tail.removeprefix(" but ").split(", ") if tail else []
            wrong = [a for a in sorted(part.axes | whole.axes) if a not in off and bound.get(a) != exact.get(a)]
            if wrong:
                bad.append((seed, budget, f"not exact on {wrong}"))
        if stop_when is not None and stop_when(bad):
            break
    return truncated, bad


def test_a_budgeted_relative_part_is_an_upper_bound_exact_where_its_note_says(monkeypatch):
    """On random parts and wholes over three axes and budgets 1 to 8: never below the exact min(1, part - whole) on
    an axis ray or a random ray, within its budget, and exact on every axis ray its note does not name (a reading
    within budget has no note and is exact)."""
    truncated, bad = relative_violations(monkeypatch)
    assert truncated > 100 and bad == []


def test_a_group_read_from_above_breaks_the_relative_part_property(monkeypatch):
    """Negative control: `solve._floor` replaced by the monomial ABOVE a group (the greatest power per axis) makes the
    property above fail, both below the exact ratio and inexact on an axis ray the note does not except."""
    def above(x):
        group = x.groups[0] if isinstance(x, Envelope) else (x,)
        return Mono.from_dict({a: max(m.get(a) for m in group) for a in set().union(*(m.axes for m in group))})

    def both_witnesses(bad):
        return any("below" in what for *_, what in bad) and any("not exact" in what for *_, what in bad)

    monkeypatch.setattr(solve, "_floor", above)
    _, bad = relative_violations(monkeypatch, stop_when=both_witnesses)
    assert both_witnesses(bad)


def bottleneck() -> Graph:
    """x -> W_in -> h0 -> W_c (a contraction into a fixed code) -> W_up -> W_out, and W_s reading h0 through a
    stop-gradient into the side contraction W_o2."""
    g = Graph()
    d_in, n, k, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("code"), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu", name="h0")
    u = g.act(g.linear(g.linear(h, k, "W_c"), n, "W_up"), "relu", name="h1")
    side = g.linear(g.stop_gradient(h, "h0_detached"), n, "W_s")
    g.loss(g.add(g.linear(u, d_out, "W_out"), g.linear(side, d_out, "W_o2"), "logits"))
    return g


# the use -> its weight and the parameters upstream or downstream of it, read off `bottleneck`'s construction
OWNERS = {"W_c": {"W_c", "W_in", "W_up", "W_out"}, "W_o2": {"W_o2", "W_s", "W_in"}}


def _pinned_note_and_carriers(use, monkeypatch):
    """(the `Checked.BOUNDED` note of ``use`` pinned at the bound (forced) in `bottleneck`, the parameters whose rules
    carry it in `Rule.qualified_by` and `Rule.assumes`)."""
    real = provenance.built_parts

    def pinned(d):
        return [BuiltPart(p.use, p.param, p.input, p.change, p.change, p.settled, "forced") if p.use == use else p
                for p in real(d)]
    monkeypatch.setattr(provenance, "built_parts", pinned)
    d = derive_for(bottleneck(), ADAM)
    assert d.capped_shares == {use: "forced"}
    (note,) = [n for n in d.joint_optimality_unchecked if n.reason.startswith(f"built share of {use}:")]
    carriers = set()
    for name, rule in parameterize(d, ADAM).items():
        carried = [s for s in rule.qualified_by if note.reason in s.line]
        assert all(s in rule.assumes for s in carried), name
        if carried:
            carriers.add(name)
    return note, carriers


@pytest.mark.parametrize("use", sorted(OWNERS))
def test_a_pinned_share_is_owned_around_its_weight_and_qualifies_exactly_their_rules(use, monkeypatch):
    """A use pinned at the bound (forced): its `Checked.BOUNDED` note is owned by the weight and the parameters upstream
    of it (a stop-gradient's upstream included) or downstream of it, and by no other branch (W_s, W_o2 for W_c; W_c,
    W_up, W_out for W_o2); exactly those rules carry it in `Rule.qualified_by` and `Rule.assumes`."""
    note, carriers = _pinned_note_and_carriers(use, monkeypatch)
    assert set(note.owners) == carriers == OWNERS[use]


def test_a_pinned_share_owned_by_its_weight_alone_fails_the_owner_check(monkeypatch):
    """Negative control: `share_owners` returning only the use's weight leaves the owners and the carriers short of the
    weight's surroundings."""
    monkeypatch.setattr(provenance, "share_owners", lambda graph, use: (graph.tensors[use].producer.param.name,))
    note, carriers = _pinned_note_and_carriers("W_o2", monkeypatch)
    assert set(note.owners) == carriers == {"W_o2"} != OWNERS["W_o2"]


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=lambda o: o.name)
def test_a_pinned_share_of_a_tied_weight_qualifies_the_rules_its_other_uses_reach(optimizer, monkeypatch):
    """`tied_roundtrip`: Wf's share sets the tied weight W's rule, whose transposed use Wt feeds R (a = W^T c), so R's
    rule rests on it too though R is neither upstream nor downstream of Wf: R carries Wf's pin."""
    real = provenance.built_parts

    def pinned(d):
        return [BuiltPart(p.use, p.param, p.input, p.change, p.change, p.settled, "forced") if p.use == "Wf" else p
                for p in real(d)]
    monkeypatch.setattr(provenance, "built_parts", pinned)
    d = derive_for(M.tied_roundtrip(), optimizer)
    assert d.capped_shares == {"Wf": "forced"}
    (note,) = [n for n in d.joint_optimality_unchecked if n.reason.startswith("built share of Wf:")]
    assert set(note.owners) == {"W", "V0", "V1", "R"}
    assert any(note.reason in s.line for s in parameterize(d, optimizer)["R"].qualified_by)
