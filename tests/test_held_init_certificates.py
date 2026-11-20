"""The inits a multi-axis derivation holds at their per-axis products on joint rays (`Derivation.held_inits`), floated
over the whole cone in the joint-ray rows (`solve._float_held`): where the certified lexicographic maximum takes every
returned rule and no constant of those rows was derived at the held inits (previous-solve reads only where
`frozen_reads.greatest` certifies them), they are maximal on every joint ray and not stated; where it moves past
them, a `NotMaximal` gives the certified family's gap and the statement stays."""
from dataclasses import replace
from fractions import Fraction

import pytest
from scipy import stats

from tensor_engine import ADAM, SGD, Assumptions, Graph, Mono, Propagation, derive, derive_for, frozen_reads, solve
from tensor_engine.assumptions import Decision, NotMaximal
from tensor_engine.exponents import Envelope
from tensor_engine.graph import along_scale
from tensor_engine.model_zoo.models import attention_block, deep_transformer, hourglass, prenorm_attention_block
from tensor_engine.validate import BATCH, SEQ, measure
from tests.derivation_grid import ASSUMPTIONS

HELD = "inits held on joint rays"
FIXED_POINT = "previous-solve fixed point"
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


def given(make, **kwargs) -> Assumptions:
    """The built shares and grown starts ``make``'s derivation derives, given: constants that do not move with an init."""
    d = derive_for(make(), ADAM, **kwargs)
    return Assumptions(propagation=d.assumptions.propagation, grown_starts=d.assumptions.grown_starts)


# deep_transformer's restricted multiplier (scores: width) is pinned at 0 by Graph.along, at its width rule on a joint
# ray: only hourglass is compared with the single-axis derivations along its rays
@pytest.mark.parametrize("make, rays", [(hourglass, RAYS), (deep_transformer, ())])
def test_held_inits_proved_maximal_are_not_stated(monkeypatch, make, rays):
    """The floated atlas takes every returned rule: the statement is gone at every held init, no rule changes."""
    assumptions = given(make)
    d = derive_for(make(), ADAM, assumptions)
    check = d.held_check
    assert d.held_inits and d.held_maximal == d.held_inits and not check.unchecked and check.held is None
    assert not [s for s in d.stated if s.name == HELD] and not held_stated(d)
    (decided,) = [o for o in d.decided if o.name == HELD]
    assert decided.outcome is Decision.DERIVED and decided.reason.startswith(", ".join(d.held_maximal) + ": ")
    assert {f"sigma[{name}]" for name in check.inits} <= set(check.floated)
    assert all(solve.same(rule, solve._returned(d, label)) for label, rule in check.floated.items())
    before = unchecked(monkeypatch, make, ADAM, assumptions=assumptions)
    assert rules(before) == rules(d)
    assert held_stated(before) == set(d.held_inits) and not before.held_maximal
    assert not [o for o in before.decided if o.name == HELD]
    assert not any(op.free_axes is not None for op in make().free_scales) or not rays
    for ray in rays:            # independently, on sampled joint rays: the single-axis derivation along each
        rates = dict(zip(check.axes, map(Fraction, ray)))
        along = derive_for(make().along(rates), ADAM)
        assert all(along.params[name].sigma.get("t") == d.params[name].sigma.at(rates) for name in d.held_inits)


def test_a_check_missing_a_held_init_proves_none(monkeypatch):
    """A check whose floated rules lack one held init's sigma does not cover it: no held init is proved maximal."""
    assumptions = given(hourglass)
    original = solve._float_held

    def dropping(*args):
        check = original(*args)
        return replace(check, floated={label: rule for label, rule in check.floated.items()
                                       if label != f"sigma[{check.inits[0]}]"})
    monkeypatch.setattr(solve, "_float_held", dropping)
    d = derive_for(hourglass(), ADAM, assumptions)
    assert d.held_inits and not d.held_maximal and held_stated(d) == set(d.held_inits)


@pytest.mark.parametrize("make", [hourglass, deep_transformer])
def test_constants_derived_at_the_held_inits_keep_them_stated(make):
    """Derived, the built shares (and deep_transformer's grown starts) would move with floated inits: no atlas is
    floated (it could prove nothing) and the statement stays."""
    d = derive_for(make(), ADAM)
    check = d.held_check
    assert "the built shares are derived at the held inits" in check.unchecked
    assert check.floated is None and check.held is None
    assert not d.held_maximal and held_stated(d) == set(d.held_inits)
    assert rules(d) == rules(derive_for(make(), ADAM, given(make)))


def two_branch() -> Graph:
    """W reads z = A x + B y, frozen branches whose given inits make them vanish along a and along b: z is
    max(a^-1/2, b^-1/2), so W's largest stable init is min(a, b)^1/2 where the per-axis product is 1."""
    g = Graph()
    x = g.input("x", g.dim("a", a=1, base_size=64), encoding="dense")
    y = g.input("y", g.dim("b", b=1, base_size=64), encoding="dense")
    d = g.dim("d", base_size=16)
    z = g.add(g.linear(x, d, "A"), g.linear(y, d, "B"), "z")
    g.loss(g.linear(z, g.dim("out", base_size=16), "W"))
    g.freeze("A", "B")
    return g


INIT = {"A": Mono.of(a=-1), "B": Mono.of(b=-1)}


def gaps(d) -> list:
    return [issue for issue in d.issues if isinstance(issue, NotMaximal) and "held on the joint rays" in issue]


@pytest.mark.parametrize("optimizer", [None, SGD, ADAM])
def test_a_held_init_below_the_joint_maximum_stays_stated_with_its_gap(optimizer):
    """With the built shares given, the floated atlas proves W's held init below the joint maximum: a `NotMaximal`
    with the gap. Derived, they would move with W's init: no atlas is floated and there is no gap."""
    def run(assumptions):
        if optimizer is None:
            return derive(two_branch(), assumptions, init=INIT)
        return derive_for(two_branch(), optimizer, assumptions, init=INIT)
    derived = run(Assumptions())
    assert derived.held_check.unchecked and derived.held_check.floated is None and not gaps(derived)
    assert held_stated(derived) == {"A", "B", "W"}
    d = run(given(two_branch, init=INIT))
    check = d.held_check
    assert not check.unchecked and check.inits == ("W",) and check.held is not None and not d.held_maximal
    assert held_stated(d) == {"A", "B", "W"}
    returned, floated = d.params["W"].sigma, check.floated["sigma[W]"]
    assert returned.le(floated) and not floated.le(returned)
    (gap,) = gaps(d)
    assert gap.params == ("W",) and f"sigma[W] to {floated} (returned {returned})" in gap
    for ray in RAYS:            # the gap through the exact single-axis LP on each sampled joint ray
        rates = dict(zip(check.axes, map(Fraction, ray)))
        init = {name: along_scale(m, rates) for name, m in INIT.items()}
        along = derive(two_branch().along(rates), init=init)
        assert along.params["W"].sigma.get("t") == floated.at(rates) > returned.at(rates)


def test_the_gap_executes():
    """Through the shipped ops on the diagonal, orthogonal inits: W's output is Theta(1) at the floated init and
    vanishes by the gap at the held one (W's init moved by it, every other rule the diagonal's own).

    Exact law: with x, y unit Gaussian and A, B orthogonal (rows of squared norm s_A^2, s_B^2), each of the N = batch
    x seq rows of z is N(0, (s_A^2 + s_B^2) I_d); W square orthogonal keeps every norm times s_W^2. So W's output mean
    square is s_W^2 (s_A^2 + s_B^2) chi2_{N d} / (N d), and at independent seeds the ratio at r to the base is
    F(N d, N d) times r^(2 sigma_W + exponent of z's mean square): the band is its quantiles at ALPHA."""
    d = derive_for(two_branch(), SGD, given(two_branch, init=INIT), init=INIT)
    assert not d.held_check.unchecked and gaps(d)
    rates = dict.fromkeys(d.held_check.axes, Fraction(1))
    gap = d.params["W"].sigma.at(rates) - d.held_check.floated["sigma[W]"].at(rates)
    graph = two_branch().along(rates)
    diagonal = derive_for(graph, SGD, init={name: along_scale(m, rates) for name, m in INIT.items()})
    assert diagonal.params["W"].sigma.get("t") == d.held_check.floated["sigma[W]"].at(rates)

    def held(rendered):
        rendered["W"] = replace(rendered["W"], init_std=rendered["W"].init_std + Mono.of(t=gap))
        return rendered

    def mean_square(edit, ratio, seed):
        _, _, data, _ = measure(graph, SGD, "t", (ratio,), {"a": 64, "b": 64, "d": 16, "out": 16}, {},
                                derivation=diagonal, edit_rules=edit, seeds=1, seed_offset=seed, init_law="orthogonal")
        return data[ratio]["forward", "W"][0] ** 2

    ratios, alpha = (1, 4, 16), 1e-6    # alpha: the band's false-failure probability over both ratios
    floated = {r: mean_square(None, r, seed) for seed, r in enumerate(ratios)}
    moved = {r: mean_square(held, r, seed) for seed, r in enumerate(ratios)}
    for r in ratios:            # paired (same draws): the held output is the floated one times r^gap, exactly
        assert moved[r] / floated[r] == pytest.approx(float(r) ** float(2 * gap), rel=1e-9)
    law = stats.f(BATCH * SEQ * 16, BATCH * SEQ * 16)
    band = law.ppf(alpha / 4), law.isf(alpha / 4)
    shift = [float(r) ** float(2 * gap) for r in ratios[1:]]
    assert all(band[0] < floated[r] / floated[1] < band[1] for r in ratios[1:])
    assert not any(band[0] < moved[r] / moved[1] < band[1] for r in ratios[1:])
    assert max(law.cdf(band[1] / s) - law.cdf(band[0] / s) for s in shift) < 1e-12     # the held init's pass chance


def pretrained(trained: bool) -> Graph:
    """V reads h = W z, z = A x + B y as in `two_branch`; W is pretrained with A and B (given inits) unless ``trained``."""
    g = Graph()
    x = g.input("x", g.dim("a", a=1, base_size=64), encoding="dense")
    y = g.input("y", g.dim("b", b=1, base_size=64), encoding="dense")
    d = g.dim("d", base_size=16)
    z = g.add(g.linear(x, d, "A"), g.linear(y, d, "B"), "z")
    h = g.linear(z, g.dim("e", base_size=16), "W")
    g.loss(g.linear(h, g.dim("out", base_size=8), "V"))
    if trained:
        g.freeze("A", "B")
    else:
        g.freeze("A", "B", "W", pretrained=True)
    return g


@pytest.mark.parametrize("optimizer", [SGD, ADAM])
def test_a_pretrained_init_held_in_its_pretraining_stays_stated(optimizer):
    """W's pretraining (W trained) holds its init below the joint maximum; the main derivation takes it as a pin, so
    its floated atlas takes every returned rule: V is proved maximal, W (pretrained at a held init) stays stated."""
    assumptions = Assumptions(propagation=solve.Propagation())
    training = derive(pretrained(True), assumptions, init=INIT)        # as `solve._pretraining` derives it
    assert "W" in held_stated(training)
    (gap,) = gaps(training)
    assert "W" in gap.params
    d = derive_for(pretrained(False), optimizer, assumptions, init=INIT)
    assert d.pretraining["W"][0] == training.params["W"].sigma
    assert not d.held_check.unchecked and set(d.held_inits) == {"A", "B", "V", "W"}
    assert d.held_maximal == ("A", "B", "V") and held_stated(d) == {"W"}


INIT_GRADS = Assumptions(gradient_scale="init", propagation=Propagation(whole=False))     # the grid's: shares given


def fixed_multipliers(graph: Graph, d, rates) -> Graph:
    """``graph`` with each multiplier restricted off some of ``rates``' axes fixed at its returned rule (`Graph.along`
    would pin it at 0 on the joint ray)."""
    for op in graph.free_scales:
        if op.free_axes is not None and not set(rates) <= set(op.free_axes):
            op.attrs["factor"] = d.factors[op.output.name]
            del op.attrs["free_axes"]
    return graph


@pytest.mark.parametrize("optimizer", [SGD, ADAM])
def test_certified_previous_solve_reads_let_the_held_inits_float(monkeypatch, optimizer):
    """attn_plain (shares given): the rows read the residual's previous-solve scale; `frozen_reads.greatest` certifies
    it, so the floated atlas (reads at 1) holds every self-consistent point: it takes every returned rule, the statement
    is gone, no rule changes. Uncertified (greatest refused), the same atlas proves nothing and the statement stays."""
    d = derive_for(attention_block(), optimizer, INIT_GRADS)
    check = d.held_check
    assert check.reads == ("res",) and check.reads_certified and not check.unchecked
    assert d.held_inits and d.held_maximal == d.held_inits and not held_stated(d)
    assert not any(s.name == FIXED_POINT for s in d.stated)
    assert all(solve.same(rule, solve._returned(d, label)) for label, rule in check.floated.items())
    before = unchecked(monkeypatch, attention_block, optimizer, assumptions=INIT_GRADS)
    assert rules(before) == rules(d) and held_stated(before) == set(d.held_inits)
    monkeypatch.undo()
    monkeypatch.setattr(frozen_reads, "greatest", lambda *args: False)
    refused = derive_for(attention_block(), optimizer, INIT_GRADS)
    assert refused.held_check.reads == ("res",) and not refused.held_check.reads_certified
    assert rules(refused) == rules(d) and held_stated(refused) == set(d.held_inits) and not refused.held_maximal
    monkeypatch.undo()
    for ray in RAYS:            # independently: the single-axis derivation along each sampled joint ray
        rates = dict(zip(check.axes, map(Fraction, ray)))
        along = derive_for(fixed_multipliers(attention_block(), d, rates).along(rates), optimizer, INIT_GRADS)
        assert all(along.params[name].sigma.get("t") == d.params[name].sigma.at(rates) for name in d.held_inits)


def test_uncertified_previous_solve_reads_keep_the_held_inits_stated():
    """attn_plain under independent activations (shares given): `frozen_reads.greatest` does not certify the reads (a
    desideratum reads the held divisor), so the atlas proves nothing and the statement stays at every held init."""
    independent = ASSUMPTIONS["indep_act_beta_half"]
    shares = given(attention_block, assumptions=independent)
    d = derive_for(attention_block(), ADAM, replace(independent, propagation=shares.propagation,
                                                    grown_starts=shares.grown_starts))
    check = d.held_check
    assert check.reads == ("res",) and not check.reads_certified and not check.unchecked
    assert any(s.name == FIXED_POINT for s in d.stated)
    assert d.held_inits and not d.held_maximal and held_stated(d) == set(d.held_inits)


# the scenario's shares, given: prenorm_attention_block's and along each of RAYS as derived on 539cd1d53 (its readout
# reads whole over the W0-only whole since, where the atlas no longer moves past the returned rules)
PRENORM_SHARES = Assumptions(propagation=Propagation(sizes=(
    ("unembed", Envelope(((Mono.of(seq=Fraction(-1, 2)),), (Mono.of(width=Fraction(-1, 2)),)))),),
    derived_at=(("unembed", Mono()),)))
PRENORM_ALONG_SHARES = Assumptions(propagation=Propagation(sizes=(("unembed", Mono.of(t=Fraction(-1, 4))),),
                                                           derived_at=(("unembed", Mono()),)))


def test_certified_reads_give_no_gap():
    """prenorm_attention_block (ADAM, master's shares given, joint and along each ray): the reads are certified but the
    atlas at reads 1 moves past the returned rules. That relaxation's maximum need not be self-consistent: no
    `NotMaximal`, the statement stays. Executed: along joint rays a held init really is below the single-axis maximum
    (and above the relaxation's)."""
    d = derive_for(prenorm_attention_block(), ADAM, PRENORM_SHARES)
    check = d.held_check
    assert check.reads and check.reads_certified and not check.unchecked
    assert any(not solve.same(rule, solve._returned(d, label)) for label, rule in check.floated.items())
    assert not gaps(d) and not d.held_maximal and held_stated(d) == set(d.held_inits)
    shortfalls = []
    for ray in RAYS:
        rates = dict(zip(check.axes, map(Fraction, ray)))
        along = derive_for(fixed_multipliers(prenorm_attention_block(), d, rates).along(rates), ADAM,
                           PRENORM_ALONG_SHARES)
        for name in d.held_inits:
            alone, returned = along.params[name].sigma.get("t"), d.params[name].sigma.at(rates)
            if alone != returned:
                shortfalls.append((alone, returned, check.floated[f"sigma[{name}]"].at(rates)))
    assert shortfalls and all(returned < alone < floated for alone, returned, floated in shortfalls)
