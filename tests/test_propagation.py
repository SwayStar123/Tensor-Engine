"""The propagation reading is derived, not chosen (todo P0.7.1): which part of a change to a layer's input was built
through that layer's own weight transpose, and what the engine does with its size.

`provenance.built_parts` / `derive_propagation` (the derivation), `Assumptions.propagation` (where it lives), the rule
(`rules.propagation_gain`, claims.PROPAGATION_SPLIT) and the solver's fixed point (`solve._derived_propagation`).
`tests/test_propagation_prereg.py` compares the derived reading with the engine's pre-registered predictions.
"""
import copy
import json
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from fractions import Fraction

import pytest

from experiments.tp_engine_check import base_lr
from tensor_engine import (ADAM, SGD, Assumptions, Graph, Mono, Propagation, derive_for, fixpoint, limit_reference,
                           parameterize, rules, solve)
from tensor_engine.assumptions import BUILT_PART_OF_A_PART, BUILT_SHARE_BOUNDED, Checked, Verdict
from tensor_engine.errors import ScaleTooComplex
from tensor_engine import exponents
from tensor_engine.exponents import ONE, mono_max, mono_min, witness
from tensor_engine import provenance
from tensor_engine.provenance import (built_parts, contractions, damp_propagation, derive_propagation,
                                      extrapolate_propagation)
from tensor_engine.rules import ParamScales
from tensor_engine.rules_data import export_rules, load_rules
from tensor_engine.model_zoo import models as M
from tensor_engine.primitives.route import moe_block
from tests.propagation_cases import derived_from

F = Fraction
W = Mono.of(width=1)


def full_built() -> Assumptions:
    """The operator-norm bound for every use: the reading the engine had by default before it was derived."""
    return Assumptions(propagation=Propagation())


def parts(d) -> dict:
    return {p.use: p for p in built_parts(d)}


def share_of(p) -> Mono | None:
    """A built part's share of its change, as `Propagation.share` reads it."""
    return Propagation(((p.use, p.built),)).share(p.use, p.change)


# ----- readouts: the whole change is built (engine finding 7) ------------------------------------------------------

@pytest.mark.parametrize("opt", [SGD, ADAM])
def test_a_readout_is_the_losss_only_consumer_so_its_input_change_is_fully_built(opt):
    d = derive_for(M.mlp(2), opt)
    (p,) = built_parts(d)
    assert (p.use, p.change, p.whole) == ("W_out", ONE, True)
    assert d.assumptions.propagation == Propagation()          # nothing to list: the default is the whole change built
    assert d.issues == []


@pytest.mark.parametrize("build", [lambda: M.mlp(2), lambda: M.deep_transformer(), lambda: M.deep_transformer(tied=True),
                                   lambda: M.deep_transformer(kv_groups=True), lambda: M.transformer()])
def test_the_derived_reading_is_the_operator_norm_bound_where_every_consumer_is_maximal(build):
    """Where the update can make every consumer of a tensor as large as any other (gauge freedom), each is the largest
    contributor, its share is 0 and the derivation is the old spectral one, exponent for exponent."""
    d, d0 = derive_for(build(), ADAM), derive_for(build(), ADAM, full_built())
    assert d.assumptions.propagation == Propagation()
    assert {n: (r.sigma, r.mu) for n, r in d.params.items()} == {n: (r.sigma, r.mu) for n, r in d0.params.items()}
    assert d.delta == d0.delta and d.forward == d0.forward


def test_contractions_are_the_uses_with_more_fan_in_than_fan_out():
    names = {op.output.name for op in contractions(M.deep_transformer(kv_groups=True))}
    assert names == {"W_k", "W_v", "unembed"}                 # fixed kv heads: fan_out does not grow
    assert {op.output.name for op in contractions(M.deep_transformer())} == {"unembed"}
    assert {op.output.name for op in contractions(M.mlp(3))} == {"W_out"}


def _query(stacked: bool, latent: dict, heads: dict) -> Graph:
    """norm -> linear -> norm -> a query projection into fixed-size heads, as one matrix split into heads or as a
    broadcast stack of per-head matrices (the same function), then a head norm, merged into a residual."""
    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    lat, n_heads, head_dim, merged = g.dim("latent", **latent), g.dim("heads", **heads), g.dim("head_dim"), g.dim(
        "merged", **heads)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    x = g.norm(g.linear(g.norm(h, "ln"), lat, "wq_a"), "q_norm")
    q = g.grouped(x, n_heads, head_dim, "wq_b") if stacked else g.reshape(g.linear(x, merged, "wq_b"),
                                                                           (n_heads, head_dim), "q")
    o = g.reshape(g.act(g.norm(q, "head_norm"), "silu", "act"), (merged,), "merge")
    g.loss(g.linear(g.norm(g.add(h, g.linear(o, d, "W_o"), "res"), "ln_f"), vocab, "unembed"))
    return g


@pytest.mark.parametrize("opt", [ADAM, SGD])
@pytest.mark.parametrize("latent, heads", [({"width": 1}, {"width": 1}),                    # a contraction per head
                                           ({"width": 1, "rank": 1}, {"width": 1, "groups": 1})])  # crossed fans
def test_a_broadcast_stack_derives_as_the_matrix_it_stacks(latent, heads, opt, monkeypatch):
    """Under an entrywise optimizer a broadcast stack of per-head matrices and the one matrix split into heads are the
    same function and the same step: its init acts on a change built through its transpose as the stacked matrix does,
    so both encodings derive the same scales, the same built shares, through the same number of derivations."""
    calls = []
    derive_with = solve._derive_with
    monkeypatch.setattr(solve, "_derive_with", lambda *a, **k: calls.append(1) or derive_with(*a, **k))
    derived = {}
    for stacked in (False, True):
        calls.clear()
        derived[stacked] = derive_for(_query(stacked, latent, heads), opt), len(calls)
    (dense, n_dense), (stack, n_stack) = derived[False], derived[True]
    assert dense.settled and stack.settled
    assert {n: r.sigma for n, r in dense.params.items()} == {n: r.sigma for n, r in stack.params.items()}
    assert dense.scales == stack.scales
    assert (dense.forward["q"], dense.delta["q"]) == (stack.forward["wq_b"], stack.delta["wq_b"])
    assert dense.assumptions.propagation == stack.assumptions.propagation
    assert n_dense == n_stack


def test_a_routed_stack_reads_its_change_on_the_active_members_rows():
    """A route's k active members are the rows a built change reaches (k x a member's fan-out); a batched stack is
    block-diagonal, each member's change its own (its member fans)."""
    from tensor_engine.primitives import of
    from tensor_engine.primitives.linear import read_fans
    stacks = [op for op in moe_block().ops if op.kind == "grouped"]
    assert {op.attrs["batched"] for op in stacks} == {False, True}
    for op in stacks:
        fan_in, fan_out = read_fans(op)
        rows = fan_out if op.attrs["batched"] else op.attrs["support"] + fan_out
        assert of(op).propagation_fans(op) == (fan_in, rows)
        assert op.attrs["batched"] or rows != op.param.group + fan_out      # k, not every member
    # k = granularity active rows of n / granularity: no contraction, the CLT init; with k fixed they narrow below n
    assert {"W_gate", "W_up"} <= {op.output.name for op in contractions(moe_block(fixed_top=True))}
    assert not {"W_gate", "W_up"} & {op.output.name for op in contractions(moe_block())}
    d = derive_for(moe_block(), ADAM)
    assert d.params["W_gate"].sigma == d.params["W_up"].sigma == W * F(-1, 2)


# ----- a weak consumer: a vanishing share ----------------------------------------------------------------------------

# the owners of W_side's built share: its weight and the parameters upstream of its input (not W_main)
SIDE_OWNERS = ("W_h", "W_in", "W_side")


def audited(side_sigma: Mono, assumptions: Assumptions = Assumptions(), side_mu: Mono = W * -1):
    """`two_heads` evaluated at hand-written scales (an audit, as of a paper's table): W_main at the maximal readout
    scale n^-1, W_side at ``side_sigma`` (and an update of size ``side_mu`` per entry)."""
    g = M.two_heads()
    one = Mono()
    s = {"W_in": ParamScales(one, one), "W_h": ParamScales(W * F(-1, 2), W * -1),
         "W_main": ParamScales(W * -1, W * -1), "W_side": ParamScales(side_sigma, side_mu)}
    return g, solve.evaluate(g, {n: ParamScales(v.sigma, v.mu, v.mu) for n, v in s.items()}, assumptions)


def test_a_consumer_much_weaker_than_the_other_builds_a_vanishing_part_of_the_change():
    """Both heads read h1; W_side's init is n^-1/2 smaller than W_main's, so the gradient it sends to h1 (and from there
    to every upstream update) is n^-1/2 smaller: only an n^-1/2 share of h1's change is built through W_side^T, while
    all of it is built through W_main^T."""
    _, d = audited(W * F(-3, 2))
    p = parts(d)
    assert p["W_main"].whole
    assert (p["W_side"].change, p["W_side"].built) == (ONE, W * F(-1, 2))
    assert d.assumptions.propagation == Propagation((("W_side", W * F(-1, 2)),), derived_at=(("W_side", ONE),))
    # the coherent gain on the built part is then fi - fo/2 + share = 1/2, not the operator-norm bound's 1
    assert rules.propagation_gain(W, ONE, W * F(-1, 2)) == W * F(1, 2)
    assert rules.propagation_gain(W, ONE, ONE) == W


def test_a_member_private_input_keeps_the_whole_change_built():
    """Positive control: a batched member reads its own input, whose change only its own rows built: each member is a
    contraction along width at the whole change's share."""
    d = derive_for(M.private_members(), ADAM)
    assert "W" in {u.output.name for u in contractions(d.graph)}
    assert parts(d)["W"].whole


def test_a_share_whose_evaluation_does_not_settle_is_the_whole_change_built(monkeypatch):
    """A built evaluation that does not settle gives no share: it is read at the bound, named in
    `joint_optimality_unchecked` (never at a per-axis product, which can under-read the joint share: below)."""
    _, d = audited(W * F(-3, 2))
    real = provenance.built_parts
    monkeypatch.setattr(provenance, "built_parts", lambda derivation: [replace(p, settled=False)
                                                                       for p in real(derivation)])
    assert derive_propagation(d) == Propagation()
    assert [n for n in d.joint_optimality_unchecked if n.reason.startswith("built share of W_side:")] == [
        Verdict(Checked.BOUNDED, SIDE_OWNERS,
                f"built share of W_side: its evaluation does not settle: {provenance.WHOLE_CHANGE_READ}")]


def test_a_built_part_evaluated_above_the_change_is_read_at_the_change_and_stated(monkeypatch):
    """The certificate's premise, a built part at most the change, is checked where the share is formed. A forward
    built part n^1/2 above W_side's input change (monkeypatched: no shipped graph is known to give one) is read at
    the change (share 1) and named in `joint_optimality_unchecked`; the real parts, at most their changes, are not."""
    _, d = audited(W * F(-3, 2))
    real = provenance.built_parts
    assert all(p.exceeds is None for p in real(d))
    above = W * F(1, 2)

    def exceeding(derivation):
        return [replace(p, built=p.change + above) if p.use == "W_side" else p for p in real(derivation)]

    monkeypatch.setattr(provenance, "built_parts", exceeding)
    assert derive_propagation(d) == Propagation()
    change = parts(d)["W_side"].change
    assert [n for n in d.joint_optimality_unchecked if n.reason.startswith("built share of W_side:")] == [
        Verdict(Checked.BOUNDED, SIDE_OWNERS,
                f"built share of W_side: its built part {change + above} exceeds the change {change} on some ray: "
                f"{provenance.CLIP_READ}")]


def test_a_built_part_above_the_change_on_one_ray_only_exceeds():
    """`BuiltPart.exceeds` is the exact check on every ray (`Envelope.le`): a built part below the change along width
    and above it along depth exceeds, although its share is below 1 on the width axis."""
    change, depth = W, Mono.of(depth=1)
    part = provenance.BuiltPart("u", "W", "x", change, mono_max([W * F(1, 2), depth]))
    share = share_of(part)
    assert part.exceeds == part.built and not part.whole and share.get("width") == F(-1, 2) and share.get("depth") == 0
    assert provenance.BuiltPart("u", "W", "x", change, mono_min([W, depth])).exceeds is None


def test_a_capped_share_in_an_unsettled_evaluation_is_recorded_capped(monkeypatch):
    """W_side's built evaluation outgrew the scale cap in an evaluation that did not settle: it is read at the bound and
    recorded capped (`solve._derived_propagation` pins it), with no note of its own."""
    _, d = audited(W * F(-3, 2))
    real = provenance.built_parts

    def capped(derivation):
        return [replace(p, built=p.change, settled=False, capped="a reduced scale of 33 monomials (more than 32)")
                if p.use == "W_side" else p for p in real(derivation)]

    monkeypatch.setattr(provenance, "built_parts", capped)
    assert derive_propagation(d) == Propagation()
    assert d.capped_shares == {"W_side": "a reduced scale of 33 monomials (more than 32)"}
    assert not [n for n in d.joint_optimality_unchecked if n.reason.startswith("built share of W_side:")]


def jumping_stream():
    """A stream whose block narrows it (W_a: n -> n^1/4, a contraction), normalises and widens back, at hand-written
    scales (an audit): its own streams settle, but with W_a's input's built part scaled down the block's gain on the
    stream changes sign inside the cone, so that evaluation's least fixed point jumps (no envelope is it)."""
    g = Graph()
    n, mid = g.dim("hidden", width=1), g.dim("mid", width=F(1, 4))
    h = g.stream(g.linear(g.input("x", g.dim("in")), n, "W_e"), "stream", depth=Mono.of(depth=1))
    b = g.linear(g.norm(g.linear(h, mid, "W_a"), "nb", gain=False), n, "W_b")
    g.loss(g.linear(g.residual(h, b, "res", scale=ONE), g.dim("out"), "W_out"))
    tiny = Mono.of(width=-100)
    scales = {"W_e": ParamScales(ONE, ONE, ONE), "W_a": ParamScales(W * F(-5, 4), tiny, tiny),
              "W_b": ParamScales(W * F(-3, 8), tiny, tiny), "W_out": ParamScales(W * -1, tiny, tiny)}
    return g, solve.evaluate(g, scales)


# jumping_stream's W_a share as dd690b8 shipped it: the per-axis product (each axis's own evaluation)
SHIPPED_PER_AXIS = W * F(-5, 16)


def _ray_share(d, rates) -> Fraction | None:
    """W_a's built share on the ray ``rates`` alone (`provenance.along_ray`: one ray, where its evaluation settles)."""
    found = [p for p in built_parts(provenance.along_ray(d, rates)) if p.use == "W_a"]
    assert all(p.settled and not p.bounded for p in found)
    return share_of(found[0]).get("t") if found and found[0].built is not None else None


def test_a_jumping_built_share_is_exact_in_absolute_sizes_where_the_per_axis_product_under_reads():
    """jumping_stream's W_a: its stream is led by its own coherent built term. Read in absolute sizes (a part d at
    min(h, d)), its built evaluation settles at the least fixed point, with no pre-fixed-point bound (gpt-6-pro P65
    section 4.2), and the share equals each ray's own evaluation exactly: below the operator-norm bound where width
    grows alone. The per-axis product the engine shipped (`SHIPPED_PER_AXIS`) reads below it where depth grows with
    width."""
    g, d = jumping_stream()
    assert d.settled
    (p,) = [p for p in built_parts(d) if p.use == "W_a"]
    assert p.settled and not p.bounded
    share = derive_propagation(d).share("W_a", p.change)
    assert not [n for n in d.joint_optimality_unchecked if n.reason.startswith("built share of W_a:")]
    rays = [{"width": F(1), "depth": F(k, 4)} for k in range(9)]
    assert [_ray_share(d, ray) for ray in rays] == [share.at(ray) for ray in rays]
    assert share.at(rays[0]) < 0                # below the operator-norm bound where width grows alone
    assert any(share.at(ray) > SHIPPED_PER_AXIS.at(ray) for ray in rays)


def test_without_the_bound_a_jumping_built_evaluation_still_settles(monkeypatch):
    """Negative control of the absolute-size reading (premise `BUILT_PART_OF_A_PART`): with `fixpoint.bounded` a no-op,
    jumping_stream's built evaluation of W_a settles in absolute sizes, at a share below the whole change; the same-share
    reading (cd678e801) left it unsettled there and read it as the whole change built."""
    _, d = jumping_stream()

    @contextmanager
    def exact():
        yield []
    monkeypatch.setattr(fixpoint, "bounded", exact)
    (p,) = [p for p in built_parts(d) if p.use == "W_a"]
    assert p.settled and not p.bounded
    assert derive_propagation(d).share("W_a", p.change) != ONE


def test_a_capped_share_is_the_bound_without_negating_its_change(monkeypatch):
    """A capped use's share is the bound (ONE) as is: its change max(min(a^-1,b^-1), ..., min(g^-1,h^-1)) has 8
    monomials, its negation 64 (over the scale cap), so subtracting it would raise and lose W_side's exact share."""
    inverse = [Mono.of(**{axis: -1}) for axis in "abcdefgh"]
    change = mono_max(mono_min(inverse[i:i + 2]) for i in range(0, 8, 2))
    with pytest.raises(ScaleTooComplex):
        -change
    _, d = audited(W * F(-3, 2))
    real = provenance.built_parts

    def capped(derivation):
        return [replace(p, change=change, built=change, capped="cap") if p.use == "W_main" else p
                for p in real(derivation)]

    monkeypatch.setattr(provenance, "built_parts", capped)
    assert derive_propagation(d) == Propagation((("W_side", W * F(-1, 2)),), derived_at=(("W_side", ONE),))
    assert d.capped_shares == {"W_main": "cap"}


def test_the_derived_share_changes_the_audited_change_only_for_the_weak_consumer():
    """With a small update on the weak head (n^-2 per entry, so its own update term is n^-1) the init part's action on
    the change decides its output's change: the operator-norm bound reads sigma + fi - fo/2 = -3/2 + 1 = -1/2, the
    derived share n^-1/2 lowers it by exactly that to -1. The strong head is unchanged."""
    _, derived = audited(W * F(-3, 2), side_mu=W * -2)
    _, bound = audited(W * F(-3, 2), full_built(), side_mu=W * -2)
    assert bound.delta["W_side"] == W * F(-1, 2) and derived.delta["W_side"] == W * -1
    assert derived.delta["W_main"] == bound.delta["W_main"] == ONE
    assert derived.issues == bound.issues == []


def test_a_stop_gradient_input_has_nothing_built_through_the_weight():
    """The side head reads a detached copy of h1: no gradient goes back through W_side^T, so no change of its input is
    built through it (the Z-dot term is empty): its action on the change is the CLT one, fi/2, not the coherent fi."""
    d = derive_for(M.two_heads(detach=True), ADAM)
    p = parts(d)
    assert p["W_main"].whole
    assert p["W_side"].built is None and p["W_side"].change is not None
    r, r0 = d.params["W_side"], derive_for(M.two_heads(detach=True), ADAM, full_built()).params["W_side"]
    # the init the CLT reading allows: sigma + fi/2 <= 0 (n^-1/2) instead of the coherent sigma + fi <= 0 (n^-1)
    assert (r.sigma, r0.sigma) == (W * F(-1, 2), W * -1)
    assert d.issues == []


def test_a_use_whose_evaluation_outgrows_the_scale_cap_alone_is_read_at_the_bound(monkeypatch):
    """W_main's built evaluation (its seeded backward) is forced over the scale cap: W_main alone is read as the whole
    change built, stated as a premise of the rules resting on it, and W_side keeps its exact share (None: the CLT init
    n^-1/2), not the bound's n^-1. Pinning one share at its upper bound is conservative for that use only (the
    coherent gain is monotone in it); the other shares are read off the derivation it gives, at the fixed point."""
    real = solve._backward

    def capped(graph, fwd, scales, ctx, seeds=None, symmetry=None):
        if seeds and any(t.name == "h1" for t in seeds):
            raise ScaleTooComplex("a reduced scale of 33 monomials (more than 32)")
        return real(graph, fwd, scales, ctx, seeds, symmetry)

    monkeypatch.setattr(solve, "_backward", capped)
    d = derive_for(M.two_heads(detach=True), ADAM)
    assert d.assumptions.propagation == Propagation((("W_side", None),), derived_at=(("W_side", ONE),))
    assert (d.params["W_side"].sigma, d.params["W_main"].sigma) == (W * F(-1, 2), W * -1)
    assert d.issues == [] and d.capped_shares == {"W_main": "a reduced scale of 33 monomials (more than 32)"}
    pin = Verdict(Checked.BOUNDED, ("W_h", "W_in", "W_main"),
                  "built share of W_main: its evaluation is past a tractability bound (a reduced scale of 33 "
                  f"monomials (more than 32)): {provenance.WHOLE_CHANGE_READ}")
    assert pin in d.joint_optimality_unchecked
    assert_qualifies(d, pin)


def assert_qualifies(d, note: Verdict) -> None:
    """``note`` is a premise of exactly its owners' rules (`Rule.assumes`, `Rule.qualified_by`), and their exported
    coefficients are qualified by it, no longer plain exponents (codegen: `tests/test_codegen.py`)."""
    rules = parameterize(d, ADAM)
    data = json.loads(json.dumps(export_rules(d, rules, optimizer=ADAM, base_sizes={"width": 32})))
    assert set(note.owners) < set(rules)
    for name, rule in rules.items():
        owned = name in note.owners
        carried = [s for s in rule.qualified_by if note.reason in s.statement]
        assert bool(carried) == owned and all(s in rule.assumes for s in carried), name
        exported = data["parameters"][name]
        assert any(note.reason in item["statement"] for item in exported["premises"]) == owned, name
        assert (exported["entries"]["lr"]["status"] == "qualified") >= owned, name
    assert load_rules(data).rules == rules


def fixed_bottleneck() -> Graph:
    """h0 -> A -> z (a fixed-size code) -> B (frozen) -> h -> W: every change of h comes through z."""
    g = Graph()
    d_in, n, code, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("code"), g.dim("out")
    h0 = g.act(g.linear(g.input("x", d_in), n, "V"), "relu", name="h0")
    h = g.act(g.linear(g.linear(h0, code, "A"), n, "B"), "relu", name="h")
    g.freeze("B")
    g.loss(g.linear(h, d_out, "W"))
    return g


@pytest.mark.parametrize("opt", [SGD, ADAM], ids=lambda o: o.name)
def test_a_gradient_through_a_fixed_size_tensor_builds_nothing_through_the_weight(opt):
    """W^T g reaches A only as z's gradient, finitely many sums over the width: in the limit a deterministic scalar, so
    h's change (B's frozen columns times dz) carries no coordinate of W^T g and W acts on it as a CLT sum
    (`solve._backward_sweep`'s cut). The engine's change of W's output at the CLT init n^-1/2 is the TP limit's; read
    as built (no cut), the init is n^-1 and that change disagrees with the limit where W's first step is short: SGD's,
    linear in its gradient. Adam's is not short where its eps sits at the run's smallest reading (`solve.size_eps`): the
    built change then agrees too, and the disagreement shows with eps forced to the training gradient."""
    d = derive_for(fixed_bottleneck(), opt)
    assert parts(d)["W"].built is None and parts(d)["W"].change is not None
    assert d.params["W"].sigma == W * F(-1, 2)
    cut = [("agree", F(-1, 2), F(-1, 2)), ("agree", F(0), F(0))]
    assert _limit_rows(d, opt) == cut
    built = derive_for(fixed_bottleneck(), opt, Assumptions(propagation=Propagation()))
    assert built.params["W"].sigma == W * -1
    short = [("agree", F(-1), F(-1)), ("real", F(0), F(-1, 2))]
    if opt.sized_by_peak(built.params["W"].param, built.params["W"].geometry):     # a step linear in its gradient
        assert _limit_rows(built, opt) == short
        return
    assert _limit_rows(built, opt) == [("agree", F(-1), F(-1)), ("agree", F(0), F(0))]
    assert _limit_rows(_eps_at_training(d), opt) == cut
    assert _limit_rows(_eps_at_training(built), opt) == short


def _eps_at_training(d):
    """``d`` with each eps sized at its training-scale gradient, not the smallest reading of its run."""
    out = copy.copy(d)
    out.params = {name: replace(r, eps_gradient=r.grad) for name, r in d.params.items()}
    out.orders_memo = {}
    return out


def _limit_rows(d, opt):
    """(kind, engine, TP limit) of W's output scale and change, by `limit_reference`."""
    result = limit_reference(d, {"in": 8, "hidden": 16, "code": 8, "out": 8, "ctx": 4}, lr=base_lr(d.graph, opt),
                             steps=1, robust=0, virtual=32, sample=128)
    return [(r.kind, r.engine, r.tp) for r in result.rows if r.name == "W" and r.quantity in ("forward", "delta")]


@pytest.mark.parametrize("opt", [SGD, ADAM], ids=lambda o: o.name)
def test_a_reader_of_a_transpose_onto_a_fixed_size_code_takes_the_clt_init(opt):
    """R reads a = W^T c, c fixed-size: R's gradient reaches c only through finitely many sums, so a's change carries no
    coordinate of R^T g (the cut) and R takes the CLT init 1 (a is n^-1/2). Every row of the limit agrees over two steps;
    without the cut (init n^-1/2) V1's step-1 gradient is n^-1/2 against the limit's 1."""
    d = derive_for(M.tied_roundtrip(), opt)
    result = limit_reference(d, {"in": 8, "hidden": 16, "code": 8, "ctx": 4}, lr=base_lr(d.graph, opt), steps=2,
                             robust=0, virtual=32, sample=128)
    assert [r for r in result.rows if r.kind == "real"] == []
    (row,) = [r for r in result.rows if (r.quantity, r.name, r.step) == ("forward", "R", 0)]
    assert (row.kind, row.engine, row.tp) == ("agree", F(0), F(0))
    assert d.params["R"].sigma == ONE


def test_a_given_propagation_is_used_as_is():
    g = M.mlp(2)
    d = derive_for(g, ADAM, Assumptions(propagation=Propagation(whole=False)))     # nothing built anywhere
    assert d.assumptions.propagation == Propagation(whole=False)
    assert d.params["W_out"].sigma == W * F(-1, 2)            # the old 'independent' reading (its logits grow: TP limit)
    assert d.params["W_out"].sigma != derive_for(g, ADAM).params["W_out"].sigma == W * -1
    a = rules.noise_assumptions(Assumptions(), rules.Channel.NOISE)
    assert a.propagation == Propagation(whole=False) and a.propagation.share("anything", ONE) is None


def test_derivation_and_evaluation_agree_on_the_derived_reading():
    g = M.two_heads(detach=True)
    d = derive_for(g, SGD)
    e = solve.evaluate(g, d.scales, Assumptions(), d.evaluated_factors)
    assert e.assumptions.propagation == d.assumptions.propagation
    assert e.delta == d.delta and e.grad == d.grad


# ----- the fixed point -----------------------------------------------------------------------------------------------

def test_damped_move_between_sizes():
    """Per use, the shares move, each read at its own change (u: n^-2 given at the evaluation's n, n^-1 derived at n,
    halfway n^-3/2, the size n^-1/2 at n; w: whole in the old, n^-1/2 at 1 in the new, halfway n^-1/4); v, nothing
    built on one side, reads as the new reads it."""
    a = Propagation((("u", W * -1), ("v", None)))
    b = Propagation((("u", ONE), ("w", W * F(-1, 2))), whole=False, derived_at=(("u", W), ("w", ONE)))
    changes = {"u": W, "v": ONE, "w": ONE}
    half = damp_propagation(a, b, F(1, 2), changes)
    assert half == Propagation((("u", W * F(-1, 2)), ("w", W * F(-1, 4))), whole=False,
                               derived_at=(("u", W), ("w", ONE)))
    assert damp_propagation(a, b, F(1), changes) == b


def _uses() -> Graph:
    """x -> u -> v -> w -> loss: the uses the fake steps name."""
    g = Graph()
    n = g.dim("hidden", width=1)
    g.loss(g.linear(g.linear(g.linear(g.input("x", n), n, "u"), n, "v"), n, "w"))
    return g


@dataclass
class _Solved:
    """A fake solver step's result: the assumptions it was solved with."""
    assumptions: Assumptions
    graph: Graph = field(default_factory=_uses)
    stated: tuple = ()
    param_stated: dict = field(default_factory=dict)
    issues: list = field(default_factory=list)
    settled: bool = True
    final: bool = False
    held_inits: tuple = ()
    capped_shares: dict = field(default_factory=dict)
    joint_optimality_unchecked: list = field(default_factory=list)
    built_changes: dict = field(default_factory=dict)


def _at_one(implied):
    """A fake `derive_propagation` whose sizes are derived at the change 1 (`Propagation.derived_at`)."""
    return lambda d: _one(implied(d))


def _one(p: Propagation) -> Propagation:
    """``p`` with its sizes derived at the change 1, as `_at_one`'s."""
    return replace(p, derived_at=tuple((use, ONE) for use, h in p.sizes if h is not None))


def _step(maps):
    """A fake solver step."""
    calls = []

    def step(a):
        calls.append(a.propagation)
        return _Solved(a)
    return step, calls


def test_an_oscillating_fixed_point_is_found_by_halving_the_step(monkeypatch):
    """The share a solution implies is a decreasing function of the share it was solved with (a larger share makes the
    coherent term bind harder, so the weak consumer's init smaller, so its gradient and share smaller): G(s) = -1/2 - s on
    [-1/2, 0], whose fixed point is -1/4. A plain iteration alternates between 0 and -1/2."""

    def implied(d):
        s = d.assumptions.propagation.share("u", ONE)
        return Propagation((("u", W * F(-1, 2) - s),)) if W * F(-1, 2) - s != ONE else Propagation()
    monkeypatch.setattr(solve, "derive_propagation", _at_one(implied))
    step, calls = _step(None)
    result = solve._derived_propagation(Assumptions(), step)
    assert result.assumptions.propagation == _one(Propagation((("u", W * F(-1, 4)),)))
    assert result.issues == []
    assert calls[0] == Propagation() and len(calls) <= 5


def test_a_share_whose_evaluation_outgrows_the_cap_is_pinned_at_the_bound_for_good(monkeypatch):
    """u's share n^-1/2 implies n^-1/4, whose evaluation of u outgrows the scale cap; read at the bound (0), u implies
    n^-1/2 again: a cycle. u stays at the bound once capped, so v's exact None share is the fixed point, and u's pin is
    stated (the shape of DeepSeek-V4.1 / Adam's experts and indexers)."""
    half, quarter = W * F(-1, 2), W * F(-1, 4)

    def implied(d):
        u = d.assumptions.propagation.share("u", ONE)
        if u == quarter:
            d.capped_shares = {"u": "a reduced scale of 33 monomials (more than 32)"}
            return Propagation((("v", None),))
        return Propagation((("u", quarter if u == half else half), ("v", None)))
    monkeypatch.setattr(solve, "derive_propagation", _at_one(implied))
    step, calls = _step(None)
    evaluated = []

    def kept(a):
        evaluated.append(step(a))
        return evaluated[-1]
    result = solve._derived_propagation(Assumptions(), kept)
    assert all(not d.joint_optimality_unchecked for d in evaluated)     # the evaluations kept carry no pin into a retry
    assert result.assumptions.propagation == _one(Propagation((("v", None),)))
    # the pin taken at the transient quarter share stays advertised, though the fixed point's evaluation does not cap u
    assert evaluated[-1].capped_shares == {}
    assert result.capped_shares == {"u": "a reduced scale of 33 monomials (more than 32)"}
    assert result.issues == [] and result.joint_optimality_unchecked == [
        provenance.capped_share(result.graph, "u", "a reduced scale of 33 monomials (more than 32)")]
    result.issues.append("a caller's issue")            # the returned copy's lists are its own, not the cached step's
    assert all(d.issues == [] for d in evaluated)
    assert calls == [Propagation(), _one(Propagation((("u", half), ("v", None)))),
                     _one(Propagation((("u", quarter), ("v", None)))),
                     _one(Propagation((("v", None),)))]


def test_a_pin_taken_at_the_extrapolated_limit_restarts_plain_steps(monkeypatch):
    """u's plain steps oscillate (0 <-> n^-1/2), its damped ones approach n^-1/8 geometrically and are extrapolated
    there; that evaluation caps w, and the pinned map sends u to n^-1/3. The pin is a new map: the next step is plain
    (to what the last damped iterate implied), not damped or extrapolated off the old map's trail."""
    eighth, pins = W * F(-1, 8), []

    def implied(d):
        u = d.assumptions.propagation.share("u", ONE)
        if pins or u == eighth:
            pins.append(u)
            d.capped_shares = {"w": "a reduced scale of 33 monomials (more than 32)"}
            return Propagation((("u", W * F(-1, 3)),))
        if u == ONE:
            return Propagation((("u", W * F(-1, 2)),))
        return Propagation() if u == W * F(-1, 2) else Propagation((("u", eighth + (u - eighth) * F(1, 2)),))
    monkeypatch.setattr(solve, "derive_propagation", _at_one(implied))
    step, calls = _step(None)
    result = solve._derived_propagation(Assumptions(), step)
    assert result.assumptions.propagation == _one(Propagation((("u", W * F(-1, 3)),)))
    assert calls[calls.index(_one(Propagation((("u", eighth),)))) + 1:] == [
        _one(Propagation((("u", W * F(-41, 256)),))), _one(Propagation((("u", W * F(-1, 3)),)))]


def _bound_note(shares: Propagation) -> Verdict:
    return Verdict(Checked.BOUNDED, None, f"built share of every use: the shares did not settle; at {shares} they "
                                          f"imply at most themselves: {provenance.PRE_FIXED_READ}")


def test_shares_that_never_settle_are_read_at_the_last_iterate_above_the_shares_it_implies(monkeypatch):
    """The implied share falls by n^-1/7 at every step: no fixed point is reached, but every iterate implies less than
    itself, so each bounds every size from above. The last one evaluated is returned, stated, with no issue."""
    n = [0]

    def implied(d):
        n[0] += 1
        return Propagation((("u", W * F(-n[0], 7)),))           # never repeats
    monkeypatch.setattr(solve, "derive_propagation", _at_one(implied))
    step, calls = _step(None)
    result = solve._derived_propagation(Assumptions(), step)
    last = _one(Propagation((("u", W * F(1 - solve.MAX_FIXED_POINT_ITERATIONS, 7)),)))
    assert result.assumptions.propagation == last == calls[-1]
    assert result.issues == [] and result.joint_optimality_unchecked == [_bound_note(last)]


def test_shares_that_rise_and_never_settle_are_read_as_the_whole_change_built(monkeypatch):
    """Negative control: the implied share rises towards 1 at every step (n^-1, n^-1/2, n^-1/3, ...), so every iterate
    is below the share it implies: read there, the sizes would be under-stated. None is accepted: the shares are read
    as the whole change built, with the issue."""
    n = [0]

    def implied(d):
        n[0] += 1
        return Propagation((("u", W * F(-1, n[0])),))
    monkeypatch.setattr(solve, "derive_propagation", _at_one(implied))
    step, calls = _step(None)
    result = solve._derived_propagation(Assumptions(), step)
    assert all(solve._implied_at_most(later, earlier, {"u": ONE}) is False
               for earlier, later in zip(calls[1:], calls[2:]))
    assert result.assumptions.propagation == Propagation() and result.joint_optimality_unchecked == []
    assert any("did not settle" in i for i in result.issues)


def _clipped(changes):
    """A fake `derive_propagation`: u's implied share is its share clipped to [n^-1, n^-1/2] (n^-1 from nothing built),
    a monotone map whose fixed points are that whole interval; ``changes(u)``: u's input's change at the share u."""
    def implied(d):
        u = d.assumptions.propagation.share("u", ONE)
        d.built_changes = {"u": changes(u)}
        return Propagation((("u", W * (F(-1) if u is None else max(F(-1), min(u.get("width"), F(-1, 2))))),))
    return implied


def test_the_least_fixed_point_is_reached_from_nothing_built_where_the_changes_agree(monkeypatch):
    """The share map's fixed points fill [n^-1, n^-1/2]: the descent from the whole change built stops at the largest,
    n^-1/2. u's input changes alike with nothing built and with the whole change built, so the ascent from nothing
    built is taken, and stops at the least, n^-1."""
    monkeypatch.setattr(solve, "derive_propagation", _at_one(_clipped(lambda u: W)))
    step, calls = _step(None)
    result = solve._derived_propagation(Assumptions(), step)
    assert result.assumptions.propagation == _one(Propagation((("u", W * -1),)))
    assert result.issues == [] and result.joint_optimality_unchecked == []
    assert calls == [Propagation(), _one(Propagation(whole=False)), _one(Propagation((("u", W * -1),)))]
    descent = solve._derived_propagation(Assumptions(), _step(None)[0], start=Propagation())
    assert descent.assumptions.propagation == _one(Propagation((("u", W * F(-1, 2)),)))


def test_the_descent_is_kept_where_the_changes_differ_with_nothing_built(monkeypatch):
    """Negative control: u's input changes less with nothing built, so the shares' denominators move and the ascent
    is not proved to reach the least fixed point: the descent's fixed point is returned."""
    monkeypatch.setattr(solve, "derive_propagation", _at_one(_clipped(lambda u: W * F(1, 2) if u is None else W)))
    step, calls = _step(None)
    result = solve._derived_propagation(Assumptions(), step)
    assert result.assumptions.propagation == _one(Propagation((("u", W * F(-1, 2)),)))
    assert calls == [Propagation(), _one(Propagation(whole=False)), _one(Propagation((("u", W * F(-1, 2)),)))]


def test_a_size_without_its_change_reads_every_change_at_the_least_monotone_majorant():
    """A built size h listed without the change it was derived at (the built evaluations' reading) reads a change d at
    the share min(0, h - d): the part read, min(h, d), and the rule's output on d (CLT gain n^0, coherent gain n^2: the
    gains under which the old same-share reading's output fell as the whole change grew) are nondecreasing in d."""
    h = W * -1
    p = Propagation((("u", h),))
    changes = [W * F(k, 2) for k in range(-6, 5)]
    assert [p.share("u", d) for d in changes] == [W * min(F(0), F(-1) - F(k, 2)) for k in range(-6, 5)]
    assert [d + p.share("u", d) for d in changes] == [W * min(F(-1), F(k, 2)) for k in range(-6, 5)]
    out = [d + rules.propagation_gain(ONE, W * -4, p.share("u", d)) for d in changes]
    assert all(a.le(b) for a, b in zip(out, out[1:]))
    envelope = Propagation((("u", mono_min([W * -1, Mono.of(depth=-1)])),))       # on every ray, two axes
    grid = [Mono.of(width=F(i, 2), depth=F(j, 2)) for i in range(-3, 2) for j in range(-3, 2)]
    assert all((c + envelope.share("u", c)).le(d + envelope.share("u", d)) for c in grid for d in grid if c.le(d))


def test_a_size_with_its_change_reads_the_share_at_that_change_whatever_change_is_given():
    """`Propagation.derived_at`: the share a derivation's rules and linear program read is fixed at the change the size
    was derived at, min(0, h - c), not moved by the change given."""
    p = Propagation((("u", W * -1),), derived_at=(("u", ONE),))
    assert {p.share("u", d) for d in (W * -1, ONE, W)} == {W * -1}


# graphs reading a derived share below 1 (where the removed nested-share premise was stated), by optimizer
BELOW_ONE = {"tied_roundtrip": (M.tied_roundtrip, ADAM), "hourglass": (M.hourglass, ADAM),
             "moe_block": (moe_block, ADAM)}


@pytest.mark.parametrize("case", sorted(BELOW_ONE))
def test_a_derived_size_below_the_change_states_the_part_premise(case):
    """A derivation reading a built size below the change rests on the parts' built components not cancelling
    (`built part of a part`, the min(h, d) reading): stated globally and for the coefficients on that use, and the
    removed same-share premise nowhere."""
    build, opt = BELOW_ONE[case]
    d = derive_for(build(), opt)
    prop = d.assumptions.propagation
    assert any(prop.share(use, d.built_changes[use]) not in (None, ONE) for use, _ in prop.sizes)
    names = {s.name for s in d.stated} | {s.name for stated in d.param_stated.values() for s in stated}
    assert not [name for name in names if "nested" in name]
    assert BUILT_PART_OF_A_PART in {s.name for s in d.stated}
    owners = {o for use, h in prop.sizes if h is not None for o in provenance.share_owners(d.graph, use)}
    assert owners and all(BUILT_PART_OF_A_PART in {s.name for s in d.param_stated[o]} for o in owners)


def test_an_audited_or_given_size_below_the_change_states_the_part_premise():
    """The evaluation path (`solve.evaluate`), derived or given sizes below the change: the part premise is stated."""
    for d in (audited(W * F(-3, 2))[1],
              audited(W * -1, Assumptions(propagation=Propagation((("W_main", W * F(-1, 2)),
                                                                   ("W_side", W * F(-1, 2))))))[1]):
        prop = d.assumptions.propagation
        assert any(prop.share(use, ONE) not in (None, ONE) for use, _ in prop.sizes)
        assert BUILT_PART_OF_A_PART in {s.name for s in d.stated}


def stacked_heads():
    """`two_heads` with the side head through two contractions, A (n -> n^1/2) then B (n^1/2 -> out), at hand-written
    scales (an audit): A weak, so its built size is below its change, and the other built evaluations pass A."""
    g = Graph()
    d_in, n, mid, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("mid", width=F(1, 2)), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu", name="h0")
    h = g.act(g.linear(h, n, "W_h"), "relu", name="h1")
    g.loss(g.add(g.linear(h, d_out, "W_main"), g.linear(g.linear(h, mid, "A"), d_out, "B"), "logits"))
    s = {"W_in": (ONE, ONE), "W_h": (W * F(-1, 2), W * -1), "W_main": (W * -1, W * -1), "A": (W * F(-3, 2), W * -1),
         "B": (W * F(-3, 4), W * -1)}
    return solve.evaluate(g, {name: ParamScales(sigma, mu, mu) for name, (sigma, mu) in s.items()})


def test_a_built_size_read_inside_another_built_evaluation_is_the_least_of_it_and_the_part(monkeypatch):
    """`built_parts` at its least fixed point: every read of A's share in the built evaluations (sizes without their
    changes) is min(0, h_A - d) of the part d it is given, so the part read is min(h_A, d); some part lies strictly
    between h_A and A's whole change, where the old same-share reading, d + h_A - c_A, under-reads it."""
    d = stacked_heads()
    reads, real = [], Propagation.share

    def recorded(self, use, change):
        reads.append((self, use, change))
        return real(self, use, change)
    monkeypatch.setattr(Propagation, "share", recorded)
    found = {p.use: p for p in built_parts(d)}
    monkeypatch.setattr(Propagation, "share", real)
    a = found["A"]
    assert not a.whole and a.built.le(a.change)
    fixed = Propagation(tuple((p.use, p.change if p.whole else p.built) for p in found.values()))
    nested = {change for p, use, change in reads if p == fixed and use == "A"}
    assert all(change + real(fixed, "A", change) == mono_min([a.built, change]) for change in nested)
    # parts strictly between A's size and its change: there the same-share reading c + h - change was below min(h, c)
    assert [c for c in nested if a.built.le(c) and c.le(a.change) and c not in (a.built, a.change)]


def test_implied_at_most_compares_use_by_use_on_every_ray():
    at = {"u": ONE}

    def most(implied, sizes):
        return solve._implied_at_most(implied, sizes, at)
    low, high = Propagation((("u", W * F(-1, 2)),)), Propagation((("u", W * F(-1, 4)),))
    assert most(low, high) and not most(high, low)
    assert most(Propagation((("u", None),)), low)                     # no built part: below any
    assert not most(low, Propagation((("u", None),)))
    assert not most(Propagation(), low)                           # the default whole change against u's size
    crossing = Propagation((("u", Mono.of(depth=F(-1, 2))),))                           # below low along depth only
    assert not most(crossing, low) and not most(low, crossing)
    # at most b on each axis ray, but not on the diagonal (a = -2 > -3): the rays of the whole space decide
    a = Mono.of(width=-1, depth=-1)
    b = mono_max([Mono.of(width=-4, depth=1), Mono.of(width=1, depth=-4)]).min(ONE)
    assert not most(Propagation((("u", a),)), Propagation((("u", b),)))
    # shares compare at the change each size was derived at: equal sizes at different changes are different shares
    assert not most(Propagation((("u", low.sizes[0][1]),), derived_at=(("u", W * F(-1, 2)),)),
                    Propagation((("u", low.sizes[0][1]),), derived_at=(("u", ONE),)))


def test_a_flat_piece_of_the_share_map_is_reached_by_trying_its_value(monkeypatch):
    """u's plain steps oscillate (1 <-> n^-1/2); every other share implies the envelope min(n^-1/3, L^-1/3). The halved
    steps only approach it (and envelopes are not extrapolated); once two of them imply the same shares, those are
    tried and are the fixed point."""
    flat = mono_min([W * F(-1, 3), Mono.of(depth=F(-1, 3))])

    def implied(d):
        u = d.assumptions.propagation.share("u", ONE)
        if u == ONE:
            return Propagation((("u", W * F(-1, 2)),))
        return Propagation() if u == W * F(-1, 2) else Propagation((("u", flat),))
    monkeypatch.setattr(solve, "derive_propagation", _at_one(implied))
    step, calls = _step(None)
    result = solve._derived_propagation(Assumptions(), step)
    assert result.assumptions.propagation == _one(Propagation((("u", flat),))) == calls[-1]
    assert result.issues == [] and result.joint_optimality_unchecked == []
    assert len(calls) == 5      # 1, n^-1/2, two halved steps, the flat value


def test_a_restarted_iteration_evaluates_each_exact_shares_once(monkeypatch):
    """The cheap step settles at the default shares; the final step never settles (its implied share falls by n^-1/7
    each time), so it is iterated from the cheap fixed point, each shares evaluated once, and read at its last
    iterate, which implies less than itself (stated)."""
    drift = [Propagation()]

    def implied(d):
        if not d.final:
            return Propagation()
        level = drift.index(d.assumptions.propagation)
        if level + 1 == len(drift):
            drift.append(_one(Propagation((("u", W * F(-(level + 1), 7)),))))
        return drift[level + 1]
    monkeypatch.setattr(solve, "derive_propagation", _at_one(implied))
    step, _ = _step(None)
    calls = []

    def final(a):
        calls.append(a.propagation)
        return _Solved(a, final=True)
    result = solve._derived_propagation(Assumptions(), step, final=final)
    assert len(calls) == len(set(calls)) == solve.MAX_FIXED_POINT_ITERATIONS and calls[0] == Propagation()
    last = drift[solve.MAX_FIXED_POINT_ITERATIONS - 1]
    assert result.assumptions.propagation == last
    assert result.issues == [] and result.joint_optimality_unchecked == [_bound_note(last)]


def test_a_final_step_that_never_settles_from_below_reuses_the_default_result(monkeypatch):
    """The final step's implied share rises at every step (never at most the iterate): it is iterated from the cheap
    fixed point and again from the start, then read at the default shares. The two runs walk the same shares and the
    fallback is the default shares' result: each is evaluated once, and the fallback carries no note `implied`
    appended to that result."""
    drift = [Propagation()]

    def implied(d):
        if not d.final:
            return Propagation()
        d.issues.append("a note implied() adds")
        level = drift.index(d.assumptions.propagation)
        if level + 1 == len(drift):
            drift.append(_one(Propagation((("u", W * F(-1, level + 1)),))))
        return drift[level + 1]
    monkeypatch.setattr(solve, "derive_propagation", _at_one(implied))
    step, _ = _step(None)
    calls = []

    def final(a):
        calls.append(a.propagation)
        return _Solved(a, final=True)
    result = solve._derived_propagation(Assumptions(), step, final=final)
    assert len(calls) == len(set(calls)) == solve.MAX_FIXED_POINT_ITERATIONS and calls[0] == Propagation()
    assert result.issues == [
        f"{solve.UNSETTLED_SHARES}did not settle ({drift[solve.MAX_FIXED_POINT_ITERATIONS]}): "
        "read as the whole change built (the operator-norm bound)"]
    assert result.assumptions.propagation == Propagation()


def test_derive_propagation_lists_only_non_default_shares():
    d = derive_for(M.two_heads(detach=True), ADAM)
    assert derive_propagation(d) == Propagation((("W_side", None),), derived_at=(("W_side", ONE),))
    assert d.assumptions.propagation == derive_propagation(d)           # the derivation is its own fixed point


# ----- a weight used in both orientations (the opposite orientation is a built source) ------------------------------

@pytest.mark.parametrize("opt", [SGD, ADAM])
def test_the_forward_pass_through_the_opposite_orientation_builds_the_change_a_detached_input_has(opt):
    """W acts on a stop-gradient copy of W^T c (c moved by trained layers): no gradient reaches that input through a use
    of W in W's own orientation, but the input IS W^T applied to a change, so W acts on it coherently (W W^T c). The
    gradient-only derivation read it as independent (share None): the forward pass of the other orientation is a source."""
    p = parts(derive_for(M.tied_roundtrip(), opt))
    assert p["Wf"].change is not None and p["Wf"].whole
    # the control: the same graph with the transposed use its own weight: nothing is built through W^T
    assert parts(derive_for(M.tied_roundtrip(tied=False), opt))["Wf"].built is None


def test_without_the_opposite_orientation_source_the_roundtrip_reads_as_independent(monkeypatch):
    monkeypatch.setattr(provenance, "_built_through_opposite_uses", lambda *args: (None, True, ()))
    assert parts(derive_for(M.tied_roundtrip(), ADAM))["Wf"].built is None


def test_a_tied_head_has_no_opposite_source_because_the_embedding_lookup_has_no_input_change():
    """The tied head's other orientation is the embedding lookup, whose input is a one-hot token: nothing moves there, so
    the forward source is empty and the tied head's share is the untied head's: the whole change."""
    tied, untied = (parts(derive_for(M.deep_transformer(tied=t), ADAM)) for t in (True, False))
    assert tied["unembed"].whole and untied["unembed"].whole


# ----- the fixed point does not depend on where the iteration starts ----------------------------------------------

def weak(graph: Graph) -> Propagation:
    """Every contraction's built part of size n^-1/4."""
    return Propagation(tuple((op.output.name, W * F(-1, 4)) for op in contractions(graph)))


STARTS = {"whole": lambda g: Propagation(), "nothing": lambda g: Propagation(whole=False), "weak": weak,
          "mixed": lambda g: Propagation((("W_side", W * F(-1, 2)),), whole=False)}


@pytest.mark.parametrize("build", [M.two_heads, lambda: M.two_heads(detach=True), M.tied_roundtrip,
                                   lambda: M.mlp(2), lambda: M.deep_transformer(tied=True)])
@pytest.mark.parametrize("opt", [SGD, ADAM])
def test_every_start_reaches_the_same_fixed_point(build, opt):
    """The shares and the parameterization are mutually dependent (`solve._derived_propagation`); starting from the whole
    change built, from nothing built, from a weak share and from a mixed one gives the same shares and the same
    parameterization, with no 'did not settle' issue (a few graphs here; every pre-registered model, five starts: the
    draft)."""
    results = []
    for start in STARTS.values():
        d = derived_from(build(), opt, start(build()))
        results.append((str(d.assumptions.propagation), {n: (r.sigma, r.mu) for n, r in d.params.items()}, d.issues))
    assert all(r == results[0] for r in results), results
    assert results[0][2] == []


def test_extrapolation_lands_on_the_limit_of_a_halving_sequence_exactly():
    """Under the halving step the shares converge geometrically (ratio 1/2); Aitken's extrapolation of three iterates is
    their exact limit, per use and axis, so the iteration ends after a few derivations (with halving alone it would
    approach 0 only as 2^-k and fall back to 'did not settle')."""
    seq = [Propagation((("a", W * F(-1)), ("b", W * F(-1, 2) + Mono.of(depth=-1)))),
           Propagation((("a", W * F(-1, 2)), ("b", W * F(-1, 4) + Mono.of(depth=F(-1, 2))))),
           Propagation((("a", W * F(-1, 4)), ("b", W * F(-1, 8) + Mono.of(depth=F(-1, 4)))))]
    changes = {"a": ONE, "b": ONE}
    assert extrapolate_propagation(seq, changes) == Propagation()     # both shares reach 0: the whole change, unlisted
    assert extrapolate_propagation([seq[2], seq[2], seq[2]], changes) is None      # nothing moves


def test_the_two_consumer_fixed_point_equations_have_one_solution():
    """The mechanism, in the class where consumers couple only through the total gradient T of their common input:
    a consumer's strength x (the exponent of what it sends back) obeys x = min(A, B + T - x) (its init is the largest the
    stability bound allows, c - share, with share = x - T), whose unique solution is x = min(A, (B + T) / 2); and
    T = max(K, max_u x_u(T)) is a contraction of the real line (slope <= 1/2), so T, hence every share, is unique. Checked
    on random instances against a brute-force scan of the fixed-point equations."""
    import random
    rng = random.Random(0)
    for _ in range(200):
        K = F(rng.randint(-8, 0), 4)
        consumers = [(F(rng.randint(-8, 0), 4), F(rng.randint(-8, 0), 4)) for _ in range(rng.randint(1, 4))]

        def x(T, A, B):
            return min(A, (B + T) / 2)

        def f(T):
            return max([K] + [x(T, A, B) for A, B in consumers])
        T = F(-100)
        for _ in range(80):
            T = f(T)
        assert abs(f(T) - T) < F(1, 10 ** 9)
        for T2 in (F(rng.randint(-40, 4), 4) for _ in range(5)):        # slope <= 1/2: |f(T) - f(T2)| <= |T - T2| / 2
            assert abs(f(T) - f(T2)) <= abs(T - T2) / 2
        # the equations themselves: every x_u = min(A, B + T - x_u) at the solution, and T = max(K, x_u)
        for A, B in consumers:
            xu = x(T, A, B)
            assert abs(xu - min(A, B + T - xu)) < F(1, 10 ** 6) or xu == A


# ----- a part relative to its whole past the scale cap (`provenance._relative`) --------------------------------------

def relative_case():
    """(part, whole, their exact ratio capped at 1: 14 monomials) over three axes; each of the whole's groups has a
    monomial below it that grows (`solve._floor`)."""
    n, depth, g = Mono.of(n=1), Mono.of(depth=1), Mono.of(g=1)
    whole = mono_max([mono_min([n * 2 + depth, n + depth * 2]), mono_min([depth * 2 + g, depth + g * 2]),
                      mono_min([n + g * 2, n * 2 + g])])
    part = mono_max([mono_min([n, depth]), mono_min([g, n * F(1, 2) + depth * F(1, 2)])])
    return part, whole, (part - whole).min(ONE)


def relative_under(cap: int, monkeypatch, floor=None):
    """(`_relative`'s reading of `relative_case` under ``cap`` monomials, its notes), ``floor`` replacing
    `solve._floor`."""
    part, whole, _ = relative_case()
    notes = []
    with monkeypatch.context() as m:
        m.setattr(exponents, "MAX_MONOMIALS", cap)
        if floor is not None:
            m.setattr(solve, "_floor", floor)
        return provenance._relative(part, whole, notes), notes


@pytest.mark.parametrize("cap", [11, 12, 13])
def test_relative_part_is_exact_where_only_the_negated_whole_outgrows_the_cap(cap, monkeypatch):
    """The ratio fits these caps but its direct form (the whole negated first) does not: every group is read exactly,
    with no note."""
    part, whole, exact = relative_case()
    with monkeypatch.context() as m, pytest.raises(ScaleTooComplex):
        m.setattr(exponents, "MAX_MONOMIALS", cap)
        (part - whole).min(ONE)
    assert relative_under(cap, monkeypatch) == (exact, [])


@pytest.mark.parametrize("cap, floors", [(4, True), (5, True), (6, False), (9, True), (10, True)])
def test_relative_part_past_the_cap_is_an_upper_bound(cap, floors, monkeypatch):
    """Under a cap below the exact ratio's size the reading is at least the exact ratio on every ray (`Envelope.le`),
    at most 1, not 1, and noted. ``floors``: a group read at the monomial below it changes the bound (the reading
    differs from the one whose floors are far below every group, as good as dropped)."""
    _, _, exact = relative_case()
    bound, notes = relative_under(cap, monkeypatch)
    assert exact.le(bound) and bound.le(ONE) and bound not in (exact, ONE)
    assert len(notes) == 1 and "lowered or dropped" in notes[0]
    off = notes[0].rsplit("exact on every axis ray", 1)[1].removeprefix(" but ").split(", ")
    assert all(bound.get(axis) == exact.get(axis) for axis in exact.axes if axis not in off)
    dropped, _ = relative_under(cap, monkeypatch, floor=lambda group: Mono.of(n=-100, depth=-100, g=-100))
    assert (bound != dropped) == floors


@pytest.mark.parametrize("cap", [4, 5])
def test_relative_part_with_a_group_read_from_above_under_states(cap, monkeypatch):
    """Negative control: a group read at a monomial above it (the greatest power per axis) instead of below it gives
    a ratio below the exact one on some ray; `_relative`'s own reading has no such ray."""
    _, _, exact = relative_case()

    def above(group):
        return Mono.from_dict({a: max(m.get(a) for m in exponents._groups(group)[0]) for a in group.axes})
    assert witness(exact, relative_under(cap, monkeypatch, floor=above)[0]) is not None
    assert witness(exact, relative_under(cap, monkeypatch)[0]) is None


def test_an_evaluation_outgrowing_the_cap_is_run_at_coarser_ratios():
    """`_coarsened`: the ratios' budget halves from the cap until the run fits; a reading already refused is not run
    again; the result is noted with the first refusal and the budget. After a refusal the reading of nothing below
    the whole (the pin, not a bound) is skipped, not run: a smaller budget's reading can still fit. The first refusal
    is raised where no reading fits. A run that fits at the cap has no note."""
    cap, runs = exponents.MAX_MONOMIALS, []

    def read(budget):
        return min(budget, cap // 4), budget        # the same reading at the cap, a half and a quarter of it

    def run(fits):
        def at(key, budget):
            runs.append((key, budget))
            if key > fits:
                raise ScaleTooComplex(f"{key} monomials")
            return key
        return at
    result, refused, budget = provenance._coarsened(read, run(cap // 8), 0)
    assert result == cap // 8 and runs == [(cap // 4, cap), (cap // 8, cap // 8)]
    assert (str(refused), budget) == (f"{cap // 4} monomials", cap // 8)
    assert provenance._coarsened(read, run(cap), 0) == (cap // 4, None, cap)
    assert provenance._coarsened(read, run(cap), cap // 4) == (cap // 4, None, cap)     # the whole itself fits: exact
    del runs[:]     # started below the cap after an earlier refusal: the whole skipped, the refusal kept
    assert provenance._coarsened(read, run(cap), cap // 4, cap // 2, refused) == (cap // 8, refused, cap // 8)
    assert [key for key, _ in runs] == [cap // 8]
    del runs[:]
    assert provenance._coarsened(read, run(cap // 8), cap // 8)[0] == cap // 16         # the whole skipped
    assert [key for key, _ in runs] == [cap // 4, cap // 16]
    for fits, whole in ((0, 0), (1, 1)):
        with pytest.raises(ScaleTooComplex, match=f"^{cap // 4} monomials$"):
            provenance._coarsened(read, run(fits), whole)


def test_a_reading_refused_above_a_budget_is_halved_down_like_a_run_refused_there():
    """`_coarsened`: a ``read`` that outgrows the cap at the larger budgets is halved down like a refused run, the first
    refusal noted; one refused at every budget is raised."""
    def read(budget):
        if budget > 16:
            raise ScaleTooComplex(f"{budget} monomials")
        return budget, budget
    result, refused, budget = provenance._coarsened(read, lambda key, value: value, 0)
    assert (result, budget, str(refused)) == (16, 16, f"{exponents.MAX_MONOMIALS} monomials")

    def never(budget):
        raise ScaleTooComplex(f"{budget} monomials")
    with pytest.raises(ScaleTooComplex, match=f"^{exponents.MAX_MONOMIALS} monomials$"):
        provenance._coarsened(never, lambda key, value: value, 0)


def test_a_ratio_within_a_budget_fits_it_and_is_at_least_the_exact_ratio():
    """`_relative` at the budgets `_coarsened` steps through: each reading holds at most its budget of monomials and
    is at least the exact ratio (the readings are not ordered by the budget); at a budget of 1 it is a monomial."""
    part, whole, exact = relative_case()
    budget = exponents.MAX_MONOMIALS
    while budget:
        bound = provenance._relative(part, whole, [], budget)
        assert exact.le(bound) and sum(map(len, exponents._groups(bound))) <= budget
        budget //= 2
    assert isinstance(provenance._relative(part, whole, [], 1), Mono)


def test_a_built_sweep_rerun_at_coarser_ratios_is_noted_on_the_part_and_in_its_verdict(monkeypatch):
    """`_coarsened`'s note (forced here: `two_heads`' built sweeps fit the cap) reaches `BuiltPart.truncated` and the
    share's `RATIO_READ` verdict (`tests/test_damping.py` takes it from there to the step's status)."""
    _, d = audited(W * F(-3, 2))
    real = provenance._coarsened
    note = "its evaluation is past a tractability bound (forced): each ratio read within 1 monomials"
    monkeypatch.setattr(provenance, "_coarsened", lambda read, run, whole, start, refused: (
        real(read, run, whole)[0], ScaleTooComplex("forced"), 1))
    assert all(p.truncated == (note,) for p in built_parts(d) if p.change is not None)
    derive_propagation(d)
    assert [n for n in d.joint_optimality_unchecked if n.reason.startswith("built share of W_side:")] == [
        Verdict(Checked.BOUNDED, SIDE_OWNERS,
                f"built share of W_side: a ratio outgrows the scale cap ({note}): {provenance.RATIO_READ}")]


def test_a_built_sweep_that_outgrew_the_cap_is_not_run_again_for_another_use(monkeypatch):
    """Every use's updates scaled alike (each ratio read 1, forced) and the built sweep outgrowing the cap (forced):
    each use is capped, and the sweep is run once, not once per use."""
    _, d = audited(W * F(-3, 2))
    real, runs = solve._sweep, []

    def outgrowing(*args, **kwargs):
        if "ceiling" not in kwargs:
            return real(*args, **kwargs)
        runs.append(args)
        raise ScaleTooComplex("forced")
    monkeypatch.setattr(solve, "_sweep", outgrowing)
    monkeypatch.setattr(provenance, "_relative", lambda part, whole, notes, budget=None: ONE)
    found = [p for p in built_parts(d) if p.change is not None]
    assert len(found) > 1 and all(p.capped == "forced" for p in found)
    assert len(runs) == 1


def test_a_ratio_read_past_the_cap_states_built_shares_bounded(monkeypatch):
    """Every ratio `built_parts` takes outgrowing the cap (a cap of 0 inside `_relative` only): each share is read at
    1 with its own note (`RATIO_READ`, not the streams' `BOUND_READ`), and the derivation states `built shares
    bounded`."""
    real = provenance._relative

    def outgrown(part, whole, notes, budget=None):
        return real(part, whole, notes, 0)
    monkeypatch.setattr(provenance, "_relative", outgrown)
    d = derive_for(M.two_heads(), ADAM)
    notes = [n for n in d.joint_optimality_unchecked if n.reason.startswith("built share of ")]
    assert notes and all(n.kind is Checked.BOUNDED and n.reason.endswith(provenance.RATIO_READ) for n in notes)
    assert all(p.whole and p.truncated for p in built_parts(d) if p.built is not None)
    assert BUILT_SHARE_BOUNDED.name in {s.name for s in d.stated}
    # each use's note is owned by its weight and the parameters upstream of its input: W_side's not by W_main
    assert {n.reason.split(":")[0]: n.owners for n in notes} == {"built share of W_main": ("W_h", "W_in", "W_main"),
                                                                  "built share of W_side": SIDE_OWNERS}
    for note in notes:
        assert_qualifies(d, note)


def _above_per_axis(d) -> set[str]:
    """The uses whose derived share is above its per-axis product on some ray."""
    prop = d.assumptions.propagation
    shares = {use: prop.share(use, d.built_changes[use]) for use, _ in prop.sizes}
    return {use for use, s in shares.items()
            if s is not None and not s.le(Mono.from_dict({a: s.get(a) for a in s.axes}))}


def _latent_stack():
    from experiments.built_share_members import latent_stack
    return latent_stack()


def test_a_share_above_its_per_axis_product_is_read_as_the_whole_change():
    """A held init keeps its per-axis rules on joint rays, so the solve reads its use's share at the share's per-axis
    product there. On a two-block latent stack the second block's W_gate1 share is above that product where width and
    granularity grow together (P65's majorant lets the first block's experts act on its part), and a requirement
    resting on its change fails there: it is pinned at the whole change (`solve.under_read`, a bound owned by
    `share_owners`), and nothing fails."""
    d = derive_for(_latent_stack(), ADAM)
    assert d.violations == ()
    assert set(d.under_read) == {"W_gate1"}
    assert all(n.kind is Checked.BOUNDED and n.owners == provenance.share_owners(d.graph, use)
               and n in d.joint_optimality_unchecked for use, n in d.under_read.items())
    assert d.assumptions.propagation.share("W_gate1", d.built_changes["W_gate1"]) == ONE
    assert d.params["W_gate1"].sigma == Mono.of(width=F(-1, 2), granularity=F(-1, 2))


def test_without_the_pin_the_held_inits_fail_where_the_axes_grow_together(monkeypatch):
    """Negative control: with no share pinned (`solve.under_read` keeping every one), the latent stack's derivation fails
    requirements resting on W_gate1's change, on rays where width and granularity grow together only."""
    monkeypatch.setattr(solve, "under_read", lambda d, shares: {})
    d = derive_for(_latent_stack(), ADAM)
    assert "W_gate1" in _above_per_axis(d)
    assert d.violations
    assert all(v.excess.get(axis) <= 0 for v in d.violations for axis in ("width", "granularity", "experts"))
    rays = [witness(v.excess, ONE) for v in d.violations]
    assert all(ray["width"] > 0 and ray["granularity"] > 0 for ray in rays)


def test_a_share_above_its_per_axis_product_that_no_failed_requirement_rests_on_is_kept_and_noted():
    """`moe_block` (k fixed) under Adam: W_gate's and W_up's shares are above their per-axis products, and their held
    inits' rules meet every requirement at the shares themselves (the evaluation reads the envelope on every ray): kept,
    each with a `Checked.KEPT` note owned by `share_owners`."""
    d = derive_for(moe_block(fixed_top=True), ADAM)
    assert d.violations == ()
    assert set(d.under_read) == _above_per_axis(d) == {"W_gate", "W_up"}
    assert all(n.kind is Checked.KEPT and n.owners == provenance.share_owners(d.graph, use)
               and n in d.joint_optimality_unchecked for use, n in d.under_read.items())


def test_a_built_sweep_past_its_search_budget_is_read_at_the_bound(monkeypatch):
    """`hourglass` under Adam with no normal-form search step allowed to a built sweep (`BUILT_SEARCH_STEPS`): each use
    whose built sweep searches is read as the whole change built, recorded capped and noted `Checked.BOUNDED` (owned
    by `share_owners`), never silently."""
    monkeypatch.setattr(provenance, "BUILT_SEARCH_STEPS", 0)
    d = derive_for(M.hourglass(), ADAM)
    why = "the normal-form searches took more than 0 steps"
    assert d.capped_shares == dict.fromkeys(("merge", "split", "W_out"), why)
    assert d.assumptions.propagation == Propagation()
    assert all(provenance.capped_share(d.graph, use, why) in d.joint_optimality_unchecked for use in d.capped_shares)


def test_a_w0_only_whole_past_the_scale_cap_reads_every_use_at_the_bound(monkeypatch):
    """Where the shares' W0-only whole (`built_parts`' backward at grown-free scales) outgrows the scale cap, no use has
    a whole to read its share over: each is recorded capped and read as the whole change built, never silently."""
    import sys
    backward = solve._backward

    def refused(graph, acts, scales, *args):
        if sys._getframe(1).f_code.co_name == "built_parts" and all(s.grown is None for s in scales.values()):
            raise ScaleTooComplex("the test's cap")
        return backward(graph, acts, scales, *args)

    monkeypatch.setattr(solve, "_backward", refused)
    d = derive_for(M.hourglass(), ADAM)
    assert set(d.capped_shares) == {"merge", "split", "W_out"}
    assert all(why.startswith("the share's W0-only whole") for why in d.capped_shares.values())
    assert d.assumptions.propagation == Propagation()


@pytest.mark.parametrize("model", ["hourglass", "two_stage_stack"])
def test_a_search_budget_refuses_a_built_sweep_alike_cold_memo_warm_and_with_no_memo(monkeypatch, model):
    """A built sweep's step budget charges the computation's own steps (`Logs.steps` on a replay, nothing for a memo
    entry's check): the whole evaluation takes the same steps with no memo, cold and memo-warm, and at every budget up
    to it the uses capped are the same in all three (the steps past a refusal depend on where it fires)."""
    from tensor_engine import rule_memo
    d = derive_for(getattr(M, model)(), ADAM)

    def capped(budget):
        monkeypatch.setattr(provenance, "BUILT_SEARCH_STEPS", budget)
        start = exponents._steps()
        return {p.use for p in built_parts(d) if p.capped is not None}, exponents._steps() - start
    _, whole = capped(10 ** 9)
    assert whole > 0
    with rule_memo.scope(fresh=True):
        assert capped(10 ** 9)[1] == capped(10 ** 9)[1] == whole
    found = set()
    for budget in range(0, whole + 1, 40):
        bare = capped(budget)[0]
        with rule_memo.scope(fresh=True):
            cold = capped(budget)[0]
        with rule_memo.scope(fresh=True):
            capped(10 ** 9)
            warm = capped(budget)[0]
        assert bare == cold == warm, budget
        found.add(frozenset(cold))
    assert len(found) > 1       # the budgets span capped and derived readings
