"""The final solve as tagged LPs (`tensor_engine.tagged_solve`): the shadow build is the solve's LP with each sign
gain's exact shift, every released coefficient renders alike at every vertex of its tags' box, and a premise whose
failure moves a coefficient stays charged."""
import itertools
import math
import statistics
from contextlib import contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
from types import MappingProxyType, SimpleNamespace

import pytest
import torch

from tensor_engine import (ADAM, SGD, Assignment, Chain, Gauge, Graph, MultiplierFree, derive_for, parameterization,
                           parameterize, premise_tags, primitives, rule_memo, solve, tagged_solve, torch_ops)
from tensor_engine.assumptions import TESTED_USE_NONCANCELLATION, Assumptions
from tensor_engine.calculus import Elementwise
from tensor_engine.claims.core import growing, shifted
from tensor_engine.exponents import ONE, Mono, Var, mono_max, without_axes
from tensor_engine.model_zoo import models as M
from tensor_engine.narrowing import Interval, TaggedLP, TaggedRow, release
from tensor_engine.objectives import MSE
from tensor_engine.parameterization import LR_FORM
from tensor_engine.premise_tags import TESTED, axis_pair
from tensor_engine.primitives import linear
from tensor_engine.rulelang import ONE_, UPDATE, X, Expr, Ref, Sub, Sum, semantics
from tensor_engine.rules import SIGN_PREMISES
from tests import bands

NO_DESIDERATA = Assumptions(desiderata=())
COHERENCE = SIGN_PREMISES[0]


def wide(depth: int, act: str = "relu", zero_first: bool = False, fixed_input: bool = False) -> Graph:
    """A dense width-sized input (fixed: an ``in`` one) -> ``depth`` hidden layers (width) -> a width-sized MSE
    output: no use with fan_in > fan_out, so no built share binds; with the input width-sized every sign use's fan-in
    grows, so each states the tested use's noncancellation its contract rests on."""
    g = Graph()
    n = g.dim("hidden", width=1)
    h = g.input("x", g.dim("in")) if fixed_input else g.input("x", n, encoding="dense")
    for i in range(depth):
        h = g.act(g.linear(h, n, f"W{i}", zero_init=zero_first and not i), act)
    g.loss(g.linear(h, n, "W_out"), MSE)
    return g


def frozen_first(act: str = "relu") -> Graph:
    """`wide` (1) with W0 frozen: W_out's input does not change, so its update gain acts on its tested input alone."""
    g = wide(1, act)
    g.freeze("W0")
    return g


def quantity_of(d, tag: str) -> tuple:
    """The key (`premise_tags.read`'s) of the quantity ``tag`` shifts: `§sign gain i` is the nominal key pass's i-th."""
    keys = tagged_solve._shadow(d.traced, d.traced.inputs[1], None)[0].keys
    return keys[int(tag.partition(tagged_solve.SPLIT)[0].removesuffix(TESTED).rsplit(" ", 1)[1])]


def form(kind: str, name: str) -> tuple:
    return ((Var(kind, name), Fraction(1)),)


def test_the_shadow_build_stripped_is_the_solve_and_carries_each_gain_on_its_own_tag():
    d = derive_for(wide(2), ADAM, NO_DESIDERATA)
    (axis,) = tagged_solve.tagged_lps(d)
    (lp,) = axis.lps
    assert len(lp.rows) == len(d.traced.rows) and axis.traced.mode == "order"
    shifted_vars = {lp.names[i] for row in lp.rows if row.shifts for i in row.form}
    assert {"mu[W1]", "mu[W_out]"} <= shifted_vars
    readings = {tag.partition(tagged_solve.SPLIT)[0].removesuffix(TESTED) for row in lp.rows for tag in row.shifts}
    assert readings == {f"{tagged_solve.FORMAL}sign gain {i}" for i in range(3)}


def test_a_reading_reaching_two_terms_shifts_each_on_a_tag_of_its_own():
    """W_out's one update gain reaches its action on x and its grown part's on dx, which fail independently (x aligned
    with the sign rows, dx not): each row (each term the reading reaches) gets a tag of its own. Regression: only the
    action on the tested input x has the contract, which the tested use's noncancellation bounds from below; nothing
    bounds the grown part's action on dx, so its copy has none, and W0's init_std, released before, keeps the solve."""
    d = derive_for(wide(1), ADAM, NO_DESIDERATA)
    (axis,) = tagged_solve.tagged_lps(d)
    (lp,) = axis.lps
    names, mu = list(lp.names), lp.names.index("mu[W_out]")
    on_x = next(row for row in lp.rows if row.form.get(mu) and row.form.get(names.index("F[relu(W0)]")))
    on_dx = next(row for row in lp.rows if row.form.get(mu) and row.form.get(names.index("Dshared[relu(W0)]")))
    assert on_x.shifts.keys() != on_dx.shifts.keys()
    (quantity,) = {quantity_of(d, tag) for tag in (*on_x.shifts, *on_dx.shifts)}       # one reading, two tags
    assert quantity[:2] == ("W_out", "sign gain")
    assert all(lp.contracts[tag] == Interval(Fraction(-1, 2), Fraction(0), ("tested-use noncancellation",))
               and tag.partition(tagged_solve.SPLIT)[0].endswith(TESTED) for tag in on_x.shifts)
    assert not on_dx.shifts.keys() & lp.contracts.keys()
    (note,) = rendered(d, ADAM)["W0"].verification["init_std"].value.narrowed
    assert note.startswith("whole solve: width: test B keeps") and note.endswith("which has no contract")


def test_only_the_marked_tested_use_gets_a_contract():
    """Regression: a gain gets its contract only where its rule marks it as acting on its tested input
    (`rulelang.OnTestedInput`), not wherever a sum also holds the update and an input. Planted: the grown part's action on
    dx summed with mu, x and its inverse (the same value), whose copy still has no contract."""
    on_dx = _update_refs(linear.DELTA, [])[1]
    acting = Sum(UPDATE, X)
    planted = Sum(Ref("updates"), UPDATE, X, Sub(ONE_, acting))
    evaluate = semantics._EVALUATORS[Ref]

    def ref(node, env):
        if node is on_dx and semantics.evaluate(acting, env):
            return semantics.evaluate(planted, env)
        return evaluate(node, env)
    semantics._EVALUATORS[Ref] = ref
    try:
        with shifted(lambda claim, inputs, terms: terms):
            d = derive_for(wide(1), ADAM, NO_DESIDERATA)
            (axis,) = tagged_solve.tagged_lps(d)
    finally:
        semantics._EVALUATORS[Ref] = evaluate
    (lp,) = axis.lps
    names, mu = list(lp.names), lp.names.index("mu[W_out]")
    on_dx = next(row for row in lp.rows if row.form.get(mu) and row.form.get(names.index("Dshared[relu(W0)]")))
    assert on_dx.shifts and not on_dx.shifts.keys() & lp.contracts.keys()


def test_a_shared_shift_certifies_what_independent_shifts_refuse():
    """Why one tag per term: y (maximised first) under x <= 1 + θ and y <= x - θ is 1 when the two rows share θ; with
    a θ each, y moves."""
    shared = TaggedLP(("x", "y"), (TaggedRow({0: Fraction(1)}, Fraction(1), {"§t": Fraction(1)}),
                                   TaggedRow({1: Fraction(1), 0: Fraction(-1)}, Fraction(0), {"§t": Fraction(-1)})),
                      (1, 0), {"§t": Interval(Fraction(-1, 2), Fraction(0))})
    split = replace(shared, rows=(shared.rows[0], replace(shared.rows[1], shifts={"§u": Fraction(-1)})),
                    contracts={**shared.contracts, "§u": shared.contracts["§t"]})
    y = ({1: Fraction(1)}, Fraction(0))
    assert release(shared, y).kept == frozenset() and release(split, y).kept == {"§t", "§u"}


def test_a_row_reading_a_gain_positively_shifts_its_bound_down_and_the_rederivation_agrees():
    """mu + gain + ... - D <= 0 is form . x <= -const: the gain's θ is -1 on the bound, so W_out's lr rises by the
    gain's fall at the contract's low end (-1/2 along width)."""
    d = derive_for(wide(1), ADAM, NO_DESIDERATA)
    (axis,) = tagged_solve.tagged_lps(d)
    (lp,) = axis.lps
    mu = lp.names.index("mu[W_out]")
    shifts = {shift for row in lp.rows if row.form.get(mu, 0) > 0 for shift in row.shifts.values()}
    tags = {tag for row in lp.rows if row.form.get(mu, 0) > 0 for tag in row.shifts if tag in lp.contracts}
    assert shifts == {-1} and {(lp.contracts[tag].lo, lp.contracts[tag].hi) for tag in tags} == {(Fraction(-1, 2), 0)}
    tag = min(tags)
    with shifted(vertex("lo")):
        moved = derive_for(wide(1), ADAM, NO_DESIDERATA)
    assert moved.params["W_out"].mu.get("width") - d.params["W_out"].mu.get("width") == -1 * lp.contracts[tag].lo


def test_a_gain_reaches_another_op_s_row_through_an_exact_form():
    """A zero-init W0's grown forward (its update gain) is tanh's exact input: the row tanh's rule emits carries W0's
    tag. Attributing a row to the rule call that emitted it (`solve.RowLog`) names tanh, which reads no gain: the
    planted fault the value-carried tags avoid."""
    d = derive_for(wide(1, "tanh", zero_first=True), ADAM, NO_DESIDERATA)
    traced = d.traced
    keys = tagged_solve._shadow(traced, traced.inputs[1], None)
    tags = {key: f"{tagged_solve.FORMAL}sign gain {i}" for i, key in enumerate(keys[0].keys)}
    rows = tagged_solve._shadow(traced, traced.inputs[1], tags)[1]
    gain = axis_pair(tags[next(key for key in tags if key[0] == "W0")])[0]
    index = next(i for i, (expr, why) in enumerate(rows) if why.startswith("input of act")
                 and gain in expr.const.axes)
    graph, a, known, zero, grown, structure = traced.inputs
    with solve.row_log(lambda op, direction, xs, dxs, p, ctx: SimpleNamespace(op=op, ctx=ctx)) as log:
        built = solve.build(graph, a, known, zero, grown, False, structure)
    attributed = log.builds[id(built.rows)][1][index][0]
    assert attributed.param is None and attributed.output.name == "tanh(W0)"


def test_a_shadow_that_is_not_the_solve_is_told_from_a_built_share():
    """Planted: a solve missing one row. Its shadow differs at nothing built and at the nominal shares alike, so the
    refusal names the mismatch, not a built share."""
    d = derive_for(wide(1), ADAM, NO_DESIDERATA)
    traced = replace(d.traced, rows=d.traced.rows[:-1], built=d.traced.built - 1, tagged=None, released={})
    assert tagged_solve._tagged(d, traced) == "the shadow build's rows or requests are not the solve's"


def test_an_untagged_gain_reading_refuses(monkeypatch):
    d = derive_for(wide(1), ADAM, NO_DESIDERATA)
    monkeypatch.setattr("tensor_engine.rules.premise_tags.read", lambda key, terms, failure: terms)
    assert tagged_solve._tagged(d, d.traced).endswith(
        " readings of ['sign_update_coherence'] but 0 through `premise_tags.read`")


def vertex(end: str):
    """Every whole sign gain at its contract's ``end`` ([fan_in / 2, fan_in]), backward readings included; a part
    shifted alike."""
    def shift(claim, inputs, terms):
        if claim.name != "sign_update_coherence":
            return terms
        target = inputs["fan_in"] * (Fraction(1, 2) if end == "lo" else 1)
        return [term + (target - mono_max(terms)) for term in terms]
    return shift


@contextmanager
def world(theta: dict[str, Fraction], backward: dict[str, str] | None = None):
    """The failure world shifting the whole sign gain read at each op by ``theta`` (along width) in forward and change
    readings; its backward readings nominal (the shadow's model, `premise_tags.STRUCTURAL`), or with ``backward`` at
    each op's given end ("lo" or "hi") of their own contract, as the physical failure moves them too. A `tagging` block
    names the rule call each reading is made in."""
    def shift(claim, inputs, terms):
        use = premise_tags._USE.get()
        if claim.name != "sign_update_coherence" or use is None:
            return terms
        if use[1] != premise_tags.STRUCTURAL:
            return [term + Mono.of(width=theta.get(use[0], 0)) for term in terms]
        if backward is None or use[0] not in backward:
            return terms
        target = inputs["fan_in"] * (Fraction(1, 2) if backward[use[0]] == "lo" else 1)
        return [term + (target - mono_max(terms)) for term in terms]
    with premise_tags.tagging(tagged_solve.CLAIMS), shifted(shift):
        yield


def mixed(sgd: str):
    """``sgd`` on SGD, every other parameter on Adam."""
    return Assignment([(lambda p, geometry: p.name == sgd, SGD, None), (lambda p, geometry: True, ADAM, None)], "mix")


def vertices(d) -> list[tuple[dict[str, Fraction], dict[str, str]]]:
    """Every vertex of the box the released tags' contracts span, by the op each tag's quantity is read at (one
    quantity per op here), with the end ("lo" or "hi") each op takes."""
    (axis,) = tagged_solve.tagged_lps(d)
    (lp,) = axis.lps
    ends = {quantity_of(d, tag)[0]: (c.lo, c.hi) for tag, c in lp.contracts.items()}
    assert len({quantity_of(d, tag) for tag in lp.contracts}) == len(ends)     # each op's tags: one reading's copies
    return [({op: ends[op][k] for op, k in zip(ends, corner)}, {op: ("lo", "hi")[k] for op, k in zip(ends, corner)})
            for corner in itertools.product((0, 1), repeat=len(ends))]


def rendered(d, optimizer) -> dict:
    return parameterize(d, optimizer, MultiplierFree())


def _update_refs(node, found: list) -> list:
    """The `Ref("updates")` nodes of a rule expression, in order: in `primitives.linear.DELTA` the update's action on
    x, then its grown part's on dx."""
    if isinstance(node, Ref) and node.name == "updates":
        found.append(node)
    for value in vars(node).values() if hasattr(node, "__dict__") else ():
        for child in value if isinstance(value, tuple | list) else (value,):
            if isinstance(child, Expr):
                _update_refs(child, found)
    return found


@contextmanager
def split_world(ends: dict[tuple[str, str], str]):
    """The failure world where one update gain fails apart at the two terms it reaches: at (op, "x") its action on x,
    at (op, "dx") its grown part's on dx, each at the given end ("lo" or "hi") of the gain's contract; a recorded rule
    call is not replayed meanwhile (`claims.core.shifted`)."""
    on_x, on_dx = _update_refs(linear.DELTA, [])[:2]
    evaluate = semantics._EVALUATORS[Ref]

    def ref(node, env):
        out = evaluate(node, env)
        use = "x" if node is on_x else "dx" if node is on_dx else None
        if (end := ends.get((env.op.output.name, use))) is None or not out:
            return out
        fan_in = linear.read_fans(env.op)[0]
        return [term + (fan_in * (Fraction(1, 2) if end == "lo" else 1) - mono_max(out)) for term in out]
    semantics._EVALUATORS[Ref] = ref
    try:
        with shifted(lambda claim, inputs, terms: terms):
            yield
    finally:
        semantics._EVALUATORS[Ref] = evaluate


def test_a_released_coefficient_renders_alike_at_every_box_vertex():
    """Each coefficient test B releases, rendered, is the same at every vertex of the readings' box, with the backward
    readings nominal (the shadow's model) and at the same ends (the physical failure), and wherever one gain fails
    apart at its two terms, on Adam and on a mixed SGD / Adam assignment; exactly the kept lrs the gains size move at
    one: W_out's on Adam, both with W_out on SGD (its lr reads its gradient's peak, which W0's gain moves)."""
    for graph, optimizer, kept in ((frozen_first, ADAM, {("W_out", "lr")}),
                                   (lambda: wide(1), mixed("W_out"), {("W0", "lr"), ("W_out", "lr")})):
        d = derive_for(graph(), optimizer, NO_DESIDERATA)
        rules = rendered(d, optimizer)
        released = [(name, c) for name, rule in rules.items() for c, v in rule.verification.items()
                    if v.value.narrowed[:1] == ("released by test B on width",)]
        assert released, (graph, optimizer)
        moved = set()

        def check(at, where):
            found = rendered(at, optimizer)
            assert all(getattr(found[name], c) == getattr(rules[name], c) for name, c in released), (graph, where)
            moved.update((name, c) for name in rules for c in ("init_std", "lr")
                         if getattr(found[name], c) != getattr(rules[name], c))
        for theta, ends in vertices(d):
            for backward in (None, ends):
                with world(theta, backward):
                    check(derive_for(graph(), optimizer, NO_DESIDERATA), (theta, backward))
        for op in (op for op in d.params if op.startswith("W")):
            for ends in itertools.product(("lo", "hi"), repeat=2):
                with split_world({(op, "x"): ends[0], (op, "dx"): ends[1]}):
                    check(derive_for(graph(), optimizer, NO_DESIDERATA), (op, ends))
        assert moved == kept, (graph, moved)


def test_an_sgd_lr_sized_by_its_gradient_keeps_the_solve():
    """SGD's lr is mu minus its gradient's peak, which the backward pass reads off the downstream sign gains: like every
    lr it has no form, so it keeps every LP premise, and the low end of W_out's gain moves it."""
    for depth, sgd in ((1, "W0"), (2, "W1")):
        d = derive_for(wide(depth), mixed(sgd), NO_DESIDERATA)
        rule = rendered(d, mixed(sgd))[sgd]
        assert rule.verification["lr"].value.narrowed == ("whole solve: " + LR_FORM,)
        assert COHERENCE in rule.verification["lr"].value.stated
        with world({"W_out": Fraction(-1, 2)}):
            low = derive_for(wide(depth), mixed(sgd), NO_DESIDERATA)
        assert rendered(low, mixed(sgd))[sgd].lr != rule.lr, depth


def test_the_value_part_drops_only_released_premises_and_says_why():
    d = derive_for(frozen_first(), ADAM, NO_DESIDERATA)
    rules = parameterize(d, ADAM, MultiplierFree())
    w0, out = rules["W0"].verification, rules["W_out"].verification
    assert COHERENCE not in w0["init_std"].value.stated and w0["init_std"].value.narrowed == (
        "released by test B on width",)
    assert COHERENCE in w0["init_std"].exists.stated and w0["init_std"].level == out["lr"].level
    assert COHERENCE in out["lr"].value.stated and out["lr"].value.narrowed == ("whole solve: " + LR_FORM,)
    assert out["eps"].value.narrowed[0].startswith("whole solve: its rendering reads")


def test_the_zoo_mlp_is_refused_with_its_reason():
    """A readout reads a built share, which another solve derived: nothing released, and the reason recorded."""
    d = derive_for(M.mlp(), ADAM)
    reason = ("whole solve: the rows with nothing built through a weight's transpose are not the solve's: they read a "
              "built share (`Assumptions.propagation`), which another solve derived")
    assert tagged_solve.released(d, form("sigma", "W_h1")) == (frozenset(), reason)
    assert parameterize(d, ADAM, MultiplierFree())["W_h1"].verification["init_std"].value.narrowed == (reason,)


WIDTHS, ROWS, SEEDS = (256, 4096), 32, 16


def slopes(planted: bool) -> list[float]:
    """Per seed, the RMS gain exponent of one Adam step's action on its tested input x between the two `WIDTHS`, through
    `torch.optim.Adam` and `torch_ops.linear`: G = c x^T + R per row (R standard normal); c = 1 keeps mu fixed,
    c = n^-1/2 (``planted``) makes mu ~ n^-1/2, where the coherence fails."""
    found = []
    for seed in range(SEEDS):
        gen = torch.Generator().manual_seed(seed)
        logs = []
        for n in WIDTHS:
            x = torch.randn(n, generator=gen, dtype=torch.float64)
            w = torch.zeros(ROWS, n, dtype=torch.float64, requires_grad=True)
            w.grad = (n ** -0.5 if planted else 1.0) * x.expand(ROWS, n) + torch.randn(
                ROWS, n, generator=gen, dtype=torch.float64)
            torch.optim.Adam([w], lr=1.0, eps=1e-30).step()
            logs.append(0.5 * math.log(torch_ops.linear(x, w.detach(), 1, 1).square().mean().item()))
        found.append((logs[1] - logs[0]) / math.log(WIDTHS[1] / WIDTHS[0]))
    return found


def expected(planted: bool) -> float:
    """The slope of claims.SIGN_UPDATE_COHERENCE's E y^2 = n^2 mu^2 + n (1 - mu^2), mu^2 = (2/pi) c^2 / (c^2 + 1):
    the gain's exponent (x's RMS is 1) between the `WIDTHS`."""
    def square(n):
        c2 = 1 / n if planted else 1.0
        mu2 = 2 / math.pi * c2 / (c2 + 1)
        return n * n * mu2 + n * (1 - mu2)
    return 0.5 * math.log(square(WIDTHS[1]) / square(WIDTHS[0])) / math.log(WIDTHS[1] / WIDTHS[0])


def test_negative_control_a_failing_coherence_moves_the_gain_and_the_lr_stays_charged():
    """Executed: the planted law drops the action's gain exponent from about 1 to about 1/2, its contract's low end
    (each the claim's exact slope within its band), so W_out's lr, set by that gain, must stay charged, and the
    re-derivation there moves it by the 1/2 the gain fell."""
    for planted in (False, True):
        found = slopes(planted)
        assert abs(statistics.fmean(found) - expected(planted)) <= bands.mean(found, tests=2), (planted, found)
    assert round(expected(False) - expected(True), 2) == 0.5      # the contract's low end: half the fan-in
    d = derive_for(frozen_first(), ADAM, NO_DESIDERATA)
    kept, why = tagged_solve.released(d, form("mu", "W_out"))
    assert kept == frozenset() and why.startswith("whole solve: test B keeps")
    with shifted(vertex("lo")):
        low = derive_for(frozen_first(), ADAM, NO_DESIDERATA)
    assert low.params["W_out"].mu.get("width") - d.params["W_out"].mu.get("width") == Fraction(1, 2)


def test_the_order_and_desiderata_lps_must_both_release_and_render_alike():
    """The two-LP path no release model reaches yet (an enforced desiderata solve: `solve._solve_rows`' modes): x and
    y on rows x <= 1, y <= 1 + §t (§t in [-1/2, 0]); the desiderata LP adds a union {x <= 1} or {x <= 0}, which keeps
    x = 1, or a single {x <= 0}, which moves it. x is released only where both LPs render it alike; y never."""
    x, y = Var("sigma", "a"), Var("mu", "a")
    rows = (TaggedRow({0: Fraction(1)}, Fraction(1)), TaggedRow({1: Fraction(1)}, Fraction(1), {"§t": Fraction(1)}))
    contracts = {"§t": Interval(Fraction(-1, 2), Fraction(0))}

    def lps(*branches):
        order = TaggedLP(("x", "y"), rows, (0, 1), contracts)
        return order, replace(order, disjunctions=(tuple((TaggedRow({0: Fraction(1)}, b),) for b in branches),))

    def released(found, renderer):
        axis = tagged_solve.AxisLPs(solve.TracedAxis("width", {}, frozenset(), "enforced", {x: 1, y: 1}), found,
                                    {x: 0, y: 1}, frozenset(SIGN_PREMISES))
        return tagged_solve._released(SimpleNamespace(stated=(), param_stated={}), [axis], renderer)
    assert released(lps(Fraction(1), Fraction(0)), form("sigma", "a")) == (
        frozenset(SIGN_PREMISES), "released by test B on width")
    assert released(lps(Fraction(1), Fraction(0)), form("mu", "a"))[1].startswith("whole solve: test B keeps §t")
    assert released(lps(Fraction(0)), form("sigma", "a")) == (
        frozenset(), "whole solve: width: the tagged LP's optimum is not the solve's")
    order, single = lps(Fraction(0))
    axis = solve.TracedAxis("width", {}, frozenset(), "enforced", {x: 0, y: 1})
    assert tagged_solve._released(SimpleNamespace(stated=(), param_stated={}), [tagged_solve.AxisLPs(
        axis, (order, single), {x: 0, y: 1}, frozenset(SIGN_PREMISES))], form("sigma", "a")) == (
        frozenset(), "whole solve: width: the order's and the desiderata's optima render it differently (0, 1), and "
                     "a failure world may take either")


def test_a_release_resting_on_an_unstated_given_premise_refuses():
    """A released tag's contract given a premise (`Interval.given`) keeps it: the derivation must state it."""
    x, y = Var("sigma", "a"), Var("mu", "a")
    lp = TaggedLP(("x", "y"), (TaggedRow({0: Fraction(1)}, Fraction(1)),
                               TaggedRow({1: Fraction(1)}, Fraction(1), {"§t": Fraction(1)})), (0, 1),
                  {"§t": Interval(Fraction(-1, 2), Fraction(0), ("G",))})
    axis = tagged_solve.AxisLPs(solve.TracedAxis("width", {}, frozenset(), "order", {x: 1, y: 1}), (lp,), {x: 0, y: 1},
                                frozenset(SIGN_PREMISES))
    stated = SimpleNamespace(name="G")
    assert tagged_solve._released(SimpleNamespace(stated=(), param_stated={}), [axis], form("sigma", "a")) == (
        frozenset(), "whole solve: the release rests on G, which the derivation does not state")
    assert tagged_solve._released(SimpleNamespace(stated=(stated,), param_stated={}), [axis], form("sigma", "a")) == (
        frozenset(SIGN_PREMISES), "released by test B on width")


def test_a_copy_stating_less_is_not_served_its_original_s_release():
    """Regression: copies of a derivation share its traced solve (`solve.eps_sized_for`), whose release cache is keyed
    by form and the statements the release is checked against: one no longer stating the given premise refuses."""
    d = derive_for(frozen_first(), ADAM, NO_DESIDERATA)
    assert tagged_solve.released(d, form("sigma", "W0")) == (frozenset(SIGN_PREMISES), "released by test B on width")

    def kept(items):
        return tuple(s for s in items if s.name != TESTED_USE_NONCANCELLATION.name)
    bare = replace(d, stated=kept(d.stated), param_stated={name: kept(s) for name, s in d.param_stated.items()})
    assert bare.traced is d.traced and tagged_solve.released(bare, form("sigma", "W0")) == (
        frozenset(), "whole solve: the release rests on tested-use noncancellation, which the derivation does not state")


def test_the_falsifiers_refuse_only_what_test_b_keeps():
    """`tagged_solve`'s refusal before test B (a contract end's world moving the value or a prefix stage) names a tag
    `narrowing.release` keeps."""
    d = derive_for(frozen_first(), ADAM, NO_DESIDERATA)
    (axis,) = tagged_solve.tagged_lps(d)
    (lp,) = axis.lps
    fast = 0
    for name in d.params:
        for kind in ("sigma", "mu"):
            _, why = tagged_solve.released(d, form(kind, name))
            if why.endswith("(its contract's end moves the value or a prefix stage)"):
                fast += 1
                tag = why.removeprefix("whole solve: test B keeps ").split(" (")[0]
                assert tag in release(lp, ({axis.index[Var(kind, name)]: Fraction(1)}, Fraction(0))).kept
    assert fast


def test_no_memoised_rule_call_crosses_a_premise_tagging():
    """A computation `rule_memo.once` (the stream fixed points' `OnceMemo` alike) recorded outside a premise tagging is
    run anew inside one, and one run inside is not recorded (`rule_memo._live`): no reading is replayed past the
    tags."""
    runs = []

    def compute():
        runs.append(premise_tags.active())
        return len(runs)
    with rule_memo.scope(fresh=True):
        key = ("a computation",)
        assert rule_memo.once(key, None, compute) == 1 and rule_memo.once(key, None, compute) == 1     # replayed
        with premise_tags.tagging(tagged_solve.CLAIMS):
            assert rule_memo.once(key, None, compute) == 2 and rule_memo.once(("inside",), None, compute) == 3
        assert rule_memo.once(("inside",), None, compute) == 4
    assert runs == [False, True, True, False]


def test_a_fixed_fan_in_sign_use_bounds_nothing_it_does_not_state():
    """Regression: W0 reads a fixed input, so its use states no tested-use noncancellation, on which the sign gain's
    contract rests (two weighted sign terms may cancel to a residual falling with width). Its reading has no contract,
    so test B keeps W0's mu: the gain falling by 1/2 along width moves its lr."""
    d = derive_for(wide(1, fixed_input=True), ADAM, NO_DESIDERATA)
    rules = rendered(d, ADAM)
    kept, note = tagged_solve.released(d, form("mu", "W0"))
    assert not kept and note.startswith("whole solve: width: test B keeps §sign gain 0") and note.endswith("which has no contract")
    with world({"W0": Fraction(-1, 2)}):
        low = derive_for(wide(1, fixed_input=True), ADAM, NO_DESIDERATA)
    assert rendered(low, ADAM)["W0"].lr != rules["W0"].lr


def test_a_contract_rests_on_the_noncancellation_its_own_use_states(monkeypatch):
    """Regression: W_out's gain contract rests on the tested-use noncancellation stated at W_out; with it stated at W0
    alone (planted), the derivation states it but W_out's reading has no contract, and the releases go."""
    released = {name for name, rule in rendered(derive_for(frozen_first(), ADAM, NO_DESIDERATA), ADAM).items()
                if rule.verification["init_std"].value.narrowed == ("released by test B on width",)}
    assert released == {"W0", "W_out"}
    own = linear.Linear.own_stated

    def planted(self, op, assumptions=None):
        found = own(self, op, assumptions)
        return tuple(s for s in found if op.output.name != "W_out" or s.name != TESTED_USE_NONCANCELLATION.name)
    monkeypatch.setattr(linear.Linear, "own_stated", planted)
    d = derive_for(frozen_first(), ADAM, NO_DESIDERATA)
    assert TESTED_USE_NONCANCELLATION in d.stated
    for name in released:
        (note,) = rendered(d, ADAM)[name].verification["init_std"].value.narrowed
        assert note.startswith("whole solve: width: test B keeps §sign gain") and note.endswith("no contract"), note


def test_each_gain_reading_s_prerequisite_is_what_its_own_use_states():
    """Wherever a rule reads an update gain (`rulelang` `UpdateGains`: linear, depth_read), the op it is read at states
    the contract's given premises exactly where the reading's fan-in grows: a fixed one (an `in` input, an embedding)
    states none, so its contract is never in force."""
    from tests.test_attnres_residual_reading import _derived
    read = premise_tags.read
    for d, fixed in ((derive_for(wide(2), ADAM, NO_DESIDERATA), set()), (derive_for(frozen_first(), ADAM), set()),
                     (_derived(True), {"embed.weight"}), (derive_for(wide(1, fixed_input=True), ADAM), {"W0"})):
        found = []

        def recorded(key, terms, failure):
            if failure.given and (use := premise_tags._USE.get())[1] != premise_tags.STRUCTURAL:     # tagged ones
                found.append((use[0], key[1], failure.given))
            return read(key, terms, failure)
        graph, a = d.traced.inputs[:2]
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(premise_tags, "read", recorded)
            tagged_solve._shadow(d.traced, a, None)       # the key pass, whatever `tagged_lps` refuses before it
        stated = {op.output.name: {s.name for s in primitives.of(op).stated(op, a)} for op in graph.ops}
        assert found and all((set(given) <= stated[op]) == growing(fan_in) for op, fan_in, given in found), found
        assert {op for op, fan_in, _ in found if not growing(fan_in)} == fixed, found


def at_low_end() -> Fraction:
    """mu[W_out]'s width exponent on `frozen_first` in the failure world at the low end of W_out's gain."""
    with world({"W_out": Fraction(-1, 2)}):
        return derive_for(frozen_first(), ADAM, NO_DESIDERATA).params["W_out"].mu.get("width")


def jumps(r, target: Fraction) -> Mono:
    """n where W_out's mu, its formal axes dropped, has width exponent ``target``, else 1: constant under every probe
    and +-1 move, not affine."""
    hit = r.param.name == "W_out" and r.mu is not None and without_axes(r.mu, tagged_solve.FORMAL).get("width") == target
    return Mono.of(width=1) if hit else ONE


class Jumping(MultiplierFree):
    def __init__(self, target: Fraction):
        self.target = target

    def multiplier(self, r):
        return jumps(r, self.target)


class Forged:
    """`jumps`, carrying the probed MultiplierFree multiplier as its ``__func__``."""

    def __init__(self, target: Fraction):
        self.target, self.__func__ = target, parameterization.PROBED_MULTIPLIERS[MultiplierFree]

    def __call__(self, r):
        return jumps(r, self.target)


class EqualToMultiplierFree(type):
    """A metaclass whose classes compare and hash equal to MultiplierFree."""

    def __eq__(cls, other):
        return other is MultiplierFree or type.__eq__(cls, other)

    def __hash__(cls):
        return hash(MultiplierFree)


class Spoofed(Gauge, metaclass=EqualToMultiplierFree):
    name, unit = "spoofed", False

    def __init__(self, target: Fraction):
        self.multiplier = Forged(target)


def test_a_gauge_without_a_form_known_by_construction_keeps_the_solve():
    """Regression: a gauge that is not the library's has no form known by construction, so it keeps every premise:
    probes cannot establish one (each renders `jumps`, constant under every probe), and W_out's gain at its low end
    moves it. Planted: a subclass, a MultiplierFree instance whose multiplier is overridden by a callable copying the
    probed function as ``__func__``, a class comparing equal to MultiplierFree, and a duck-typed gauge with no name."""
    target = at_low_end()
    forged = MultiplierFree()
    forged.multiplier = Forged(target)
    d = derive_for(frozen_first(), ADAM, NO_DESIDERATA)
    assert d.params["W_out"].mu.get("width") != target
    with world({"W_out": Fraction(-1, 2)}):
        low = derive_for(frozen_first(), ADAM, NO_DESIDERATA)
    for gauge in (Jumping(target), forged, Spoofed(target),
                  SimpleNamespace(unit=False, multiplier=lambda r: jumps(r, target))):
        rule = parameterize(d, ADAM, gauge)["W_out"]
        for c in ("multiplier", "init_std"):
            assert rule.verification[c].value.narrowed == (
                "whole solve: the gauge's multiplier is not a library gauge's, so it has no form known by "
                "construction",), (gauge, c)
            assert COHERENCE in rule.verification[c].value.stated
        assert parameterize(low, ADAM, gauge)["W_out"].multiplier != rule.multiplier


def self_deleting(target: Fraction) -> MultiplierFree:
    """A MultiplierFree whose instance override renders `jumps` and deletes itself once it has rendered W_out: from
    then on the gauge is the library's again."""
    gauge = MultiplierFree()

    def multiplier(r):
        if r.param.name == "W_out":
            del gauge.multiplier
        return jumps(r, target)
    gauge.multiplier = multiplier
    return gauge


def test_a_gauge_override_gone_after_rendering_keeps_the_solve():
    """Regression: the forms are confirmed with the gauge the coefficients were rendered by, decided once: an override
    that renders W_out's multiplier and then deletes itself leaves a library gauge behind, whose probed form would
    release init_std's sign premises, though the override's multiplier moves in W_out's low-end world."""
    target = at_low_end()
    d = derive_for(frozen_first(), ADAM, NO_DESIDERATA)
    rule = parameterize(d, ADAM, self_deleting(target))["W_out"]
    for c in ("multiplier", "init_std"):
        value = rule.verification[c].value
        assert value.narrowed[:1] and value.narrowed[0].startswith("whole solve: "), (c, value.narrowed)
        assert COHERENCE in value.stated, c
    with world({"W_out": Fraction(-1, 2)}):
        low = derive_for(frozen_first(), ADAM, NO_DESIDERATA)
    assert parameterize(low, ADAM, self_deleting(target))["W_out"].multiplier != rule.multiplier


@dataclass(frozen=True)
class JumpAdam(Elementwise):
    """Adam's entry, but n where the stored gradient's width exponent (formal axes dropped) is ``target``."""
    contract_key = "jump adam@1"
    target: Fraction = Fraction(0)

    def entry(self, g, fi, fo):
        hit = without_axes(g, tagged_solve.FORMAL).get("width") == self.target
        return Mono.of(width=1) if hit else super().entry(g, fi, fo)


def test_an_lr_has_no_form_and_keeps_the_solve():
    """Regression: an lr runs its transform's code, whose form is not known by construction (here a user transform's
    entry, `JumpAdam`, constant under every probe), so every lr keeps the whole solve; it jumps where W_out's gain is
    at its low end."""
    with world({"W_out": Fraction(-1, 2)}):
        low_grad = derive_for(wide(1), ADAM, NO_DESIDERATA).params["W0"].grad.get("width")
    jump = Chain(JumpAdam(target=low_grad), "jump adam")
    rule = rendered(derive_for(wide(1), jump, NO_DESIDERATA), jump)["W0"]
    assert rule.verification["lr"].value.narrowed == ("whole solve: " + LR_FORM,)
    assert set(rule.verification["lr"].exists.stated) <= set(rule.verification["lr"].value.stated)
    with world({"W_out": Fraction(-1, 2)}):
        low = derive_for(wide(1), jump, NO_DESIDERATA)
    assert rendered(low, jump)["W0"].lr != rule.lr


def test_a_known_form_the_probes_contradict_keeps_the_solve(monkeypatch):
    """The probes confirm a form known by construction, never establish it: a wrong declaration keeps the solve."""
    d = derive_for(frozen_first(), ADAM, NO_DESIDERATA)
    assert rendered(d, ADAM)["W0"].verification["init_std"].value.narrowed == ("released by test B on width",)
    monkeypatch.setattr(parameterization, "PROBED_FORMS",
                        MappingProxyType({**parameterization.PROBED_FORMS, MultiplierFree: (("mu", Fraction(1)),)}))
    d = derive_for(frozen_first(), ADAM, NO_DESIDERATA)
    (note,) = rendered(d, ADAM)["W0"].verification["init_std"].value.narrowed
    assert note.startswith("whole solve: its probed form") and " is not its form by construction " in note, note


def test_a_release_frees_only_what_every_reading_names():
    """The premises released are those every tagged reading's failure names (`premise_tags.Failure.premises`)."""
    x = Var("sigma", "a")
    lp = TaggedLP(("x",), (TaggedRow({0: Fraction(1)}, Fraction(1)),), (0,))

    def axis(name, premises):
        return tagged_solve.AxisLPs(solve.TracedAxis(name, {}, frozenset(), "order", {x: 1}), (lp,), {x: 0},
                                    frozenset(premises))
    d = SimpleNamespace(stated=(), param_stated={})
    assert tagged_solve._released(d, [axis("width", "AB"), axis("depth", "B")], form("sigma", "a")) == (
        frozenset("B"), "released by test B on width, depth")
