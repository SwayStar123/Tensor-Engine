"""The shared rank reading (`calculus.read_rank`) of every transform with ``rank="auto"``: r = min(R, b_in, b_out) at
the declared base counts, the regime of the smallest term there, and the crossover where another term takes over,
carried by the derivation at the use's change row with its premise stated. Expected values come from the declared
counts through a two-term oracle (`_expected`), independent of the engine's walk."""
import json
import math
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import Mono, derive_for, parameterize, primitives
from tensor_engine.claims import FLAT_UPDATE_ACTION
from tensor_engine.assumptions import BALANCED_EXPOSURE
from tensor_engine.calculus import (ADAM, LAG_LIFT, RANK_READING, Assignment, Chain, Elementwise, Grafted, Kronecker,
                                    Orthogonal, Rotated, Sphere, Wrapper, _outer_products, lag_count, read_rank)
from tensor_engine.crossover import UNIT_CROSSOVER_CONSTANT, crossovers
from tensor_engine.dual import Dual
from tensor_engine.exponents import ONE
from tensor_engine.graph import Graph
from tensor_engine.param_geometry import ParamGeometry, is_matrix, is_vector, param_geometry, routed_share
from tensor_engine.rules_data import export_rules, load_rules
from tensor_engine.update_norms import Balanced, PostSecondMoment, SignOrthogonal, UnitRMS

FAN = 64            # the hidden matrix W's base fans
FEW, MANY = 16, 256     # R below and above them


def _graph(base_uses: int | None, uses=Mono.of(batch=1)):
    """Dense input (8) -> W_in -> W (FAN x FAN, width) -> head (8); every use counted ``base_uses`` at the base,
    growing like ``uses``."""
    g = Graph(uses=uses)
    d_in, d, out = g.dim("in", base_size=8), g.dim("d", width=1, base_size=FAN), g.dim("out", base_size=8)
    h = g.act(g.linear(g.input("x", d_in, encoding="dense"), d, "W_in", base_uses=base_uses), "relu", name="h0")
    h = g.act(g.linear(h, d, "W", base_uses=base_uses), "relu", name="h1")
    g.loss(g.linear(h, out, "head", base_uses=base_uses))
    return g


def _muon_lift(uses):
    """Muon's lag lift at ``uses`` directions per lag: its quintic of its filter (`lag_count`, checked against
    execution in tests/test_lag_count.py)."""
    return lag_count(Orthogonal(), uses)


def _two_terms(r, e_r, fan, e_fan, derived):
    """[(holds, ratio)] bounding where the exponent ``derived`` holds along an axis, r = min(R, fan) of two terms."""
    (b0, e0), (b1, e1) = sorted([(r, e_r), (fan, e_fan)], key=lambda t: (t[0], t[1]))
    if e1 >= e0:
        return [] if derived == e0 else [("below", 1.0)]
    meet = (b1 / b0) ** (1 / float(e0 - e1))
    return [("below", meet)] if derived == e0 else [("above", meet)] if derived == e1 else [("below", 1.0)]


def _expected(geometry, lift=None):
    """(rank, {(axis, holds, ratio)}, {(axis, holds): constant}) of W's r = min(R, fan) (its two fans equal): R's regime
    where R is smaller at the base, else "full", with the derived exponent per axis the regime's min with the fan's.
    Past step one R is ``lift`` R along axes R does not grow on (undetermined, None, along its own): per axis and side
    the more conservative of the two terms' bounds holds, its constant the lift."""
    r, fan = geometry.base_uses, geometry.base_fan_out
    assert geometry.base_read_fan_in == fan and geometry.read_fan_in == geometry.fan_out
    crossings, constants = set(), {}
    for axis in sorted(geometry.uses.axes | geometry.fan_out.axes):
        e_r, e_fan = geometry.uses.get(axis), geometry.fan_out.get(axis)
        derived = e_fan if r > fan else min(e_r, e_fan)
        lifted = lift if e_r == 0 else None
        bounds = _two_terms(r, e_r, fan, e_fan, derived)
        if lifted is not None:
            bounds += _two_terms(lifted * r, e_r, fan, e_fan, derived)
        for holds, pick in (("above", max), ("below", min)):
            if found := [ratio for h, ratio in bounds if h == holds]:
                crossings.add((axis, holds, pick(found)))
                constants[axis, holds] = lifted
    rank = "full" if r > fan else "one" if geometry.uses == ONE else geometry.uses
    return rank, crossings, constants


def _read(geometry, lifted_by=Orthogonal()):
    return read_rank(geometry, lifted_by)


def _rank_crossovers(d, tensor="W"):
    return {(c.axis, c.holds, c.crossover) for c in d.crossovers.get(("delta", tensor), ())
            if c.claim == RANK_READING.name and c.tensor == tensor}


def _resolved_rank(transform):
    if isinstance(transform, Grafted):
        return transform.direction.rank
    return transform.inner.rank if isinstance(transform, Wrapper) else transform.rank


# each with whether its outermost step declares Muon's per-lag response (`Transform.lag_response`): Muon, Dual's spectral
# step and UnitRMS by shape do; Shampoo's rests on the group's betas, SOAP, Sinkhorn, a graft and a post-moment do not
TRANSFORMS = [(Orthogonal(rank="auto"), True), (Dual(rank="auto"), True), (Kronecker(rank="auto"), False),
              (Rotated(rank="auto"), False), (Balanced(rank="auto"), False),
              (Grafted(Elementwise(damped=False), Kronecker(rank="auto")), False),
              (Grafted(Orthogonal(rank="auto"), Orthogonal(rank="auto")), False),
              (UnitRMS(Orthogonal(rank="auto")), True), (UnitRMS(Orthogonal(rank="auto"), by="actual"), False),
              (PostSecondMoment(Orthogonal(rank="auto"), block="rows"), False)]


@pytest.mark.parametrize("base_uses", [FEW, MANY])
@pytest.mark.parametrize("transform,lifts", TRANSFORMS, ids=lambda t: getattr(t, "name", str(t)))
def test_every_rank_reading_transform_reads_the_shared_rank_and_its_crossover(transform, lifts, base_uses):
    graph = _graph(base_uses)
    geometry = param_geometry(graph)["W"]
    lift = _muon_lift(base_uses) if lifts else None
    rank, crossings, constants = _expected(geometry, lift)
    step_one = {(a, h) for a, h, _ in _expected(geometry)[1]}
    assert step_one                         # each side has one: along batch (R below) or width (R above)
    optimizer = Chain(transform)
    reading = optimizer.rank_reading(graph.params["W"], geometry)
    assert reading.rank == rank == _resolved_rank(transform.resolved(geometry))
    assert reading.crossings == _read(geometry, transform).crossings
    assert (reading.lift("width") is None) == (not lifts) and reading.lift("batch") is None     # R grows on batch
    d = derive_for(graph, optimizer)
    found = _rank_crossovers(d)
    assert {(a, h) for a, h, _ in found} == {(a, h) for a, h, _ in crossings}
    for axis, holds, ratio in crossings:
        assert next(c for a, h, c in found if (a, h) == (axis, holds)) == pytest.approx(ratio, rel=1e-12)
    assert {RANK_READING, LAG_LIFT} <= set(d.stated) and {RANK_READING, LAG_LIFT} <= set(d.param_stated["W"])
    rank_crossovers = [c for c in d.crossovers[("delta", "W")] if c.claim == RANK_READING.name]
    assert all(RANK_READING in c.stated for c in rank_crossovers)
    for c in rank_crossovers:       # R is a term of each: the constant is the lift, None (read at 1) where undetermined
        assert c.constant == pytest.approx(constants[c.axis, c.holds]) if constants[c.axis, c.holds] else (
            c.constant is None)
        assert (UNIT_CROSSOVER_CONSTANT in c.stated) == (c.constant is None)
    if lifts and base_uses == FEW:      # 16 R below the fan, L R above it: the lift adds the width crossing
        assert ("width", "above") in {(a, h) for a, h, _ in crossings} - step_one


@pytest.mark.parametrize("base_uses", [FEW, MANY])
def test_a_rank_crossovers_ratio_bounds_the_side_its_exponent_holds_on(base_uses):
    """A min's exponent is exact on its stretch: an "above" crossing's minimum ratio is the crossing itself (0 for a
    tolerance past the exponents' gap), a "below" one bounds the ratio from above only."""
    d = derive_for(_graph(base_uses), Chain(Orthogonal(rank="auto")))
    found = [c for c in d.crossovers[("delta", "W")] if c.claim == RANK_READING.name]
    expected = _expected(param_geometry(_graph(base_uses))["W"], _muon_lift(base_uses))[1]
    assert {c.holds for c in found} == {h for _, h, _ in expected}
    for c in found:
        gap = abs(float(c.leading - c.dropped))
        if c.holds == "above":
            assert c.leading < c.dropped and c.min_ratio(gap / 2) == c.crossover > 1 and c.max_ratio() == math.inf
            assert c.crossed_by(c.crossover / 2, c.crossover) and not c.crossed_by(c.crossover, 2 * c.crossover)
            assert not replace(c, kind="identity").crossed_by(c.crossover / 2, c.crossover)
            with pytest.raises(ValueError, match="dropped exponent exceeds the leading one"):
                replace(c, kind="identity").min_ratio(gap / 2)
        else:
            assert c.leading > c.dropped and c.min_ratio(gap / 2) == 0.0 and c.max_ratio() == c.crossover > 1
            assert c.crossed_by(1, 2 * c.crossover) and not c.crossed_by(1, c.crossover)
        assert c.min_ratio(gap) == 0.0


def test_an_entrywise_post_moment_checks_its_inner_rank_once_it_is_read():
    """PostSecondMoment's default (entrywise) block refuses a rank-capped flat inner: an "auto" inner constructs, and is
    checked at each parameter's reading (rank one and full derive; a growing R, flat and capped, is refused)."""
    transform = PostSecondMoment(Orthogonal(rank="auto"))
    for graph in (_graph(FEW, ONE), _graph(MANY)):
        geometry = param_geometry(graph)["W"]
        rank, crossings, _ = _expected(geometry)        # the post-moment declares no lift
        assert transform.resolved(geometry).inner.rank == rank
        assert _rank_crossovers(derive_for(graph, Chain(transform))) == crossings
    capped = param_geometry(_graph(FEW))["W"]
    assert _read(capped).rank == capped.uses != ONE
    with pytest.raises(ValueError, match=f"rank cap {capped.uses}: an entrywise division .* not derived"):
        derive_for(_graph(FEW), Chain(transform))


@pytest.mark.parametrize("transform", [t for t, _ in TRANSFORMS], ids=lambda t: t.name)
def test_auto_refuses_unknown_base_counts(transform):
    graph = _graph(None)
    with pytest.raises(ValueError, match="parameter W_in: rank 'auto': unknown base uses per step"):
        derive_for(graph, Chain(transform))


@pytest.mark.parametrize("transform", [Kronecker, Rotated])
def test_auto_refuses_blocks(transform):
    """A block's rank is min(R, b_in, b_out) over the block's fans, which carry no base size to read it at."""
    block = (Mono.of(width=1), ONE)
    with pytest.raises(ValueError, match="rank 'auto' with block .*no base size"):
        transform(rank="auto", block=block)
    assert transform(rank="one", block=block).rank == "one"


@pytest.mark.parametrize("optimizer", [
    Assignment([(is_vector, ADAM, None), (is_matrix, Chain(Orthogonal(rank="auto")), None)], "assigned"),
    Sphere(Chain(Orthogonal(rank="auto")))], ids=lambda o: o.name)
def test_assignments_delegate_the_reading_to_each_parameters_optimizer(optimizer):
    graph = _graph(MANY)
    geometry = param_geometry(graph)
    expected = _read(geometry["W"], Orthogonal(rank="auto"))
    assert optimizer.rank_reading(graph.params["W"], geometry["W"]) == expected
    assert _rank_crossovers(derive_for(graph, optimizer)) == _expected(geometry["W"], _muon_lift(MANY))[1]


def _geometry(fan_in, fan_out, uses, bases):
    """A hand-built geometry: scales and base counts (fan_in, fan_out, uses)."""
    return ParamGeometry(fan_in, fan_out, uses=uses, base_fan_in=bases[0], base_fan_out=bases[1], base_uses=bases[2])


def test_ties_at_the_base_read_the_term_smallest_along_every_axis():
    """Tied at the base, the term of smallest exponent reads (R first): a fixed R ties the fans and reads "one", with no
    crossing; an R growing as the fans reads its Mono."""
    n = Mono.of(width=1)
    fixed = _read(_geometry(n, n, ONE, (FAN, FAN, FAN)))
    assert (fixed.rank, fixed.base, fixed.crossings) == ("one", FAN, ())
    grown = _read(_geometry(n, n, n, (FAN, FAN, FAN)))
    assert (grown.rank, grown.crossings) == (n, ())


def test_ties_smallest_along_different_axes_are_refused():
    """R growing along batch and the fans along width, equal at the base: R is the smaller along width, a fan along
    batch, and on a joint ray neither regime holds."""
    with pytest.raises(ValueError, match="none is the smallest along every axis.*Graph.along"):
        _read(_geometry(Mono.of(width=1), Mono.of(width=1), Mono.of(batch=1), (FAN, FAN, FAN)))


def test_three_terms_along_one_axis_bound_the_derived_stretch_on_both_sides():
    """fan_out ~ n^2 (base 4) is smallest at the base, fan_in ~ n (64) overtakes it at (64 / 4)^(1 / (2 - 1)) = 16,
    a fixed R (2048) overtakes fan_in at 2048 / 64 = 32: "full" reads min(fans) ~ n, which holds between the two."""
    reading = _read(_geometry(Mono.of(width=1), Mono.of(width=2), ONE, (64, 4, 2048)))
    assert (reading.rank, reading.base) == ("full", 4)
    above, below = reading.crossings
    assert (above.axis, above.holds, above.derived, above.other) == ("width", "above", 1, 2)
    assert above.ratio == pytest.approx(64 / 4) and [c.input for c in above.counts] == ["fan_out", "fan_in"]
    assert (below.axis, below.holds, below.derived, below.other) == ("width", "below", 1, 0)
    assert below.ratio == pytest.approx(2048 / 64) and [c.input for c in below.counts] == ["fan_in", "uses"]


def test_a_derived_exponent_on_no_stretch_holds_nowhere_past_the_base():
    """fan_out ~ n^2 (base 4) meets a fixed R (32) at sqrt(32 / 4) before fan_in ~ n (64) is ever the smallest: the
    derived min(fans) ~ n is on no stretch, so it holds only at the base (a "below" crossing at ratio 1)."""
    (crossing,) = _read(_geometry(Mono.of(width=1), Mono.of(width=2), ONE, (64, 4, 32))).crossings
    assert (crossing.axis, crossing.holds, crossing.derived, crossing.other, crossing.ratio) == ("width", "below", 1,
                                                                                              2, 1.0)
    assert [c.input for c in crossing.counts] == ["fan_out"]


def test_a_graft_carries_both_parts_crossings():
    """Sign(M)'s direction reads no crossing; the graft keeps its Muon norm's."""
    geometry = param_geometry(_graph(MANY, ONE))["W"]
    graft = Grafted(Orthogonal(rank="auto"), SignOrthogonal(rank="auto"))
    assert graft.rank_reading(geometry).crossings == _read(geometry, graft).crossings != ()


def test_one_sided_rotation_reads_rank_one_and_refuses_full():
    one_sided = Rotated(True, False, rank="auto")
    few, many = (param_geometry(_graph(r, ONE))["W"] for r in (FEW, MANY))
    assert _expected(few)[0] == one_sided.resolved(few).rank == "one"
    assert _expected(many)[0] == "full"
    with pytest.raises(ValueError, match="one-sided SOAP has only the rank-one model"):
        one_sided.resolved(many)


def test_sign_orthogonal_is_rank_one_only_for_one_exact_term_without_momentum():
    """Its own mapping of the shared reading: Sign(M) is spread unless M is one term (R = 1 at the base, fixed) and
    there is no momentum; the reading's crossovers do not apply to a step spread at every reading."""
    exact, few, many = (param_geometry(_graph(r, ONE))["W"] for r in (1, FEW, MANY))
    assert _read(exact).rank == _read(few).rank == "one" and _read(many).rank == "full"
    assert SignOrthogonal(rank="auto", momentum=0.0).resolved(exact).rank == "one"
    for geometry in (few, many):
        assert SignOrthogonal(rank="auto", momentum=0.0).resolved(geometry).rank == "full"
    assert SignOrthogonal(rank="auto").resolved(exact).rank == "full"
    assert _read(many).crossings and not SignOrthogonal(rank="auto").rank_reading(many).crossings
    with pytest.raises(ValueError, match="unknown base"):
        SignOrthogonal(rank="auto").resolved(param_geometry(_graph(None, ONE))["W"])


def _vocab_graph(vocab_size: int):
    """Embedding of a one-hot vocab -> norm -> hidden W (FAN x FAN) -> head, R = 1024 per use at the base."""
    g = Graph(uses=Mono.of(batch=1))
    vocab, d = g.dim("vocab", base_size=vocab_size), g.dim("d", width=1, base_size=FAN)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed", base_uses=1024), "ln")
    g.loss(g.linear(g.act(g.linear(x, d, "W", base_uses=1024), "relu", name="h"), g.dim("out", base_size=8),
                    "head", base_uses=1024))
    return g


def test_vocab_caps_the_rank_through_position_wise_ops():
    """W's inputs take at most V values per step (`input_set`), so with R_base >> V: a V below the fans is the
    reading (fixed: rank one, at every width); a V above them reads "full", holding below the width where the fans
    reach V."""
    small = param_geometry(_vocab_graph(16))["W"]
    assert small.input_set == (ONE, 16)
    reading = _read(small)
    assert (reading.rank, reading.base, reading.crossings) == ("one", 16, ())
    assert Orthogonal(rank="auto").resolved(small).rank == "one"
    large = param_geometry(_vocab_graph(4 * FAN))["W"]
    (crossing,) = _read(large).crossings
    assert _read(large).rank == "full"
    assert (crossing.axis, crossing.holds, crossing.ratio) == ("width", "below", 4 * FAN / FAN)
    assert [c.input for c in crossing.counts] == ["fan_in", "input_set"]
    d = derive_for(_vocab_graph(4 * FAN), Chain(Orthogonal(rank="auto")))
    assert _rank_crossovers(d) == {("width", "below", crossing.ratio)}


def _blocks(kind: str, vocab_size: int):
    """A lookup -> norm feeding W (FAN x FAN) inside a residual stream's block, a depth stack's block, or as a routed
    member of a stack of 8 (top-2), then a head; every use counted 1024 at the base."""
    g = Graph(uses=Mono.of(batch=1))
    vocab, d = g.dim("vocab", base_size=vocab_size), g.dim("d", width=1, base_size=FAN)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed", base_uses=1024), "ln")
    if kind == "stream":
        h = g.stream(x, "stream", depth=Mono.of(depth=1))
        up = g.act(g.linear(g.norm(h, "ln_mlp"), d, "W", base_uses=1024), "relu", "act")
        h = g.residual(h, g.linear(up, d, "W_down", base_uses=1024), "res")
    elif kind == "depth_stack":
        stack = g.depth_stack(x, "stack", depth=Mono.of(depth=1))
        h = g.depth_push(stack, g.linear(g.norm(g.depth_read(stack, "read"), "ln_read"), d, "W", base_uses=1024),
                         "push")
    else:
        experts, top = g.dim("experts", base_size=8), g.dim("top", base_size=2)
        scores = g.act(g.linear(x, experts, "gate", base_uses=1024), "sigmoid", "scores")
        h = g.route(scores, g.grouped(x, experts, d, "W", base_uses=1024), experts, top, "routed")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head", base_uses=1024))
    return g


@pytest.mark.parametrize("vocab_size", [1, 4])
@pytest.mark.parametrize("kind", ["stream", "depth_stack", "grouped"])
def test_stacked_blocks_and_members_read_the_vocab_cap(kind, vocab_size):
    """W in a repeated block or a routed member still reads at most V inputs per step: a fixed V below its uses and
    fans reads rank one (a single-token vocab included), at its base V."""
    geometry = param_geometry(_blocks(kind, vocab_size))["W"]
    assert geometry.input_set == (ONE, vocab_size)
    reading = _read(geometry)
    assert (reading.rank, reading.base) == ("one", vocab_size)
    assert Orthogonal(rank="auto").resolved(geometry).rank == "one"


def test_incomparable_input_sets_refuse_only_the_reading():
    """W reads two vocabs growing along different axes: a derivation reading no rank runs; "auto" is refused."""
    g = Graph(uses=Mono.of(batch=1))
    d = g.dim("d", width=1, base_size=FAN)
    xs = [g.norm(g.linear(g.input(f"t{i}", vocab), d, f"e{i}", base_uses=1024), f"n{i}")
          for i, vocab in enumerate((g.dim("v0", width=1, base_size=16), g.dim("v1", depth=1, base_size=16)))]
    h = g.add(g.linear(xs[0], d, "W", base_uses=1024), g.linear(xs[1], d, "W1", shared="W", base_uses=1024), "s")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head", base_uses=1024))
    derive_for(g, ADAM)
    with pytest.raises(ValueError, match="parameter W: distinct-input bounds .* are incomparable"):
        derive_for(g, Chain(Orthogonal(rank="auto")))


def _moe_graph(base_uses: int, experts_grow: bool = False):
    """Dense input -> norm -> a top-2 of 8 experts (up, down: FAN x FAN, width) -> head, every use counted
    ``base_uses`` at the base."""
    g = Graph(uses=Mono.of(batch=1))
    d, ff = g.dim("d", width=1, base_size=FAN), g.dim("ff", width=1, base_size=FAN)
    experts, top = g.dim("experts", base_size=8, width=int(experts_grow)), g.dim("top", base_size=2)
    x = g.norm(g.input("x", d, encoding="dense"), "ln")
    scores = g.act(g.linear(x, experts, "gate", base_uses=base_uses), "sigmoid", "scores")
    hidden = g.act(g.grouped(x, experts, ff, "up", base_uses=base_uses), "relu", "expert_hidden")
    h = g.route(scores, g.grouped(hidden, experts, d, "down", base_uses=base_uses), experts, top, "routed")
    g.loss(g.linear(h, g.dim("out", base_size=8), "head", base_uses=base_uses))
    return g


@pytest.mark.parametrize("base_uses", [4 * FEW, 4 * MANY])
def test_a_routed_member_reads_its_share_of_the_uses(base_uses):
    """An expert's gradient sums over the k / N of the positions that select it (the route's exposure): R is that
    share of the uses, so 4 * FEW uses at top-2 of 8 read FEW (R the smallest), 4 * MANY read MANY ("full"). The
    router's one matrix spans the members: its gradient sums over every use. The share rests on the route's balance
    (`BALANCED_EXPOSURE`), stated with the reading."""
    graph = _moe_graph(base_uses)
    gate = next(op for op in graph.ops if op.param is not None and op.param.name == "gate")
    assert "support_over" in gate.attrs and param_geometry(graph)["gate"].routed == (None,)
    (op,) = (op for op in graph.ops if op.output.name == "up")
    geometry = param_geometry(graph)["up"]
    assert geometry.routed == ((op.attrs["exposure_scale"], op.attrs["exposure_constant"]),)
    share = geometry.base_uses * op.attrs["exposure_constant"]
    assert share in (FEW, MANY) and geometry.uses + op.attrs["exposure_scale"] == geometry.uses
    rank, crossings, _ = _expected(replace(geometry, base_uses=int(share), routed=()), _muon_lift(share))
    assert _read(geometry).rank == rank and _read(geometry).base == min(share, FAN)
    assert _read(geometry).stated == (RANK_READING, BALANCED_EXPOSURE, LAG_LIFT)
    assert _read(param_geometry(graph)["gate"]).stated == (RANK_READING, LAG_LIFT)
    derivation = derive_for(graph, Chain(Orthogonal(rank="auto")))
    assert _rank_crossovers(derivation, "up") == crossings
    found = [c for c in derivation.crossovers.get(("delta", "up"), ()) if c.claim == RANK_READING.name]
    assert len(found) == len(crossings) and all(BALANCED_EXPOSURE in c.under for c in found)


@pytest.mark.parametrize("base_uses", [4 * FEW, 4 * MANY])
def test_a_routed_members_base_counts_agree_with_the_rank_readings_share(base_uses):
    """The member's cap on a flat update's rank is the share the rank reading reads (one `use_terms`); the router's
    stays the full uses. A member's `positions` stays the full uses: `ROUTED_EFFECTIVE_POSITIONS` takes them as its
    argument and applies k / N itself (a P_eff bound). The claim crossover on the cap sits at the reading's count."""
    graph = _moe_graph(base_uses)
    geometry = param_geometry(graph)
    reading = _outer_products(geometry["up"])[0]
    counts = {}
    for op in graph.ops:
        if op.output.name in ("up", "gate"):
            counts[op.output.name] = {c.input: c for c in primitives.of(op).base_counts(op, graph)}
    cap, positions = counts["up"]["cap"], counts["up"]["positions"]
    assert (cap.size, cap.base) == (reading.size, reading.base) and cap.base < base_uses
    assert (positions.size, positions.base) == (geometry["up"].uses, geometry["up"].base_uses)
    for name in ("cap", "positions"):
        assert (counts["gate"][name].size, counts["gate"][name].base) == (geometry["gate"].uses,
                                                                          geometry["gate"].base_uses)
    inputs = (("update", ONE), ("fan_in", Mono.of(width=1)), ("rank", Mono.of(width=1)), ("cap", reading.size),
              ("x", ONE))
    (found,) = (c for c in crossovers("up", "delta", [(FLAT_UPDATE_ACTION, inputs)], tuple(counts["up"].values()))
                if c.axis == "width")
    assert found.base == (cap,) and found.crossover == pytest.approx(reading.base / FAN)


def test_a_routed_share_that_is_not_a_whole_count_is_refused_not_truncated():
    """k / N of a count that does not divide is refused by the one share function every reader uses."""
    graph = _moe_graph(4 * MANY + 1)
    with pytest.raises(ValueError, match="not a whole count"):
        derive_for(graph, Chain(Orthogonal(rank="auto")))
    with pytest.raises(ValueError, match="not a whole count"):
        routed_share(5, Fraction(1, 4), "terms")


def test_a_routed_member_whose_share_shrinks_is_refused():
    """Experts growing with the width at a fixed k: each sees a shrinking share of the uses, below one term per step
    past some width, so no rank is read."""
    with pytest.raises(ValueError, match="parameter up: rank 'auto': a routed member's terms per step .* shrink"):
        derive_for(_moe_graph(4 * MANY, experts_grow=True), Chain(Orthogonal(rank="auto")))


def test_a_routed_member_without_its_exposure_refuses_only_the_rank_reading():
    """A routed member whose route exposure is not recorded has no share to read: "auto" refuses it, naming why."""
    graph = _moe_graph(4 * MANY)
    for op in graph.ops:
        if op.output.name in ("up", "down"):
            del op.attrs["exposure_scale"], op.attrs["exposure_constant"]
    assert param_geometry(graph)["up"].routed == ((None, None),)
    with pytest.raises(ValueError, match="parameter up: rank 'auto': a routed member's share k / N is not recorded"):
        derive_for(graph, Chain(Orthogonal(rank="auto")))


@pytest.mark.parametrize("base_uses", [FEW, MANY])
def test_rank_crossovers_round_trip_through_the_rules_export(base_uses):
    optimizer = Chain(Orthogonal(rank="auto"))
    d = derive_for(_graph(base_uses), optimizer)
    data = json.loads(json.dumps(export_rules(d, parameterize(d, optimizer), optimizer=optimizer,
                                              base_sizes={"width": FAN})))
    loaded = load_rules(data).crossovers
    assert loaded == d.crossovers and _rank_crossovers(d)
    assert {c.holds for c in loaded[("delta", "W")] if c.claim == RANK_READING.name} == {
        h for _, h, _ in _expected(param_geometry(_graph(base_uses))["W"], _muon_lift(base_uses))[1]}


def test_an_optimizers_settings_reach_every_transform_it_runs():
    """`Optimizer.with_settings`: a rank reaches each rule's transform (and a chain's vector rule), the optimizer kind
    and every other setting kept."""
    sphere = Sphere(Chain(Orthogonal()), edge=Chain(Balanced()), exclude_input=True)
    read = sphere.with_settings(rank="auto")
    assert type(read) is Sphere and read.name == sphere.name
    for (applies, before, manifold), (applies_read, after, manifold_read) in zip(sphere.rules, read.rules):
        assert (applies_read, manifold_read, after.name) == (applies, manifold, before.name)
        assert after.transform == replace(before.transform, rank="auto")
        assert after.vectors == after.transform.vectors()
    assert sphere.rules[0][1].transform.rank == "full"
