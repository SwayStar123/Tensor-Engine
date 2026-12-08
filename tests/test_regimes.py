"""Degenerate reads (`Derivation.regimes`): an op reading an input against an O(1) scale of its own (`rules._regime`: a
bounded activation's knee, a softmax's temperature, a norm's eps) is linear in training where the read (the input's
trained scale, init or change per step, times the op's gain) vanishes. Each such read is reported with a ray where it
vanishes, as an issue naming the op, unless its declaration selects the diagnostic channel. Reads Theta(1) in training
(also ones vanishing only at init) and scale-free ops (relu) are not reported. Only saturating reads through attained
claims are enforced (`Read.enforced`), and non-saturating ones a primitive marks a desideratum (the delta rule's
erasure).
"""
from __future__ import annotations

from tensor_engine.objectives import CROSS_ENTROPY
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import ADAM, LION, MUON, SGD, Graph, Mono, derive_for
from tensor_engine.assumptions import Stated
from tests.cached import copied
from tests.tp_models import attention_graph
from tensor_engine.exponents import ONE
from tensor_engine.claims.attainment import attains_table
from tensor_engine.claims.positivity import READINGS
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.primitives.base import Primitive
from tensor_engine import rules
from tensor_engine.rules import ParamScales
from tensor_engine.solve import evaluate
from tensor_engine.validate import engine_slope, fired, measure, off
from tests.slope_checks import slope_check

N, L = Mono.of(width=1), Mono.of(depth=1)


def _act_on(fn: str, scale: Mono | None, interior: bool = False) -> Graph:
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.linear(g.input("x", fixed), width, "W_in")
    small = g.add(g.scale(x, -N, "w"), g.scale(x, -L, "l"), "small") if interior else g.scale(x, scale, "small")
    g.loss(g.linear(g.act(small, fn, "act"), fixed, "W_out"))
    return g


def _norm_on(scale: Mono | None, kind: str = "rms") -> Graph:
    """A norm over a width-sized input, behind a fixed (unfused) ``scale`` if given."""
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.linear(g.input("x", fixed), width, "W_in")
    g.loss(g.linear(g.norm(x if scale is None else g.scale(x, scale, "small"), "ln", kind=kind), fixed, "W_out"))
    return g


def _degenerate(d) -> list[str]:
    return [issue for issue in d.issues if issue.startswith("degenerate:")]


def _rays(d) -> dict[tuple[str, str], dict | None]:
    return {(r.op, r.tensor): ray for r, ray in d.regimes().items()}


HEAD_PART = "head-specific score part"


def _collapses(d) -> list[tuple[object, object]]:
    return [(read, ray) for read, ray in d.regimes().items() if read.what == HEAD_PART]


def _states_alignment(d) -> bool:
    return "aligned head change" in {assumption.name for assumption in d.stated}


def _attention(heads: tuple[tuple[str, dict], ...], head_dim: dict, optimizer=ADAM):
    """Self-attention over ``heads`` (extra (name, axes) dims in front of a ``head_dim`` of the given axes)."""
    g = Graph()
    fixed = g.dim("fixed")
    shape = (*(g.dim(name, **axes) for name, axes in heads), g.dim("head_dim", **head_dim))
    x = g.input("x", fixed)
    q, k, v = (g.linear(x, shape, name) for name in ("W_q", "W_k", "W_v"))
    scores = g.contract(q, k, over=shape[-1], name="scores")
    attended = g.attend(g.softmax(scores, "probs"), v, "attn")
    g.loss(g.linear(attended, fixed, "W_out"))
    return derive_for(g, optimizer)


@pytest.mark.parametrize("optimizer", [SGD, ADAM, LION, MUON], ids=lambda o: o.name)
def test_growing_head_dimension_reports_head_collapse(optimizer):
    """The distinction is diagnostic, not an enforced desideratum."""
    d = derive_for(attention_graph(scale_heads=False), optimizer)
    [(read, ray)] = _collapses(d)
    assert (read.op, read.kind, read.tensor, read.ratio, read.enforced) == ("attn", "attend", "scores", True, False)
    assert read.scale(d) == -N / 2
    assert ray == {"width": 1}
    assert _states_alignment(d)
    assert d.diagnostic_issues() == [(
        "degenerate: attend attn reads its head-specific score part scores below its trained scale on the ray "
        "width=1: the read (init / trained) n^(-1/2) vanishes there")]
    assert d.degenerate_issues() == []


def test_growing_heads_do_not_state_fixed_head_alignment():
    d = derive_for(attention_graph(scale_heads=True), ADAM)
    assert _collapses(d) == [] and not _states_alignment(d)


def test_growing_heads_state_head_averaged_scores_and_growing_head_dimension_does_not():
    def states(d):
        return "head-averaged scores" in {assumption.name for assumption in d.stated}
    assert states(derive_for(attention_graph(scale_heads=True), ADAM))
    assert not states(derive_for(attention_graph(scale_heads=False), ADAM))
    assert not states(_attention((("heads", {"width": 1}),), {"width": 1}))


def test_heads_and_head_dimension_growing_together_do_not_state_fixed_head_alignment():
    d = _attention((("heads", {"width": 1}),), {"width": 1})
    assert _collapses(d) == [] and not _states_alignment(d)


def test_fixed_heads_report_collapse_with_an_unrelated_growing_group():
    d = _attention((("groups", {"experts": 1}), ("heads", {})), {"width": 1})
    [(read, ray)] = _collapses(d)
    assert read.scale(d) == -N / 2
    assert ray == {"width": 1}
    assert "experts" not in ray and _states_alignment(d)


def test_heads_growing_on_one_axis_while_head_dimension_grows_on_another_report_the_other_ray():
    """Heads grow with width, the head dimension with width and depth: only the pure depth ray keeps the heads fixed."""
    d = _attention((("heads", {"width": 1}),), {"width": 1, "depth": 1})
    [(_, ray)] = _collapses(d)
    assert ray == {"depth": 1} and _states_alignment(d)


def test_fixed_heads_and_head_dimension_do_not_report_collapse():
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    heads, head_dim = g.dim("heads"), g.dim("head_dim")
    x = g.input("x", fixed)
    wide_path = g.linear(g.linear(x, width, "W_wide"), fixed, "W_narrow")
    q, k, v = (g.linear(x, (heads, head_dim), name) for name in ("W_q", "W_k", "W_v"))
    scores = g.contract(q, k, over=head_dim, name="scores")
    attended = g.attend(g.softmax(scores, "probs"), v, "attn")
    g.loss(g.add(wide_path, g.linear(attended, fixed, "W_out"), "combined"))
    d = derive_for(g, ADAM)
    assert _collapses(d) == [] and not _states_alignment(d)


def test_attend_without_a_softmax_score_read_does_not_state_alignment():
    g = attention_graph(scale_heads=False)
    attend = next(op for op in g.ops if op.kind == "attend")
    attend.inputs = (attend.inputs[0].producer.inputs[0], attend.inputs[1])
    d = derive_for(g, ADAM)
    assert _collapses(d) == [] and not _states_alignment(d)


def test_a_linearised_gelu_is_reported():
    """A fixed width^-1 scale before a GELU (unfused, so no weight can absorb it): the GELU is read in its linear
    regime on every width ray."""
    d = derive_for(_act_on("gelu", -N), ADAM)
    assert _rays(d) == {("act", "small"): {"width": 1}}
    assert _degenerate(d) == ["degenerate: act act reads its input small below its own O(1) scale on the ray width=1: "
                              "the read (trained: init scale or change) n^-1 vanishes there"]
    assert {(read.op, read.tensor, read.what): scale
            for read, scale in d.unmet()["nondegenerate"].items()} == {("act", "small", "input"): -N}


def test_a_gelu_input_vanishing_only_inside_the_cone_is_reported():
    """width^-1 + depth^-1 is Theta(1) on each axis alone: the per-axis check passed it."""
    g = _act_on("gelu", None, interior=True)
    d = evaluate(g, {"W_in": ParamScales(ONE, ONE), "W_out": ParamScales(-N, -N)})
    assert _rays(d) == {("act", "small"): {"depth": Fraction(1, 2), "width": Fraction(1, 2)}}
    assert _degenerate(d) == [
        "degenerate: act act reads its input small below its own O(1) scale on the ray depth=1, width=1: the read "
        "(trained: init scale or change) max(L^-1, n^-1) vanishes there"]


@pytest.mark.parametrize("fn, scale", [("gelu", None), ("gelu", ONE), ("relu", -N)])
def test_theta_1_inputs_and_scale_free_ops_are_not_reported(fn, scale):
    """A derived (free) multiplier or a fixed Theta(1) scale keeps the GELU's input Theta(1); a ReLU has no input scale
    of its own (relu(c x) = c relu(x)), so a vanishing input does not linearise it and it is not a read."""
    d = derive_for(_act_on(fn, scale), ADAM)
    assert _rays(d) == ({} if fn == "relu" else {("act", "small"): None})
    assert _degenerate(d) == [] and d.degenerate() == {}


def test_a_saturating_read_keeps_its_upper_bound():
    d = evaluate(_act_on("gelu", ONE), {"W_in": ParamScales(N, N), "W_out": ParamScales(-N, -N)})
    assert "violated: input of act act must be O(1) (scale n)" in d.issues


def test_a_norm_over_a_vanishing_input_is_reported_not_enforced():
    """x / sqrt(ms(x) + eps) with ms(x) ~ width^-2: eps dominates, the norm is the linear map x / sqrt(eps). It is
    scale-free above its eps (no upper bound). Reported, not a desideratum (todo P0.10.1 nondegeneracy (a))."""
    d = derive_for(_norm_on(-N), ADAM)
    (read,) = d.reads
    assert (read.kind, read.op, read.tensor, read.what, read.saturates, read.enforced) == (
        "norm", "ln", "small", "input", False, False)
    assert _rays(d) == {("ln", "small"): {"width": 1}}
    assert _degenerate(d) == ["degenerate: norm ln reads its input small below its own O(1) scale on the ray width=1: "
                              "the read (trained: init scale or change) n^-1 vanishes there"]
    assert "nondegenerate" not in d.unmet()


@pytest.mark.parametrize("scale, ray", [(-N / 2, None), (-N, {"width": 1})])
def test_an_l2_norm_reads_the_length(scale, ray):
    """x / sqrt(n ms(x) + eps): unit-length vectors (entries width^-1/2) are not eps-dominated; entries width^-1 are."""
    assert _rays(derive_for(_norm_on(scale, kind="l2"), ADAM)) == {("ln", "small"): ray}


def _late_norm_read():
    """The norm reads W_in's output: forward n^-1 at init, a Theta(1) change per step."""
    late = evaluate(_norm_on(None), {"W_in": ParamScales(-N, ONE), "ln": ParamScales(ONE, ONE),
                                     "W_out": ParamScales(-N, -N)})
    (read,) = late.reads
    assert late.forward["W_in"] == -N and late.trained("W_in") == ONE
    return late, read


def test_an_attained_theta_1_change_makes_a_vanishing_forward_nondegenerate():
    assert _rays(derive_for(_norm_on(None), ADAM)) == {("ln", "W_in"): None}
    late, read = _late_norm_read()
    assert (read.forward is not None, read.change is not None) == (True, True)
    assert late.regimes()[read] is None and late.degenerate() == {} and _degenerate(late) == []


def test_an_unattained_theta_1_change_makes_a_vanishing_forward_unknown():
    """An O(1) change upper bound prevents proving vanishing but cannot establish a nonvanishing trained read: a tanh
    between W_in and the norm passes W_in's Theta(1) change through its Lipschitz bound, upper_only in ATTAINS."""
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.linear(g.input("x", fixed), width, "W_in")
    g.loss(g.linear(g.norm(g.act(x, "tanh", "act"), "ln"), fixed, "W_out"))
    late = evaluate(g, {"W_in": ParamScales(-N, ONE), "ln": ParamScales(ONE, ONE), "W_out": ParamScales(-N, -N)})
    assert attains_table()[("act", "delta", "act_lipschitz", 0, "tanh: dx0")][0] == "upper_only"
    (read,) = [r for r in late.reads if r.op == "ln"]
    assert late.forward["act"] == -N and late.delta["act"] == ONE and late.attained_delta.get("act") is None
    assert (read.forward is not None, read.change is not None) == (True, False)
    assert late.regimes()[read] == "unknown" and _degenerate(late) == [] and late.degenerate() == {}


def test_a_read_without_an_attained_alternative_is_explicitly_unknown():
    d = evaluate(_norm_on(None), {"W_in": ParamScales(-N, ONE), "ln": ParamScales(ONE, ONE),
                                "W_out": ParamScales(-N, -N)})
    d.reads = (replace(d.reads[0], forward=None, change=None),)
    (read,) = d.reads
    assert d.regimes()[read] == "unknown"
    assert d.degenerate_issues() == []


def test_an_attained_theta_1_alternative_is_nondegenerate():
    d = evaluate(_act_on("gelu", ONE), {"W_in": ParamScales(ONE, -N), "W_out": ParamScales(-N, -N)})
    (read,) = d.reads
    assert (read.forward is not None, read.change is not None) == (True, True)
    assert d.regimes()[read] is None
    assert d.degenerate() == {}


def test_only_enforced_reads_are_desiderata():
    """The LP enforces the lower bound of a saturating read (a GELU's input) and only reports a scale-free one."""
    def whys(g):
        return [x.why for x in derive_for(g, ADAM).desiderata if x.family == "nondegenerate"]
    assert whys(_act_on("gelu", None)) == ["small is Theta(1) in training (read by act)"]
    assert whys(_norm_on(None)) == []


def _softmax_graph() -> Graph:
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    scores = g.linear(g.input("x", fixed), width, "W_in")
    g.loss(g.linear(g.softmax(scores, "weights", mask="none"), fixed, "W_out"))
    return g


@pytest.mark.parametrize("kind, graph, reads", [     # reads: (what, saturates, attained, enforced)
    ("act", lambda: _act_on("gelu", ONE), (("input", True, True, True),)),
    ("norm", lambda: _norm_on(ONE), (("input", False, True, False),)),
    ("softmax", _softmax_graph, (("input", True, True, True),)),
    ("pool", lambda: PRIMITIVES["pool"].conformance_case().graph(),
     (("logits", True, True, True), ("positional bias", True, False, False))),
    ("sink_softmax", lambda: PRIMITIVES["sink_softmax"].conformance_case().graph(),
     (("input", True, True, True), ("sink logit", True, True, True))),
    ("delta_rule", lambda: PRIMITIVES["delta_rule"].conformance_case().graph(),
     (("decay", True, True, True), ("key length", False, True, True), ("write strength", False, True, True))),
    ("sinkhorn", lambda: PRIMITIVES["sinkhorn"].conformance_case().graph(), (("input", True, True, True),)),
])
def test_every_regime_primitive_declares_its_reads(kind, graph, reads):
    """A zero-init parameter read (a pool's positional bias, a sink logit) is read at its update, unattained where its
    gradient is an upper bound (`Derivation.unattained_grads`: it passes an upper_only backward row,
    `_PARAMETER_READ_CUTS`); a sink logit's gradient passes a conditional row (`_parameter_read_cut`): attained."""
    d = derive_for(graph(), ADAM)
    found = [r for r in d.reads if r.kind == kind]
    assert {(r.what, r.saturates, r.attained, r.enforced) for r in found} == set(reads)
    assert all(r.tensor in d.unattained_grads[0] for r in found if r.parameter and not r.attained)


def test_regime_declarations_drive_the_runtime_reads():
    graphs = [_act_on("gelu", ONE), _norm_on(ONE), _softmax_graph()]
    graphs += [PRIMITIVES[kind].conformance_case().graph()
               for kind in ("pool", "sink_softmax", "delta_rule", "sinkhorn")]
    for graph in graphs:
        derivation = derive_for(graph, ADAM)
        for op in graph.ops:
            declared = PRIMITIVES[op.kind].regime_reads(op)
            actual = [(read.tensor, read.what, read.saturates, read.gain) for read in derivation.reads
                      if read.op == op.output.name]
            expected = [((read.ratio_of.name if read.ratio_of else
                          op.param.name if read.input_index is None else op.inputs[read.input_index].name),
                         read.what, read.saturates, read.gain) for read in declared]
            assert actual == expected, op.kind


# the backward row each zero-init parameter read's gradient passes: upper_only (its update is not attained) or
# conditional (attained, its reading stated: the attention probabilities' mean term, `positivity.READINGS`)
_PARAMETER_READ_CUTS = {"pool": ("pool", "backward", "block_softmax_derivative", 0, "in1: g+x0"),
                        "sink_softmax": ("attend", "backward", "attend_backward_probs", 0, "in0: g+x1")}


def _parameter_read_cut(kind, d) -> bool:
    """Whether kind's read row is upper_only; a conditional row's reading is stated by ``d``."""
    how = attains_table()[_PARAMETER_READ_CUTS[kind]][0]
    assert how in ("upper_only", "conditional")
    if how == "conditional":
        assert set(READINGS[_PARAMETER_READ_CUTS[kind]]) <= set(d.stated)
    return how == "upper_only"


@pytest.mark.parametrize("kind, what", [("pool", "positional bias"), ("sink_softmax", "sink logit")])
@pytest.mark.parametrize("sigma", [None, "random"])
def test_a_parameter_read_is_reported_where_it_vanishes_and_unknown_where_it_is_theta_1(kind, what, sigma):
    """The op's own parameter (a pool's positional bias, a sink logit) is read against an O(1) scale: scaled to vanish
    with width in init and update it is reported. At Theta(1) a pool's is unknown, not reported: the graph declares it
    zero init (a sigma is ignored), and its update's gradient passes an upper_only backward row, so the update is only
    an upper bound. A sink logit's passes a conditional row: its Theta(1) read is met."""
    g = PRIMITIVES[kind].conformance_case().graph()
    d = derive_for(g, ADAM)
    cut = _parameter_read_cut(kind, d)
    (read,) = [r for r in d.reads if r.what == what][:1]
    name = read.tensor
    assert (name in d.unattained_grads[0]) == cut

    def regimes(scale):
        scales = dict(d.scales)
        scales[name] = ParamScales(None if sigma is None else scale, scale, scale)
        e = evaluate(g, scales, factors=d.evaluated_factors)
        return {(r.op, r.what): ray for r, ray in e.regimes().items()}[(read.op, what)], e
    ray, e = regimes(-N)
    assert ray == {"width": 1}
    assert any(f"reads its {what} {name} below" in issue for issue in e.degenerate_issues())
    ray, e = regimes(ONE)
    assert ray == ("unknown" if cut else None) and not any(name in issue for issue in e.degenerate_issues())


@pytest.mark.parametrize("kind, what", [("pool", "positional bias"), ("sink_softmax", "sink logit")])
def test_a_pretrained_zero_init_parameter_is_read_at_its_grown_size(kind, what):
    """A zero-init parameter trained, then frozen as pretrained, has no init and no update but a grown part: that is its
    read, attained iff its pretraining updates were. A pool's gradient passes an upper_only backward row, so the
    read is an upper bound: unknown, not enforced; a sink logit's a conditional one: its read is its grown part,
    enforced and met."""
    g = PRIMITIVES[kind].conformance_case().graph()
    name = next(r.tensor for r in derive_for(g, ADAM).reads if r.what == what)
    g.freeze(name, pretrained=True)
    d = derive_for(g, ADAM)
    cut = _parameter_read_cut(kind, d)
    (read,) = [r for r in d.reads if r.what == what and r.tensor == name]
    assert d.scales[name].sigma is None and d.scales[name].mu is None and d.scales[name].grown is not None
    assert (name in d.unattained_grads[0]) == cut
    assert (read.forward is not None, read.change is not None, read.enforced) == (not cut, False, not cut)
    assert d.regimes()[read] == ("unknown" if cut else None)
    assert d.unmet() == {}


def test_a_biased_pool_cannot_be_evaluated_with_its_scale_entry_missing():
    """The op owns a parameter its rule reads as a regime read: a call without that parameter's scales is malformed."""
    from tensor_engine.errors import DerivationError
    g = PRIMITIVES["pool"].conformance_case().graph()
    scales = {name: s for name, s in derive_for(g, ADAM).scales.items() if name != "pooled_bias"}
    with pytest.raises(DerivationError, match="declares its parameter as a regime read, but has none"):
        evaluate(g, scales)


def test_a_pool_without_a_bias_has_no_positional_bias_read():
    g = Graph()
    feats, d = g.dim("feats"), g.dim("d", width=1)
    block = g.dim("block", compression=1)
    h = g.linear(g.input("x", feats, encoding="dense"), d, "W_in")
    g.loss(g.linear(g.pool(g.linear(h, d, "W_v"), g.linear(h, d, "W_z", zero_init=True), block, "pooled", bias=False),
                    g.dim("classes"), "W_out"), CROSS_ENTROPY)
    (op,) = [o for o in g.ops if o.kind == "pool"]
    assert op.param is None and [r.input_index for r in PRIMITIVES["pool"].regime_reads(op)] == [1]
    d = derive_for(g, ADAM)
    assert [(r.op, r.what) for r in d.reads if r.kind == "pool"] == [("pooled", "logits")]


def test_a_rule_sets_parameter_read_without_a_parameter_is_an_error():
    from tensor_engine.errors import DerivationError
    from tensor_engine.rulelang import NOTHING, Do, Regime, RuleSet
    from tensor_engine.rulelang.semantics import forward

    (op,) = [o for o in _act_on("gelu", ONE).ops if o.kind == "act"]
    assert op.param is None
    probe = RuleSet("probe", Do(Regime(None, "parameter"), NOTHING), NOTHING, ())
    with pytest.raises(DerivationError, match="declares its parameter as a regime read, but has none"):
        forward(probe, op, [ONE], None, None)


def test_a_rule_sets_out_of_range_input_read_is_an_error():
    from tensor_engine.errors import DerivationError
    from tensor_engine.rulelang import NOTHING, Do, Regime, RuleSet
    from tensor_engine.rulelang.semantics import forward

    (op,) = [o for o in _act_on("gelu", ONE).ops if o.kind == "act"]
    probe = RuleSet("probe", Do(Regime(1, "input"), NOTHING), NOTHING, ())
    with pytest.raises(DerivationError, match="act op .* declares the regime read of its input 1, but has none"):
        forward(probe, op, [ONE], None, None)


def test_identical_operand_scales_keep_the_declared_input():
    from tensor_engine import rules
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.solve import _LPContext
    g = Graph()
    fixed = g.dim("fixed")
    x = g.input("x", fixed)
    first = g.scale(x, ONE, "first")
    second = g.scale(x, ONE, "second")
    op = g.add(first, second, "sum").producer
    scales = (ONE, ONE)
    assert scales[0] is scales[1]
    ctx = _LPContext(Assumptions(), {})
    ctx.operands = op.inputs
    rules._regime(ctx, op, scales[0], 0, "first")
    assert ctx.reads == [(first, "first", True, ONE)]


def test_duplicate_tensor_reads_keep_each_op_identity():
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.scale(g.linear(g.input("x", fixed), width, "W_in"), -N, "small")
    left = g.act(x, "gelu", "left")
    right = g.act(x, "tanh", "right")
    g.loss(g.linear(g.add(left, right), fixed, "W_out"))
    d = derive_for(g, ADAM)
    assert {(read.op, read.tensor, read.what): scale for read, scale in d.degenerate().items()} == {
        ("left", "small", "input"): -N,
        ("right", "small", "input"): -N,
    }


@pytest.mark.parametrize("scaled", [True, False])
def test_a_traced_unfused_width_scale_before_a_gelu_is_reported(scaled):
    """The user's path (`frontend.trace`): ``gelu(fc(x) / width)`` traces to a fixed width^-1 factor, flagged."""
    import torch
    import torch.nn.functional as F
    from torch import nn
    from tensor_engine.frontend import trace

    class Unfused(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc, self.out, self.width = nn.Linear(8, width), nn.Linear(width, 8), width

        def forward(self, x):
            h = self.fc(x)
            return self.out(F.gelu(h / self.width if scaled else h))

    traced = trace(Unfused, lambda m: (torch.randn(2, 3, 8),), (8, 16), {"x": "BTF"})
    assert _degenerate(derive_for(traced.graph, ADAM)) == ([
        "degenerate: act gelu reads its input truediv below its own O(1) scale on the ray width=1: the read (trained: "
        "init scale or change) n^-1 vanishes there"] if scaled else [])


def _weak(graph):
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.solve import unattained_gradients, resolve_assumptions
    zero = {name for name, p in graph.params.items() if p.zero_init}
    weak_params, weak_tensors = unattained_gradients(graph, resolve_assumptions(graph, Assumptions()), zero)
    return weak_params, {t.name for t in weak_tensors}


# upper_only ATTAINS rows beside the Sinkhorn's that cut mHC gradients: the stream sum's coherent backward into the block
# output (training alignment) and a bias's update term. A norm gain's own gradient is witnessed by its noise term (exact)
# beside its coherent one (which may cancel)
NORM_GAIN_GRADIENT = ("norm", "param_activation", "gain_param_gradient", 0, "1")
NORM_GAIN_NOISE = ("norm", "param_activation", "gain_param_gradient", 1, "1")
STREAM_SUM_COHERENT = ("hyper_residual", "backward", "weighted_sum_coherent", 0, "in3: factor+g+x2")


def _exempt(monkeypatch, *keys):
    """Read the ATTAINS rows ``keys`` attained, to isolate another row's effect."""
    from tensor_engine.claims import positivity
    for key in keys:
        assert attains_table()[key][0] == "upper_only", key
        monkeypatch.setitem(positivity.ATTAINS, key, "exact")


def test_a_grown_bias_behind_an_unattained_gradient_does_not_attain_its_read(monkeypatch):
    """mHC's Sinkhorn backward annihilates the gradient of streams that are copies (`SINKHORN_STEP_DERIVATIVE.unattained`,
    where the loss is invariant to the projection by copy symmetry), and the mixing is reached by no other path: the
    logits projection and its zero-init bias have no attained gradient, so the bias's grown size is no attained
    alternative of the Sinkhorn read; the mixing's own gradient is unattained too (`COEFFICIENT_GRADIENT.unattained`).
    The block's gradient is an upper bound by its own row (`STREAM_SUM_COHERENT`), so the pre map's read is unknown
    too, and the block's norm gain is weak below it; the final norm's gain gradient is witnessed by its exact noise term
    (`NORM_GAIN_NOISE`, beside the upper_only coherent `NORM_GAIN_GRADIENT`). With the block's row exempted, only the
    Sinkhorn's remain."""
    from tensor_engine.primitives.hyper_residual import conformance_graph
    assert [attains_table()[key][0] for key in (NORM_GAIN_GRADIENT, NORM_GAIN_NOISE)] == ["upper_only", "exact"]
    g = conformance_graph()
    assert _weak(g) == ({"S_res", "W_res", "S_pre", "W_pre", "W_up", "W_down", "ln"},
                        {"B", "S_res", "W_res", "A", "S_pre", "W_pre", "W_up", "W_down", "act", "ln", "read"})
    attained = {(read.op, read.tensor): read.attained for read in derive_for(g, ADAM).reads}
    assert attained == {("xh", "stream"): True, ("A", "S_pre"): False, ("C", "S_post"): True, ("B", "S_res"): False,
                        ("ln", "read"): True, ("xf", "res"): True, ("head_pre", "S_head_pre"): True,
                        ("ln_f", "collapse"): True}
    _exempt(monkeypatch, STREAM_SUM_COHERENT)
    assert _weak(conformance_graph()) == ({"S_res", "W_res"}, {"B", "S_res", "W_res"})


def test_attained_changes_stop_where_the_gradient_is_unattained(monkeypatch):
    """mHC's logits W_res x + S_res sit where the gradient is unattained (the Sinkhorn annihilates it): the attained
    parts upstream rest there on updates that gradient drives (W_res's grown part, the part of x's change built through
    W_res^T), so they do not pass into S_res (`solve._carries_attained`) and the Sinkhorn read stays unknown; so does
    x's change, the hyper-residual stream's sum of writes (`solve._accumulation_checked`). Carried, with that sum read
    attained, the read would be marked reached (measured on an ungated build, S_res's change falls like width^-0.31:
    `tests/test_conformance.py::test_primitive_case[hyper_residual-width-adam]`)."""
    from tensor_engine import solve
    from tensor_engine.primitives.hyper_residual import conformance_graph

    def sinkhorn():
        d = derive_for(conformance_graph(), ADAM)
        (read,) = [read for read in d.reads if (read.op, read.tensor) == ("B", "S_res")]
        return read, d.regimes()[read]
    read, regime = sinkhorn()
    assert not read.attained and regime == "unknown"
    monkeypatch.setattr(solve, "_carries_attained", lambda op, unattained: True)
    read, regime = sinkhorn()
    assert not read.attained and regime == "unknown"        # the stream's sum still witnesses nothing
    monkeypatch.setattr(solve, "_accumulation_checked", lambda graph, stream: True)
    read, regime = sinkhorn()
    assert read.attained and regime is None


def test_a_sinkhorn_never_attains_its_upstream_updates():
    """`SINKHORN_STEP_DERIVATIVE` is an upper bound whose lower bound is unproved (copies are one known failure, the
    projection's row / column gauge shifts another): an ordinary consumer, no copied stream, still leaves the logits'
    parameter weak, so a zero-init bias's grown size is no attained alternative of the read through it. (The norm's
    gain gradient is witnessed by its exact noise term, `NORM_GAIN_NOISE`: not weak.)"""
    g = Graph()
    vocab, d, n, m = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("m", width=1)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln0", gain=False)
    logits = g.bias(g.linear(x, (n, n), "W_res"), "S_res")
    weights = g.sinkhorn(logits, n, n, "B")
    g.loss(g.linear(g.norm(g.mix(weights, g.linear(x, (n, n, m), "W_x"), (n, n), "read"), "ln"), vocab, "head"))
    assert attains_table()[NORM_GAIN_NOISE][0] == "exact"
    assert _weak(g) == ({"S_res", "W_res"}, {"S_res", "W_res"})
    (read,) = [read for read in derive_for(g, ADAM).reads if read.kind == "sinkhorn"]
    assert not read.attained


def _two_branches() -> Graph:
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.input("x", fixed)
    a, b = g.linear(x, width, "W_a"), g.linear(x, width, "W_b")
    g.loss(g.linear(g.add(g.mul(a, b, "prod"), b, "sum"), fixed, "W_out"))
    return g


def _cut_input_1_of_mul(monkeypatch):
    from tensor_engine import claims
    from tensor_engine.primitives.mul import Mul
    from tests.patching import patch_claim
    patch_claim(monkeypatch, claims, "MUL_BACKWARD", replace(claims.MUL_BACKWARD, unattained="test"))
    monkeypatch.setattr(Mul, "unattained_inputs", lambda self, op, claim, graph: frozenset({1}))


def test_an_unattained_backward_result_weakens_only_its_input(monkeypatch):
    """Weakness follows the edge: a two-input op whose backward reads an unattained claim for input 1 only (as its
    primitive declares in `unattained_inputs`) weakens input 1's branch, not input 0's, and not the op's own parameter."""
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.input("x", fixed)
    g.loss(g.linear(g.mul(g.linear(x, width, "W_a"), g.linear(x, width, "W_b"), "prod"), fixed, "W_out"))
    assert _weak(g) == (set(), set())
    _cut_input_1_of_mul(monkeypatch)
    assert _weak(g) == ({"W_b"}, {"W_b"})


def test_one_attained_path_keeps_a_tensor_and_its_parameter_attained(monkeypatch):
    """Fan-out: W_b reaches the loss through the cut mul edge and through an attained add; the paths reconverge, so W_b
    and the parameter upstream of it stay attained."""
    _cut_input_1_of_mul(monkeypatch)
    assert _weak(_two_branches()) == (set(), set())


def test_a_change_with_mixed_attained_and_unattained_contributions_keeps_the_attained_ones(monkeypatch):
    """merged = W_a + W_b, both forwards vanishing with O(1) updates, W_a's update unattained: the read of merged keeps
    W_b's Theta(1) contribution (nondegenerate); with both unattained it is unknown."""
    from tensor_engine import solve
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.input("x", fixed)
    merged = g.add(g.linear(x, width, "W_a"), g.linear(x, width, "W_b"), "merged")
    g.loss(g.linear(g.act(merged, "tanh", "act"), fixed, "W_out"))
    scales = {"W_a": ParamScales(-N, ONE), "W_b": ParamScales(-N, ONE), "W_out": ParamScales(-N, -N)}

    def verdict(weak):
        monkeypatch.setattr(solve, "unattained_gradients", lambda *args: (set(weak), set()))
        d = evaluate(g, scales)
        (read,) = d.reads
        return d.forward["merged"], read.change is not None, d.regimes()[read]
    assert verdict({"W_a"}) == (-N, True, None)
    assert verdict({"W_a", "W_b"}) == (-N, False, "unknown")
    assert verdict(set()) == (-N, True, None)


def test_a_wholly_unattained_change_does_not_borrow_the_larger_unattained_term(monkeypatch):
    """The attained change is the attained terms' own scale: W_a's Theta(1) update is unattained and W_b's attained
    update vanishes, so the read stays unknown rather than taking the Theta(1) total."""
    from tensor_engine import solve
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.input("x", fixed)
    merged = g.add(g.linear(x, width, "W_a"), g.linear(x, width, "W_b"), "merged")
    g.loss(g.linear(g.act(merged, "tanh", "act"), fixed, "W_out"))
    none = frozenset()      # W_a's gradient unattained structurally and at every order (`_attained_by_order` reads both)
    monkeypatch.setattr(solve, "unattained_paths", lambda *args: solve.UnattainedPaths(
        frozenset({"W_a"}), none, frozenset({"W_a"}), none, none, none, none, none, none, none, {}))
    d = evaluate(g, {"W_a": ParamScales(-N, ONE), "W_b": ParamScales(-N, -N), "W_out": ParamScales(-N, -N)})
    (read,) = d.reads
    assert d.delta["merged"] == ONE and d.attained_delta["merged"] == -N
    assert d.regimes()[read] == "unknown"


@copied
def _mhc_derivation(optimizer):
    """The mHC conformance graph's derivation, once per optimizer (it holds its graph)."""
    from tensor_engine.primitives.hyper_residual import conformance_graph
    return derive_for(conformance_graph(), optimizer)


# Finite-size allowance (`validate.off`) on the trained read's slope along depth 2..16, and the seeds giving every check
# k se within it (the power rule)
MHC_SIZES = 0.1
MHC_SEEDS = 6
MHC_RATIOS = (1, 2, 4, 8)
MHC_BASE = {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}


def _mhc_checks(optimizer, step, edit_rules=None):
    """The trained reads of S_pre and S_res (the larger forward / change RMS per seed) against the derivation's."""
    d = _mhc_derivation(optimizer)
    _, _, data, executed = measure(d.graph, optimizer, "depth", MHC_RATIOS, MHC_BASE, {"stream": 2}, batch=2, seq=4,
                                   seeds=MHC_SEEDS, step=step, init_independent_of=(), derivation=d,
                                   edit_rules=edit_rules)
    return d, [slope_check("trained", tensor, engine_slope(d.trained(tensor), "depth", MHC_RATIOS), MHC_RATIOS,
                           [[max(f, c) for f, c in zip(data[r][("forward", tensor)], data[r][("delta", tensor)])]
                            for r in MHC_RATIOS],
                           varying=bool({("forward", tensor), ("delta", tensor)} & executed.varying))
               for tensor in ("S_pre", "S_res")]


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [ADAM, MUON])
@pytest.mark.parametrize("step", [1, 10, 40])
def test_the_mhc_trained_reads_conform_to_the_engine(optimizer, step):
    """The shipped trained read (the larger forward/change RMS) must have the engine's depth exponent."""
    d, checks = _mhc_checks(optimizer, step)
    # S_pre's update is an upper bound too: its gradient passes `STREAM_SUM_COHERENT`
    assert _rays(d)[("B", "S_res")] == _rays(d)[("A", "S_pre")] == "unknown"
    assert off(checks, MHC_SIZES) == []


@pytest.mark.slow
def test_the_mhc_gate_fires_on_a_shifted_init():
    """The pre and residual maps' init raised by depth^1/2: each trained read leaves the engine's."""
    def edit(rules):
        for name in ("W_pre", "W_res"):
            rules[name] = replace(rules[name], init_std=rules[name].init_std + Mono.of(depth=Fraction(1, 2)))
        return rules

    _, checks = _mhc_checks(ADAM, 1, edit)
    failing = fired(checks, MHC_SIZES)
    assert all(any(f.startswith(f"trained {t}") for f in failing) for t in ("S_pre", "S_res"))


def test_a_primitive_declares_only_diagnostic_reads():
    """The reads a forward applies are `Regime` effects of its rule set; what a primitive declares by hand is a
    diagnostic (`ratio_of`), which no forward applies."""
    # a graph where the kind's diagnostic read exists
    graphs = {"attend": attention_graph(scale_heads=False)}
    for kind, primitive in PRIMITIVES.items():
        if type(primitive).declared_regime_reads is not Primitive.declared_regime_reads:
            assert kind in graphs, f"{kind}: declares reads; add a graph where they exist"
            declared = [read for op in graphs[kind].ops if op.kind == kind
                        for read in primitive.declared_regime_reads(op)]
            assert declared and all(read.ratio_of is not None for read in declared), kind


def _planted_in(monkeypatch, sweep) -> Stated:
    """A regime read in each `_propagate` whose context ``sweep`` selects, as a rule's `read_under` would."""
    from tensor_engine import solve
    from tensor_engine.claims.core import read_under
    planted = Stated("planted regime", "read only in the selected sweep")
    propagate = solve._propagate

    def reading(graph, scales, ctx, *args, **kwargs):
        if sweep(ctx):
            read_under(planted, over=Mono.of(width=1))
        return propagate(graph, scales, ctx, *args, **kwargs)
    monkeypatch.setattr(solve, "_propagate", reading)
    return planted


def test_a_regime_read_only_in_the_refined_attained_sweep_is_stated(monkeypatch):
    """The attained changes re-read at the refined sets (`_resolved`'s second sweep) state what their reads rest on:
    W_a's gradient read unattained only by order, the planted regime read in that sweep alone."""
    from tensor_engine import solve
    g = Graph()
    fixed, width = g.dim("fixed"), g.dim("width", width=1)
    x = g.input("x", fixed)
    merged = g.add(g.linear(x, width, "W_a"), g.linear(x, width, "W_b"), "merged")
    g.loss(g.linear(g.act(merged, "tanh", "act"), fixed, "W_out"))
    refined = ({"W_a"}, set())
    monkeypatch.setattr(solve, "_attained_by_order", lambda *args: refined)
    planted = _planted_in(monkeypatch, lambda ctx: (ctx.weak_params, ctx.unattained) == refined)
    d = evaluate(g, {"W_a": ParamScales(-N, ONE), "W_b": ParamScales(-N, ONE), "W_out": ParamScales(-N, -N)})
    assert (d.unattained_grads[0], planted in d.stated) == ({"W_a"}, True)


def test_a_regime_read_only_at_a_blocks_earliest_layer_is_stated(monkeypatch):
    """A block read at its earliest layer (`earliest_layer`, whose readings raise its gradients and size its eps)
    states what those reads rest on: the planted regime read there alone."""
    from tensor_engine.primitives.stream_map import conformance_graph
    planted = _planted_in(monkeypatch, lambda ctx: bool(ctx.assumptions.earliest))
    assert planted in derive_for(conformance_graph(), ADAM).stated
