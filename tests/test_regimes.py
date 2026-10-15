"""Degenerate reads (`Derivation.regimes`): an op reading an input against an O(1) scale of its own (`rules._regime`: a
bounded activation's knee, a softmax's temperature, a norm's eps) is linear in training where the read (the input's
trained scale, init or change per step, times the op's gain) vanishes. Each such read is reported with a ray where it
vanishes, as an issue naming the op; reads Theta(1) in training (also ones vanishing only at init) and scale-free ops
(relu) are not reported. Only saturating reads through attained claims are enforced (`Read.enforced`).
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import ADAM, MUON, Graph, Mono, derive_for
from tensor_engine.exponents import ONE
from tensor_engine.primitives import PRIMITIVES
from tensor_engine.rules import ParamScales
from tensor_engine.solve import evaluate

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


def test_a_saturating_read_bounds_its_gain(monkeypatch):
    from tensor_engine.primitives.act import Act
    from tensor_engine.primitives.base import RegimeRead

    def gained(self, op):
        return (RegimeRead(0, "gained input", gain=N),)

    monkeypatch.setattr(Act, "regime_reads", gained)
    d = evaluate(_act_on("gelu", ONE), {"W_in": ParamScales(ONE, ONE), "W_out": ParamScales(-N, -N)})
    assert "violated: gained input of act act must be O(1) (scale n)" in d.issues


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


def test_an_unattained_theta_1_change_makes_an_attained_vanishing_forward_unknown():
    """An O(1) change upper bound prevents proving vanishing but cannot establish a nonvanishing trained read."""
    assert _rays(derive_for(_norm_on(None), ADAM)) == {("ln", "W_in"): None}
    late = evaluate(_norm_on(None), {"W_in": ParamScales(-N, ONE), "ln": ParamScales(ONE, ONE),
                                     "W_out": ParamScales(-N, -N)})
    (read,) = late.reads
    assert late.forward["W_in"] == -N and late.trained("W_in") == ONE
    assert (read.forward_attained, read.change_attained) == (True, False)
    assert _rays(late) == {("ln", "W_in"): "unknown"}
    assert _degenerate(late) == []
    assert late.degenerate() == {}


def test_a_read_without_an_attained_alternative_is_explicitly_unknown():
    d = evaluate(_norm_on(None), {"W_in": ParamScales(-N, ONE), "ln": ParamScales(ONE, ONE),
                                "W_out": ParamScales(-N, -N)})
    d.reads = (replace(d.reads[0], forward_attained=False, change_attained=False),)
    (read,) = d.reads
    assert d.regimes()[read] == "unknown"
    assert d.degenerate_issues() == []


def test_an_attained_theta_1_alternative_is_nondegenerate():
    d = evaluate(_act_on("gelu", ONE), {"W_in": ParamScales(ONE, -N), "W_out": ParamScales(-N, -N)})
    (read,) = d.reads
    assert (read.forward_attained, read.change_attained) == (True, False)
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


@pytest.mark.parametrize("kind, graph, what, saturates", [
    ("act", lambda: _act_on("gelu", ONE), "input", True),
    ("norm", lambda: _norm_on(ONE), "input", False),
    ("softmax", _softmax_graph, "input", True),
    ("pool", lambda: PRIMITIVES["pool"].conformance_case().graph(), "logits", True),
    ("sink_softmax", lambda: PRIMITIVES["sink_softmax"].conformance_case().graph(), "input", True),
    ("delta_rule", lambda: PRIMITIVES["delta_rule"].conformance_case().graph(), "decay", True),
    ("sinkhorn", lambda: PRIMITIVES["sinkhorn"].conformance_case().graph(), "input", True),
])
def test_every_regime_primitive_declares_its_read(kind, graph, what, saturates):
    d = derive_for(graph(), ADAM)
    assert {(r.what, r.saturates, r.attained, r.enforced) for r in d.reads if r.kind == kind} == {
        (what, saturates, True, saturates)}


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
            expected = [(op.inputs[read.input_index].name, read.what, read.saturates, read.gain)
                        for read in declared]
            assert actual == expected, op.kind


def test_a_read_with_an_invalid_input_index_is_an_error(monkeypatch):
    from tensor_engine.errors import DerivationError
    from tensor_engine.primitives.act import Act
    from tensor_engine.primitives.base import RegimeRead

    monkeypatch.setattr(Act, "regime_reads", lambda self, op: (RegimeRead(1, "input"),))
    with pytest.raises(DerivationError, match="input 1, but the op has 1 inputs"):
        derive_for(_act_on("gelu", ONE), ADAM)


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


def test_a_grown_bias_behind_an_unattained_gradient_does_not_attain_its_read():
    """mHC's Sinkhorn backward annihilates the gradient of identical streams (`SINKHORN_STEP_DERIVATIVE.unattained`), so
    the zero-init logits bias S_res and its projection W_res have no attained update: the bias's grown size is not an
    attained alternative of the Sinkhorn read. S_pre (a sigmoid read) keeps its."""
    from tensor_engine.assumptions import Assumptions
    from tensor_engine.primitives.hyper_residual import conformance_graph
    from tensor_engine.solve import _unattained_gradients, resolve_assumptions
    g = conformance_graph()
    zero = {name for name, p in g.params.items() if p.zero_init}
    weak, _ = _unattained_gradients(g, resolve_assumptions(g, Assumptions()), zero)
    assert {"S_res", "W_res"} <= weak and "S_pre" not in weak
    attained = {read.tensor: read.attained for read in derive_for(g, ADAM).reads if read.tensor.startswith("S_")}
    assert attained == {"S_pre": True, "S_post": True, "S_res": False, "S_head_pre": True}


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", [ADAM, MUON])
@pytest.mark.parametrize("step", [1, 10, 40])
def test_the_mhc_trained_reads_conform_to_the_engine(optimizer, step):
    """The shipped trained read (the larger forward/change RMS) must have the engine's depth exponent."""
    import numpy as np
    from tensor_engine.primitives.hyper_residual import conformance_graph
    from tensor_engine.validate import measure
    g, ratios = conformance_graph(), (1, 2, 4, 8)
    d = derive_for(g, optimizer)
    assert _rays(d)[("B", "S_res")] == {"depth": 1} and _rays(d)[("A", "S_pre")] is None
    _, _, data = measure(g, optimizer, "depth", ratios, {"vocab": 64, "d": 32, "n": 4, "d_ff": 64}, {"stream": 2},
                         batch=2, seq=4, seeds=3, step=step, init_independent_of=(), derivation=d)
    for tensor in ("S_pre", "S_res"):
        measured = [max(data[r][("forward", tensor)], data[r][("delta", tensor)]) for r in ratios]
        slope = np.polyfit(np.log(ratios), np.log(measured), 1)[0]
        expected = float(d.trained(tensor).get("depth"))
        assert abs(slope - expected) < 0.1, (tensor, slope, expected)
