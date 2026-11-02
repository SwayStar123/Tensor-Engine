"""Conformance: the engine's exponents against measured scaling of the real computation (`validate.py`).

Every tensor's forward / loss-gradient / parameter-gradient / per-step-change slope is measured in
torch at several sizes and compared with the engine. Tolerances absorb finite sizes. Known,
explained deviations are listed per case (EXPECTED) with the reason; anything else fails, so a wrong
rule, a missing sum, or drift between the rules and the executor shows up here.
"""
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch
from torch import nn

from tensor_engine import ADAMUON, DUAL, NORMUON, Graph, Mono, derive, derive_for, parameterize
from tensor_engine import validate
from tensor_engine.calculus import ADAM, MUON, Chain, executed_transforms
from tensor_engine.validate import Check, conformance, expected_quantities, measured
from tensor_engine.frontend import trace
from tensor_engine.graph import Count
from tensor_engine.assumptions import GradientScale
from tensor_engine.solve import _evaluate, evaluate

from tensor_engine.model_zoo.models import attention_block, deep_transformer, mlp

TRANSFORMER = {"vocab": 512, "d_model": 32, "heads": 2, "head_dim": 16, "d_ff": 86}


def off(checks, tol, expected=()):
    return [str(c) for c in checks if c.exceeds(tol) and (c.quantity, c.name) not in expected]


class _FixedFactor:
    def factor(self, op):
        return op.factor


def _reduction(operation):
    from tensor_engine.primitives import of

    positions = Mono.of(seq=1)
    graph = Graph(seq=positions, positions=positions)
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    op = graph.position_reduce(x, "pooled", keepdim=True, operation=operation).producer
    return graph, op, of(op)


def _slope(measure, counts=(8, 32, 128)):
    values = [measure(count) for count in counts]
    return float(np.polyfit(np.log(counts), np.log(values), 1)[0])


@pytest.mark.parametrize(("operation", "forward_gain"), [("mean", -0.5), ("sum", 0.5)])
def test_growing_position_reduction_forward_conformance(operation, forward_gain):
    """The registered forward rule (and, where the solver is feasible, the derivation) against the executed reduction
    of positions that are independent at initialization."""
    from tensor_engine import rules

    graph, op, primitive = _reduction(operation)

    def measure(count):
        torch.manual_seed(count)
        inputs = torch.randn(4096, count, 4)
        return primitive.run(op, [inputs], None, None).square().mean().sqrt().item()

    assert rules.forward(op, [Mono()], None, _FixedFactor()) == [Mono.of(seq=forward_gain)]
    assert _slope(measure) == pytest.approx(forward_gain, abs=0.03)
    if operation == "mean":     # the sum has no stable parameterization to derive without a free scale
        graph.loss(graph.norm(op.output, "normalized", gain=False))
        assert derive(graph).forward[op.output.name] == Mono.of(seq=forward_gain)


@pytest.mark.parametrize(("operation", "delta_gain"), [("mean", 0.0), ("sum", 1.0)])
def test_growing_position_reduction_coherent_change_conformance(operation, delta_gain):
    """The registered trained-change rule against a perturbation that is the same at every position (the stated
    coherent alignment): the sum's change grows like the count (LLN) and the mean's is order one, while a perturbation
    independent across positions follows the CLT slopes instead."""
    from tensor_engine import rules

    _, op, primitive = _reduction(operation)

    def change(count, coherent):
        torch.manual_seed(count)
        base = torch.randn(256, count, 4)
        step = torch.randn(256, 1, 4) if coherent else torch.randn(256, count, 4)
        step = step.expand(-1, count, -1) * 1e-3
        moved = primitive.run(op, [base + step], None, None) - primitive.run(op, [base], None, None)
        return moved.square().mean().sqrt().item()

    assert rules.delta(op, [Mono()], [Mono()], None, _FixedFactor()) == [Mono.of(seq=delta_gain)]
    assert _slope(lambda count: change(count, True)) == pytest.approx(delta_gain, abs=0.03)
    clt_gain = 0.5 if operation == "sum" else -0.5
    assert _slope(lambda count: change(count, False)) == pytest.approx(clt_gain, abs=0.05)


@pytest.mark.parametrize(("operation", "factor"), [("mean", lambda count: 1 / count), ("sum", lambda count: 1)])
def test_growing_position_reduction_input_backward_factor(operation, factor):
    from tensor_engine.primitives import of

    positions = Mono.of(seq=1)
    graph = Graph(seq=positions, positions=positions)
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    reduced = graph.position_reduce(x, operation, keepdim=True, operation=operation)
    op = reduced.producer
    inputs = torch.randn(2, 6, 3, requires_grad=True)

    output = of(op).run(op, [inputs], None, None)
    gradient = torch.autograd.grad(output.sum(), inputs)[0]

    torch.testing.assert_close(gradient, torch.full_like(inputs, factor(inputs.shape[1])))
    expected = Mono.of(seq=-1) if operation == "mean" else Mono()
    assert of(op).backward(op, [Mono()], Mono(), None, op.attrs["factor"], None) == [expected]


# Explained first-step deviations. AdaMuon: one use, no momentum history yet, so Sign(M) is exactly rank one and acts
# aligned, above the flat full-rank rule its training steps follow (`update_norms.SIGN_RANK_ONE_STEP`)
FIRST_STEP_EXPECTED = {"sign_muon_entry_moment_rms": {("delta", n) for n in ("W_h1", "b_h1", "h1", "W_out", "b_out")}}


@pytest.mark.parametrize("opt, init_law", [(Chain(t), "gaussian") for t in executed_transforms()]
                         + [(DUAL, "gaussian"), (ADAM, "orthogonal"), (MUON, "orthogonal")],
                         ids=lambda v: getattr(v, "name", v))
def test_mlp_width(opt, init_law):
    """Every executed transform (`calculus.executed_transforms`) as a chain: a new optimizer is checked automatically;
    DUAL's step is resolved per parameter (no bare executed instance).
    The gradient is rank one (batch 1 x 1 position); SOAP's rank-one rule holds only with a damping above float32's
    noise in the rotated gradient (`validate.BASE_EPS`, findings 2026-10-02). Orthogonal init changes no exponent
    (`init_law`). A weight-relative step has no rule from a zero init (`calculus._weight_scale`; tests/test_relative.py
    checks it is undetermined), so its biases start at unit scale."""
    graph = mlp(zero_bias=not opt.transform.weight_relative)
    checks = conformance(graph, opt, "width", ratios=(2, 8, 32), base={"in": 32, "hidden": 32, "out": 32},
                         batch=1, seq=1, seeds=4, init_law=init_law)
    assert measured(checks) == expected_quantities(graph)
    deviating = [c for c in checks if c.exceeds(0.15)]
    assert {(c.quantity, c.name) for c in deviating} == FIRST_STEP_EXPECTED.get(opt.name, set())
    assert all(c.measured > c.engine for c in deviating)


@pytest.mark.parametrize("activation", ["sin", "relu6", "hardsigmoid", "hardswish"])
def test_mlp_width_bounded_activation(activation):
    """Frontend-relevant bounded-input activations are numerically measured like relu."""
    checks = conformance(mlp(act=activation), ADAM, "width",
                         ratios=(2, 8, 32), base={"in": 32, "hidden": 32, "out": 32},
                         batch=1, seq=1, seeds=4)
    assert measured(checks) == expected_quantities(mlp(act=activation))
    assert off(checks, 0.15) == []


ORTHOGONAL_SLOW = ["gaussian", pytest.param("orthogonal", marks=pytest.mark.slow)]


@pytest.mark.parametrize("init_law", ORTHOGONAL_SLOW)
@pytest.mark.parametrize("opt", [ADAM, MUON, DUAL, NORMUON, ADAMUON], ids=lambda o: o.name)
def test_transformer_width(opt, init_law):
    checks = conformance(deep_transformer(modern=True), opt, "width", ratios=(1, 2, 4, 8), base=TRANSFORMER,
                         base_depth={"stream": 2}, batch=1, seq=4, seeds=3, init_law=init_law)
    # the head's per-step change approaches its width-independent limit only from below at these
    # small widths (as the MLP's W_out does, flat by width ~1000)
    assert measured(checks) == expected_quantities(deep_transformer(modern=True))
    assert off(checks, 0.3, expected={("delta", "unembed")}) == []


@pytest.mark.parametrize("init_law", ORTHOGONAL_SLOW)
def test_transformer_depth(init_law):
    checks = conformance(deep_transformer(modern=True), ADAM, "depth", ratios=(1, 2, 4, 8), base=TRANSFORMER,
                         base_depth={"stream": 2}, batch=2, seq=8, seeds=4, init_law=init_law)
    # the stream's total per-step change decays with depth: propagated changes add incoherently while
    # the engine bounds them as coherent (docs/findings.md, depth coherence)
    assert measured(checks) == expected_quantities(deep_transformer(modern=True))
    assert off(checks, 0.25, expected={("delta", "res_mlp"), ("delta", "res_attn")}) == []


@pytest.mark.parametrize("padding_mode", ["reflect", "replicate", "circular"])
def test_frontend_conv2d_padding_mode_conformance(padding_mode):
    """Fixed padding only repeats a bounded number of input coordinates, so it changes constants but not the
    channel fan-in, fan-out, gradient or update exponents.  Vary both channel dimensions read by those rules."""
    class Convolution(nn.Module):
        def __init__(self, fan_in, fan_out):
            super().__init__()
            self.conv = nn.Conv2d(fan_in, fan_out, 3, padding=1, padding_mode=padding_mode, bias=False)

        def forward(self, x):
            return self.conv(x)

    def example(model):
        return (torch.randn(2, model.conv.in_channels, 6, 6),)

    axes = {"fan_in": (8, 16), "fan_out": (8, 16)}
    traced = trace(Convolution, example, None, {"x": "BCHW"}, axes=axes, check=True)
    derivation = derive(traced.graph)
    checks = validate.module_conformance(
        Convolution, example, traced, derivation, parameterize(derivation, ADAM), ADAM,
        ratios=(1, 2, 4), seeds=3, device="cpu")
    for axis in axes:
        assert expected_quantities(traced.graph) <= measured(checks[axis])
        assert off(checks[axis], 0.3) == []


def _physical_l2(dim):
    """A projection followed by ``F.normalize`` over physical axis ``dim`` (0: batch, 1: position), with the module
    class and its example inputs."""
    class PhysicalL2(nn.Module):
        def __init__(self, batch=4, position=4):
            super().__init__()
            self.batch = batch
            self.position = position
            self.projection = nn.Linear(3, 4, bias=False)

        def forward(self, x):
            return torch.nn.functional.normalize(self.projection(x), dim=dim)

    def example(model):
        count = model.batch * model.position * 3
        return (torch.linspace(-1.0, 1.0, count).reshape(model.batch, model.position, 3),)

    return PhysicalL2, example


def _l2_checks(module, example, traced, axis):
    derivation = derive(traced.graph)
    checks = validate.module_conformance(
        module, example, traced, derivation, parameterize(derivation, ADAM), ADAM,
        ratios=(1, 2, 4), seeds=3, device="cpu")
    return {key: next(check for check in checks[axis] if (check.quantity, check.name) == key)
            for key in (("forward", _l2_norm(traced).output.name), ("grad", _l2_norm(traced).output.name))}


def _l2_norm(traced):
    return next(op for op in traced.graph.ops if op.kind == "norm" and op.attrs["norm_kind"] == "l2")


@pytest.mark.parametrize(("axis", "dim"), (("batch", 0), ("position", 1)))
def test_frontend_l2_reduction_uses_physical_axis_count(axis, dim):
    """A traced physical-axis L2 norm has one entry scale as the reduced count to -1/2."""
    module, example = _physical_l2(dim)
    traced = trace(module, example, None, {"x": "BTF"}, axes={axis: (4, 8)}, check=True)
    checks = _l2_checks(module, example, traced, axis)
    name = _l2_norm(traced).output.name
    assert checks["forward", name].engine == pytest.approx(-0.5)
    assert abs(checks["forward", name].error) < 0.15
    assert abs(checks["grad", name].error) < 0.15


@pytest.mark.parametrize(("axis", "dim", "wrong_count"),
                         (("batch", 0, Mono.of(position=1)),
                          ("position", 1, Mono.of(batch=1))))
def test_frontend_l2_conformance_detects_wrong_reduction_count(axis, dim, wrong_count):
    """The measured scale exposes a count taken from the other axis (swapped reduced axis), not an arbitrary one."""
    module, example = _physical_l2(dim)
    traced = trace(module, example, None, {"x": "BTF"},
                   axes={"batch": (4, 8), "position": (4, 8)}, check=True)
    normalized = _l2_norm(traced)
    correct_count = Mono.of(batch=1) if axis == "batch" else Mono.of(position=1)
    assert normalized.attrs["over"].size == correct_count
    normalized.attrs["over"] = replace(normalized.attrs["over"], extents=(Count(wrong_count),))
    assert _l2_checks(module, example, traced, axis)["forward", normalized.output.name].exceeds(0.15)


def test_attention_sequence_gradients():
    """The audit's bug: dq_i = sum_j dS_ij k_j sums over keys (the engine said T^-1 before the fix).
    Measured at init, each q, k, v gradient slope must lie between the engine's init-scale value (the
    keys' terms independent: CLT) and its training-scale value (coherent): at init dS correlates with k
    only through the shared input, adding T_eff / d_model to dq's mean square (tests/test_rule_findings.py), so
    over T = 16..256 at d_model 64 the slope sits in between."""
    ratios = (1, 4, 16)
    kwargs = dict(ratios=ratios, seq=16, batch=2, seeds=3, positions=Mono.of(seq=1),
                  base={"vocab": 4096, "d_model": 64, "heads": 2, "head_dim": 32})
    init = {(c.quantity, c.name): c for c in conformance(attention_block(), ADAM, "seq", **kwargs)}
    assert set(init) == expected_quantities(attention_block())
    training = derive_for(attention_block(), ADAM)
    assert training.assumptions.gradient_scale == GradientScale.TRAINING
    for name in ("W_q", "W_k", "W_v"):
        hi = float(np.polyfit(np.log(ratios), [math.log(training.grad[name].value(validate._ratios("seq", r)))
                                               for r in ratios], 1)[0])
        lo, got = init[("grad", name)].engine, init[("grad", name)].measured
        assert lo < hi and lo - 0.1 <= got <= hi + 0.1, (name, lo, got, hi)
    assert abs(init[("forward", "scores")].error) < 0.2 and abs(init[("forward", "probs")].error) < 0.2


def test_the_init_gradient_reading_is_taken_from_the_shipped_scales_not_a_new_solve():
    """A parameterization that is not the solver's (W_v's init halved in width): the init reading must evaluate its
    own scales; re-solving under init gives the maximal parameterization's gradients instead."""
    graph = attention_block()
    maximal = derive_for(graph, ADAM)
    scales = {n: replace(s, sigma=s.sigma + Mono.of(width=-1)) if n == "W_v" else s for n, s in maximal.scales.items()}
    shipped = evaluate(graph, scales, maximal.assumptions, maximal.evaluated_factors)
    init = replace(shipped.assumptions, gradient_scale=GradientScale.INIT)
    reading = _evaluate(graph, shipped.scales, init, shipped.evaluated_factors)
    assert reading.params["W_q"].grad != derive_for(graph, ADAM, init).params["W_q"].grad
    ratios = (1, 2, 4)
    checks = conformance(graph, ADAM, "width", ratios=ratios, base={"vocab": 64, "d_model": 16, "heads": 2, "head_dim": 8},
                         batch=1, seq=4, seeds=1, derivation=shipped)

    def slope(m):
        return float(np.polyfit(np.log(ratios), [math.log(m.value(validate._ratios("width", r))) for r in ratios], 1)[0])
    got = {(c.quantity, c.name): c.engine for c in checks}
    for name, p in reading.params.items():
        assert got["grad", name] == pytest.approx(slope(reading.grad[name]))
        assert got["param", name] == pytest.approx(slope(parameterize(shipped, ADAM)[name].multiplier + p.grad))


@pytest.mark.parametrize("step", [1, 2])
def test_gradients_are_read_at_the_step_they_are_measured_at(monkeypatch, step):
    """The gradients taken for step 1 are the init reading's (independent terms), from step 2 on the training
    reading's. The mix weights' gradient sums the mixed values' terms: n^-1/2 at init, 1 in training."""
    from tensor_engine.primitives.mix import _conformance_graph
    graph, ratios = _conformance_graph(), (1, 2, 4)
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM)
    data = {r: {("grad", "weights"): [1.0], ("param", "W_w"): [1.0]} for r in ratios}
    monkeypatch.setattr(validate, "measure_seeds", lambda *args, **kwargs: (derivation, rules, data))
    got = {c.quantity: c.engine for c in conformance(graph, ADAM, "width", ratios=ratios, step=step)}

    def slope(m):
        return np.polyfit(np.log(ratios), [math.log(m.value(validate._ratios("width", r))) for r in ratios], 1)[0]
    readings = {scale: _evaluate(graph, derivation.scales, replace(derivation.assumptions, gradient_scale=scale),
                                 derivation.evaluated_factors) for scale in GradientScale}
    slopes = {scale: {"grad": slope(r.grad["weights"]), "param": slope(rules["W_w"].multiplier + r.params["W_w"].grad)}
              for scale, r in readings.items()}
    assert slopes[GradientScale.INIT] == pytest.approx({"grad": -0.5, "param": -0.5})
    assert slopes[GradientScale.TRAINING] == pytest.approx({"grad": 0, "param": 0})
    assert got == pytest.approx(slopes[GradientScale.INIT if step == 1 else GradientScale.TRAINING])


def test_the_init_reading_averages_a_use_over_its_own_positions():
    """At init the step's mean over a use's positions adds independent terms: a parameter used at the T / r pooled
    positions (W_out, the pooled biases) reads (T / r)^-1/2 of one use's gradient, +1/2 along compression; the uses at
    the graph's T positions and the training reading (coherent: the mean is one use's) are unchanged."""
    from tensor_engine.primitives.pool import conformance_graph
    graph = conformance_graph()
    d = derive_for(graph, ADAM)
    readings = {scale: _evaluate(graph, d.scales, replace(d.assumptions, gradient_scale=scale), d.evaluated_factors)
                for scale in GradientScale}
    slopes = {scale: {name: p.grad.at({"compression": 1}) for name, p in r.params.items()}
              for scale, r in readings.items()}
    before = {name: -1 for name in ("W_in", "W_v", "W_z", "W_v2", "W_z2")}
    assert slopes[GradientScale.TRAINING] == {**before, "W_out": 0, "pooled_bias": -1, "pooled_overlap_bias": -1}
    assert slopes[GradientScale.INIT] == {**before, "W_out": 0, "pooled_bias": Fraction(-1, 2),
                                          "pooled_overlap_bias": Fraction(-1, 2)}


# ----- the measurement must not drop or hide a quantity ---------------------------------------------------------------

MLP = dict(ratios=(2, 8, 32), base={"in": 32, "hidden": 32, "out": 32}, batch=1, seq=1, seeds=1)


def poisoned(monkeypatch, value, key=("forward", "h0")):
    """`validate.measure_seeds` with ``value`` injected as ``key``'s measurement of every seed at every ratio."""
    real = validate.measure_seeds

    def measure(*args, **kwargs):
        d, rules, data = real(*args, **kwargs)
        for per_ratio in data.values():
            per_ratio[key] = [value] * len(per_ratio[key])
        return d, rules, data
    monkeypatch.setattr(validate, "measure_seeds", measure)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0, 0.0])
def test_a_bad_measurement_raises_instead_of_vanishing(monkeypatch, value):
    """A NaN, infinite, negative or (unpredicted) zero RMS used to drop its check silently, and the tests'
    ``>= 25`` count let it pass."""
    poisoned(monkeypatch, value)
    with pytest.raises(ValueError, match="forward h0"):
        conformance(mlp(), ADAM, "width", **MLP)


@pytest.mark.parametrize("ratio", [2, 8, 32])
def test_a_quantity_missing_at_a_ratio_raises(monkeypatch, ratio):
    real = validate.measure_seeds

    def measure(*args, **kwargs):
        d, rules, data = real(*args, **kwargs)
        del data[ratio][("forward", "h0")]
        return d, rules, data
    monkeypatch.setattr(validate, "measure_seeds", measure)
    with pytest.raises(ValueError, match="not measured at every ratio"):
        conformance(mlp(), ADAM, "width", **MLP)


def test_a_structural_zero_the_engine_predicts_is_left_out():
    """A zero-initialised readout makes the hidden layer's gradient exactly zero at init (`onset`): that
    quantity is skipped, because the engine predicts it, and every other one is still measured."""
    g = Graph()
    d_in, width, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), width, "W_in"), "relu", name="h")
    g.loss(g.linear(h, d_out, "W_out", zero_init=True))
    got = measured(conformance(g, ADAM, "width", **MLP))
    zero_gradients = {("grad", "W_in"), ("grad", "h"), ("param", "W_in")}    # through the zero readout
    zero_changes = {("delta", "W_in"), ("delta", "h")}                        # W_in does not move on step one
    assert not got & (zero_gradients | zero_changes)
    assert expected_quantities(g) == got


def test_a_nan_error_fails_the_tolerance_filter():
    nan = Check("forward", "x", 0.0, float("nan"), 0.1)
    assert math.isnan(nan.error) and nan.exceeds(0.15) and off([nan], 0.15) == [str(nan)]
    assert not Check("forward", "x", 0.0, 0.1, 0.1).exceeds(0.15) and Check("forward", "x", 0.0, 0.2, 0.1).exceeds(0.15)


def test_an_inverted_interval_raises():
    """A low end above the upper one is no interval: it raises rather than letting every slope above it conform."""
    assert Check("grad", "x", -0.5, 0.3, 0.1, bound=0.0).error == 0.3
    with pytest.raises(ValueError, match="above its upper end"):
        Check("grad", "x", 0.5, 0.3, 0.1, bound=0.0)


@pytest.mark.parametrize("step", [0, -1, True, 1.5])
def test_measure_rejects_invalid_selected_steps(step):
    with pytest.raises(ValueError, match="positive integer selected step"):
        validate.measure(mlp(), ADAM, "width", **MLP, base_depth={}, step=step)


def test_a_layered_parameters_gradient_is_one_value_per_seed():
    """`measure_seeds` records a parameter of a repeated block once per seed (the mean over its layers), as the module
    executor does, so `_slope_se` counts seeds, not seeds x layers."""
    from tensor_engine.model_zoo.models import prenorm_mlp_stack
    kwargs = dict(base={"in": 16, "d_model": 16, "d_ff": 32, "out": 16}, base_depth={"stream": 3}, batch=1, seq=2)

    def gradients(**options):
        data = validate.measure_seeds(prenorm_mlp_stack(), ADAM, "width", (1,), **kwargs, **options)[2][1]
        return {key: values for key, values in data.items() if key[0] == "param"}
    both = gradients(seeds=2)
    first, second = gradients(seeds=1), gradients(seeds=1, seed_offset=1)
    assert {"W_a", "W_b"} <= {name for _, name in both}
    assert all(len(values) == 2 and values == first[key] + second[key] and values[0] != values[1]
               for key, values in both.items())


def test_measure_runs_updates_through_the_selected_step(monkeypatch):
    events = []
    real_optimizer = validate.EngineOptimizer

    class RecordingOptimizer:
        def __init__(self, groups):
            self.optimizer = real_optimizer(groups)

        def zero_grad(self):
            events.append("zero_grad")
            self.optimizer.zero_grad()

        def step(self):
            events.append("step")
            self.optimizer.step()

    monkeypatch.setattr(validate, "EngineOptimizer", RecordingOptimizer)
    kwargs = dict(ratios=(2,), base=MLP["base"], batch=1, seq=1, seeds=1, base_depth={})

    validate.measure(mlp(), ADAM, "width", **kwargs, step=1)
    assert events == ["zero_grad", "step"]

    events.clear()
    validate.measure(mlp(), ADAM, "width", **kwargs, step=2)
    assert events == ["zero_grad", "step", "zero_grad", "step"]


# ----- every primitive's own case (`Primitive.conformance_case`): a new primitive is measured automatically --------

def _optimizer(name):
    from tensor_engine.calculus import SGD
    from tensor_engine.geometry import HYPERP
    return {"adam": ADAM, "muon": MUON, "sgd": SGD, "hyperp": HYPERP}[name]


def _case_ids():
    from tensor_engine.primitives import conformance_cases
    return [(kind, axis, opt) for kind, case in sorted(conformance_cases().items())
            for axis in case.axes for opt in case.optimizers]


@pytest.mark.parametrize("kind,axis,opt", _case_ids(), ids=lambda v: str(v))
def test_primitive_case(kind, axis, opt):
    from tensor_engine.primitives import conformance_cases
    case = conformance_cases()[kind]
    assert kind in {op.kind for op in case.graph().ops}, f"{kind}'s conformance graph does not use it"
    assert case.run(axis, _optimizer(opt)) == []


def test_the_graph_measurement_holds_the_selections_of_its_measured_passes_but_not_of_earlier_steps(monkeypatch):
    from tensor_engine.primitives import conformance_cases
    case = conformance_cases()["route"]
    draws = []
    mask = validate.HeldSelection.mask

    def spy(self, draw):
        used = mask(self, draw)
        draws.append((used, draw()))                                # (the selection used, the one drawn afresh)
        return used

    monkeypatch.setattr(validate.HeldSelection, "mask", spy)
    conformance(case.graph(), ADAM, "experts", **{**dict(case.kwargs), "ratios": (1, 2, 4), "seeds": 2, "step": 2})
    assert len(draws) == 3 * 2 * 2                                  # before and after the step, per seed and ratio
    moved = False
    for before, after in (draws[i:i + 2] for i in range(0, len(draws), 2)):
        assert (after[0] == before[0]).all()
        moved |= bool((after[1] != before[0]).any())
    assert moved, "no selection moved: the test would not tell holding from redrawing"


def _block_reference(graph, d, axis, ratios, keys, base, base_depth):
    """The engine slopes `_checks` compares ``keys`` with, from stand-in measurements."""
    data = {r: {key: [float(r)] for key in keys} for r in ratios}
    checks = validate._checks(graph, d, parameterize(d, ADAM), ADAM, axis, ratios, data, before=1, through=2,  # training
                              positions=Mono(), seq=4, blocks=validate._graph_blocks(graph, axis, base, base_depth))
    return {(c.quantity, c.name): c.engine for c in checks}


def _rms_slope(ratios, values):
    return float(np.polyfit(np.log(ratios), np.log(values), 1)[0])


def test_the_reference_of_a_gradient_zero_in_the_first_block_is_the_rms_over_the_recorded_blocks():
    """mHC's first block reads identical copies, so its read gate's gradients are zero there (`onset.first_block_null`):
    the RMS over L blocks is sqrt((L - 1) / L) of the typical block's, which the engine's reference includes; the write
    gate's is typical in every block."""
    from tensor_engine.primitives.hyper_residual import conformance_graph
    graph = conformance_graph()
    d = derive_for(graph, ADAM, init_independent_of=())
    ratios = (1, 2, 4)
    blocks = np.array([2 * r for r in ratios], dtype=float)                 # base depth 2
    engine = _block_reference(graph, d, "depth", ratios, [("grad", "A"), ("param", "W_pre"), ("param", "W_post")],
                              {"vocab": 16, "d": 16, "n": 4, "d_ff": 32}, {"stream": 2})
    rms = np.sqrt((blocks - 1) / blocks)
    assert d.grad["A"] == Mono.of(depth=-2) and engine["grad", "A"] == pytest.approx(_rms_slope(ratios, rms / blocks ** 2))
    assert engine["param", "W_pre"] == pytest.approx(_rms_slope(ratios, rms / blocks ** 2))
    assert engine["param", "W_post"] == pytest.approx(-1.0)


@pytest.mark.parametrize("slope,conforms", [(0.0, True), (-0.25, True), (-0.5, True), (-1.0, False), (0.5, False)])
def test_a_first_step_change_is_compared_with_the_interval_of_its_eps_regime(slope, conforms):
    """mHC's read gate W_pre sees an init-scale gradient n^-1 below its eps's (the training one): Adam's first step is
    sign-like where |g| >> eps and eps-damped (n^-1/2 smaller here) where |g| << eps, and which one a measured size sees
    is set by |g| / eps's constant, which the exponents do not carry. Its output's change is compared with the interval
    [damped, undamped] (`validate._step_changes`): any slope in it conforms, one beyond it by more than 0.4 does not."""
    from tensor_engine.primitives.hyper_residual import conformance_graph
    graph = conformance_graph()
    d = derive_for(graph, ADAM, init_independent_of=())
    ratios, key = (1, 2, 4, 8), ("delta", "W_pre")
    data = {r: {key: [float(r) ** slope]} for r in ratios}
    (check,) = validate._checks(graph, d, parameterize(d, ADAM), ADAM, "width", ratios, data, before=0, through=1,
                                positions=Mono(), seq=4, blocks={})
    assert (check.engine, check.bound) == (pytest.approx(-0.5), pytest.approx(0.0))
    assert check.exceeds(0.4) is not conforms


def test_a_block_changes_first_block_is_read_at_each_compared_ends_reading(monkeypatch):
    """A block tensor's change is compared with the RMS over its blocks at each end of its interval; the first block's
    part is read at that end's reading (`validate._step_readings`): step 1's init-scale one above, the damped one
    (W_pre's update eps-damped) below, never the derivation's training reading."""
    from tensor_engine.primitives.hyper_residual import conformance_graph
    from tensor_engine.solve import first_block_change
    graph = conformance_graph()
    d = derive_for(graph, ADAM, init_independent_of=())
    seen = []

    def recording(reading):
        seen.append(reading)
        return first_block_change(reading)
    monkeypatch.setattr(validate, "first_block_change", recording)
    ratios, key = (1, 2, 4, 8), ("delta", "W_pre")
    data = {r: {key: [float(r) ** -0.25]} for r in ratios}
    validate._checks(graph, d, parameterize(d, ADAM), ADAM, "width", ratios, data, before=0, through=1,
                     positions=Mono(), seq=4, blocks={("tensor", "W_pre"): lambda ratio: 2})
    assert d.assumptions.gradient_scale == GradientScale.TRAINING
    assert len(seen) == 2 and all(r.assumptions.gradient_scale == GradientScale.INIT for r in seen)
    assert seen[0].scales["W_pre"].mu == d.scales["W_pre"].mu != seen[1].scales["W_pre"].mu


def test_an_interval_is_the_hull_of_its_two_readings_slopes(monkeypatch):
    """The two readings of a change bracket it, but their block averages' slopes can come out in either order at finite
    size (a first block damped at one end only): the interval is their hull, not an error. Here the low reading is
    forced above the upper one."""
    from tensor_engine.primitives.hyper_residual import conformance_graph
    graph = conformance_graph()
    d = derive_for(graph, ADAM, init_independent_of=())
    real = validate._step_changes

    def swapped(readings, damped, before, read):
        upper, lower = real(readings, damped, before, read)
        return upper, {**lower, "W_pre": upper["W_pre"] + Mono.of(width=Fraction(1, 2))}
    monkeypatch.setattr(validate, "_step_changes", swapped)
    ratios, key = (1, 2, 4, 8), ("delta", "W_pre")
    data = {r: {key: [float(r) ** 0.25]} for r in ratios}
    (check,) = validate._checks(graph, d, parameterize(d, ADAM), ADAM, "width", ratios, data, before=0, through=1,
                                positions=Mono(), seq=4, blocks={})
    assert check.bound - check.engine == pytest.approx(0.5) and not check.exceeds(0.0), check


@pytest.mark.parametrize("heads,slope,conforms", [(2, 0.0, True), (2, -0.5, True), (2, -1.0, False),
                                                   (1, 0.0, True), (1, -0.5, False)])
def test_a_built_share_is_compared_down_to_the_clt_reading_unless_the_structure_fixes_its_constant(heads, slope,
                                                                                                   conforms):
    """A frozen head W reads h (n -> fixed out), so its output's change is W0 dh alone. Its built part (dh's part built
    through W^T) has the whole change's exponent, but with a second head W_main reading h it is W's share of the update
    of W_h, whose constant is the ratio of the two heads' gradient parts: its local slope lies between the CLT reading
    (n^-1/2) and the coherent one (n^0). With W the only head the whole gradient comes through W^T, a Gram form whose
    constant the network fixes: the lower end stays the coherent reading (`validate._step_changes`)."""
    from tensor_engine.model_zoo.models import two_heads
    if heads == 2:
        graph = two_heads()
    else:
        graph = Graph()
        n, out = graph.dim("hidden", width=1), graph.dim("out")
        h = graph.act(graph.linear(graph.input("x", graph.dim("in")), n, "W_h"), "relu", name="h1")
        graph.loss(graph.linear(h, out, "W_side"))
    graph.freeze("W_side")
    d = derive_for(graph, ADAM)
    ratios, key = (1, 2, 4, 8), ("delta", "W_side")
    data = {r: {key: [float(r) ** slope]} for r in ratios}
    (check,) = validate._checks(graph, d, parameterize(d, ADAM), ADAM, "width", ratios, data, before=0, through=1,
                                positions=Mono(), seq=4, blocks={})
    assert (check.engine, check.bound) == ((pytest.approx(-0.5), pytest.approx(0.0)) if heads == 2
                                           else (pytest.approx(0.0), None))
    assert check.exceeds(0.4) is not conforms


@pytest.mark.slow
def test_the_mhc_read_gate_gradient_is_pre_asymptotic_at_two_blocks_only():
    """The depth residue of mHC's read-gate gradient (findings 2026-10-31): over the live blocks (float64, 16 seeds) its
    RMS falls as the engine's L^-2 from 4 to 8 blocks but much slower from 2 to 4, with the copy deviation and the
    read's norm-output gradient (each L^-1) also short at 2 blocks: a finite-depth correction at L = 2, not a block
    position effect (the live blocks' values are alike)."""
    from tensor_engine.primitives.hyper_residual import conformance_graph
    from tensor_engine.torch_model import GraphModel, Shape
    graph = conformance_graph()
    d = derive_for(graph, ADAM, init_independent_of=())
    rules = parameterize(d, ADAM)
    rms = {}
    for blocks in (2, 4, 8):
        shape = Shape({"vocab": 64, "d": 32, "n": 4, "d_ff": 64}, {"width": 1.0, "depth": blocks / 2}, {"stream": 2})
        sums = {"A": np.zeros(blocks), "dev": np.zeros(blocks), "ln": np.zeros(blocks)}
        for seed in range(16):
            torch.manual_seed(seed)
            model = GraphModel(graph, d, rules, shape).double()
            inputs = {k: v.double() for k, v in validate._inputs(graph, shape, 2, 4).items()}
            logits, rec = model(None, record=True, retain_grad=True, inputs=inputs)
            torch.nn.functional.cross_entropy(logits[0].flatten(0, 1), torch.randint(0, 64, (8,))).backward()
            streams = [rec["stream"][0]] + rec["res"][:-1]            # each block's input
            for layer in range(blocks):
                sums["A"][layer] += rec["A"][layer].grad.pow(2).mean().item()
                sums["ln"][layer] += rec["ln"][layer].grad.pow(2).mean().item()
                sums["dev"][layer] += (streams[layer] - streams[layer].mean(-2, keepdim=True)).pow(2).mean().item()
        rms[blocks] = {key: np.sqrt(v[1:].mean() / 16) for key, v in sums.items()}
        assert sums["A"][0] <= 1e-20 * sums["A"][1:].min()                  # the first block's zero
        assert sums["A"][1:].max() < 3 * sums["A"][1:].min()

    def local(key, a, b):
        return math.log(rms[b][key] / rms[a][key]) / math.log(b / a)
    assert local("A", 2, 4) > -1.5 and local("A", 4, 8) < -1.75
    assert local("dev", 2, 4) > local("dev", 4, 8) and local("ln", 2, 4) > local("ln", 4, 8)


def _frozen_input_stack():
    from tensor_engine.model_zoo.models import prenorm_mlp_stack
    graph = prenorm_mlp_stack()
    graph.freeze("W_e")
    return graph


def test_a_block_reading_a_frozen_stream_input_is_unchanged_in_the_first_block_only():
    """The first block of a stream has no earlier block's write upstream: with the stack's input frozen, its stream input
    does not move over a step (`solve.first_block_change`: no change), the later blocks' does (typical)."""
    from tensor_engine.solve import first_block_change
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.torch_optim import EngineOptimizer
    from tensor_engine.torch_model import param_groups
    graph = _frozen_input_stack()
    d = derive_for(graph, ADAM)
    assert first_block_change(d)["ln"] is None and d.delta["ln"] is not None
    torch.manual_seed(0)
    shape = Shape({"in": 8, "d_model": 16, "d_ff": 32, "out": 4}, {"width": 1.0, "depth": 1.0}, {"stream": 3})
    model = GraphModel(graph, d, parameterize(d, ADAM), shape).double()
    inputs = {"x": torch.randn(2, 4, 8, dtype=torch.float64)}
    _, before = model(None, record=True, inputs=inputs)
    opt = EngineOptimizer(param_groups(model, 1e-2, 1e-8, optimizer=ADAM))
    model(None, inputs=inputs)[0][0].pow(2).mean().backward()
    opt.step()
    _, after = model(None, record=True, inputs=inputs)
    moved = [(a - b).abs().max().item() for a, b in zip(after["ln"], before["ln"])]
    assert moved[0] == 0 and min(moved[1:]) > 0


def test_the_reference_of_a_change_absent_in_the_first_block_is_the_rms_over_the_recorded_blocks():
    graph = _frozen_input_stack()
    d = derive_for(graph, ADAM)
    ratios = (1, 2, 4)
    blocks = np.array([2 * r for r in ratios], dtype=float)
    engine = _block_reference(graph, d, "depth", ratios, [("delta", "ln"), ("delta", "act")],
                              {"in": 8, "d_model": 16, "d_ff": 32, "out": 4}, {"stream": 2})
    typical = np.array([d.delta["ln"].value(validate._ratios("depth", r)) for r in ratios])
    assert engine["delta", "ln"] == pytest.approx(_rms_slope(ratios, np.sqrt((blocks - 1) / blocks) * typical))
    assert engine["delta", "act"] == pytest.approx(_rms_slope(ratios, [d.delta["act"].value(validate._ratios("depth", r))
                                                                        for r in ratios]))


# Kinds without an optimizer conformance case. Position reduction instead has direct forward, coherent-change and input-backward
# checks above because growing reductions reject reachable trainable parameters pending count-lineage tracking.
WITHOUT_OWN_CASE = {
    "act", "add", "attend", "bias", "concat", "contract", "dropout", "expand", "gain", "lerp",
    "linear", "mul", "norm", "offset", "reshape", "residual", "rope", "scale", "softmax", "stream",
    "position_reduce",
}


def test_every_new_primitive_has_a_conformance_case():
    from tensor_engine.primitives import KINDS, conformance_cases
    missing = sorted(KINDS - WITHOUT_OWN_CASE - set(conformance_cases()))
    assert not missing, f"primitives without a conformance case (`Primitive.conformance_case`): {missing}"


@pytest.mark.parametrize("detached", [False, True], ids=["frozen", "stop-gradient"])
def test_expected_quantities_follow_gradient_paths(detached):
    g = Graph()
    d_in, width, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), width, "W_in"), "relu", name="h")
    if detached:
        h = g.stop_gradient(h, "h_detached")
    else:
        g.freeze("W_in")
    # A direct loss also trains the trunk in the detached case, while the auxiliary head does not.
    if detached:
        g.loss(g.linear(g.tensors["h"], d_out, "W_main"))
    g.loss(g.linear(h, d_out, "W_out"))
    checks = conformance(g, ADAM, "width", **MLP)
    assert measured(checks) == expected_quantities(g)
    if detached:
        assert ("grad", "h_detached") not in measured(checks)
        assert ("delta", "h_detached") in measured(checks)
    else:
        assert not measured(checks) & {("grad", "h"), ("grad", "W_in"), ("param", "W_in"),
                                       ("delta", "h"), ("delta", "W_in")}


@pytest.mark.parametrize("quantity", ["forward", "grad", "delta", "param"])
def test_unknown_structural_zero_name_raises(quantity):
    with pytest.raises(KeyError, match="unknown"):
        validate._structural_zeros(mlp())(quantity, "unknown")


@pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
def test_frozen_stream_input_pins_typical_layer_limitation(tied):
    g = deep_transformer(tied=tied)
    g.freeze("embed")
    from tensor_engine.onset import onset
    assert onset(g).change["stream"] == 1
    assert ("delta", "stream") in expected_quantities(g)
    with pytest.raises(ValueError, match="delta stream: unexpected zero RMS"):
        conformance(g, ADAM, "width", ratios=(1, 2), base=TRANSFORMER,
                    base_depth={"stream": 2}, batch=1, seq=2, seeds=1)


def test_primitive_case_rejects_a_quantity_missing_at_all_ratios(monkeypatch):
    real = validate.conformance

    def incomplete(*args, **kwargs):
        return [c for c in real(*args, **kwargs) if (c.quantity, c.name) != ("forward", "h0")]

    monkeypatch.setattr(validate, "conformance", incomplete)
    case = validate.ConformanceCase(mlp, kwargs=tuple(MLP.items()))
    with pytest.raises(ValueError, match="missing"):
        case.run("width", ADAM)


def test_parameter_and_output_gradient_onsets_are_distinct():
    # Same name, different gradients: the zero input makes dW zero, while the output has a live loss gradient.
    g = Graph()
    x = g.input("x", g.dim("in"))
    z = g.linear(x, g.dim("hidden"), "W_zero", zero_init=True)
    g.loss(g.linear(z, g.dim("out"), "W"))
    zero = validate._structural_zeros(g)
    assert zero("param", "W") and not zero("grad", "W")


@pytest.mark.parametrize("ratio", [2, 32])
def test_a_quantity_present_only_at_one_ratio_raises(monkeypatch, ratio):
    real = validate.measure_seeds

    def measure(*args, **kwargs):
        d, rules, data = real(*args, **kwargs)
        data[ratio][("forward", "unknown")] = [1.0]
        return d, rules, data

    monkeypatch.setattr(validate, "measure_seeds", measure)
    with pytest.raises(ValueError, match="not measured at every ratio"):
        conformance(mlp(), ADAM, "width", **MLP)
