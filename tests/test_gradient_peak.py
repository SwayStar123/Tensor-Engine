"""An update linear in the gradient is sized by the largest gradient of the run (`ParamResult.grad_peak`,
`onset.peak_gradients`).


A normaliser divides its gradient by the size of its input, which is smaller at init than after training has grown it
(a projection whose output feeds the normaliser starts at its init scale, n^-1/2, and its first update makes it Theta(1)).
So the init-scale gradient can exceed the training-scale one, and an lr sized from the training scale over-steps the first
SGD step: the one-step change of the projection's output grows like n^1/2 (the same mechanism as Kimi's per-head q / k / v
projections feeding the delta rule's head-wise RMSNorm, `docs/findings_log.md`). Adam and Muon normalise the step: no change.
"""
import copy
import functools
from dataclasses import replace
from fractions import Fraction
import math

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, MUON, SGD, Graph, Mono, derive_for, parameterize, rules, solve
from tensor_engine.objectives import CROSS_ENTROPY, Objective
from tensor_engine.calculus import (Chain, Elementwise, Grafted, Identity, Kronecker, Orthogonal, Rotated, Sphere)
from tensor_engine.dual import Dual
from tensor_engine.relative import LAMB, LARS, started_matrices
from tensor_engine.update_norms import Balanced, PostSecondMoment, SignOrthogonal, UnitRMS
from tensor_engine.assumptions import (INIT_SIZED_STEP, LAYER_NORM_UNCORRELATED, PEAK_STEP_ONSET, SGD_PEAK,
                                       SPREAD_CE_TARGETS, UNIT_LOSS_GRADIENT, Assumptions, GradientScale,
                                       NotMaximal, Stated)
from tensor_engine.claims.core import read_under
from tensor_engine.geometry import PRESETS
from tensor_engine.linting import lint
from tensor_engine.onset import orders
from tensor_engine.provenance import gradient_premises, nonlinear_gradients
from tensor_engine.solve import above_somewhere, evaluate_resolved
from tensor_engine.tp.finite import finite_trace
from tensor_engine.validate import SMALL_SIZES, conformance, fired
from tests import bands
from tests.known_misses import listed
from tests.slope_null import FINDING, SEEDS_PER_SET, SETS, Mean, expected_miss, log_slope, predicted, shifted

from tensor_engine.model_zoo.models import deep_transformer, mlp, topk_moe, transformer

GAUGE = PRESETS["mup"].gauge


def normalised_projection() -> Graph:
    """tokens -> embed (width) -> norm -> W_r (to a fixed dim k, output-like: init n^-1) -> norm over k -> unembed."""
    g = Graph()
    vocab, d, k = g.dim("vocab"), g.dim("d_model", width=1), g.dim("k")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    y = g.norm(g.linear(g.norm(h, "ln"), k, "W_r"), "ln_r")
    g.loss(g.linear(y, vocab, "unembed"), CROSS_ENTROPY)
    return g


def width(m):
    return m.get("width")


def first_gradient(d, name: str):
    """``name``'s gradient at step 1 (the init state's), in onset's recurrence."""
    return orders(d, SGD).at("grad", name, 1)


def test_init_gradient_above_the_training_gradient_sizes_the_sgd_lr():
    d = derive_for(normalised_projection(), SGD)
    r = d.params["W_r"]
    first = first_gradient(d, "W_r")
    assert width(first) == 0.5 and width(r.grad) == 0          # the normaliser amplifies the init gradient
    assert r.grad_peak == first
    rules = parameterize(d, SGD, GAUGE)
    assert width(rules["W_r"].lr) == -1.5                            # mu - entry(init gradient) = -1 - 1/2 (was -1)
    for name in ("unembed", "ln_r"):                                 # init gradient not above the training one: unchanged
        assert d.params[name].grad_peak == d.params[name].grad


def test_the_training_gradient_sizes_sgd_where_it_is_the_larger():
    """A pre-norm transformer: aligned training sums make the training-scale gradient the larger one everywhere, so the
    rule is the training-scale one, though some step-1 gradients are below it (an onset)."""
    d = derive_for(deep_transformer(), SGD)
    assert all(r.grad_peak == r.grad for r in d.params.values())
    assert any(above_somewhere(r.grad, first_gradient(d, name)) for name, r in d.params.items())


@pytest.mark.parametrize("optimizer", [ADAM, MUON])
def test_normalised_steps_do_not_read_the_peak(optimizer):
    d = derive_for(normalised_projection(), optimizer)
    assert all(r.grad_peak is None for r in d.params.values())


def gated_mix(readout: bool = True) -> Graph:
    """tokens -> W_gate (to a fixed n) -> sigmoid -> mix over n with a dense input v (n, m ~ width) -> W_out (without
    ``readout``: the loss on the mix, cross-entropy over the m ~ width coordinates as classes)."""
    g = Graph()
    vocab, n, m = g.dim("vocab"), g.dim("n"), g.dim("m", width=1)
    gate = g.act(g.linear(g.input("tokens", vocab), n, "W_gate"), "sigmoid")
    mixed = g.mix(gate, g.input("v", (n, m), "dense"), n, "mix")
    if readout:
        g.loss(g.linear(mixed, vocab, "W_out"), CROSS_ENTROPY)
    else:
        g.loss(mixed, CROSS_ENTROPY)
    return g


def peak_issues(d) -> dict[str, NotMaximal]:
    """The `NotMaximal` issues on the parameters whose peak and training-scale gradients differ."""
    peaked = {n for n, r in d.params.items() if r.grad_peak is not None and r.grad_peak != r.grad}
    return {issue.params[0]: issue for issue in d.issues if isinstance(issue, NotMaximal) and issue.params[0] in peaked}


def test_a_peak_sized_step_reports_its_gap_where_its_peak_exceeds_its_training_gradient():
    """W_gate's gradient sums sigma' g_r v_ir over the width m, with g = W_out^T dL independent of v at init: CLT at
    step 1 (m^-1/2 times the training sum, aligned: LLN). Its peak is the training gradient: the short first steps are
    an onset, not a `NotMaximal` gap, and as its readings rest on the mix's premises (`gradient_premises`) no onset is
    decided. A normaliser's W_r and the parameters upstream of it (step-1 gradient the peak) are below in training,
    where the derivation reads its update as attained: a gap, resting on `SGD_PEAK`, as does every step whose readings
    rest on a premise (W_gate's and W_out's on the mix's). Adam: neither."""
    graph = gated_mix()
    d = derive_for(graph, SGD)
    gate = d.params["W_gate"]
    first = first_gradient(d, "W_gate")
    assert not gate.grad.le(first) and first.le(gate.grad) and gate.grad_peak == gate.grad    # training exceeds init
    assert not peak_issues(d) and not [f for f in lint(graph, SGD, derivation=d) if f.kind == "not_maximal"]
    premised = gradient_premises(d.graph, d.assumptions, d.scales)
    assert {"W_gate", "W_out"} <= set(premised)
    assert not any(o.name == PEAK_STEP_ONSET.name for o in d.decided)
    assert {name for name, rule in parameterize(d, SGD, GAUGE).items() if SGD_PEAK in rule.assumes} == set(premised)
    projection = derive_for(normalised_projection(), SGD)
    r = projection.params["W_r"]
    assert f"below its derived update by ({r.grad} / {r.grad_peak})^1" in peak_issues(projection)["W_r"]
    below = {name for name, p in projection.params.items() if p.grad_peak != p.grad}
    assert set(peak_issues(projection)) == below
    assert "W_r" in below and "unembed" not in below
    peaked = below | set(gradient_premises(projection.graph, projection.assumptions, projection.scales))
    assert {name for name, rule in parameterize(projection, SGD, GAUGE).items() if SGD_PEAK in rule.assumes} == peaked
    plain = derive_for(mlp(), SGD)
    assert not peak_issues(plain)
    assert {name for name, stated in plain.param_stated.items() if SGD_PEAK in stated} == set(
        gradient_premises(plain.graph, plain.assumptions, plain.scales))
    adam = derive_for(gated_mix(), ADAM)
    assert not peak_issues(adam) and SGD_PEAK not in adam.stated


def test_an_onset_below_the_peak_is_decided_bounded_not_a_gap(monkeypatch):
    """With the mix's premises taken as holding (patched away), W_gate's short first steps are decided
    (`PEAK_STEP_ONSET`): short by exactly (G_1 / P) at step 1 and at most by the smaller bracket after, which never
    reaches P (the CLT sum stays unaligned there), so attained only on the training-built alignment; no `NotMaximal`.
    W_out takes its full update from step 1: derived."""
    monkeypatch.setattr(solve, "gradient_premises", lambda graph, assumptions, scales: {})
    monkeypatch.setattr(solve, "nonlinear_gradients", lambda graph, assumptions, scales: frozenset())
    d = derive_for(gated_mix(), SGD)
    gate, run = d.params["W_gate"], orders(d, SGD)
    assert not peak_issues(d)
    (bounded,) = [o for o in d.decided if o.name == PEAK_STEP_ONSET.name and o.outcome.value == "bounded"]
    assert bounded.reason.startswith(f"W_gate: short step 1 by exactly ({first_gradient(d, 'W_gate')} / {gate.grad})^1")
    assert bounded.reason.endswith(f"attained from step {run.first('update', 'W_gate')} on the training-built "
                                   "alignment only")
    (derived,) = [o for o in d.decided if o.name == PEAK_STEP_ONSET.name and o.outcome.value == "derived"]
    assert derived.reason.startswith("W_out: ") and "W_gate" not in derived.reason


def test_executed_sgd_steps_never_over_step_and_the_first_is_short_by_its_onset():
    """The transformer on the shipped path (`experiments.sgd_onset_check`), widths 1..8x, 8 seeds, 4 steps. Plain SGD:
    no parameter's stored change grows faster with width than its upper bracket at any step (the peak-sized lr
    over-steps nowhere); W_q / W_k's first step sits at its exact onset, n^-1/2 below the steady update, rejecting the
    steady order (the detector fires). Adam: their gradients alone rest on the training-built alignment, so their steps
    are at the steady update from step 1, as the statement's removal claims."""
    from experiments.sgd_onset_check import BASE, measured, predicted
    from tensor_engine.validate import at_measurement

    attention = ("W_q0", "W_k0", "W_q1", "W_k1")
    for optimizer, lr in ((SGD, 0.05), (ADAM, 0.003)):
        d = derive_for(at_measurement(transformer(), BASE, {}, batch=8, seq=16), optimizer)
        derived = parameterize(d, optimizer)
        bracket = predicted(d, optimizer, derived, 4)
        slopes = measured(d, optimizer, derived, [1, 2, 4, 8], 8, 4, lr, 8, 16)
        for name, steps in bracket.items():
            for k, (_, upper) in enumerate(steps):
                assert slopes[name][:, k].mean() < upper + 0.15, (name, k + 1, slopes[name][:, k], upper)
        for name in attention:
            (low, up), steady = bracket[name][0], bracket[name][-1][1]
            first = slopes[name][:, 0].mean()
            if optimizer is SGD:
                # the seeds' band plus the finite-size allowance: at the onset, and the steady order's own band rejected
                reach = bands.mean(slopes[name][:, 0], tests=len(attention)) + SMALL_SIZES
                assert low == up == steady - 0.5, (name, low, up, steady)
                assert abs(first - low) < reach, (name, first, reach)
                assert steady - first > reach, (name, first, reach)
            else:
                assert low == up == steady and all(abs(slopes[name][:, k].mean() - steady) < 0.1 for k in range(4))


@pytest.mark.parametrize("where", ["undamped", "damped"])
def test_a_peak_no_step_holds_leaves_the_derivation_unsettled(monkeypatch, where):
    """A refusal, not a crash (`onset.Overstep` is a `DerivationError`): where every round over-steps again (no stable
    peak), or the executed (damped) recurrence over-steps the peak the undamped one read, no lr is derived."""
    from tensor_engine import onset
    real = onset.orders

    def planted(d, optimizer, damping=True, reading=None, peak=None):
        if damping == (where == "damped"):
            peak = peak or {p: optimizer.step_gradient(r) for p, r in d.params.items() if r.mu is not None}
            raise onset.Overstep({p: g + Mono.of(width=1) for p, g in peak.items()}, "planted over-step")
        return real(d, optimizer, damping, reading, peak)
    monkeypatch.setattr(onset, "orders", planted)
    d = derive_for(mlp(), SGD)
    why = "no stable peak within" if where == "undamped" else "over-steps in the damped recurrence: planted over-step"
    assert len(d.unsettled) == 1 and why in d.unsettled[0]


def test_above_somewhere_is_above_on_some_ray():
    """The predicate behind the peak's two directions: above on one axis and below on another is above on some ray."""
    init = Mono.of(width=0, depth=0)
    assert above_somewhere(Mono.of(width=1, depth=-1), init)
    assert above_somewhere(Mono.of(width=0, depth=1), init)
    assert not above_somewhere(Mono.of(width=-1, depth=-1), init) and not above_somewhere(init, init)


@pytest.mark.parametrize("optimizer", [SGD, ADAM])
def test_the_derived_ce_seed_does_not_state_a_unit_loss_gradient(optimizer):
    """Neither growing-class CE (derived) nor fixed-class CE (constant order) reads a unit-gradient premise."""
    scaled = parameterize(derive_for(gated_mix(readout=False), optimizer), optimizer, GAUGE)
    assert SPREAD_CE_TARGETS in scaled["W_gate"].assumes and UNIT_LOSS_GRADIENT not in scaled["W_gate"].assumes
    fixed = parameterize(derive_for(gated_mix(), optimizer), optimizer, GAUGE)
    assert not any(UNIT_LOSS_GRADIENT in rule.assumes for rule in fixed.values())


def test_cross_entropy_over_a_scaled_dim_derives_its_gradient_rms():
    """The executed CE gradient over the mix's m classes agrees with the derived seed, without a unit premise."""
    checks = conformance(gated_mix(readout=False), SGD, "width", ratios=(1, 2, 4, 8),
                         base={"vocab": 32, "n": 32, "m": 32}, seeds=8)
    (row,) = [c for c in checks if (c.quantity, c.name) == ("grad", "mix")]
    assert not fired([row], SMALL_SIZES) and SPREAD_CE_TARGETS in row.stated and UNIT_LOSS_GRADIENT not in row.stated


def test_ce_entry_peak_reaches_class_parameters_but_not_the_contracted_input():
    """Equal-growing hidden and output axes are different index spaces even with the same Dim."""
    g = Graph()
    d = g.dim("d", width=1, base_size=16)
    h = g.linear(g.input("x", g.dim("in", base_size=8), encoding="dense"), d, "a")
    z = g.bias(g.linear(h, d, "b"), "c", zero_init=False)
    g.loss(g.act(z, "tanh"), CROSS_ENTROPY)
    derv = derive_for(g, SGD)
    assert not derv.params["a"].entry_peaks
    for name in ("b", "c"):
        r = derv.params[name]
        assert r.grad_peak == r.grad + d.size / 2
        assert SGD_PEAK in derv.param_stated[name]


@pytest.mark.parametrize("build,dim,head", [(mlp, "out", {"W_out", "b_out"}), (transformer, "vocab", {"unembed"}),
                                      (lambda: topk_moe(False, top=2), "vocab", {"head"})])
def test_growing_class_peaks_stop_at_the_readout_contraction(build, dim, head):
    graph = build()
    classes = graph.dims[dim]
    growing = copy.deepcopy(graph, {id(classes): replace(classes, size=Mono.of(width=1))})
    d = derive_for(growing, SGD)
    assert {name for name, r in d.params.items() if r.entry_peaks} == head
    assert {name for name, r in d.params.items() if r.grad_peak != r.grad} == head


def test_a_regroup_with_no_class_link_keeps_the_peak_bound():
    graph = Graph()
    x = graph.input("x", graph.dim("features", base_size=16), encoding="dense")
    split = graph.dim("a", base_size=2), graph.dim("b", width=1, base_size=8)
    logits = graph.linear(x, split, "w")
    classes = graph.dim("c", width=1, base_size=16)
    graph.loss(graph.reshape(logits, (classes,), "z"), CROSS_ENTROPY)
    d = derive_for(graph, SGD)
    assert d.params["w"].grad_peak == d.params["w"].grad + classes.size / 2
    assert "w" in peak_issues(d)


def test_a_tied_readout_charges_its_transposed_class_index_once():
    graph = Graph()
    classes = graph.dim("classes", width=1, base_size=8)
    h = graph.linear(graph.input("tokens", classes), graph.dim("features", base_size=16), "table")
    graph.loss(graph.linear(h, classes, "logits", shared="table"), CROSS_ENTROPY)
    d = derive_for(graph, SGD)
    r = d.params["table"]
    # The input use dominates the RMS; the readout's absolute peak on stored columns is only one.
    assert r.entry_peaks == ((1, Mono()),)
    assert r.grad_peak == r.grad == classes.size / 2
    assert parameterize(d, SGD)["table"].lr == r.mu - r.grad_peak


def _ce_readout(auxiliary=False):
    graph = Graph()
    classes = graph.dim("classes", width=1, base_size=64)
    x = graph.input("x", graph.dim("features", base_size=32), encoding="dense")
    h = graph.linear(x, classes, "p")
    graph.loss(h, CROSS_ENTROPY)
    if auxiliary:
        graph.loss(graph.act(h, "tanh"), Objective("value", "sum", "mean", "mean"))
    return graph


def test_adam_caps_the_scalar_temperature_of_a_growing_class_head():
    graph = Graph()
    logits = graph.input("logits", graph.dim("classes", width=1, base_size=32), encoding="dense")
    graph.loss(graph.gain(logits, "temp", dims=()), CROSS_ENTROPY)
    d = derive_for(graph, ADAM)
    assert parameterize(d, ADAM)["temp"].lr == Mono()


GRADIENT_RMS = UnitRMS(Identity(memory_class="fixed"), by="actual")
SIGN = Elementwise(damped=False)


@pytest.mark.parametrize("optimizer", [SGD, Chain(GRADIENT_RMS)], ids=lambda opt: opt.name)
def test_a_dense_auxiliary_gradient_joins_the_ce_peak_not_its_ratio(optimizer):
    d = derive_for(_ce_readout(auxiliary=True), optimizer)
    r = d.params["p"]
    assert r.grad == parameterize(d, optimizer)["p"].lr == Mono()
    if optimizer is SGD:
        assert r.grad_peak == r.grad


@pytest.mark.parametrize("refuse", [False, True], ids=["unsettled", "refused"])
def test_a_missing_transient_sweep_keeps_the_full_ce_concentration_bound(monkeypatch, refuse):
    """The dense auxiliary removes the charge only with a complete peak/RMS reading."""
    optimizer = Chain(GRADIENT_RMS)
    d = derive_for(_ce_readout(auxiliary=True), optimizer)
    assert d.settled and optimizer.step_peak_excess(d.params["p"]) == Mono()
    sweep = solve._sweep

    def incomplete(*args, **kwargs):
        result = sweep(*args, **kwargs)
        if result[0].fell is not None:       # an aligned transient state, not the steady reading
            if refuse:
                raise solve.Unsolved("no transient stream map")
            result[0].unsettle("no transient stream solution")
        return result

    d.orders_memo.clear()
    monkeypatch.setattr(solve, "_sweep", incomplete)
    solve.size_eps(d, optimizer, [], None)
    assert optimizer.step_peak_excess(d.params["p"]) == Mono.of(width="1/2")


def _label_action(transform, d, transposed):
    """Two labels, uniform logits. Compare against a dense gradient of the same RMS, not the realized step's
    RMS: the latter can fall under damping. Use the transform's epsilon rule on the stored matrix."""
    x = torch.tensor([[1., 1.] * 8, [.5, -.5] * 8], dtype=torch.float64)
    g = (1 / d - torch.eye(2, d, dtype=x.dtype)).T @ x
    g = (g.T if transposed else g).contiguous()
    width = Mono.of(width=1)
    fi, fo = (width, Mono()) if transposed else (Mono(), width)
    power = transform.eps(-width / 2, fi, fo)
    eps = None if power is None else .0625 * power.value({"width": d / 64})

    def step(v):
        return transform.execute(v, {}, 1, (.9, .99), eps, weight=torch.ones_like(v))

    u = step(g)
    u = u.T if transposed else u
    dense = step(torch.ones_like(g) * g.square().mean().sqrt())
    return ((u[:2] * x).mean(1).abs().mean() / dense.square().mean().sqrt()).item()


@pytest.mark.parametrize("transform", [
    Identity(), Elementwise(), Elementwise(moment="rows"), Elementwise(moment="columns"),
    Elementwise(moment="factored"), SIGN, Orthogonal(), Balanced(), Balanced(iterations=1),
    LAMB.transform, LARS.transform, GRADIENT_RMS, UnitRMS(Elementwise(memory_class="fixed"), by="actual"),
    UnitRMS(SIGN, by="actual"), PostSecondMoment(block="rows"), SignOrthogonal(), Kronecker(), Rotated(),
    PostSecondMoment(Elementwise(memory_class="fixed"), block="columns"),
    PostSecondMoment(Elementwise(memory_class="fixed"), block="rows"),
    Grafted(Identity(memory_class="fixed"), SIGN), Dual("rows"), Dual("columns"), Dual("sign"), Dual("spectral")
], ids=lambda tr: tr.name)
def test_ce_readout_step_uses_the_transform_coordinate_bound(transform):
    """Distinguish a flat direction from sqrt(d) by the nearer log slope, on both storage orientations."""
    for axis, power in enumerate(transform.peak_axes):
        ratio = _label_action(transform, 1024, axis) / _label_action(transform, 64, axis)
        slope = math.log(ratio, 1024 / 64)
        assert abs(slope - power / 2) < abs(slope - (1 - power) / 2), (axis, ratio)


def test_the_label_action_check_rejects_a_transposed_declaration(monkeypatch):
    rows = Elementwise(moment="rows")
    wrong = Elementwise(moment="columns").peak_axes
    monkeypatch.setattr(Elementwise, "peak_axes", wrong)
    with pytest.raises(AssertionError):
        test_ce_readout_step_uses_the_transform_coordinate_bound(rows)


@pytest.mark.parametrize("optimizer", [SGD, ADAM, Chain(Elementwise(moment="rows")), Chain(Elementwise(moment="columns")),
                                      Chain(Elementwise(moment="factored")), LAMB, LARS, Chain(GRADIENT_RMS),
                                      Sphere(SGD, per="row"), Chain(Balanced())], ids=lambda opt: opt.name)
def test_readout_lr_is_sized_to_the_executed_label_step(optimizer):
    from tensor_engine import format_table
    d = derive_for(_ce_readout(), optimizer)
    r, rules = d.params["p"], parameterize(d, optimizer)
    assert r.grad == Mono.of(width="-1/2")
    tr = optimizer.transform_for(r.param, r.geometry)
    if optimizer.manifold_for(r.param, r.geometry) is not None:
        # The executed step is scaled to each row's own fixed radius, regardless of its norm before scaling.
        concentrated = False
    else:
        concentrated = _label_action(tr, 1024, False) / _label_action(tr, 64, False) > (1024 / 64) ** .25
    short = concentrated and not optimizer.sized_by_peak(r.param, r.geometry)
    assert rules["p"].lr == (r.grad if short else Mono())
    assert ("p*" in format_table(rules)) == short
    assert any(isinstance(i, NotMaximal) and "p" in i.params for i in d.issues) == concentrated


@pytest.mark.parametrize("optimizer", [ADAM, started_matrices(LAMB),
                                      Chain(UnitRMS(Elementwise(memory_class="fixed"), by="actual")),
                                      Chain(GRADIENT_RMS), SGD], ids=lambda opt: opt.name)
@pytest.mark.parametrize("dormant", [False, True])
def test_label_step_is_flat_at_the_rendered_lr_and_eps(optimizer, dormant):
    """The auxiliary VJP through h*q is q: zero on step one, though the training gradient is dense."""
    from tensor_engine import EngineOptimizer, validate
    from tensor_engine.step_damping import damping
    from tensor_engine.torch_model import GraphModel, Shape, param_groups

    graph = _ce_readout()
    if dormant:
        q = graph.linear(graph.tensors["x"], graph.dims["classes"], "q", zero_init=True)
        graph.loss(graph.mul(graph.tensors["p"], q, "aux"), Objective("value", "sum", "mean", "mean"))
    d = derive_for(graph, optimizer)
    rules = parameterize(d, optimizer)
    rule = rules["p"]
    rms = Mono.of(width="-1/2")
    assert orders(d, optimizer).grad[0]["p"] == rms
    assert d.params["p"].grad == (Mono() if dormant else rms)

    def label_step(classes):
        shape = Shape({"features": 32, "classes": 64}, {"width": classes / 64}, {})
        model = GraphModel(graph, d, rules, shape).double()
        with torch.no_grad():
            model.params["p__0"].fill_(1 / 32)
        opt = EngineOptimizer(param_groups(model, .01, .125, optimizer=optimizer, base_betas=(.9, .99)))
        x = {"x": torch.ones(1, 1, 32, dtype=torch.float64)}
        before, _ = model(None, inputs=x)
        validate.mean_loss(graph, before, torch.zeros(1, 1, dtype=torch.long), 1, shape.ratios).backward()
        opt.step()
        after, _ = model(None, inputs=x)
        return (after[0] - before[0])[0, 0, 0].item()

    def expected(classes):
        # Uniform scores. For a normalized step the LR's 1/sqrt(d) cancels the RMS divisor's 1/sqrt(d).
        if rule.eps is None:
            label, other = 1 - 1 / classes, 1 / classes
        else:
            eps = 1 / math.sqrt(classes)
            label = (classes - 1) / (classes - 1 + classes * eps)
            other = 1 / (1 + classes * eps)
        return label if optimizer in (ADAM, SGD) else label / math.sqrt(label ** 2 + (classes - 1) * other ** 2)

    p = d.params["p"]
    direction = optimizer.transform_for(p.param, p.geometry)
    assert rule.eps == (None if optimizer is SGD or direction == GRADIENT_RMS else rms)
    assert rule.lr == (Mono() if optimizer in (ADAM, SGD) else rms)
    assert label_step(16384) / label_step(64) == pytest.approx(expected(16384) / expected(64))
    if optimizer is ADAM:
        assert damping(d, optimizer, steps=1).update("p", 1).status == "upper_bound"
    elif optimizer is not SGD:
        assert any(isinstance(i, NotMaximal) and "p" in i.params for i in d.issues)


def test_damping_includes_the_class_peak_in_the_update_and_propagated_change():
    from tensor_engine.step_damping import Estimate, damping
    opt = Chain(GRADIENT_RMS)
    d = derive_for(_ce_readout(), opt)
    expected = Estimate(Mono.of(width="-1/2"))
    report = damping(d, opt, steps=1)
    assert report.update("p", 1) == report.change[0]["p"] == expected
    assert orders(d, opt).update[0]["p"] == expected.value


def test_a_falling_step_is_sized_by_the_training_gradient():
    """`Optimizer.step_gradient` reads the peak only for a step growing with the gradient (degree > 0): Shampoo's
    inverse-root step (degree -1) is sized at the training scale even where the init gradient is the larger."""
    from tensor_engine.calculus import SHAMPOO2
    r = derive_for(normalised_projection(), SGD).params["W_r"]
    assert SHAMPOO2.noise_powers(r.param, r.geometry)[0] < 0 and r.grad_peak != r.grad
    assert SHAMPOO2.step_gradient(r) == r.grad and SGD.step_gradient(r) == r.grad_peak


def test_a_regime_read_only_at_init_reaches_the_parameters_whose_sgd_step_compares_the_init_gradient(monkeypatch):
    """A regime the readout's backward reads at the init gradient scale only reaches the parameters upstream whose SGD
    step is sized by the peak max(training, init gradient): those whose init gradient exceeds the training one (embed,
    ln, W_r) and ln_r, whose equal peak rests on the init reading too; not unembed (not upstream of its own backward).
    Under Adam the same parameters carry it: the eps onset reading (`solve.eps_readings`) decides each damped step at
    the init scale."""
    probe = Stated("init-only probe", "read by the readout's backward at the init gradient scale only")
    backward = rules.backward

    def probed(op, xs, g, p, factor, a):
        if op.param is not None and op.param.name == "unembed" and a.gradient_scale == GradientScale.INIT:
            read_under(probe)
        return backward(op, xs, g, p, factor, a)

    monkeypatch.setattr(rules, "backward", probed)
    d = derive_for(normalised_projection(), SGD)
    assert first_gradient(d, "ln_r") == d.params["ln_r"].grad
    assert {name for name, stated in d.param_stated.items() if probe in stated} == {"embed", "ln", "W_r", "ln_r"}
    assert probe in d.stated
    adam = derive_for(normalised_projection(), ADAM)
    assert {name for name, stated in adam.param_stated.items() if probe in stated} == {"embed", "ln", "W_r", "ln_r"}
    assert probe in adam.stated


def first_step_slope(optimizer, quantity, peak=True, ratios=(1, 4, 16, 64), seeds=SEEDS_PER_SET, positions=4,
                     first_seed=0) -> float:
    """Log-log slope along the width ratio of the RMS change of ``quantity`` after the first step (mean of ``seeds``)."""
    g = normalised_projection()
    d = derive_for(g, optimizer)
    if not peak:
        for r in d.params.values():
            r.grad_peak = None
    rules = parameterize(d, optimizer, GAUGE)
    base, changes = {"vocab": 16, "d_model": 16, "k": 8}, []
    for ratio in ratios:
        runs = []
        for seed in range(first_seed, first_seed + seeds):
            gen = torch.Generator().manual_seed(seed)
            tokens = torch.randint(0, 16, (2, positions), generator=gen)
            targets = torch.randint(0, 16, (2, positions), generator=gen)
            trace = finite_trace(g, d, rules, optimizer, base, {"width": float(ratio)}, tokens, targets, 1, base_lr=0.02,
                                 seed=seed)
            change = trace["values"][1][(quantity, 0)] - trace["values"][0][(quantity, 0)]
            runs.append(change.double().pow(2).mean().sqrt().item())
        changes.append(sum(runs) / seeds)
    return float(np.polyfit([math.log(r) for r in ratios], [math.log(c) for c in changes], 1)[0])


def sized_by_training_gradient(d) -> dict:
    """The scales of ``d`` with each lr sized by the training gradient instead of the peak (`ParamResult.grad_peak`)."""
    scales = {}
    for name, r in d.params.items():
        scales.update(shifted(d, name, r.grad_peak - r.grad))
    return scales


@functools.cache
def _first_step_means(quantity):
    """{peak rule on: Mean of the first step's slope} over SETS independent seed sets, and the derived exponents."""
    d = derive_for(normalised_projection(), SGD)
    key = ("delta", quantity)
    means = {peaked: Mean.of([first_step_slope(SGD, quantity, peaked, first_seed=SEEDS_PER_SET * k)
                              for k in range(SETS)])
             for peaked in (True, False)}
    return means, predicted(d, {})[key], predicted(d, sized_by_training_gradient(d))[key]


@pytest.mark.parametrize("quantity", ["W_r", "embed"])
def test_the_first_sgd_step_is_flat_in_width_under_the_peak_rule(quantity):
    """The first step's change has the derived exponent under the peak rule and rejects the exponent derived for the lr
    sized by the training gradient, with power. Without the peak rule it is not flat: it rejects the peak rule's
    exponent (with power against the training one) and its band reaches no higher than the exponent derived for that lr,
    an upper bound on a change (the exponents are worst-case readings, `solve.evaluate` without
    `Assumptions.propagation`): the bound's side only; whether it is attained is
    `test_the_unpeaked_first_sgd_step_attains_the_derived_exponent`."""
    means, peak, training = _first_step_means(quantity)
    assert means[True].within(peak) and means[True].rejects(training, at=peak), (means[True], peak, training)
    assert means[False].rejects(peak, at=training), (means[False], peak, training)
    assert means[False].value - means[False].band <= training, (means[False], training)


UNATTAINED = listed("gradient peak unattained")     # the worst-case bound not attained (`tests/known_misses.py`)


@pytest.mark.parametrize("quantity", ["embed", "W_r"])
def test_the_unpeaked_first_sgd_step_attains_the_derived_exponent(quantity):
    """Without the peak rule the first step's slope is the exponent derived for that lr; `UNATTAINED`: a strict expected
    miss (`expected_miss`)."""
    means, _, training = _first_step_means(quantity)
    missed = [] if means[False].conforms(training) else [f"{means[False]} not at {training}"]
    if quantity in UNATTAINED:
        expected_miss(missed, f"the bound is not attained ({FINDING})")
    assert not missed


@pytest.mark.parametrize("optimizer", [ADAM, MUON])
def test_adam_and_muon_first_steps_are_the_same_with_or_without_the_peak_rule(optimizer):
    assert first_step_slope(optimizer, "W_r") == first_step_slope(optimizer, "W_r", peak=False)


def _small_readout() -> Graph:
    """loss(W_out relu(W_h x)): a width hidden layer under a readout whose init exponent the test pins."""
    g = Graph()
    h = g.act(g.linear(g.input("x", g.dim("in"), encoding="dense"), g.dim("h", width=1), "W_h"), "relu", name="hh")
    g.loss(g.linear(h, g.dim("out"), "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("readout", [-2, -1], ids=["below-its-growth", "at-it"])
def test_init_scale_steps_state_their_over_step_where_training_grows_the_gradient(readout):
    """Under `GradientScale.INIT` W_h's SGD lr is sized at its init-scale gradient. With W_out's init n^-2, below what
    its updates grow it to, the training-scale gradient is n above it: `INIT_SIZED_STEP` is stated on W_h. With W_out at
    n^-1 the two gradients agree, but W_h's backward reads W_out's scale, which rests on W_out's premises
    (`gradient_premises`): stated too, conservatively."""
    graph = _small_readout()
    d = derive_for(graph, SGD, Assumptions(gradient_scale=GradientScale.INIT), init_independent_of=("depth",),
                   init={"W_out": Mono.of(width=readout)})
    over = readout == -2
    assert INIT_SIZED_STEP in d.param_stated["W_h"]
    assert over or "W_h" in gradient_premises(d.graph, d.assumptions, d.scales)


def _later_step_changes(d, quantity: str, step: int, ratios, seeds: int) -> np.ndarray:
    """RMS change of ``quantity`` over step ``step`` of SGD on one batch (`finite_trace`), by seed then ratio."""
    g, rules = d.graph, parameterize(d, SGD, GAUGE)
    changes = np.empty((seeds, len(ratios)))
    for i, ratio in enumerate(ratios):
        for seed in range(seeds):
            gen = torch.Generator().manual_seed(seed)
            tokens, targets = (torch.randint(0, 16, (2, 4), generator=gen) for _ in range(2))
            values = finite_trace(g, d, rules, SGD, {"vocab": 16, "d_model": 16, "k": 8}, {"width": float(ratio)},
                                  tokens, targets, step, base_lr=0.2, seed=seed)["values"]
            changes[seed, i] = (values[step][(quantity, 0)] - values[step - 1][(quantity, 0)]).double().pow(2).mean() \
                .sqrt().item()
    return changes


def _later_step_slope(d, quantity: str, step: int, ratios=(1, 4, 16, 64), seeds: int = 4) -> float:
    """Log-log width slope of the seed-averaged RMS change (`_later_step_changes`)."""
    return log_slope(ratios, _later_step_changes(d, quantity, step, ratios, seeds).mean(0))


def _later_step_slopes(d, quantity: str, step: int, ratios=(1, 4, 16, 64), seeds: int = SETS) -> list[float]:
    """The log-log width slope of each seed's RMS change (`_later_step_changes`): independent draws of the slope."""
    return [log_slope(ratios, row) for row in _later_step_changes(d, quantity, step, ratios, seeds)]


def test_an_init_sized_step_above_its_training_gradient_is_reported_below_its_update(monkeypatch):
    """Under `GradientScale.INIT` W_r's step is sized at its init-scale gradient n^1/2, above its training-scale 1 (the
    normaliser amplifies the init one). Both readings rest on the norms' premises (`gradient_premises`) and pass the
    norms' nonlinear inputs (`nonlinear_gradients`), so `INIT_SIZED_STEP` stays stated on W_r and no gap is recorded.
    With those taken as holding (patched away),
    there is no over-step: in training the step is below its derived update by up to n^-1/2, a `NotMaximal` recorded
    BOUNDED. Measured: the first step at the delta, the 12th below it, within that gap. ln_r's two gradients agree on
    no premise: recorded DERIVED, no gap."""
    init = Assumptions(gradient_scale=GradientScale.INIT)
    d = derive_for(normalised_projection(), SGD, init)
    assert INIT_SIZED_STEP in d.param_stated["W_r"]
    assert not any("W_r: " in o.reason for o in d.decided if o.name == INIT_SIZED_STEP.name)
    monkeypatch.setattr(solve, "gradient_premises", lambda graph, assumptions, scales: {})
    monkeypatch.setattr(solve, "nonlinear_gradients", lambda graph, assumptions, scales: frozenset())
    d = derive_for(normalised_projection(), SGD, init)
    assert INIT_SIZED_STEP not in d.stated
    gaps = {p for i in d.issues if isinstance(i, NotMaximal) and "init-scale gradient" in i for p in i.params}
    assert "W_r" in gaps and "unembed" not in gaps
    (record,) = [o for o in d.decided if o.name == INIT_SIZED_STEP.name and o.outcome.value == "bounded"]
    assert "W_r: " in record.reason
    (agree,) = [o for o in d.decided if o.name == INIT_SIZED_STEP.name and o.outcome.value == "derived"]
    assert "unembed: " in agree.reason and "W_r: " not in agree.reason
    delta = width(d.delta["W_r"])
    training = evaluate_resolved(d.graph, d.scales, replace(d.assumptions, gradient_scale=GradientScale.TRAINING),
                                 d.evaluated_factors, unsettled=True)
    gap = width(d.params["W_r"].grad) - width(training.params["W_r"].grad)      # the step falls by up to n^-gap
    assert gap == 0.5
    first = _later_step_slopes(d, "W_r", 1)
    assert abs(np.mean(first) - delta) < bands.mean(first), first
    assert delta - gap - 0.15 < _later_step_slope(d, "W_r", 12) < delta - 0.15


def test_a_peak_stated_parameter_is_not_recorded_decided():
    """Negative control: in training, W_r's init-scale gradient is the larger, so `SGD_PEAK` stays stated on it, and no
    `sgd sized by its largest gradient` decision names it. Every parameter's readings rest on a norm's premises, so
    none is decided."""
    d = derive_for(normalised_projection(), SGD)
    assert SGD_PEAK in d.param_stated["W_r"]
    assert not any(o.name == SGD_PEAK.name for o in d.decided)
    assert set(gradient_premises(d.graph, d.assumptions, d.scales)) == set(d.params)


def offset_projection(offset: bool = True, kind: str = "layer", mixed: bool = False) -> Graph:
    """`normalised_projection` with W_r's output shifted by a constant before the norm over k (``kind``). ``mixed``: a
    gain-free norm, then sigmoid, mixing a dense input over k (m ~ width^1/2) before the readout W_out."""
    g = Graph()
    vocab, d, k = g.dim("vocab"), g.dim("d_model", width=1), g.dim("k")
    z = g.linear(g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln"), k, "W_r")
    if offset:
        z = g.offset(z, "off", value=1.0)
    if not mixed:
        g.loss(g.linear(g.norm(z, "ln_r", kind=kind), vocab, "unembed"), CROSS_ENTROPY)
        return g
    gate = g.act(g.norm(z, "ln_r", kind=kind, gain=False), "sigmoid")
    m = g.dim("m", width=Fraction(1, 2))
    g.loss(g.linear(g.mix(gate, g.input("v", (k, m), "dense"), k, "mix"), vocab, "W_out"), CROSS_ENTROPY)
    return g


def _first_step(graph, assumptions, mixed=False, seeds=4, ratios=(1, 2, 4, 8)):
    """{(quantity, name): Check} of the first SGD step along width, gradients compared at the init scale."""
    base = {"vocab": 32, "d_model": 32, "k": 8} | ({"m": 16} if mixed else {})
    checks = conformance(graph, SGD, "width", ratios=ratios, base=base, seeds=seeds, gradient_scale="init",
                         assumptions=assumptions)
    return {(c.quantity, c.name): c for c in checks}


@pytest.mark.parametrize("scale,obligation", [(GradientScale.TRAINING, SGD_PEAK), (GradientScale.INIT, INIT_SIZED_STEP)],
                         ids=["training", "init"])
def test_a_peak_decision_on_a_premised_reading_keeps_its_statement(scale, obligation):
    """A constant offset into a LayerNorm is removed by its centring: the norm sees W_r's output at n^-1/2, not the
    Theta(1) its rule reads under `LAYER_NORM_UNCORRELATED`, and amplifies the gradient by n^1/2. W_r's two gradient
    readings rest on that premise (`gradient_premises`), stated only on ln_r's rule, so the decision comparing them is
    not made: the obligation stays stated on W_r and embed. Measured: W_r's gradient and both steps grow with width."""
    assumptions = Assumptions(gradient_scale=scale)
    d = derive_for(offset_projection(), SGD, assumptions)
    for name in ("W_r", "embed"):
        assert obligation in d.param_stated[name]
        assert not any(f"{name}: " in o.reason for o in d.decided if o.name == obligation.name)
        assert LAYER_NORM_UNCORRELATED in gradient_premises(d.graph, d.assumptions, d.scales)[name]
    rows = _first_step(offset_projection(), assumptions)
    for key in (("grad", "W_r"), ("delta", "W_r"), ("delta", "embed")):
        assert fired([rows[key]], SMALL_SIZES) and rows[key].error > 0, rows[key]


def test_a_gap_on_a_premised_reading_is_not_recorded_bounded():
    """The offset LayerNorm, then sigmoid and a mix: W_r's training gradient n^1/4 reads above its init one, a step
    below its update at init by the readings, but the init one is amplified by the centred input (n^1/2): the step is
    above. Resting on the premise, the onset is not recorded (`PEAK_STEP_ONSET`) and `SGD_PEAK` stays stated.
    Measured: both steps grow with width; without the offset they do not."""
    d = derive_for(offset_projection(mixed=True), SGD)
    assert above_somewhere(d.params["W_r"].grad, first_gradient(d, "W_r"))
    assert not any(o.name == PEAK_STEP_ONSET.name for o in d.decided)
    assert SGD_PEAK in d.param_stated["W_r"] and SGD_PEAK in d.param_stated["embed"]
    for offset in (True, False):
        rows = _first_step(offset_projection(offset, mixed=True), Assumptions(), True, seeds=6, ratios=(1, 2, 4, 8, 16))
        for name in ("W_r", "embed"):
            row = rows[("delta", name)]
            assert (row.error > 3 * row.se) if offset else not fired([row], SMALL_SIZES), (offset, row)


def relu_after_readout(offset: float) -> Graph:
    """A readout (init n^-1/2) plus a bias b, shifted by ``offset`` into a ReLU the loss reads: below zero the ReLU
    dies as the width grows (its live fraction a Gaussian tail), above it stays alive."""
    g = Graph()
    vocab, n = g.dim("vocab"), g.dim("d", width=1)
    h = g.act(g.linear(g.input("x", vocab), n, "W_in"), "tanh")
    z = g.bias(g.linear(h, vocab, "W_out"), "b")
    g.loss(g.act(g.offset(z, "off", value=offset), "relu", "r"), CROSS_ENTROPY)
    return g


def relu_after_scaled_input(offset: float) -> Graph:
    """`relu_after_readout` with the readout replaced by a dense input scaled by n^-1/2: no op upstream of the ReLU
    states a premise, so only its own derivative's reading of its input carries the dependence."""
    g = Graph()
    vocab = g.dim("vocab")
    z = g.bias(g.scale(g.input("x", vocab, encoding="dense"), Mono.of(width=Fraction(-1, 2)), "s"), "b")
    g.loss(g.act(g.offset(z, "off", value=offset), "relu", "r"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("scale,obligation", [(GradientScale.TRAINING, SGD_PEAK), (GradientScale.INIT, INIT_SIZED_STEP)],
                         ids=["training", "init"])
@pytest.mark.parametrize("build,offset,base", [(relu_after_readout, 0.25, {"vocab": 32, "d": 32}),
                                               (relu_after_scaled_input, 1.0, {"vocab": 32})],
                         ids=["readout", "scaled_input"])
def test_a_gradient_through_an_activation_rests_on_its_input_law(scale, obligation, build, offset, base):
    """b's gradient passes the ReLU, whose derivative reads its input's law at its value, not only its scale
    (`nonlinear_gradients`), so the decision comparing b's readings is not made and the obligation stays stated on b.
    Measured: shifted below zero, b's step falls with width (the ReLU dies); shifted above, it does not."""
    assumptions = Assumptions(gradient_scale=scale)
    d = derive_for(build(-offset), SGD, assumptions)
    assert obligation in d.param_stated["b"] and "b" in nonlinear_gradients(d.graph, d.assumptions, d.scales)
    assert not any(o.name == obligation.name for o in d.decided)
    for shift in (-offset, offset):
        row = {(c.quantity, c.name): c for c in conformance(
            build(shift), SGD, "width", ratios=(1, 2, 4, 8), base=base, seeds=6, gradient_scale=scale.value,
            assumptions=assumptions)}[("delta", "b")]
        assert (row.error < -3 * row.se) if shift < 0 else not fired([row], SMALL_SIZES), (shift, row)


def gain_on_relu(offset: float) -> Graph:
    """A gain the loss reads, on a ReLU of a premise-free n^-1/2-scaled input shifted by ``offset``: the gain's
    gradient never passes the ReLU but reads its output, which dies with width below zero."""
    g = Graph()
    vocab = g.dim("vocab")
    z = g.scale(g.input("x", vocab, encoding="dense"), Mono.of(width=Fraction(-1, 2)), "s")
    g.loss(g.gain(g.act(g.offset(z, "off", value=offset), "relu", "r"), "gn", (vocab,)), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("scale,obligation", [(GradientScale.TRAINING, SGD_PEAK), (GradientScale.INIT, INIT_SIZED_STEP)],
                         ids=["training", "init"])
def test_a_gradient_reading_a_nonlinear_output_keeps_its_statement(scale, obligation):
    """gn's own gradient reads the ReLU's output, computed through an input the ReLU is not linear in
    (`nonlinear_gradients`): the obligation stays stated on gn, not decided. Measured: gn's step falls with width."""
    assumptions = Assumptions(gradient_scale=scale)
    d = derive_for(gain_on_relu(-0.5), SGD, assumptions)
    assert obligation in d.param_stated["gn"] and "gn" in nonlinear_gradients(d.graph, d.assumptions, d.scales)
    assert not any(o.name == obligation.name for o in d.decided)
    row = {(c.quantity, c.name): c for c in conformance(
        gain_on_relu(-0.5), SGD, "width", ratios=(1, 2, 4, 8), base={"vocab": 32}, seeds=6, gradient_scale=scale.value,
        assumptions=assumptions)}[("delta", "gn")]
    assert row.error < -3 * row.se, row


@pytest.mark.parametrize("offset,kind", [(False, "layer"), (True, "rms")], ids=["no-offset", "rms-norm"])
def test_the_premised_peak_controls_step_at_their_derived_update(offset, kind):
    """Controls: without the offset, or with an RMS norm (no centring), the first steps are at the engine's exponents;
    their readings still rest on the norms' premises, so the statement is kept there too."""
    d = derive_for(offset_projection(offset, kind), SGD)
    assert SGD_PEAK in d.param_stated["W_r"]
    rows = _first_step(offset_projection(offset, kind), Assumptions())
    assert not fired([rows[("delta", "W_r")], rows[("delta", "embed")]], SMALL_SIZES)
