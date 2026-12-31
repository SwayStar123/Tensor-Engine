"""Two-moment batch/duration rule."""

import dataclasses
import math
from dataclasses import replace
from fractions import Fraction
from unittest import mock

import numpy as np
import pytest
import torch

from tensor_engine import (ADAM, LION, MUON, EngineOptimizer, Exposure, Mono,
                           SGD, Sphere, MultiplierFree, TrainingScale, UnitInit,
                           Graph, derive_for, parameterize)
from tensor_engine import calculus, core, parameterization, sde
from tensor_engine import training_conformance as conformance
from tensor_engine.symbolic_betas import Gaps
from tensor_engine.contract import update_contract
from tensor_engine.param_geometry import param_geometry
from tensor_engine.assumptions import (LIMITING_MEMBER_TAIL, ROUTED_SELECTION, STEP_DIFFUSION_RESPONSE, Assumptions,
                                      Monotonicity, Stated)
from tensor_engine.calculus import (DECLARED_MOMENTUM_FILTER, MOMENTUM, SIGN_MONOTONICITY, Chain, Elementwise,
                                    Grafted, Identity, MemoryClass, Kronecker, MemoryClocks, Momentum, Orthogonal,
                                    Rotated, TransformRuleData, executed_transforms,
                                    transform_rule_data)
from tensor_engine.claims import CLAIMS, JOINT_CLOCK_ALGEBRA, SDE_STEP_DIFFUSION
from tensor_engine.dual import Dual
from tensor_engine.exponents import ONE, is_mono
from tensor_engine.graph import IdMap
from tensor_engine.filter_transforms import AdEMAMix, Corrected
from tensor_engine.grades import CONSTANT, MARK, Grade, State
from tensor_engine.linear_filter import Filter
from tensor_engine.model_zoo.models import lookup_mlp, mlp
from tensor_engine.objectives import CROSS_ENTROPY, Objective
from tensor_engine.errors import DerivationError
from tensor_engine.formats import BF16
from tensor_engine.precision.rounding import rounding_noise
from tensor_engine.relative import Relative
from tensor_engine.sde import (AT_LEAST_ONE_STEP, CENTRED_RESPONSE_LAW, CENTRED_RESPONSE_SUSCEPTIBILITY, CO_SCALED_EPS,
                               COVARIANCE_BOUND, MEAN_STATE_NOISE_RESPONSE,
                               DOMINANT_EPS, PER_SAMPLE_NOISE, NO_JOINT_DRIFT_DIFFUSION_SCALING, EXPOSURE_UNITS,
                               EpsilonResponse,
                               FAST_STATE_DIFFUSION_LIMIT, DISPLACEMENT_READING, FILTERED_RMS, FORGETTING_CONDITION,
                               HYBRID_LIMIT, ISO_HORIZON, OWN_BATCH,
                               NO_ISO_HORIZON_FAMILY, NONDEGENERATE_INNOVATIONS, NORM_GRADIENT_SUSCEPTIBILITY,
                               OPTIMUM_TRANSFER, SIGN_SUSCEPTIBILITY, Innovations, Undetermined,
                               eps_premise, matched_horizon, parameter_exposures, parameter_schedules,
                               exposure_unit, schedule, seen_scale, step_root_moment)
from tensor_engine.torch_bridge import param_groups
from tensor_engine.update_norms import ADAFACTOR, Clipped, PostSecondMoment, SignOrthogonal
from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine.validate import ERROR_RATE, POWER, fired, gate, n_tests
from tests import bands
from tests import references as ref
from tests.summed_objective import objective_factor, reduce_batch, routed_graph


MATCHED = Fraction(-1, 2)       # the matched horizon's gamma_D for Adam and SGD
WEAK = TrainingScale.noise_dominated(duration_exponent=MATCHED)    # A ~ D^-1/2, noise dominant: a = -D/2, b = -B/2
TRAINING_RUNS = {"sgd": (SGD, 1e-3), "adam": (ADAM, 3e-4)}       # optimizer, base lr: `conformance.POINTS`' calibration
DECAY_HORIZON = 0.25        # base lr wd K at ratio 1
TRAINING_PARAMS = ("W_in", "W_out")
READS = {"lr": "displacement", "one_minus_beta1": "displacement", "weight_decay": "decay"}
# Per axis and optimizer, each coefficient the run reads (heavy ball's gain carries SGD's beta1) off by 1/2 on one
# parameter: each parameter and sign is planted on each axis.
TRAINING_PLANTS = {
    ("batch", "sgd"): (("lr", "W_in", Fraction(1, 2)), ("one_minus_beta1", "W_out", Fraction(-1, 2)),
                       ("weight_decay", "W_in", Fraction(-1, 2))),
    ("batch", "adam"): (("lr", "W_out", Fraction(-1, 2)), ("weight_decay", "W_out", Fraction(1, 2))),
    ("tokens", "sgd"): (("lr", "W_out", Fraction(-1, 2)), ("one_minus_beta1", "W_in", Fraction(1, 2)),
                        ("weight_decay", "W_out", Fraction(1, 2))),
    ("tokens", "adam"): (("lr", "W_in", Fraction(1, 2)), ("weight_decay", "W_in", Fraction(-1, 2))),
}


def training_run(name: str = "sgd", axis: str = "batch", plant: tuple | None = None, graph=None,
                 training: TrainingScale = WEAK, optimizer=None, **kwargs) -> list:
    """`training_conformance` of an MLP at decay horizon `DECAY_HORIZON` (``optimizer``: in place of ``name``'s, at
    its base lr), ``plant`` (coefficient, parameter, shift) moving that coefficient's ``axis`` exponent."""
    default, lr = TRAINING_RUNS[name]
    optimizer = optimizer or default
    d = derive_for(graph or mlp(depth=1, biases=False), optimizer, init_independent_of=("depth",))
    rules = parameterize(d, optimizer, training=training)
    if plant is not None:
        field, param, shift = plant
        rules[param] = replace(rules[param], **{field: getattr(rules[param], field) + Mono.of(**{axis: shift})})
    point = conformance.POINTS[axis]
    steps = point.steps * max(conformance.RATIOS) ** point.batch_power
    kwargs = {"base": {"in": 128, "hidden": 128, "out": 32}, "base_lr": lr,
              "base_weight_decay": DECAY_HORIZON / (lr * steps)} | kwargs
    return conformance.training_conformance(d, rules, optimizer, training, axis, base_eps=1e-8, base_betas=(0.9, 0.999),
                                            **kwargs)


def ranged(A=Mono(), sigma=Mono(), duration_exponent=MATCHED, **kwargs):
    return TrainingScale(A, sigma, axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                         mean_noise_ratio=1, duration_exponent=duration_exponent, **kwargs)


SIGNAL = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                       mean_noise_ratio=100)      # mean-dominated on the family: gamma_D unasserted, lr drift-only


def test_schedule_uses_parameter_exposure_scaling():
    exposure = Exposure(Mono.of(experts=-1), Fraction(1, 4))
    scale = TrainingScale(Mono.of(tokens="-1/2"),       # read at the expert's D e: its family
                          axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384), ("experts", 1, 4)),
                          mean_noise_ratio=1)
    result = schedule(Elementwise(), scale, exposure=exposure)
    assert result.exposure == exposure
    # per selected token sqrt(v) ~ (B e)^-1/2; the rule's gradient holds the expert's e^1/2 (`exposure_unit`)
    assert result.eps == schedule(Elementwise(), scale).eps
    assert EXPOSURE_UNITS in result.assumes and EXPOSURE_UNITS not in schedule(Elementwise(), scale).assumes


EXPOSED_TRANSFORMS = [Identity(), Identity(memory_class="fixed"), Elementwise(), Elementwise(memory_class="hybrid"),
                      Elementwise(memory_class="fixed"), Elementwise(power=2), Elementwise(moment="block"),
                      LION.transform, MUON.transform, ADAFACTOR.transform, Clipped(Identity(memory_class="fixed"))]


@pytest.mark.parametrize("transform", EXPOSED_TRANSFORMS, ids=str)
@pytest.mark.parametrize("response", [None, EpsilonResponse.FIXED_DOMINANT])
def test_on_the_matched_family_an_exposure_moves_no_coefficient_in_the_rules_units(transform, response):
    """An expert sees B E tokens a step and D E in the run, its own family A ~ (D E)^-1/2: per its rule's gradient
    (sigma E^1/2, `exposure_unit`) it is a dense parameter at B and D, so every field matches the unexposed schedule's
    (the matched gamma_D: its duration shift, read at D E, vanishes)."""
    # The odd Newton-Schulz readout centres under symmetric innovations. State its response since the
    # nonmonotone quintic has no monotone-map susceptibility certificate.
    weak = replace(ROUTED, epsilon_response=response,
                   stationary_response="centred" if isinstance(transform, Orthogonal) else None)
    exposed = schedule(transform, weak, betas=(0.9, 0.95), eps=1e-8, exposure=EXPERT_EXPOSURE, parameter_scale=Mono())
    dense = schedule(transform, weak, betas=(0.9, 0.95), eps=1e-8, parameter_scale=Mono())
    for result in (dense, exposed):
        for field in ("lr", "weight_decay", "weight_decay_decoupled", "gain", "update", "step_diffusion"):
            assert is_mono(getattr(result, field)), field
        if transform.damping is not None:
            assert is_mono(result.eps)
        if transform.memory_class != MemoryClass.FIXED:
            assert is_mono(result.weight_decay_gradient_coupled)
    for field in (*EXPONENTS, "update", "step_diffusion", "gain"):
        assert getattr(exposed, field) == getattr(dense, field), field


def test_asserting_the_matched_horizon_preserves_it_when_exposure_moves_with_batch():
    exposure = Exposure(Mono.of(batch="-1/2"), Fraction(1, 4))
    transform = Identity(memory_class="fixed")
    scale = TrainingScale.noise_dominated(duration_exponent=None)
    # A token-dependent unit cancels out of the family but not out of an arbitrary duration shift.
    moving = Exposure(Mono.of(tokens="-1/2"), Fraction(1, 4))
    for duration in (None, MATCHED):
        refusal = schedule(transform, replace(scale, duration_exponent=duration), exposure=moving)
        assert isinstance(refusal.lr, Undetermined) and "token-dependent exposure" in refusal.lr.reason
    matched = matched_horizon(schedule(transform, scale, exposure=exposure).lr)
    assert matched == MATCHED
    result = schedule(transform, replace(scale, duration_exponent=matched), exposure=exposure)
    assert result.lr == Mono.of(batch=1, tokens="-1/2")
    assert result.weight_decay == Mono.of(tokens="-1/2")


@pytest.mark.parametrize("summed", [False, True])
def test_declared_response_is_already_in_global_rule_units(summed):
    reduction = Mono.of(batch=1) if summed else Mono()
    scale = replace(ROUTED, duration_exponent=None, stationary_mean_response=reduction + Mono.of(tokens="-1/2"),
                    integrated_covariance=2 * reduction + Mono.of(batch=-1))
    result = schedule(Identity(memory_class="fixed"), scale, exposure=EXPERT_EXPOSURE, summed=summed)
    assert result.lr == Mono.of(batch=1, tokens="-1/2") - reduction
    assert result.weight_decay == Mono.of(tokens="-1/2") + reduction
    assert result.update == result.step_diffusion == Mono.of(batch="1/2", tokens="-1/2")
    assert EXPOSURE_UNITS in result.assumes     # the linear step's RMS still reads the gradient


def test_declared_response_needs_no_gradient_unit_for_a_scale_invariant_step_without_damping():
    half = Mono.of(batch="1/2", tokens="-1/2")
    scale = replace(ROUTED, duration_exponent=None, stationary_mean_response=half, integrated_covariance=Mono())
    plain = schedule(Elementwise(memory_class="fixed", damped=False), scale, exposure=EXPERT_EXPOSURE)
    damped = schedule(Elementwise(memory_class="fixed"), scale, exposure=EXPERT_EXPOSURE)
    assert plain.lr == damped.lr == plain.update == damped.update == half
    assert plain.eps is None and EXPOSURE_UNITS not in plain.assumes
    assert damped.eps == Mono.of(batch="-1/2") and EXPOSURE_UNITS in damped.assumes


@pytest.mark.parametrize("support", [None, "full", "columns"])
def test_precision_and_compounding_read_the_exposed_gradient_only_with_declared_support(monkeypatch, support):
    from tensor_engine.compounding import exponents
    from tensor_engine.precision.range import Kind, Regime, stored_tensors
    from tensor_engine.primitives import of

    graph = routed_graph("mean")
    if support is not None:     # the grouped primitive itself makes no entrywise support declaration
        monkeypatch.setitem(vars(of(graph.ops[0])), "gradient_support", lambda op: support)
    d = derive_for(graph, ADAM)
    assert d.params["W"].geometry.gradient_support == support
    rows, _ = stored_tensors(d, ADAM, training=ROUTED)
    gradient, = (r for r in rows if r.param == "W" and r.kind == Kind.GRADIENT and r.regime == Regime.TRAINED)
    group = exponents(d, ADAM, training=ROUTED)["W"]
    if support is None:
        assert "no primitive-declared full or column gradient support" in gradient.open.why.reason
        assert isinstance(group.flush, Undetermined) and "gradient-support-statistic" in group.flush.reason
        assert group.eps == group.flush
    else:
        assert gradient.open is None and gradient.rms == Mono.of(batch="-1/2", experts="-1/2")
        assert (gradient.law is None) == (support == "full")   # a whole-tensor entry law needs full support
        # Flush reads the stored gradient times sqrt(1 - beta2) ~ sqrt(B / D).
        assert group.flush == group.eps == Mono.of(experts="-1/2", tokens="-1/2")
        assert EXPOSURE_UNITS in gradient.assumes and EXPOSURE_UNITS in group.assumes


def test_the_step_moment_reads_the_mean_at_the_parameters_tokens_as_the_schedule_does():
    """Mean-dominated, with no range stated along experts: A read at D E (`seen_scale`) leaves A / sigma free of
    experts, so the step moment is determined and in the rule's units equals the dense one; read at D it would compare
    across experts (no range) and come out experts^-1/2 off."""
    mean = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                         mean_noise_ratio=100)
    graph = routed_graph("mean")
    exposed, _, error = step_root_moment(graph, mean, schedule(Elementwise(), mean, exposure=EXPERT_EXPOSURE))
    dense, _, _ = step_root_moment(graph, mean, schedule(Elementwise(), mean))
    assert error is None and exposed == dense == Mono.of(tokens="-1/2")
    assert schedule(Elementwise(), mean, exposure=EXPERT_EXPOSURE).eps == schedule(Elementwise(), mean).eps


def _routed(**sizes) -> Graph:
    g = Graph(**sizes)
    d, experts = g.dim("d", width=1), g.dim("experts", base_size=8, experts=1)
    x = g.input("x", d, encoding="dense")
    scores = g.act(g.linear(x, experts, "router"), "sigmoid", "scores")
    routed = g.route(scores, g.grouped(x, experts, d, "expert"), experts, g.dim("top", base_size=2), "routed")
    g.loss(g.linear(routed, d, "readout"), CROSS_ENTROPY)
    return g


SEQ = Mono.of(seq=1)


@pytest.mark.parametrize("batch", ["mean", "sum"])
@pytest.mark.parametrize("memory", ["fixed", "slow"])
def test_coherent_sums_keep_declared_responses_but_refuse_gradient_scales(batch, memory):
    graph = reduce_batch(_routed(seq=SEQ, positions=Mono(), uses=SEQ), batch)
    d = derive_for(graph, ADAM)
    half = Mono.of(batch="1/2", tokens="-1/2")
    declared = replace(ROUTED, duration_exponent=None, stationary_mean_response=half, integrated_covariance=Mono())
    plain = Chain(Elementwise(memory_class=memory, damped=False))
    result = parameter_schedules(d, plain, declared)["expert"]
    missing = result.unit
    assert isinstance(missing, Undetermined) and "coherently along experts" in missing.reason
    assert result.lr == result.weight_decay == result.step_diffusion == result.update == half
    assert result.eps is None and EXPOSURE_UNITS not in result.assumes
    assert step_root_moment(d.graph, declared, result)[2] == missing.reason

    damped = parameter_schedules(d, Chain(Elementwise(memory_class=memory)), declared)["expert"]
    assert damped.lr == damped.step_diffusion == half and damped.eps == missing
    linear = parameter_schedules(d, Chain(Identity(memory_class=memory)), declared)["expert"]
    assert linear.lr == linear.step_diffusion == half and linear.update == missing
    derived = parameter_schedules(d, plain, ROUTED)["expert"]
    assert derived.lr == derived.step_diffusion == missing
    dominant = replace(ROUTED, epsilon_response=EpsilonResponse.FIXED_DOMINANT)
    fixed_eps = parameter_schedules(d, Chain(Elementwise(memory_class=memory)), dominant)["expert"]
    assert fixed_eps.lr == fixed_eps.weight_decay == fixed_eps.step_diffusion == missing
    assert fixed_eps.eps == fixed_eps.gain == Mono() and fixed_eps.weight_decay_decoupled == 2 * half
    assert any(p.name == DOMINANT_EPS for p in fixed_eps.assumes)


@pytest.mark.parametrize("gradient_scale", ["training", "init"])
@pytest.mark.parametrize("positions, coherent", [(SEQ, False), (Mono(), True)], ids=["routed P_eff", "P_eff 1"])
def test_the_unit_is_read_off_the_trained_weight_gradient_and_refused_where_it_sums_coherently(positions, coherent,
                                                                                               gradient_scale):
    """Each sequence's P positions select independently: the routed P_eff (P k / N) keeps the B P k / N selected terms
    independent, E^1/2; a declared P_eff of 1 sums a sequence's selected terms coherently once P k / N > 1, where
    E[g^2] ~ sigma^2 (E + P E^2) / B is no per-selected-token law: every gradient-read coefficient refuses, naming
    it, whatever scale the derivation reads its gradients at (at init every sum reads independent)."""
    d = derive_for(_routed(seq=SEQ, positions=positions, uses=SEQ), ADAM, Assumptions(gradient_scale=gradient_scale))
    units = parameter_schedules(d, ADAM, ROUTED)
    rules = parameterize(d, ADAM, training=TrainingScale.noise_dominated("experts", duration_exponent=MATCHED))
    for name in ("router", "expert"):
        if coherent:
            assert isinstance(units[name].unit, Undetermined) and "coherently along experts" in units[name].unit.reason
            assert all(getattr(rules[name], f) == units[name].unit for f in ("lr", "eps", "weight_decay")), name
        else:
            assert units[name].unit == exposure_unit(rules[name].exposure) and isinstance(rules[name].eps, Mono)
            assert EXPOSURE_UNITS in rules[name].assumes


def test_a_refused_routed_weight_gradient_refuses_only_its_own_schedule():
    """A routed lookup's row gradient is not derived (`linear._row_gradient`): its own unit and gradient-read
    coefficients are undetermined, naming it; every other group keeps its schedule."""
    from tests.test_generality_audit_primitives_a import _routed_lookup
    graph = _routed_lookup("top-k", False)
    (t,) = graph.loss_inputs
    graph.objectives[t] = Objective("cross_entropy", "sum", "mean", "mean")
    d = derive_for(graph, ADAM)
    schedules = parameter_schedules(d, ADAM, TrainingScale.noise_dominated("experts", duration_exponent=MATCHED))
    refused = schedules["E_routed"].unit
    assert isinstance(refused, Undetermined) and "routing's dependence on the looked-up id" in refused.reason
    assert schedules["E_routed"].lr == schedules["E_routed"].eps == refused
    assert all(isinstance(s.lr, Mono) and isinstance(s.eps, Mono) for name, s in schedules.items()
               if name != "E_routed")


@pytest.mark.parametrize("grows", [True, False])
def test_a_growing_tables_rows_refuse_their_schedule(grows):
    """A token row of a vocab growing with width sees B x U / V of the step's tokens (the exposure a routed member's k
    / N is): not derived, so its whole schedule is undetermined, naming the growing count; a fixed vocabulary's rows,
    the other groups, keep theirs. Its rounding noise opens the step along the count's axis and refuses its memory."""
    d = derive_for(lookup_mlp(vocab_grows=grows), ADAM)
    schedules = parameter_schedules(d, ADAM, WEAK)
    for name, s in schedules.items():
        if grows and name == "embed":
            assert isinstance(s.lr, Undetermined) and "rows read growing id counts n," in s.lr.reason
            assert s.lr == s.eps == s.one_minus_beta2 == s.weight_decay
            noise = rounding_noise(d, ADAM, WEAK, BF16)[name]
            assert "width" in s.axes and "width" in noise.update.open.axes
            with pytest.raises(DerivationError, match="rows read growing id counts"):
                noise.accumulated({"width": 1.0}, lambda t: 1.0, 1.0)
        else:
            assert isinstance(s.lr, Mono), name



def _table_read_twice(codes: Mono | None, top: dict) -> Graph:
    """One table looked up at width-growing token ids; ``codes``: also at computed ids reaching that many rows;
    ``top``: a top-2-of-8 route's extra dim scaling instead."""
    g = Graph()
    vocab, n, out = g.dim("vocab", width=1), g.dim("hidden", width=1), g.dim("out")
    if codes is None:
        experts = g.dim("experts", base_size=8, experts=1)
        x = g.grouped(g.input("tokens", vocab), experts, n, "embed")
        x = g.route(g.input("scores", experts, encoding="dense"), x, experts, g.dim("top", base_size=2, **top), "top")
        g.loss(x, Objective("cross_entropy", "sum", "mean", "mean"))
        return g
    computed = g.input("codes", vocab)
    computed.ids = IdMap(vocab, codes, 0, 4, 1, False, None, (), ())
    x = g.add(g.linear(g.input("tokens", vocab), n, "embed"), g.linear(computed, n, "embed_codes", shared="embed"),
              "sum")
    g.loss(g.linear(g.act(g.linear(x, n, "W_h"), "relu", name="h"), out, "W_out"), CROSS_ENTROPY)
    return g


def test_a_table_read_at_two_growing_counts_opens_along_both():
    """A refused table's schedule moves along every growing count's axes, each named, not only the first count's."""
    d = derive_for(_table_read_twice(Mono.of(width=1, codes=1), {}), ADAM)
    s = parameter_schedules(d, ADAM, WEAK)["embed"]
    assert {"width", "codes"} <= s.axes and "counts n, codes n" in s.lr.reason


def test_a_refused_tables_opening_survives_an_exposure_on_its_axis():
    """The growing count's axes are opened beside the exposure's, never cancelled against them: a positive exposure
    power along width (planted on the derived exposures: a route's k / N has none) keeps width open."""
    d = derive_for(_table_read_twice(None, {}), ADAM)
    exposures, unit_errors = d.schedule_exposures
    d.schedule_exposures = {**exposures, "embed": Exposure(Mono.of(width=1))}, unit_errors
    s = parameter_schedules(d, ADAM, ROUTED)["embed"]
    assert s.exposure.scale == Mono.of(width=1) and "width" in s.axes

ROUTED = TrainingScale.noise_dominated("experts", duration_exponent=MATCHED)


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=str)
def test_an_exposed_parameter_under_a_summed_objective_derives_at_the_gradient_scale_it_adds(optimizer):
    """A sum is B times the mean for every parameter alike (`objective_factor`), so the exposed parameter's gradient
    law shifts by exactly that, whatever its exposure, and an lr or decay that tracks the gradient moves by it."""
    graphs = {batch: routed_graph(batch) for batch in ("mean", "sum")}
    (exposure,) = {parameter_exposures(g, ["W"])["W"] for g in graphs.values()}
    assert exposure.scale != Mono()
    rules, laws = {}, {}
    for batch, graph in graphs.items():
        rules[batch] = parameter_schedules(derive_for(graph, optimizer), optimizer, ROUTED)["W"]
        laws[batch] = step_root_moment(graph, ROUTED, rules[batch])[0]
    shift = objective_factor(graphs["sum"]) - objective_factor(graphs["mean"])
    assert shift == Mono.of(batch=1)
    assert laws["sum"] - laws["mean"] == shift
    summed, mean = rules["sum"], rules["mean"]
    assert is_mono(summed.lr) and is_mono(summed.weight_decay)
    if optimizer is ADAM:       # scale-invariant step; eps sits beside the gradient
        assert (summed.lr, summed.weight_decay, summed.eps) == (mean.lr, mean.weight_decay, mean.eps + shift)
    else:                       # linear step: lr against the gradient, decay with it
        assert (summed.lr, summed.weight_decay) == (mean.lr - shift, mean.weight_decay + shift)


@pytest.mark.parametrize("route", [True, False])
def test_exposed_schedules_state_the_selection_premises_and_unexposed_ones_do_not(route):
    d = derive_for(routed_graph("mean", route), ADAM)
    stated = parameter_schedules(d, ADAM, ROUTED)["W"].assumes
    assert (LIMITING_MEMBER_TAIL in stated) is route
    assert (ROUTED_SELECTION in d.param_stated["W"]) is route      # the routed use states it already


def test_a_matched_horizon_is_carried_as_data_not_read_from_the_reason_text():
    unasserted = schedule(Identity(), TrainingScale.noise_dominated(duration_exponent=None)).lr
    assert matched_horizon(unasserted) == MATCHED
    assert matched_horizon(replace(unasserted, reason="reworded")) == MATCHED
    assert matched_horizon(Undetermined("no horizon")) is None


def test_exposure_leaves_sgd_lr_decay_and_the_betas_in_the_rules_units():
    scale = TrainingScale(Mono.of(tokens="-1/2"),
                          axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384), ("experts", 1, 4)),
                          mean_noise_ratio=1, duration_exponent=MATCHED)
    exposure = Exposure(Mono.of(experts=-1), Fraction(1, 4))
    unit = schedule(Identity(), scale, exposure=Exposure())
    result = schedule(Identity(), scale, exposure=exposure)
    assert result.lr == unit.lr
    assert result.weight_decay == unit.weight_decay
    assert result.weight_decay_decoupled == unit.weight_decay_decoupled
    assert (result.one_minus_beta1, result.one_minus_beta2, result.steps) == (
        unit.one_minus_beta1, unit.one_minus_beta2, unit.steps)


def test_fixed_offset_certificate_uses_exposure_scale_and_constant():
    transform = Identity(memory_class="fixed")
    exposure = Exposure(Mono.of(experts=-1), Fraction(1, 2))
    ranged_experts = TrainingScale(
        axis_ranges=(("batch", 100, 100), ("tokens", 100, 100), ("experts", 1, 100)),
        rho3=1, eps_bias=0.3, mean_noise_ratio=0.001, stationary_response="centred", innovations=None)
    base_experts = TrainingScale(
        axis_ranges=(("batch", 100, 100), ("tokens", 100, 100), ("experts", 1, 1)),
        rho3=1, eps_bias=0.3, mean_noise_ratio=0.001, stationary_response="centred", innovations=None)

    assert schedule(transform, base_experts, betas=(0.9, 0.99),
                    exposure=exposure).offset_certificate_status.value == "passed"
    assert schedule(transform, ranged_experts, betas=(0.9, 0.99),
                    exposure=exposure).offset_certificate_status.value == "failed"

    constant_threshold = TrainingScale(
        axis_ranges=ranged_experts.axis_ranges, rho3=1, eps_bias=0.7,
        mean_noise_ratio=0.001, stationary_response="centred", innovations=None)
    assert schedule(transform, constant_threshold, betas=(0.9, 0.99),
                    exposure=Exposure(Mono.of(experts=-1), Fraction(1))).offset_certificate_status.value == "passed"
    assert schedule(transform, constant_threshold, betas=(0.9, 0.99),
                    exposure=exposure).offset_certificate_status.value == "failed"


def test_adam_family_row_is_derived():
    result = schedule(Elementwise(), ranged(Mono.of(tokens="-1/2")))
    assert (result.lr, result.eps, result.weight_decay) == (
        Mono.of(batch="1/2", tokens="-1/2"), Mono.of(batch="-1/2"), Mono.of(batch="1/2", tokens="-1/2"))


@pytest.mark.parametrize("scale", [
    ranged(Mono.of(tokens=-1)),
    TrainingScale(Mono.of(tokens="-1/4"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                  mean_noise_ratio=0.25),
    ranged(Mono()),
])
def test_adam_regime_rows_off_the_family_are_refused(scale):
    assert schedule(Elementwise(), scale).lr == Undetermined(NO_ISO_HORIZON_FAMILY)


def test_complete_d_p_schedule_differs_from_the_engine_in_eps_alone_by_the_recorded_factor():
    """Every Complete(d)P Table 1 field is the engine's matched-horizon schedule on the noise-dominated family but eps,
    the one recorded disagreement: theirs is the engine's times the recorded factor."""
    result = ref.at_matched_horizon(Elementwise(), TrainingScale.noise_dominated(duration_exponent=None))
    assert [key for key in ref.KNOWN_DISAGREEMENTS if key[0] == "COMPLETE_D_P_SCHEDULE"] == [
        ("COMPLETE_D_P_SCHEDULE", "eps")]
    for quantity, paper in ref.COMPLETE_D_P_SCHEDULE.items():
        engine = getattr(result, quantity)
        expected = paper - ref.COMPLETE_D_P_EPS_OVER_ENGINE if quantity == "eps" else paper
        assert engine == expected, quantity


@pytest.mark.parametrize("transform", [Elementwise(), Elementwise(memory_class="hybrid"),
                                        Identity(memory_class="fixed")])
def test_every_decay_schedule_states_the_iso_horizon_choice(transform):
    result = schedule(transform, ranged())
    assert result.weight_decay is not None
    assert ISO_HORIZON in result.assumes
    assert "trajectory-matching choice" in ISO_HORIZON.statement


def test_a_schedule_reading_d_over_b_steps_states_at_least_one_full_step():
    """`sde_steps` pins ceil(D/B) to [D/B, 2D/B] only for B <= D, which no size ratio decides: the read states it."""
    assert AT_LEAST_ONE_STEP in schedule(Elementwise(), ranged()).assumes
    assert AT_LEAST_ONE_STEP in CLAIMS["sde_steps"].rests


def test_a_schedule_averaging_noise_states_independent_per_sample_noise():
    """`sde_moment_candidate`'s sigma / sqrt(n) reading rests on independent per-sample noise: the read states it."""
    from tensor_engine.claims.credit import BRIDGES
    assert PER_SAMPLE_NOISE in schedule(Elementwise(), ranged()).assumes
    assert PER_SAMPLE_NOISE in CLAIMS["sde_moment_candidate"].rests
    assert BRIDGES["sde_moment_candidate"] == "conditional"


def test_optimum_transfer_is_stated_exactly_where_the_schedule_determines_the_lr():
    """A determined SDE lr factor transfers a tuned optimum only under the uniform terminal-risk assumption; a rule
    without one (no training scale, or an undetermined schedule) does not state it."""
    stated = set()
    for optimizer in (SGD, ADAM, LION, MUON, Chain(Identity(memory_class="fixed"))):
        derivation = derive_for(mlp(), optimizer)
        family = Mono.of(tokens="-1/2")         # on the iso-horizon family: off it every schedule is refused
        for training in (None, ranged(family), ranged(family, epsilon_response=EpsilonResponse.UNDETERMINED)):
            schedules = {} if training is None else parameter_schedules(derivation, optimizer, training)
            for name, rule in parameterize(derivation, optimizer, training=training).items():
                expected = name in schedules and not isinstance(schedules[name].lr, Undetermined)
                assert (OPTIMUM_TRANSFER in rule.assumes) == expected, (optimizer, name, training)
                stated.add((training is not None, expected))
    assert stated == {(False, False), (True, False), (True, True)}


def test_power_lines_claim_is_separate_from_computed_engine_exponents():
    engine = ref.engine_iso_horizon_adamw(schedule(Elementwise(), ranged(Mono.of(tokens="-1/2"))))
    assert ref.POWER_LINES_ADAMW == {
        "timescale_tpp": Mono.of(tokens="-0.527", parameters="0.527"),
        "weight_decay_at_fixed_n_b_eta": Mono.of(tokens="-0.473"),
    }
    assert engine == {
        "timescale_tpp": ONE,
        "weight_decay_at_fixed_n_b_eta": Mono.of(batch=1, tokens=-1),
    }


def test_power_lines_engine_reading_rejects_undetermined_decay():
    with pytest.raises(ValueError, match="no decoupled decay"):
        ref.engine_iso_horizon_adamw(schedule(Elementwise(), TrainingScale(Mono(), Mono())))


def test_crossing_and_missing_ranges_are_undetermined():
    missing = schedule(Elementwise(), TrainingScale(Mono(), Mono()))
    assert isinstance(missing.lr, Undetermined)
    ranges = (("batch", 1 / 16, 16), ("tokens", 1, 1))
    crossing = schedule(Elementwise(), TrainingScale(Mono.of(tokens="-1/2"), Mono(), axis_ranges=ranges,
                                                     mean_noise_ratio=1))      # on the family
    assert crossing.lr.reason == "root second moment b: A and noise cross inside the stated axis ranges"
    off_family = schedule(Elementwise(), TrainingScale(Mono.of(batch="-1/4"), Mono(), axis_ranges=ranges,
                                                       mean_noise_ratio=1))
    assert off_family.lr == Undetermined(NO_ISO_HORIZON_FAMILY)     # the family refusal, not the crossing, is why

    boundary = schedule(Elementwise(), TrainingScale(
        Mono.of(tokens="-1/2"), Mono(), axis_ranges=(("batch", 1, 1), ("tokens", 1, 1)),
        mean_noise_ratio=1))
    assert isinstance(boundary.lr, Undetermined)
    assert boundary.lr.reason == "root second moment b: A and noise meet at a boundary of the stated axis ranges"


def test_fractional_power_corner_is_a_dominance_boundary():
    """1/10 1000^(1/3) = 1 exactly: a boundary; the float 0.1 is 1/10 + 5.6e-18, so its corner is past 1 and the
    regimes cross inside the range (decided exactly, no log tolerance)."""
    def dominant(ratio):
        return TrainingScale(Mono.of(batch="1/3"), axis_ranges=(("batch", 1, 1000),),
                             mean_noise_ratio=ratio)._dominant("x", Mono())[:2]
    assert dominant(Fraction(1, 10)) == (None, "x: A and noise meet at a boundary of the stated axis ranges")
    assert dominant(0.1) == (None, "x: A and noise cross inside the stated axis ranges")


def test_dominance_uses_the_stated_relative_constant():
    equal = TrainingScale(Mono(), Mono.of(tokens="1/2"), mean_noise_ratio=3)
    a, _, assumption, error = equal.moments()
    assert a == Mono()
    assert error is not None  # b still has distinct, unranged candidates
    assert "A/sigma = 3" in assumption.statement

    crossover = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 1, 20), ("tokens", 1, 1)),
                              mean_noise_ratio=0.5)     # A / sigma_step = 0.5 B^1/2: 0.5 to 2.2
    result = schedule(Elementwise(), crossover)
    assert result.lr == Undetermined("root second moment b: A and noise cross inside the stated axis ranges")
    assert "A/sigma = 0.5" in crossover.moments()[2].statement
    declared = TrainingScale(Mono.of(batch=1), Mono.of(tokens="1/2"), axis_ranges=(("batch", 1, 20), ("tokens", 1, 1)),
                             mean_noise_ratio=0.1, stationary_mean_response=Mono(), integrated_covariance=Mono())
    # a declared response is not refused for the family, so the first moment's crossing is the reason
    assert schedule(Elementwise(), declared).lr == Undetermined(
        "first moment a: A and noise cross inside the stated axis ranges")


def test_memory_clocks_and_hybrid_all_regimes():
    h = Mono.of(batch=1, tokens=-1)
    slow = schedule(Elementwise(), ranged())
    hybrid = schedule(Elementwise(memory_class="hybrid"), ranged(Mono()))
    fixed = schedule(Identity(memory_class="fixed"), ranged())
    assert (slow.one_minus_beta1, slow.one_minus_beta2) == (h, h)
    assert (hybrid.one_minus_beta1, hybrid.one_minus_beta2) == (Mono(), h)
    assert HYBRID_LIMIT in hybrid.assumes
    assert (fixed.one_minus_beta1, fixed.one_minus_beta2) == (Mono(), Mono())


def _clock_data(base, memory, clocks):
    return transform_rule_data(base, memory_class=memory, memory_clocks=clocks)


def test_expert_exposure_reaches_moments_steps_clocks_and_decay():
    expert = Exposure(Mono.of(experts=-1), Fraction(1, 4))
    scale = TrainingScale(Mono.of(tokens=-1), Mono.of(batch=1, tokens="-1/2"), Mono.of(batch=1))
    # A and sigma acquire sqrt(E) in the rule's gradient units, Delta only changes its data arguments.
    seen = seen_scale(scale, expert, summed=False, unit=exposure_unit(expert))
    assert seen.mean_gradient == Mono.of(tokens=-1, experts="1/2")
    assert seen.token_noise == Mono.of(batch=1, tokens="-1/2", experts=-1)
    assert seen.displacement == Mono.of(batch=1, experts=-1)

    h = Mono.of(batch=1, tokens=-1)
    clocks = MemoryClocks(Mono.of(tokens=-1), h)
    data = _clock_data(Elementwise(), MemoryClass.SLOW, clocks)
    # noise-dominated at the expert's own data too: A / sigma_step = 0.1 (c B E)^-1 = 0.4 at c = 1/4
    declared = replace(scale, stationary_mean_response=Mono(), integrated_covariance=-h,
                       axis_ranges=ROUTED.axis_ranges, mean_noise_ratio=0.1)
    lr, decay = Mono.of(batch=2, tokens="-3/2"), Mono.of(batch=-1, tokens="1/2")
    for exposure, first in ((Exposure(), Mono.of(tokens=-1)), (expert, Mono.of(tokens=-1, experts=1))):
        heavy = schedule(Identity(), ROUTED, exposure=exposure)
        assert (heavy.lr, heavy.weight_decay, heavy.weight_decay_decoupled) == (lr, decay, h)
        assert heavy.steps == Mono.of(batch=-1, tokens=1)
        custom = schedule(data, declared, exposure=exposure, zero_init=True)
        assert (custom.one_minus_beta1, custom.one_minus_beta2) == (first, h)
        if exposure == expert:
            for point in EXPERT_POINTS:
                # sqrt(E) sigma(B E, D E) / sqrt(B E) = sqrt(B E / D).
                assert custom.eps.value(point) == math.sqrt(point["batch"] / (point["tokens"] * point["experts"]))
                assert custom.one_minus_beta1.value(point) == _at_expert_data(clocks.first, point)


def test_declared_clocks_pass_through_and_lr_matches_declared_response():
    h = Mono.of(batch=1, tokens=-1)
    delta = h * Fraction(1, 2)
    m = h * Fraction(1, 4)
    result = schedule(_clock_data(Elementwise(), MemoryClass.SLOW, MemoryClocks(delta, delta)),
                      ranged(Mono.of(tokens="-1/2"), duration_exponent=None, stationary_mean_response=m,
                             integrated_covariance=m * 2 - h))
    assert result.lr == h - m
    assert result.weight_decay == m
    assert result.weight_decay_decoupled == h
    assert (result.one_minus_beta1, result.one_minus_beta2) == (delta, delta)


def test_declared_post_filter_response_gives_middle_memory_closed_form():
    h = Mono.of(batch=1, tokens=-1)
    delta = h * Fraction(1, 2)
    mean_response = (h - delta) * Fraction(1, 2)
    covariance = -delta
    base = Identity()
    data = TransformRuleData(base, MemoryClass.SLOW, CONSTANT, None, False, False, True, False, MemoryClocks(delta, delta))
    result = schedule(data, ranged(duration_exponent=None, stationary_mean_response=mean_response,
                                   integrated_covariance=covariance))
    assert result.lr == (h + delta) * Fraction(1, 2)
    assert result.weight_decay == (h - delta) * Fraction(1, 2)
    assert result.one_minus_beta1 == delta


def test_nonstandard_clocks_derive_where_noise_dominates_and_need_a_declared_response_elsewhere():
    h = Mono.of(batch=1, tokens=-1)
    delta = h * 2
    base = Elementwise()
    data = _clock_data(base, MemoryClass.SLOW, MemoryClocks(delta, delta))
    weak = ranged(Mono.of(tokens="-1/2"))
    # a clock slower than the run averages only the run's steps (v = B/D): the default clocks' rule
    slower = schedule(data, weak)
    assert slower.one_minus_beta1 == delta
    assert slower.lr == schedule(base, weak).lr
    missing = schedule(data, ranged())      # the mean dominates: the joint drift-diffusion law does not apply
    assert isinstance(missing.lr, Undetermined)
    assert base.name in missing.lr.reason and "off the weak force" in missing.lr.reason
    m = h * Fraction(1, 4)
    declared = schedule(data, ranged(duration_exponent=None, stationary_mean_response=m, integrated_covariance=m * 2 - h))
    assert declared.lr == h - m
    assert declared.one_minus_beta2 == delta


def test_default_clocks_do_not_force_a_declared_response():
    default = MemoryClocks(Mono.of(batch=1, tokens=-1), Mono.of(batch=1, tokens=-1))
    scale = ranged(Mono.of(tokens="-1/2"))
    declared = schedule(_clock_data(Elementwise(), MemoryClass.SLOW, default), scale)
    assert declared == schedule(Elementwise(), scale)
    assert not isinstance(declared.lr, Undetermined)


def test_nonstandard_clocks_keep_an_earlier_moment_error():
    h = Mono.of(batch=1, tokens=-1)
    data = _clock_data(Elementwise(), MemoryClass.SLOW, MemoryClocks(h * 2, h * 2))
    result = schedule(data, ranged(Mono.of(tokens="-1/2"), epsilon_response=EpsilonResponse.UNDETERMINED))
    assert "J/sqrt(Gamma)" in result.lr.reason


def test_declared_clocks_scale_only_with_batch_and_tokens():
    width = Mono.of(width=1)
    with pytest.raises(ValueError, match="only with batch and tokens"):
        schedule(_clock_data(Elementwise(), MemoryClass.SLOW, MemoryClocks(width, width)),
                 ranged(duration_exponent=None, stationary_mean_response=Mono(), integrated_covariance=Mono()))


@pytest.mark.parametrize("memory, clocks", [
    (MemoryClass.FIXED, lambda h: MemoryClocks(h, h)),
    (MemoryClass.SLOW, lambda h: MemoryClocks(Mono(), h)),
    (MemoryClass.HYBRID, lambda h: MemoryClocks(h, h)),
    (MemoryClass.HYBRID, lambda h: MemoryClocks(Mono(), Mono())),
    (MemoryClass.SLOW, lambda h: MemoryClocks(h, Mono())),      # beta1 moving, beta2 fixed: no class (`valid`)
    (MemoryClass.FIXED, lambda h: MemoryClocks(h, Mono())),
    (MemoryClass.HYBRID, lambda h: MemoryClocks(h, Mono())),
])
def test_declared_clocks_must_match_memory_class(memory, clocks):
    h = Mono.of(batch=1, tokens=-1)
    base = Elementwise()
    data = TransformRuleData(base, memory, base.output, base.damping, True, True, base.centred_response, True,
                           clocks(h))
    with pytest.raises(ValueError, match="contradicts"):
        schedule(data, ranged(duration_exponent=None, stationary_mean_response=Mono(), integrated_covariance=Mono()))


def test_gradient_coupled_l2_tracks_force_over_parameter_scale():
    result = schedule(Elementwise(), ranged(Mono.of(tokens="-1/2")),
                      parameter_scale=Mono.of(width="-1/2"))
    assert result.weight_decay_gradient_coupled == Mono.of(tokens="-1/2", width="1/2")
    assert any(item.name == "coupled L2 force balance" for item in result.assumes)


@pytest.mark.parametrize("zero_init", [False, True, None])
def test_gradient_coupled_l2_balances_force_at_the_trained_scale(zero_init):
    """lambda theta ~ A at theta of scale init * trained, not the init's alone."""
    a, init = Mono.of(tokens="-1/2"), Mono.of(width="-1/2")
    result = schedule(Elementwise(), ranged(a, displacement=DISPLACEMENT), parameter_scale=init, zero_init=zero_init)
    trained = DISPLACEMENT if zero_init else Mono()
    expected = result.weight_decay_decoupled if zero_init is None else a - init - trained
    assert result.weight_decay_gradient_coupled == expected
    assert isinstance(expected, Undetermined) == (zero_init is None)


def test_a_displacement_may_scale_only_with_batch_and_tokens():
    with pytest.raises(ValueError, match="displacement"):
        schedule(Elementwise(), ranged(displacement=Mono.of(width=1)))


@pytest.mark.parametrize("mean, ratio", [(Mono.of(tokens=-1), 1), (Mono.of(tokens="-1/4"), 100)])
def test_gradient_coupled_l2_is_undetermined_off_the_family(mean, ratio):
    result = schedule(Elementwise(), TrainingScale(
        mean, axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)), mean_noise_ratio=ratio
    ), parameter_scale=Mono())
    assert result.weight_decay_gradient_coupled == Undetermined(NO_ISO_HORIZON_FAMILY)


def test_gradient_coupled_l2_is_undetermined_for_fixed_or_declared_response():
    # the response m differs from the force scale a: the a-based balance does not apply
    h = Mono.of(batch=1, tokens=-1)
    a = Mono.of(tokens="-1/2")
    m = h * Fraction(1, 4)
    scale = ranged(a, duration_exponent=None, stationary_mean_response=m, integrated_covariance=m * 2 - h)
    for transform in (Elementwise(), Identity(memory_class="fixed")):
        result = schedule(transform, scale, parameter_scale=Mono())
        assert isinstance(result.weight_decay_gradient_coupled, Undetermined)
        assert result.weight_decay == m
    assert schedule(Elementwise(), ranged(a), parameter_scale=Mono()).weight_decay_gradient_coupled == a


def test_declared_clocks_reach_parameterized_rule():
    h = Mono.of(batch=1, tokens=-1)
    clocks = MemoryClocks(h * Fraction(1, 2), h * 2)
    optimizer = Chain(Elementwise(), memory_clocks=clocks)
    derivation = derive_for(mlp(biases=False), optimizer)
    training = ranged(Mono.of(tokens=-1), duration_exponent=None, stationary_mean_response=Mono(), integrated_covariance=-h)
    rule = parameterize(derivation, optimizer, training=training)["W_h1"]
    assert (rule.one_minus_beta1, rule.one_minus_beta2) == (clocks.first, clocks.second)
    assert not rule.gradient_coupled_l2


def test_gradient_coupled_l2_reaches_parameterized_rule_and_groups():
    optimizer = Chain(Elementwise(), gradient_coupled_l2=True)
    graph = mlp(biases=False)
    derivation = derive_for(graph, optimizer)
    training = ranged(Mono.of(tokens="-1/2"))
    mup = parameterize(derivation, optimizer, training=training)["W_h1"]
    unit = parameterize(derivation, optimizer, gauge=UnitInit(), training=training)["W_h1"]
    assert mup.gradient_coupled_l2
    assert mup.weight_decay == Mono.of(tokens="-1/2", width="-1/2")
    assert unit.weight_decay == Mono.of(tokens="-1/2", width="-3/2")
    groups = param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": mup},
                          {"width": 2, "batch": 16, "tokens": 4096}, 0.1,
                          optimizer=optimizer, graph=graph, base_eps=DEFAULT_EPS, base_weight_decay=0.01,
                              base_betas=(0.9, 0.99))
    assert groups[0]["gradient_coupled_l2"] is True


def test_a_clock_bound_record_must_match_the_rendered_betas_and_eps():
    """A rule carrying `schedule`'s moving-beta decision (`sde.clock_bound_record`) certifies only the base betas and
    a positive eps: the magnitude is free."""
    from dataclasses import replace

    from tensor_engine.sde import clock_bound_record
    optimizer = Chain(Elementwise())
    graph = mlp(biases=False)
    rule = parameterize(derive_for(graph, optimizer), optimizer, training=ranged(Mono.of(tokens="-1/2")))["W_h1"]
    rule = replace(rule, decided=(clock_bound_record((0.9, 0.95)),))

    def groups(betas, eps):
        return param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule},
                            {"width": 2, "batch": 16, "tokens": 4096}, 0.1, optimizer=optimizer, graph=graph,
                            base_eps=eps, base_betas=betas)
    assert groups((0.9, 0.95), 1e-8)[0]["betas"]
    assert groups((0.9, 0.95), 1e-6)[0]["betas"]
    assert groups({"W_h1": (0.9, 0.95)}, {"W_h1": 1e-8})[0]["betas"]       # per engine name: its own base checked
    for betas, eps in (((0.9, 0.99), 1e-8), ((0.9, 0.95), 0.0), ({"W_h1": (0.9, 0.99)}, 1e-8)):
        with pytest.raises(ValueError, match="moving-beta step bound was decided at other betas or eps"):
            groups(betas, eps)


def test_declared_clocks_reach_the_rendered_betas():
    """Declared memory clocks are the rule's beta clocks, and `param_groups` renders them: 4x the tokens at a fixed
    batch (h = 1/4) gives 1 - beta1 = 0.2 h^(1/2) and 1 - beta2 = 0.4 h^2."""
    h = Mono.of(batch=1, tokens=-1)
    clocks = MemoryClocks(h * Fraction(1, 2), h * 2)
    optimizer = Chain(Elementwise(), memory_clocks=clocks)
    graph = mlp(biases=False)
    training = ranged(Mono.of(tokens=-1), duration_exponent=None, stationary_mean_response=Mono(), integrated_covariance=-h)
    rule = parameterize(derive_for(graph, optimizer), optimizer, training=training)["W_h1"]
    assert (rule.one_minus_beta1, rule.one_minus_beta2) == (clocks.first, clocks.second)
    groups = param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule},
                          {"width": 1, "batch": 1, "tokens": 4}, 1.0,
                          optimizer=optimizer, graph=graph, base_eps=DEFAULT_EPS, base_betas=(0.8, 0.6),
                          base_weight_decay=0.0)
    assert groups[0]["betas"] == pytest.approx((0.9, 0.975))


def test_gradient_coupled_l2_one_step_is_gauge_invariant():
    optimizer = Chain(Identity(), gradient_coupled_l2=True)
    graph = mlp(biases=False)
    derivation = derive_for(graph, optimizer)
    training = ranged(Mono.of(tokens="-1/2"))
    rules = [parameterize(derivation, optimizer, gauge=gauge, training=training)
             for gauge in (MultiplierFree(), UnitInit())]
    ratios = {"width": 16, "batch": 16, "tokens": 4096}
    effective = torch.full((4, 4), 0.25)
    effective_grad = torch.full((4, 4), 0.125)
    results = []
    for rendered in rules:
        rule = rendered["W_h1"]
        multiplier = rule.multiplier.value(ratios)
        parameter = torch.nn.Parameter(effective.clone() / multiplier)
        parameter.grad = effective_grad.clone() * multiplier
        groups = param_groups({"W_h1": parameter}, {"W_h1": rule}, ratios, 0.01,
                              optimizer=optimizer, graph=graph, base_weight_decay=0.1, base_betas=(0.9, 0.99))
        EngineOptimizer(groups, momentum=None).step()
        results.append(parameter.detach() * multiplier)

    # one step at the rendered coefficients (their magnitudes over B, D are covered by the heavy-ball tests);
    # multiplier-free: the stored weight is the effective one
    rule = rules[0]["W_h1"]
    lr, decay = 0.01 * rule.lr.value(ratios), 0.1 * rule.weight_decay.value(ratios)
    expected = effective - lr * (effective_grad + decay * effective)
    torch.testing.assert_close(results[0], expected, rtol=0, atol=1e-7)
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=1e-7)


def test_fixed_response_sources():
    transform = Identity(memory_class="fixed")
    derived = schedule(transform, ranged())
    stated = schedule(transform, TrainingScale(axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                                                mean_noise_ratio=1,
                                                stationary_mean_response=Mono.of(batch="1/2", tokens="-1/2"),
                                                integrated_covariance=Mono()))
    underived = schedule(LION.transform, ranged())
    assert derived.response_source == "transform_declared"
    assert stated.response_source == "stated"
    assert isinstance(underived.lr, Undetermined)
    assert "underived" in underived.lr.reason


def test_fixed_response_uses_mean_gradient_not_linear_moment_scale():
    scale = ranged(Mono.of(tokens=-1))
    linear_moment, _, _, error = scale.moments()
    assert error is None
    assert linear_moment == Mono.of(tokens="-1/2")
    result = schedule(Identity(memory_class="fixed"), scale)
    assert result.lr == Undetermined(NO_ISO_HORIZON_FAMILY)

    stated = schedule(Elementwise(memory_class="fixed"), ranged(
        stationary_mean_response=Mono(), integrated_covariance=Mono()))
    assert stated.response_source == "stated"
    unknown = Undetermined(NO_JOINT_DRIFT_DIFFUSION_SCALING)
    assert (stated.lr, stated.eps, stated.weight_decay,
            stated.weight_decay_decoupled) == (unknown, unknown, unknown, unknown)


def test_explicitly_undetermined_stationary_response_forces_underived():
    result = schedule(Identity(memory_class="fixed"), ranged(stationary_response="undetermined"))
    assert result.response_source == "underived"
    assert isinstance(result.lr, Undetermined)
    assert "explicitly undetermined" in result.lr.reason


def test_fixed_offset_certificate_is_checked_only_for_centred_entrywise_response():
    passing = ranged(rho3=1e-9, eps_bias=1, stationary_response="centred", innovations=None)
    failing = ranged(rho3=1, eps_bias=1e-9, stationary_response="centred", innovations=None)
    passed = schedule(Identity(memory_class="fixed"), passing, betas=(0.9, 0.99))
    failed = schedule(Identity(memory_class="fixed"), failing, betas=(0.9, 0.99))
    assert passed.offset_certificate_status.value == "passed"
    assert failed.offset_certificate_status.value == "failed"
    passed_text = next(a.statement for a in passed.assumes if a.name == "fixed-memory offset condition")
    failed_text = next(a.statement for a in failed.assumes if a.name == "fixed-memory offset condition")
    assert "passes over the stated ranges" in passed_text
    assert "fails over the stated ranges" in failed_text

    unchecked = schedule(Identity(memory_class="fixed"), ranged(stationary_response="centred"))
    assert unchecked.offset_certificate_status.value == "unchecked"
    unchecked_text = next(a.statement for a in unchecked.assumes if a.name == "fixed-memory offset condition")
    assert "unchecked because the executed filter is not known" in unchecked_text

    joint = schedule(Orthogonal(), ranged(stationary_response="centred"), betas=(0.9, 0.99))
    joint_text = next(a.statement for a in joint.assumes if a.name == "fixed-memory offset condition")
    assert joint_text.endswith("control of joint third cumulants is required.")


EXPONENTS = ("steps", "lr", "eps", "weight_decay", "weight_decay_decoupled", "weight_decay_gradient_coupled",
             "one_minus_beta1", "one_minus_beta2")
FIXED_ADAM = Elementwise(memory_class="fixed")
EXPERT_EXPOSURE = Exposure(Mono.of(experts=-1), Fraction(1, 4))
DETERMINED_SCALES = [  # (scale, exposure) with a determined fixed-memory schedule
    (WEAK, Exposure()), (ranged(Mono.of(tokens="-1/2")), Exposure()),
    (TrainingScale.noise_dominated("experts", duration_exponent=MATCHED), EXPERT_EXPOSURE)]   # A at the expert's tokens


NO_CLAIMS = [LION.transform, Elementwise(power=2), Elementwise(damped=False), Identity(), MUON.transform,
             *(Elementwise(moment=moment) for moment in ("block", "factored"))]
NO_CLAIMS_FIXED = [LION.transform, MUON.transform, Orthogonal(), Identity(memory_class="fixed"),
                   Elementwise(power=2, memory_class="fixed"),
                   *(Elementwise(moment=moment, memory_class="fixed")
                     for moment in ("block", "factored"))]


def with_innovations(scale, innovations):
    return replace(scale, innovations=innovations)


def exponents(result):
    return tuple(getattr(result, name) for name in EXPONENTS)


def assumption(result, name):
    return [item for item in result.assumes if item.name == name]


def test_gaussian_innovations_are_the_default_law():
    assert TrainingScale().innovations is Innovations.GAUSSIAN
    assert WEAK.innovations is Innovations.GAUSSIAN
    assert with_innovations(TrainingScale(), None).innovations is None


@pytest.mark.parametrize("scale,exposure", DETERMINED_SCALES)
def test_default_gaussian_innovations_derive_the_fixed_adam_response_without_moving_an_exponent(scale, exposure):
    stated = schedule(FIXED_ADAM, with_innovations(scale, None), exposure=exposure)
    default = schedule(FIXED_ADAM, scale, exposure=exposure)
    symmetric = schedule(FIXED_ADAM, with_innovations(scale, Innovations.SIGN_SYMMETRIC), exposure=exposure)
    gaussian = schedule(FIXED_ADAM, with_innovations(scale, Innovations.GAUSSIAN), exposure=exposure)
    assert not any(isinstance(value, Undetermined) for value in exponents(stated)[1:5])
    assert exponents(default) == exponents(gaussian) == exponents(symmetric) == exponents(stated)
    assert default == gaussian
    assert default.response_source == "derived"
    assert default.offset_certificate_status.value == "passed"
    assert stated.offset_certificate_status.value == "unchecked"
    assert stated.response_source == "transform_declared"
    assert CENTRED_RESPONSE_LAW in stated.assumes
    assert CENTRED_RESPONSE_SUSCEPTIBILITY in stated.assumes
    assert not {CENTRED_RESPONSE_LAW, CENTRED_RESPONSE_SUSCEPTIBILITY} & set(default.assumes)
    assert not any(item.name == "fixed-memory offset condition" for item in default.assumes)
    for item in stated.assumes:      # no law: nothing about innovations is stated or explained
        assert "innovations" not in item.name.lower() and "Gaussian" not in item.name


@pytest.mark.parametrize("scale,exposure", DETERMINED_SCALES)
def test_gaussian_innovations_state_what_is_proved_and_what_stays_assumed(scale, exposure):
    gaussian = schedule(FIXED_ADAM, scale, exposure=exposure)
    assert gaussian.response_source == "derived"
    response = next(item for item in gaussian.assumes if item.name == "iid Gaussian innovations, frozen parameter")
    assert "under iid Gaussian innovations" in response.statement
    for claim in FIXED_ADAM.response_claims:
        assert claim.name in response.statement
    scope = FIXED_ADAM.response_scope
    assert scope.proved in response.statement and scope.gaps in response.statement
    for hypothesis in ("frozen parameter", "weak force", "co-scaled", "Theta only", "K >= phi^2"):
        assert hypothesis in scope.proved, hypothesis
    assert "Paper proofs only" in response.statement
    assert "Var M_K asymptotics" in response.statement and "Lemma N" not in response.statement
    for gap in ("beta-clock exponents", "frozen model is indifferent to the clocks", "moving-parameter SDE limit",
                "non-Gaussian innovations"):
        assert gap in scope.gaps, gap
    window = "uniform over the window when beta2 > 0 (betas not given: `param_groups` checks it at the rendered betas)"
    assert window in response.statement.lower()
    assert scope.window_why in response.statement and "adam_sde_ema_linear_response_efree" in scope.window_why
    assert not assumption(gaussian, "Gaussian response not derived")


@pytest.mark.parametrize("law", [Innovations.GAUSSIAN, Innovations.SIGN_SYMMETRIC])
@pytest.mark.parametrize("scale,exposure", DETERMINED_SCALES)
def test_the_offset_read_states_only_sign_symmetry(scale, exposure, law):
    result = schedule(FIXED_ADAM, with_innovations(scale, law), exposure=exposure)
    offset = next(item for item in result.assumes if item.name == "independent sign-symmetric innovations")
    assert "gaussian" not in offset.statement.lower()
    assert "adam_sde_centring" in offset.statement and "adam_sde_executed_tie" in offset.statement
    assert "constant betas" in offset.statement
    assert "E|xi| < infinity" in offset.statement
    assert result.offset_certificate_status.value == "passed"


UNDETERMINED_FIXED_SCALES = [
    TrainingScale(Mono.of(tokens="-1/4"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                  mean_noise_ratio=0.25),
    TrainingScale(axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)), mean_noise_ratio=2),      # strong force
]


@pytest.mark.parametrize("scale", UNDETERMINED_FIXED_SCALES)
def test_an_undetermined_gaussian_schedule_is_not_called_derived_nor_proved(scale):
    result = schedule(FIXED_ADAM, scale)
    stated_only = schedule(FIXED_ADAM, with_innovations(scale, None))
    assert result.lr == Undetermined(NO_ISO_HORIZON_FAMILY)       # off the family: the joint scaling fails with it
    assert exponents(result) == exponents(stated_only)
    assert result.response_source == "transform_declared"
    assert not assumption(result, "iid Gaussian innovations, frozen parameter")
    assert CENTRED_RESPONSE_LAW in result.assumes
    (stays,) = assumption(result, "Gaussian response not derived")
    assert "not noise-dominated on the iso-horizon family" in stays.statement
    assert "proved weak-force class does not apply" in stays.statement


GAUSSIAN_SCALE = ranged(Mono.of(tokens="-1/2"))


@pytest.mark.parametrize("betas", [(0.9, 0.99), (0.9, 0.7), (0.5, 0.25)])
def test_gaussian_response_is_derived_wherever_the_second_moment_has_memory(betas):
    """The remainder is uniform in t for any beta2 > 0 (adam_sde_ema_linear_response), also where beta1^2 >= beta2."""
    stated_only = schedule(FIXED_ADAM, with_innovations(GAUSSIAN_SCALE, None), betas=betas)
    derived = schedule(FIXED_ADAM, GAUSSIAN_SCALE, betas=betas)
    assert derived.response_source == "derived" and not assumption(derived, "Gaussian response not derived")
    assert f"checked at betas {betas}" in assumption(derived, "iid Gaussian innovations, frozen parameter")[0].statement
    assert exponents(derived) == exponents(stated_only)


@pytest.mark.parametrize("betas", [(0.9, 0.0)])
def test_gaussian_response_is_not_derived_without_a_second_moment_memory(betas):
    stated_only = schedule(FIXED_ADAM, with_innovations(GAUSSIAN_SCALE, None), betas=betas)
    result = schedule(FIXED_ADAM, GAUSSIAN_SCALE, betas=betas)
    assert result.response_source == "transform_declared"
    assert CENTRED_RESPONSE_LAW in result.assumes
    assert not assumption(result, "iid Gaussian innovations, frozen parameter")
    (stays,) = assumption(result, "Gaussian response not derived")
    assert "beta2 > 0" in stays.statement and str(betas) in stays.statement
    assert FIXED_ADAM.response_scope.window_why in stays.statement
    assert result.offset_certificate_status.value == "passed"      # centring holds for any betas
    assert exponents(result) == exponents(stated_only)


def test_a_fixed_epsilon_keeps_the_stated_response_and_certifies_the_offset():
    scale = ranged(Mono.of(tokens=-1), epsilon_response="fixed_dominant")
    result = schedule(FIXED_ADAM, scale)
    assert result.response_source == "transform_declared"
    assert CENTRED_RESPONSE_LAW in result.assumes
    assert result.offset_certificate_status.value == "passed"
    assert "co-scaled" in assumption(result, "Gaussian response not derived")[0].statement


@pytest.mark.parametrize("scale,exposure", DETERMINED_SCALES)
def test_sign_symmetric_innovations_certify_the_offset_but_keep_the_response_stated(scale, exposure):
    stated = schedule(FIXED_ADAM, with_innovations(scale, None), exposure=exposure)
    symmetric = schedule(FIXED_ADAM, with_innovations(scale, Innovations.SIGN_SYMMETRIC), exposure=exposure)
    assert exponents(symmetric) == exponents(stated)
    assert symmetric.offset_certificate_status.value == "passed"
    assert symmetric.response_source == "transform_declared"
    assert CENTRED_RESPONSE_LAW in symmetric.assumes
    assert CENTRED_RESPONSE_SUSCEPTIBILITY in symmetric.assumes
    assert not assumption(symmetric, "iid Gaussian innovations, frozen parameter")
    (stays,) = assumption(symmetric, "Gaussian response not derived")
    assert "need Gaussian innovations" in stays.statement and "sign-symmetric" in stays.statement


@pytest.mark.parametrize("moment", ["rows", "columns"])
@pytest.mark.parametrize("law", [Innovations.GAUSSIAN, Innovations.SIGN_SYMMETRIC])
def test_block_second_moments_get_the_exact_offset_but_a_stated_response(moment, law):
    block = Elementwise(moment=moment, memory_class="fixed")
    assert block.centring_claims and not block.response_claims
    scale = with_innovations(GAUSSIAN_SCALE, law)
    stated = schedule(block, with_innovations(GAUSSIAN_SCALE, None), betas=(0.9, 0.99))
    result = schedule(block, scale, betas=(0.9, 0.99))
    assert result.offset_certificate_status.value == "passed"
    assert stated.offset_certificate_status.value == "unchecked"
    assert result.response_source == stated.response_source == "transform_declared"
    assert CENTRED_RESPONSE_LAW in result.assumes and CENTRED_RESPONSE_SUSCEPTIBILITY in result.assumes
    assert exponents(result) == exponents(stated)
    offset = assumption(result, "independent sign-symmetric innovations")[0].statement
    assert "across steps and across the entries the step's second moment pools" in offset
    assert not assumption(result, "iid Gaussian innovations, frozen parameter")
    assert not assumption(result, "Gaussian response not derived")     # it has no response claims to leave unused


@pytest.mark.parametrize("betas,derived", [((0.9, 0.99), True), ((0.9, 0.98), True), ((0.9, 0.0), False)])
def test_ademamix_reads_its_own_window(betas, derived):
    mixture = AdEMAMix(FIXED_ADAM, alpha=3.0, memory=10.0)       # beta3 = 0.99 at beta1 = 0.9
    stated = schedule(mixture, with_innovations(GAUSSIAN_SCALE, None), betas=betas)
    result = schedule(mixture, GAUSSIAN_SCALE, betas=betas)
    assert exponents(result) == exponents(stated)
    assert result.offset_certificate_status.value == "passed"
    assert result.response_source == ("derived" if derived else "transform_declared")
    assert bool(assumption(result, "iid Gaussian innovations, frozen parameter")) == derived
    stays = assumption(result, "Gaussian response not derived")
    assert len(stays) == (not derived)
    if stays:
        assert "beta2 > 0" in stays[0].statement and str(betas) in stays[0].statement


def test_a_user_stated_centred_response_stays_stated_under_the_default_law():
    scale = ranged(Mono.of(tokens="-1/2"), stationary_response="centred")
    result = schedule(FIXED_ADAM, scale)
    assert result.response_source == "stated"
    assert CENTRED_RESPONSE_LAW in result.assumes
    assert result.offset_certificate_status.value == "passed"
    assert "centred" in assumption(result, "Gaussian response not derived")[0].statement


@pytest.mark.parametrize("law", [None, Innovations.SIGN_SYMMETRIC])
@pytest.mark.parametrize("memory", ["slow", "hybrid"])
def test_slow_and_hybrid_memory_cite_the_frozen_response_claims_only_under_gaussian_innovations(memory, law):
    transform = Elementwise(memory_class=memory)
    scale = ranged(Mono.of(tokens="-1/2"))
    none = schedule(transform, with_innovations(scale, None), betas=(0.9, 0.99))
    assert schedule(transform, with_innovations(scale, law), betas=(0.9, 0.99)) == none
    assert not assumption(none, "iid Gaussian innovations, frozen parameter")
    gaussian = schedule(transform, scale, betas=(0.9, 0.99))
    assert gaussian == schedule(transform, with_innovations(scale, Innovations.GAUSSIAN), betas=(0.9, 0.99))
    assert exponents(gaussian) == exponents(none)
    assert gaussian.response_source == none.response_source
    (cited,) = assumption(gaussian, "iid Gaussian innovations, frozen parameter")
    assert tuple(a for a in gaussian.assumes if a != cited) == none.assumes      # the citation is the only addition
    stated_limit = "slow-memory OU limit" if memory == "slow" else "hybrid two-moment limit"
    assert assumption(gaussian, stated_limit)
    for claim in transform.response_claims:
        assert claim.name in cited.statement
    assert "adam_sde_limit_classes" in cited.statement
    scope = transform.response_scope
    assert scope.proved in cited.statement and scope.gaps in cited.statement
    assert f"The {memory}-memory limit stated above" in cited.statement and "stays assumed" in cited.statement
    assert "checked at betas (0.9, 0.99)" in cited.statement


@pytest.mark.parametrize("memory", ["slow", "hybrid"])
def test_slow_and_hybrid_memory_keep_their_limit_assumptions_without_claims_to_cite(memory):
    for transform in (Elementwise(memory_class=memory, power=2), Elementwise(memory_class=memory, moment="block")):
        assert not transform.response_claims
        none = schedule(transform, with_innovations(ranged(Mono.of(tokens="-1/2")), None), betas=(0.9, 0.99))
        assert schedule(transform, ranged(Mono.of(tokens="-1/2")), betas=(0.9, 0.99)) == none


@pytest.mark.parametrize("memory,betas", [("slow", (0.9, 0.0)), ("hybrid", (0.9, 0.0))])
def test_slow_and_hybrid_memory_cite_the_claims_only_inside_their_window(memory, betas):
    transform = Elementwise(memory_class=memory)
    scale = ranged(Mono.of(tokens="-1/2"))
    result = schedule(transform, scale, betas=betas)
    assert not assumption(result, "iid Gaussian innovations, frozen parameter")
    assert result == schedule(transform, with_innovations(scale, None), betas=betas)
    eps = ranged(Mono.of(tokens="-1/2"), epsilon_response="fixed_dominant")
    assert not assumption(schedule(transform, eps, betas=(0.9, 0.99)), "iid Gaussian innovations, frozen parameter")


def test_a_declared_response_wins_over_the_default_law_and_says_so():
    declared = dict(stationary_mean_response=Mono.of(batch="1/2", tokens="-1/2"), integrated_covariance=Mono())
    scale = TrainingScale(Mono.of(batch="-1/4"), axis_ranges=(("batch", 1, 1), ("tokens", 1, 1)),
                          mean_noise_ratio=0.1, **declared)
    before = schedule(FIXED_ADAM, with_innovations(scale, None))
    after = schedule(FIXED_ADAM, scale)
    assert after.response_source == before.response_source == "stated"
    (stays,) = assumption(after, "Gaussian response not derived")
    assert "declared response" in stays.statement
    assert after.assumes == before.assumes + (stays,)
    assert replace(after, assumes=before.assumes) == before


def test_the_innovation_claims_are_transform_data_of_per_entry_adam_only():
    assert [claim.name for claim in FIXED_ADAM.centring_claims] == ["adam_sde_executed_tie", "adam_sde_centring"]
    assert {"adam_sde_susceptibility", "adam_sde_linear_response", "adam_sde_susceptibility_bounds",
            "adam_sde_integrated_covariance", "adam_sde_cross_covariance", "adam_sde_scale_invariance",
            "adam_sde_var_m_lower", "adam_sde_neg_moment", "adam_sde_linear_response_uniform",
            "adam_sde_ema_linear_response", "adam_sde_ema_neg_moment", "adam_sde_ema_linear_response_efree",
            "adam_sde_ema_integrated_covariance_efree", "adam_sde_limit_column_sums", "adam_sde_limit_classes",
            "adam_sde_limit_decay"} <= {claim.name for claim in FIXED_ADAM.response_claims}
    assert "adam_sde_ema_lambda" not in {claim.name for claim in FIXED_ADAM.response_claims}      # context only
    assert set(FIXED_ADAM.centring_claims) <= set(FIXED_ADAM.response_claims)
    assert FIXED_ADAM.response_scope.window_holds((0.9, 0.99)) and FIXED_ADAM.response_scope.window_holds((0.9, 0.7))
    assert not FIXED_ADAM.response_scope.window_holds((0.9, 0.0))
    for transform in NO_CLAIMS:
        assert (transform.centring_claims, transform.response_claims, transform.response_scope) == ((), (), None), \
            transform
    carried = transform_rule_data(FIXED_ADAM)
    assert (carried.centring_claims, carried.response_scope) == (FIXED_ADAM.centring_claims, FIXED_ADAM.response_scope)


@pytest.mark.parametrize("transform", NO_CLAIMS_FIXED)
@pytest.mark.parametrize("innovations", [None, *Innovations])
def test_innovations_leave_transforms_without_claims_unchanged_and_unstated(transform, innovations):
    scale = ranged(Mono.of(tokens="-1/2"), stationary_response="centred")
    before = schedule(transform, with_innovations(scale, None), betas=(0.9, 0.99))
    assert schedule(transform, with_innovations(scale, innovations), betas=(0.9, 0.99)) == before
    assert schedule(transform, scale, betas=(0.9, 0.99)) == before
    assert before.offset_certificate_status.value != "passed"


@pytest.mark.parametrize("field", ["rho3", "eps_bias"])
def test_innovations_exclude_the_skewed_law_inputs(field):
    with pytest.raises(ValueError, match="symmetric law.*skewed.*innovations=None"):
        TrainingScale(**{field: 0.1})        # the default law is Gaussian
    with pytest.raises(ValueError, match="symmetric law.*skewed.*innovations=None"):
        TrainingScale(innovations="gaussian", **{field: 0.1})
    with pytest.raises(ValueError, match="symmetric law.*skewed.*innovations=None"):
        TrainingScale(innovations="sign_symmetric", **{field: 0.1})
    assert TrainingScale(innovations=None, **{field: 0.1}).innovations is None


def test_innovations_exclude_a_skewed_stationary_response():
    for law in ({}, {"innovations": "sign_symmetric"}):
        with pytest.raises(ValueError, match="symmetric law.*skewed.*innovations=None"):
            TrainingScale(stationary_response="skewed", skew_batch_regime="sqrt_duration", **law)
    assert TrainingScale(innovations=None, stationary_response="skewed",
                         skew_batch_regime="sqrt_duration").innovations is None
    with pytest.raises(ValueError, match="unknown innovations"):
        TrainingScale(innovations="heavy_tailed")


DAMPED = [Elementwise(), Elementwise(power=2), Elementwise(moment="block"), Elementwise(power=2, moment="factored"),
          Kronecker("1/4", "1/4"), Kronecker("1/2", "1/2"), Rotated(True, True), AdEMAMix(), Corrected()]


def _damped_records(transform):
    """The damped quantities' gradient degrees and the power eps enters the step at once it replaces them."""
    data = transform_rule_data(transform)
    damped = {grade for quantity in data.damping for grade in quantity.grades}
    assert not any(grade.first for grade in damped)        # second-moment quantities: their scale is b's
    (power,) = data.output.without(data.damping, MARK).powers_of(MARK)
    return sorted({grade.gradient for grade in damped}), power


def _premise(assumes, name):
    (stated,) = _eps_premises(assumes)
    assert stated.name == name
    return stated.statement


@pytest.mark.parametrize("scale", [ranged(Mono.of(tokens="-1/2")), SIGNAL], ids=["noise", "signal"])
@pytest.mark.parametrize("transform", DAMPED, ids=str)
def test_each_eps_premise_states_the_power_its_schedules_read(transform, scale):
    """Co-scaled eps is b (the root second moment's scale) times its damped quantities' gradient degree, the degree
    its premise states; `FIXED_DOMINANT` holds eps constant and keeps lr * eps^p and the per-step decay, p the power
    the records give eps in the step and its premise states. b moves along batch noise-dominated and along tokens
    mean-dominated."""
    (degree,), power = _damped_records(transform)
    co_scaled = schedule(transform, scale)
    dominant = schedule(transform, replace(scale, epsilon_response="fixed_dominant"))
    assert co_scaled.eps == scale.moments()[1] * degree and dominant.eps == Mono()
    assert dominant.lr == co_scaled.lr + co_scaled.eps * power
    assert dominant.weight_decay_decoupled == co_scaled.weight_decay_decoupled
    statement = _premise(co_scaled.assumes, CO_SCALED_EPS)
    assert f"eps -> {Mono.of(c=degree)} eps" in statement
    # Along duration the kept eps ratio is stated as resting on an assumption about path averages, never as derived.
    assert "Assumed, not derived" in statement and "path averages carry no D power" in statement
    assert f"fixes only lr * {Mono.of(eps=power)} (" in _premise(dominant.assumes, DOMINANT_EPS)


@pytest.mark.parametrize("scale", [ranged(Mono.of(tokens="-1/2")), SIGNAL], ids=["noise", "signal"])
def test_a_shared_eps_states_its_degrees_and_no_rescaling(scale):
    """One eps added to quantities of two gradient degrees (a graft's parts') takes the smaller of their scales; its
    premise names the degrees and claims no rescaling identity, and its dominant premise the records' power."""
    graft = Grafted(Elementwise(), Elementwise(power=2))
    degrees, power = _damped_records(graft)
    assert len(degrees) == 2
    co_scaled = schedule(graft, scale)
    scales = [scale.moments()[1] * degree for degree in degrees]
    assert co_scaled.eps in scales and all(co_scaled.eps.le(other) for other in scales)
    statement = _premise(co_scaled.assumes, CO_SCALED_EPS)
    assert f"gradient degrees {', '.join(map(str, degrees))}: no rescaling" in statement and "g -> c g" not in statement
    dominant = schedule(graft, replace(scale, epsilon_response="fixed_dominant"))
    assert f"fixes only lr * {Mono.of(eps=power)} (" in _premise(dominant.assumes, DOMINANT_EPS)


def test_a_shared_eps_orders_its_quantities_on_the_schedule_domain():
    """Slow Muon grafted on slow Adam: one eps on B^-1 D^1/2 (the first moment's, own eps) and B^-1/2 (sqrt(v)). They
    cross componentwise but B^-1 D^1/2 = B^-1/2 K^1/2 >= B^-1/2 wherever K >= 1, so eps tracks B^-1/2 (`ownLe`)."""
    parts = [schedule(t, WEAK).eps for t in (Orthogonal(memory_class="slow"), Elementwise(memory_class="slow"))]
    assert parts == [Mono.of(batch=-1, tokens="1/2"), Mono.of(batch="-1/2")]
    graft = Grafted(Orthogonal(memory_class="slow"), Elementwise(memory_class="slow"))
    assert schedule(graft, WEAK).eps == Mono.of(batch="-1/2")


def test_a_clip_binds_by_its_step_rms_on_the_schedule_domain():
    """A step RMS B^1/2 D^-1/2 = K^-1/2 falls wherever K >= 1, though it grows along batch at fixed tokens: the clip
    cannot bind, so the clipped step keeps its inner rules under its premise (`clipBinds`)."""
    h = Mono.of(batch=1, tokens=-1)
    scale = TrainingScale(Mono.of(batch="1/2", tokens="-1/2"), Mono(), axis_ranges=(("batch", 1, 1), ("tokens", 1, 1)),
                          mean_noise_ratio=4, stationary_mean_response=Mono(), integrated_covariance=-h)
    inner, clipped = (schedule(t, scale) for t in (Identity(memory_class="fixed"),
                                                   Clipped(Identity(memory_class="fixed"))))
    assert inner.update - inner.lr == Mono.of(batch="1/2", tokens="-1/2")
    assert (clipped.lr, clipped.update) == (inner.lr, inner.update)


def _eps_premises(assumes):
    return [a for a in assumes if a.name in (CO_SCALED_EPS, DOMINANT_EPS)]


@pytest.mark.parametrize("memory", ["slow", "hybrid", "fixed"])
def test_an_emitted_eps_states_its_response(memory):
    """A damped eps factor carries its response's premise, the same whether the user declares it or not."""
    adam = Elementwise(memory_class=memory)
    data = transform_rule_data(adam)
    scale = ranged(Mono.of(tokens="-1/2"))
    for declared, dominant in ((None, False), ("co_scaled", False), ("fixed_dominant", True)):
        stated = _eps_premises(schedule(adam, replace(scale, epsilon_response=declared)).assumes)
        assert stated == [eps_premise(data, dominant)]
        assert stated[0].name == (DOMINANT_EPS if dominant else CO_SCALED_EPS)


@pytest.mark.parametrize("transform,scale", [
    (LION.transform, ranged(Mono.of(tokens="-1/2"))), (Identity(), ranged(Mono.of(tokens="-1/2"))),
    (Elementwise(), ranged(Mono.of(tokens="-1/2"), epsilon_response="undetermined")),
    (Elementwise(), ranged(Mono())),        # off the family: eps refused
])
def test_no_eps_premise_without_an_emitted_eps(transform, scale):
    result = schedule(transform, scale)
    assert not is_mono(result.eps)
    assert not _eps_premises(result.assumes)


@pytest.mark.parametrize("response,dominant", [(None, False), ("co_scaled", False), ("fixed_dominant", True)])
def test_the_shipped_rules_carry_the_eps_premise(response, dominant):
    training = replace(WEAK, epsilon_response=response)
    expected = [eps_premise(transform_rule_data(ADAM.transform), dominant)]
    for optimizer, premises in ((ADAM, expected), (LION, [])):
        derivation = derive_for(mlp(), optimizer)
        for rule in parameterize(derivation, optimizer, training=training).values():
            assert _eps_premises(rule.assumes) == premises, optimizer


@pytest.mark.parametrize("field", ["rho3", "eps_bias"])
def test_offset_certificate_inputs_are_nonnegative(field):
    with pytest.raises(ValueError, match=field + " must be nonnegative"):
        TrainingScale(**{field: -1})
    TrainingScale(innovations=None, **{field: 0})


@pytest.mark.parametrize("damping", [Grade(first=1), Grade(second=1)], ids=str)
def test_damping_grade_uses_declared_filter_moment_scales(damping):
    scale = ranged(Mono.of(tokens="-1/2"))
    a, b, _, error = scale.moments()
    assert error is None and a != b
    damped = State("d", damping)
    records = dict(output=MOMENTUM / damped, damping=(damped,))     # m over the damped quantity
    slow = schedule(transform_rule_data(Elementwise(), memory_class=MemoryClass.SLOW, **records), scale)
    fixed = schedule(transform_rule_data(Elementwise(), memory_class=MemoryClass.FIXED, **records), scale)
    assert slow.eps == (a if damping.first else b)
    assert fixed.eps == b


def test_forgetting_condition_all_memory_classes():
    result = schedule(Identity(), TrainingScale(axis_ranges=(("batch", 1, 2), ("tokens", 1, 2)), regime_change=True))
    assert FORGETTING_CONDITION in result.assumes


def test_parameterize_passes_transform_data():
    optimizer = Chain(Elementwise(memory_class=MemoryClass.HYBRID))
    rule = parameterize(derive_for(mlp(biases=False), optimizer), optimizer, training=ranged())["W_h1"]
    assert rule.one_minus_beta1 == Mono()
    assert rule.one_minus_beta2 == Mono.of(batch=1, tokens=-1)


@pytest.mark.parametrize("training", [ranged, lambda: TrainingScale.noise_dominated(duration_exponent=None)])
@pytest.mark.parametrize("inner", [ADAM, LION, Chain(Elementwise(damped=False), "sign"), MUON])
def test_parameterize_passes_normalised_sphere_rule_data(inner, training):
    """The engine derives fixed memory for a normalised sphere step: no beta clock moves, also under the execution
    convention (`TrainingScale.noise_dominated`)."""
    optimizer = Sphere(inner)
    rule = parameterize(derive_for(mlp(biases=False), optimizer), optimizer, training=training())["W_h1"]
    assert rule.memory_class == "fixed"
    assert rule.one_minus_beta1 == Mono()
    assert rule.one_minus_beta2 == Mono()
    assert rule.response_source == "underived"


def test_a_declared_scaling_clock_under_a_normalising_manifold_is_refused_for_the_manifold():
    """A normalised step runs fixed memory (`Assignment.memory_class_for`); a clock pair declared for slow memory is
    refused naming that cause, not as a contradiction with a memory class the user never chose. The refusal needs no
    training scale: `rule_data_for` and the contract (recorded as a refusal) read it too."""
    optimizer = Sphere(Chain(Elementwise(), memory_clocks=MemoryClocks(DRIFT, DRIFT)))
    graph = mlp(biases=False)
    param, geometry = graph.params["W_h1"], param_geometry(graph)["W_h1"]
    cause = "manifold normalises the step.*normalisation fixes the memory \\(fixed\\)"
    with pytest.raises(ValueError, match=cause):
        parameterize(derive_for(graph, optimizer), optimizer, training=ranged())
    with pytest.raises(ValueError, match=cause):
        optimizer.rule_data_for(param, geometry)
    recorded = [i for i in update_contract(optimizer, param, geometry).update if i.startswith("memory clocks")]
    assert len(recorded) == 1
    assert "refused (ValueError" in recorded[0] and "normalisation fixes the memory" in recorded[0]
    fixed = Sphere(Chain(Elementwise(), memory_clocks=MemoryClocks(Mono(), Mono())))
    assert parameterize(derive_for(graph, fixed), fixed, training=ranged())["W_h1"].memory_class == "fixed"


def test_innovations_do_not_reach_a_sphere_normalised_step():
    optimizer = Sphere(ADAM)
    derivation = derive_for(mlp(biases=False), optimizer)
    training = [ranged(stationary_response="centred", innovations=law) for law in (None, "gaussian")]
    rules = [parameterize(derivation, optimizer, training=scale)["W_h1"] for scale in training]
    assert rules[0].offset_certificate_status.value == rules[1].offset_certificate_status.value == "unchecked"
    assert rules[0].assumes == rules[1].assumes
    assert rules[0].response_source == rules[1].response_source == "stated"


def test_memory_classes_set_the_beta_clocks_at_the_execution_scale():
    h = Mono.of(batch=1, tokens=-1)
    clocks = [(rule.one_minus_beta1, rule.one_minus_beta2)
              for rule in (schedule(Elementwise(memory_class=memory), WEAK, betas=(0.9, 0.99))
                           for memory in ("slow", "hybrid", "fixed"))]
    assert clocks == [(h, h), (Mono(), h), (Mono(), Mono())]


def test_fixed_memory_ignores_unused_first_moment_crossing():
    scale = TrainingScale(
        Mono.of(batch="-1/4"), Mono(),
        axis_ranges=(("batch", 1 / 16, 16), ("tokens", 1, 1)),
        mean_noise_ratio=0.1,
        stationary_mean_response=Mono.of(batch="1/2", tokens="-1/2"),
        integrated_covariance=Mono(),
    )
    result = schedule(Identity(memory_class="fixed"), scale)
    assert not isinstance(result.lr, Undetermined)
    assert result.lr == Mono.of(batch="1/2", tokens="-1/2")


MEAN = TrainingScale(Mono(), axis_ranges=(("batch", 1, 1), ("tokens", 1, 1)), mean_noise_ratio=4)    # a = b = A = 0
HALF = Mono.of(batch="1/2", tokens="-1/2")
DRIFT = Mono.of(batch=1, tokens=-1)


@pytest.mark.parametrize("transform, scale, lr, update", [
    # slow Adam (p = (1, -1)): lr = h - (a - b) = B/2 - D/2; the slow first moment's RMS is a, so update = lr + a - b
    (Elementwise(), WEAK, HALF, DRIFT),
    # slow SGD (p = (1, 0)): heavy ball keeps the uncorrected sum of its filter, gain 1/(1 - beta) = D/B, so its first
    # moment is a + D - B and lr = h - (a + D - B) = B^2 D^-3/2; update = lr + a + D - B = h
    (Identity(), WEAK, Mono.of(batch=2, tokens="-3/2"), DRIFT),
    # hybrid Adam: the drift reads a (lr = h - (a - b)) but its fixed first moment's RMS is b: update = lr + b - b,
    # where drift and noise exponents differ the step RMS is not the mean response
    (Elementwise(memory_class="hybrid"), WEAK, HALF, HALF),
    # mean-dominated on the family (A / sigma_step = 100 (B/D)^1/2 >= 3.1 over SIGNAL's range): a = b = A = -D/2,
    # so lr = h - (a - b) = h; slow Adam's first moment is A (its filtered noise has A's exponent), hybrid's is A over
    # sigma_step: update = lr + a - b = h
    (Elementwise(memory_class="hybrid"), SIGNAL, DRIFT, DRIFT),
    (Elementwise(), SIGNAL, DRIFT, DRIFT),
    # fixed Adam, centred: lr = h - (A - b) = B/2 - D/2; both states at b: update = lr
    (Elementwise(memory_class="fixed"), TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=WEAK.axis_ranges,
                                                      mean_noise_ratio=0.5, stationary_response="centred",
                                                      duration_exponent=MATCHED),
     HALF, HALF),
])
def test_step_rms_hand_derived(transform, scale, lr, update):
    exps = schedule(transform, scale)
    assert (exps.lr, exps.update) == (lr, update)


def test_step_rms_undetermined():
    # MEAN is off the iso-horizon family: lr and step both undetermined, with the same reason
    exps = schedule(Elementwise(memory_class="fixed"), MEAN)
    assert isinstance(exps.update, Undetermined) and exps.update == exps.lr
    # the bias-corrected first moment averages max(1 - beta, 1/steps): a first clock (B/D)^2, slower than the run,
    # still averages only the run's D/B steps, so its noise is -B/2 + (B - D)/2 = -D/2 (as the default clock B/D)
    declared = dict(stationary_mean_response=HALF, integrated_covariance=Mono())
    slow = transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(DRIFT * 2, DRIFT))
    slow_scale = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=WEAK.axis_ranges, mean_noise_ratio=0.5, **declared)
    exps = schedule(slow, slow_scale)
    assert (exps.lr, exps.update) == (HALF, DRIFT)
    assert FILTERED_RMS in exps.assumes        # the step RMS rests on its stated model where it is derived
    # a clock (B/D)^(1/2), faster than the run: noise -B/2 + (B - D)/4 = -B/4 - D/4, above the mean D^-1/2 at the
    # base, so step = lr - B/4 - D/4 + B/2
    fast = transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(DRIFT / 2, DRIFT))
    assert schedule(fast, slow_scale).update == Mono.of(batch="3/4", tokens="-3/4")
    # 1/sqrt(D) crosses 1/steps at B = steps: there is no uniform order for the normalising sum.
    other = transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(Mono.of(tokens="-1/2"), DRIFT))
    exps = schedule(other, slow_scale)
    reason = ("transform adam: step-scale filter: sum over the run: orders D^(-1/2) and B D^-1 cross at batch K^1 "
              "(K = steps)")
    assert exps.lr == exps.update == Undetermined(reason)
    assert FILTERED_RMS not in exps.assumes


def test_mean_dominated_fixed_memory_matches_jointly_where_the_noise_response_is_nonzero():
    """`CENTRED_RESPONSE_LAW` at the mean state (claim sde_fixed_integrated_covariance): Gamma = 2 (u - A + s) - v, so
    2 m - Gamma = 2 (A - s) = h on the family and fixed memory takes the drift rule's lr with a joint match. A total
    grade p_a + p_b != 0 gives the nonzero noise response (Euler), a dominant eps's linear readout included; at grade
    0 a positive co-scaled eps or a readout across entries does, stated."""
    drift = schedule(Elementwise(memory_class="hybrid"), SIGNAL).lr
    centred = replace(SIGNAL, stationary_response="centred")
    linear = schedule(Identity(memory_class="fixed"), SIGNAL)
    cases = ((schedule(FIXED_ADAM, SIGNAL), drift, True),
             (schedule(SignOrthogonal(memory_class="fixed"), centred), drift, True),
             (linear, drift - SIGNAL.mean_gradient, False),       # a linear step's mean response is A
             (schedule(FIXED_ADAM, replace(SIGNAL, epsilon_response=EpsilonResponse.FIXED_DOMINANT)), linear.lr, False))
    for fixed, lr, stated in cases:
        assert fixed.lr == lr
        # joint: diffusion = lr + Gamma / 2 with Gamma = 2 m - h and lr = h - m, so h / 2 whatever m is
        assert fixed.step_diffusion == drift / 2
        assert COVARIANCE_BOUND not in fixed.assumes
        assert (MEAN_STATE_NOISE_RESPONSE in fixed.assumes) == stated


def test_mean_dominated_fixed_memory_matches_only_the_drift_where_the_noise_response_vanishes():
    """An entrywise readout of total grade 0 with no eps (zero-eps Adam, sign) has chi = 0 (Euler): the covariance law
    is only an upper bound, so the lr matches the drift alone, under the stated bound, and no diffusion is issued."""
    joint = schedule(FIXED_ADAM, SIGNAL)
    for transform, extra in ((FIXED_ADAM, dict(eps=0.0)),
                             (Elementwise(damped=False, memory_class="fixed"), {})):
        scale = replace(SIGNAL, stationary_response=None if transform.centred_response else "centred")
        bound = schedule(transform, scale, **extra)
        assert bound.lr == joint.lr
        assert COVARIANCE_BOUND in bound.assumes and MEAN_STATE_NOISE_RESPONSE not in bound.assumes
        assert bound.step_diffusion == Undetermined(sde._REASONS["bounded"])
        assert STEP_DIFFUSION_RESPONSE not in bound.assumes


def test_a_refused_mean_state_schedule_states_neither_covariance_premise():
    refused = (schedule(Elementwise(damped=False, memory_class="fixed"), SIGNAL),        # response not stated centred
               schedule(FIXED_ADAM, replace(SIGNAL, duration_exponent=MATCHED)))        # no joint power to assert
    for result in refused:
        assert isinstance(result.lr, Undetermined)
        assert COVARIANCE_BOUND not in result.assumes and MEAN_STATE_NOISE_RESPONSE not in result.assumes


def test_the_mean_state_checks_the_readout_filters_sum():
    """The mean passes the readout's first-moment filter at the mean state as on the weak force: a sum that may cancel
    is refused there too, whatever the step-scale filter."""
    def readout(coefficients):
        with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):
            class Constructed(Elementwise):
                def momentum_filter(self, betas):
                    return Filter.geometric(*coefficients, betas[0])

                def step_scale_filter(self, betas):
                    return Filter.geometric(1.0, 1 - betas[0], betas[0])
        return Constructed(memory_class="fixed")
    assert schedule(readout((1.0, 0.1)), SIGNAL).lr == schedule(FIXED_ADAM, SIGNAL).lr
    cancelling = schedule(readout((-0.9, 0.1)), SIGNAL).lr      # h_0 = -0.9 against 0.1 beta / (1 - beta) = 0.9
    assert isinstance(cancelling, Undetermined) and "readout filter" in cancelling.reason


def _geometric(transform) -> bool:
    filt = transform.momentum_filter((0.9, 0.99))
    return len(filt.taps) == len(filt.tails) == 1


# every executed transform whose step scales with one geometric first-moment filter,
# plus grafts, whose scale is the norm's (a mixture's flag is its inner's)
SCALED = [t for t in executed_transforms() if t.output.grade.first and _geometric(t)] + [
    Grafted(Elementwise(), Elementwise()), Grafted(Identity(), Elementwise())]


@pytest.mark.parametrize("transform", SCALED, ids=str)
def test_bias_corrected_flag_matches_execution(transform):
    # on a constant gradient a bias-corrected first moment equals it whatever beta1; an uncorrected geometric filter
    # carries its partial sum, which depends on beta1
    outputs = []
    for beta1 in (0.5, 0.9):
        state, g = {}, torch.ones(6, 4, dtype=torch.float64)
        for t in range(1, 4):
            out = transform.execute(g, state, t, (beta1, 0.99), 1e-12, weight=torch.ones_like(g))
        outputs.append(out)
    assert torch.allclose(outputs[0], outputs[1]) == transform.bias_corrected


def test_hybrid_memory_without_a_second_moment_is_refused_by_one_check():
    """The constructors and `schedule` (a wrapper imposing hybrid memory on a transform with none) refuse with the same
    text, from `calculus.checked_memory_class`."""
    with pytest.raises(ValueError) as built:
        Identity(memory_class="hybrid")
    data = dataclasses.replace(transform_rule_data(Identity()), memory_class=MemoryClass.HYBRID)
    with pytest.raises(ValueError) as scheduled:
        schedule(data, WEAK)
    expected = "transform sgd cannot use hybrid memory: it has no running second moment"
    assert str(built.value) == str(scheduled.value) == expected


@pytest.mark.parametrize("build, keeps_second_moment", [
    (lambda memory: Identity(memory_class=memory), False),
    (lambda memory: Orthogonal(memory_class=memory), False),
    (lambda memory: Elementwise(damped=False, memory_class=memory), False),
    (lambda memory: Elementwise(memory_class=memory), True),
    (lambda memory: Kronecker(memory_class=memory), True),
    (lambda memory: Rotated(memory_class=memory), True)], ids=["identity", "orthogonal", "sign", "adam", "kronecker",
                                                               "rotated"])
def test_each_constructor_admits_hybrid_memory_iff_it_keeps_a_second_moment(build, keeps_second_moment):
    if keeps_second_moment:
        assert build("hybrid").memory_class is MemoryClass.HYBRID
    else:
        with pytest.raises(ValueError, match="cannot use hybrid memory"):
            build("hybrid")
    with pytest.raises(ValueError, match="unknown memory class 'bogus'"):
        build("bogus")


def _sgd_filtered(coefficients):
    """SGD whose declared first-moment filter is h_0 = a, h_j = c beta1^j, (a, c) = coefficients(beta1). Defined
    against a copy of the transform registry: a test's local subclass is not one of the calculus's transforms."""
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):
        class Constructed(Identity):
            def step_scale_filter(self, betas):
                return Filter.geometric(*coefficients(betas[0]), betas[0])
    return Constructed()


def test_a_constructed_filter_leaves_the_transform_registry_as_it_was():
    before = list(calculus._TRANSFORMS)
    _sgd_filtered(lambda beta: (1.0, 1 - beta))
    assert calculus._TRANSFORMS == before


@pytest.mark.parametrize("form, lasting", [(Momentum.HEAVY_BALL, True), (Momentum.NESTEROV, True),
                                           (Momentum.EMA, False), (Momentum.NESTEROV_EMA, False)], ids=str)
def test_shipped_momentum_forms_have_a_partial_sum_gain(form, lasting):
    # on the slow clock B/D the partial sum is min(k, 1/(1 - beta1)) = D/B, times c: Theta(1) or Theta(1 - beta1)
    filtered = _sgd_filtered(lambda beta: (form.filter(beta).taps[0], form.filter(beta).tails[0][0]))
    assert schedule(filtered, WEAK).gain == (-DRIFT if lasting else Mono())


@pytest.mark.parametrize("coefficients, gain", [
    # h_0 = a, h_j = c beta^j on the clock B/D: the gain is the least of a's order and c's minus the run's K steps
    (lambda beta: (1.0, (1 - beta) ** 2), Mono()),          # a = 1 leads c K = (B/D)^1
    (lambda beta: ((1 - beta) ** 2, (1 - beta) ** 2), DRIFT),   # c K = B/D leads a = (B/D)^2
    (lambda beta: (-1.0, 1.0), -DRIFT),                     # c K = D/B leads the negative tap
    (lambda beta: (0.0, 1.0), -DRIFT),                      # no head tap
], ids=["mixed", "squared", "negative", "zero"])
def test_a_filters_gain_is_read_from_its_exact_leading_parts(coefficients, gain):
    assert schedule(_sgd_filtered(coefficients), WEAK).gain == gain


def test_a_gain_whose_leading_parts_may_cancel_is_refused():
    # h_0 = -1 against c K = beta / (1 - beta) (1 - beta) = Theta(1): the sum -(1 - beta) cancels at leading order
    gain = schedule(_sgd_filtered(lambda beta: (-1.0, 1 - beta)), WEAK).gain
    assert isinstance(gain, Undetermined) and "may cancel" in gain.reason
    assert isinstance(schedule(_sgd_filtered(lambda beta: (-1.0, 1 - beta)), WEAK).lr, Undetermined)


def test_a_gain_whose_sign_the_base_betas_set_is_read_at_the_given_betas():
    """h_0 = 1, h_j = c beta1^j with c = (beta2 - beta1) / (1 - beta1), order 0 on equal clocks: c K = D/B leads, its
    sign set by the base betas, so the gain is read at given betas and refused
    without them."""
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):
        class Constructed(Identity):
            def step_scale_filter(self, betas):
                return Filter.geometric(1.0, (betas[1] - betas[0]) / (1 - betas[0]), betas[0])
    data = transform_rule_data(Constructed())
    bound = schedule(data, WEAK, betas=[0.9, 0.99])
    assert bound.gain == -DRIFT
    (decision,) = bound.decided
    assert decision.reason == f"filter read at base betas ({Fraction(0.9)}, {Fraction(0.99)})"
    assert schedule(Identity(), WEAK, betas=[0.9, 0.99]).decided == ()
    gain = schedule(data, WEAK, betas=(0.99, 0.9)).gain
    assert isinstance(gain, Undetermined) and "not positive" in gain.reason
    assert schedule(data, WEAK).gain == Undetermined(
        f"transform sgd: step-scale filter: terms of the sum at order {-DRIFT} may cancel")


POINTS = ((16, 2048), (64, 2048), (16, 8192), (64, 32768))      # B, D: k = D/B from 32 to 512 steps


FIXED_CENTRED = {"stationary_response": "centred", "duration_exponent": MATCHED}
ASSERTED = {"duration_exponent": MATCHED}
DECLARED = dict(stationary_mean_response=HALF, integrated_covariance=Mono())


@pytest.mark.parametrize("data, extra, power, mean", [
    (Elementwise(memory_class="fixed"), FIXED_CENTRED, 0, 0.01),
    (Elementwise(memory_class="hybrid"), {}, 0, 100.0),       # the mean branch (fixed first clock): output 0
    (transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(DRIFT / 2, DRIFT)), DECLARED, Fraction(1, 2), 0.01),
    (Elementwise(), ASSERTED, 1, 0.01),
    (transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(DRIFT * 2, DRIFT)), DECLARED, 2, 0.01),
    (Identity(), ASSERTED, 1, 0.01),    # heavy ball: the filter's partial sum, output B^-1 D^1/2
], ids=["adam_fixed", "adam_hybrid_mean", "adam_faster", "adam_slow", "adam_slower", "heavy_ball_slow"])
def test_first_moment_step_rms_executed(data, extra, power, mean, one_thread):
    # the shipped `execute` of the transform, run for the k = D/B steps of each (B, D) on gradients of mean `mean` D^-1/2 plus
    # noise of variance 1/B, first clock 1 - beta1 = (B/D)^power (0.1 when fixed). Its last step over lr is the
    # transform output, whose exponent is update - lr. Tolerance: the finite-k biases, all in one direction (the factor
    # (1 + beta^k)/(1 - beta^k) moves the RMS by about 3.5% between k = 32 and 512 at beta = 0.9, 1/(1 + beta) by at
    # most 4%, v's spread sqrt(2/k) biases 1/sqrt(v) by about (3/4)/k <= 2.5%), plus the sampling band of a ratio of two
    # RMS over N coordinates (a Gaussian second moment's, halved, at most: each RMS is read to sqrt(2/N)/2 relative).
    # Adam's beta2 is 1 - 1e-6, not the declared clock: any beta2 with k (1 - beta2) <= 1 keeps v at the mean of g^2,
    # the scale b
    exps = schedule(data, TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=WEAK.axis_ranges, mean_noise_ratio=mean,
                                        **extra))
    output = exps.update - exps.lr
    gen = torch.Generator().manual_seed(7)
    coordinates, rms = 40_000, []
    for batch, tokens in POINTS:
        transform = data.transform if isinstance(data, TransformRuleData) else data
        betas, state = (0.9 if power == 0 else 1 - (batch / tokens) ** float(power), 1 - 1e-6), {}
        for t in range(1, tokens // batch + 1):
            g = mean / tokens ** 0.5 + torch.randn(coordinates, generator=gen, dtype=torch.float64) / batch ** 0.5
            out = transform.execute(g, state, t, betas, 1e-12)
        rms.append(out.square().mean().sqrt().item())
    bias = 0.035 + 0.04 + 0.025
    sampling = math.sqrt(2) * bands.second_moment_rel(coordinates, 3, tests=len(POINTS) - 1) / 2
    for (batch, tokens), measured in zip(POINTS[1:], rms[1:]):
        predicted = output.value({"batch": batch / POINTS[0][0], "tokens": tokens / POINTS[0][1]})
        assert measured / rms[0] == pytest.approx(predicted, rel=bias + sampling), (batch, tokens)


def _heavy_ball_run(batch, tokens, init, base_weight_decay=None, ungained=False):
    """The final weights of a W_h1 (20000 entries, all ``init``) after the k = D/B steps of shipped SGD
    (`EngineOptimizer` on `param_groups` of the rendered rule, base lr 0.01 and betas (0.9, 0.99) at B, D = 16, 2048),
    on gradients of mean 0.5 D^-1/2 plus noise of variance 1/B, and its param group. ``ungained``: decay without heavy
    ball's gain (the earlier wd D^-1/2), the rendered wd times the rendered 1 - beta1 ratio."""
    graph = mlp(biases=False)
    rule = parameterize(derive_for(graph, SGD), SGD, training=WEAK)["W_h1"]
    ratios = {"width": 1, "batch": batch / 16, "tokens": tokens / 2048}
    weight = torch.nn.Parameter(torch.full((100, 200), init, dtype=torch.float64))
    groups = param_groups({"W_h1": weight}, {"W_h1": rule}, ratios, 0.01, optimizer=SGD, graph=graph,
                          base_betas=(0.9, 0.99), base_weight_decay=base_weight_decay)
    if ungained:
        groups[0]["weight_decay"] *= rule.one_minus_beta1.value(ratios)
    optimizer, gen = EngineOptimizer(groups, momentum=None), torch.Generator().manual_seed(0)
    for _ in range(tokens // batch):
        weight.grad = 0.5 / tokens ** 0.5 + torch.randn(weight.shape, generator=gen, dtype=torch.float64) / batch ** 0.5
        optimizer.step()
    return weight.detach(), groups[0]


@pytest.mark.parametrize("batch, tokens", [(64, 2048), (16, 8192), (16, 32768)])
def test_heavy_ball_displacement_is_iso_horizon(batch, tokens, one_thread):
    # shipped SGD at the engine's rendered lr and beta1 (`_heavy_ball_run`) moves the weights by O(1) over the run, as
    # at the base: its lr absorbs the gain 1/(1 - beta1). Tolerance 10%: beta1^k = (1 - 0.1 B/D)^(D/B) is e^-0.1 up to
    # O(B/D), and 20000 coordinates give about 0.7% per run
    def displacement(b, d):
        return _heavy_ball_run(b, d, 0.0)[0].square().mean().sqrt().item()

    assert displacement(batch, tokens) / displacement(16, 2048) == pytest.approx(1.0, rel=0.1)


def _relaxed_mean(weight, group, batch, tokens):
    """The final mean of weights started at 1 under k steps of decay lr wd and steady heavy-ball drift lr g / (1 -
    beta1), g = 0.5 D^-1/2, and its error bound: the momentum's warm-up leaves the drift short by at most
    lr g beta1 / (1 - beta1)^2, plus three standard errors of the mean."""
    lr, decay, beta1 = group["lr"], group["weight_decay"], group["betas"][0]
    keep, drift = (1 - lr * decay) ** (tokens // batch), 0.5 / tokens ** 0.5
    equilibrium = -drift / ((1 - beta1) * decay)
    bound = lr * drift * beta1 / (1 - beta1) ** 2 + 3 * weight.std().item() / weight.numel() ** 0.5
    return equilibrium + (1 - equilibrium) * keep, bound


@pytest.mark.parametrize("batch, tokens", [(64, 2048), (16, 8192)])
def test_heavy_ball_decay_equilibrium_is_iso_horizon(batch, tokens, one_thread):
    """With decoupled decay at base 0.8 (lr wd k = 1.024 at the base), weights started at 1 relax as
    (1 - lr wd)^k toward the equilibrium -m / wd of the drift's first moment m = g / (1 - beta1) (`_relaxed_mean`).
    Under the rendered wd (heavy ball's gain carried) lr wd k and m / wd are the base's, so the final mean weight is the
    base's within 5% (the discrete (1 - lr wd)^k and beta1^k differ from their continuous limits by O(B/D) = 1/32).
    Without the gain (the earlier wd D^-1/2) the run follows the same relaxation at lr wd k moved by B/D, so it misses
    the base for the predicted reason."""
    runs = {}
    for b, d, without in ((16, 2048, False), (batch, tokens, False), (batch, tokens, True)):
        weight, group = _heavy_ball_run(b, d, 1.0, 0.8, without)
        predicted, bound = _relaxed_mean(weight, group, b, d)
        assert weight.mean().item() == pytest.approx(predicted, abs=bound), (b, d, without)
        runs[b, d, without] = weight.mean().item()
    assert runs[batch, tokens, False] / runs[16, 2048, False] == pytest.approx(1.0, rel=0.05)
    assert runs[batch, tokens, True] / runs[16, 2048, False] != pytest.approx(1.0, rel=0.05)


FAMILY_TRANSFORMS = [Identity(), Elementwise(), Elementwise(memory_class="hybrid"),
                     Elementwise(damped=False, memory_class="slow")]


def _family_mean(scale: TrainingScale) -> Mono:
    """The mean gradient of the iso-horizon family, restated independently of the engine: drift K A and diffusion
    K sigma^2 / B both Theta(1), so A scales as the step noise sigma B^-1/2 times K^-1/2 = (B/D)^1/2."""
    B, D = Mono.of(batch=1), Mono.of(tokens=1)
    return scale.token_noise + B * Fraction(-1, 2) + (B - D) * Fraction(1, 2)


def test_dominance_reads_the_ratio_at_the_own_batch_constant_included():
    """A/sigma_step = 1.5 (c B E)^1/2 over B in [1, 16]: above 1 at c = 1, crossing 1 at the expert's c = 1/4."""
    scale = TrainingScale(Mono(), axis_ranges=(("batch", 1, 16), ("tokens", 1, 1), ("experts", 1, 1)),
                          mean_noise_ratio=1.5, stationary_mean_response=Mono(),
                          integrated_covariance=Mono.of(batch=1, tokens=-1))
    whole, quarter = (schedule(Identity(), scale, exposure=Exposure(Mono.of(experts=-1), c)).lr
                      for c in (Fraction(1), Fraction(1, 4)))
    assert "cross inside the stated axis ranges" not in whole.reason
    assert quarter == Undetermined("root second moment b: A and noise cross inside the stated axis ranges")


def test_dominance_reads_the_constant_at_the_raw_power_of_data():
    """Exposure B^-1/2 c: own batch c B^1/2, so A/sigma_step = 1.5 (c B^1/2)^1/2 = 1.5 c^1/2 B^1/4 over B in [1, 16]:
    0.75 to 1.5 at c = 1/4 (crossing), not the shifted monomial's c^1/4 (1.06 to 2.12)."""
    scale = TrainingScale(Mono(), axis_ranges=(("batch", 1, 16), ("tokens", 1, 1)), mean_noise_ratio=1.5)
    exposure = Exposure(Mono.of(batch="-1/2"), Fraction(1, 4))
    assert scale.moments(exposure, require_first=False)[3] == ("root second moment b: A and noise cross inside the "
                                                               "stated axis ranges")
    assert scale.moments(replace(exposure, constant=Fraction(1)), require_first=False)[3] is None


@pytest.mark.parametrize("transform", FAMILY_TRANSFORMS, ids=str)
def test_a_fixed_force_has_no_iso_horizon_family_on_every_memory_class(transform):
    """Fuzzer A3: at a fixed mean force A the SGD optimum is eta* ~ A Delta / (K A^2 + sigma^2 / B), which is no
    horizon-matched monomial; slow and hybrid memory returned one (K^-1/2, B^1/2 for SGD) instead of refusing."""
    fixed = ranged()
    assert fixed.mean_gradient != _family_mean(fixed)
    result = schedule(transform, fixed)
    assert result.lr == Undetermined(NO_ISO_HORIZON_FAMILY)
    family = TrainingScale(_family_mean(fixed), axis_ranges=fixed.axis_ranges, mean_noise_ratio=0.5,
                           duration_exponent=MATCHED)
    assert not isinstance(schedule(transform, family).lr, Undetermined)


DISPLACEMENT = Mono.of(tokens="-1/2")       # below the init's scale on every ray: a nonzero init's decay is determined
EXPERT_POINTS = ({"batch": 16, "tokens": 4096, "experts": 4}, {"batch": 64, "tokens": 2048, "experts": 2})


def _at_expert_data(mono: Mono, point: dict) -> float:
    """``mono`` evaluated where the expert's data is: its batch and tokens times its exposure e = experts^-1."""
    e = 1 / point["experts"]
    return mono.value({"batch": point["batch"] * e, "tokens": point["tokens"] * e})


def _displaced(transform, displacement=DISPLACEMENT, zero_init=False):
    """(Delta = 1 schedule, displaced schedule) for an expert's parameter under the weak force."""
    unit_scale = TrainingScale.noise_dominated("experts", duration_exponent=MATCHED)
    return tuple(schedule(transform, replace(unit_scale, displacement=delta), exposure=EXPERT_EXPOSURE,
                          zero_init=zero_init) for delta in (Mono(), displacement))


@pytest.mark.parametrize("transform", [*FAMILY_TRANSFORMS, Elementwise(memory_class="fixed"), LION.transform], ids=str)
def test_a_displacement_scales_lr_and_keeps_the_family_clocks_and_eps(transform):
    """Fuzzer A5: measured in units of Delta, the drift lr K m / Delta and diffusion lr^2 K Gamma / Delta^2 are the
    Theta(1)-displacement run's at lr times Delta, with Delta the displacement at the expert's own data: so lr, the step
    and its diffusion move by that factor, and the betas and eps do not move."""
    unit, moved = _displaced(transform)
    assert isinstance(unit.lr, Mono)
    for point in EXPERT_POINTS:
        factor = _at_expert_data(DISPLACEMENT, point)
        for field in ("lr", "update", "step_diffusion"):      # slow sign's step diffusion is undetermined either way
            before, after = getattr(unit, field), getattr(moved, field)
            if isinstance(before, Mono):
                assert after.value(point) == pytest.approx(before.value(point) * factor), field
            else:
                assert after == before, field
    for field in ("eps", "one_minus_beta1", "one_minus_beta2", "steps"):
        assert getattr(moved, field) == getattr(unit, field), field
    assert set(moved.assumes) == set(unit.assumes) | {DISPLACEMENT_READING}


def test_decay_at_an_expert_reads_the_displacement_on_its_own_data():
    """At the expert's data Delta = (D E)^-1/2 = (B E)^-1/2 K^-1/2 <= 1 on the domain (B E, K >= 1), so the trained
    size is the init's: per-step decay H Delta, wd = H Delta / lr (`ownLe`)."""
    _, moved = _displaced(Identity(), zero_init=False)
    assert moved.weight_decay_decoupled == Mono.of(batch=1, tokens="-3/2", experts="1/2")
    assert moved.weight_decay == Mono.of(batch=-1, tokens="1/2")
    assert OWN_BATCH in moved.assumes       # the order reads B E >= 1


def test_decay_under_a_displacement_needs_the_init_and_orders_on_its_domain():
    no_init = schedule(Identity(), replace(WEAK, displacement=DISPLACEMENT))
    assert isinstance(no_init.lr, Mono) and isinstance(no_init.weight_decay, Undetermined)
    assert "whether the parameter starts at zero" in no_init.weight_decay_decoupled.reason
    below = schedule(Identity(), replace(WEAK, displacement=Mono.of(batch="1/4", tokens="-1/2")), zero_init=False)
    assert (below.weight_decay_decoupled, below.weight_decay) == (Mono.of(batch="5/4", tokens="-3/2"),
                                                                  Mono.of(batch=-1, tokens="1/2"))   # B^-1/4 K^-1/2
    crossing = schedule(Identity(), replace(WEAK, displacement=Mono.of(batch=-1, tokens="1/2")), zero_init=False)
    assert "cross" in crossing.weight_decay.reason      # B^-1/2 K^1/2
    unit = WEAK       # at Delta = 1 the init is not read
    assert schedule(Identity(), unit).weight_decay == schedule(Identity(), unit, zero_init=False).weight_decay


def test_parameterize_reads_each_parameters_init_for_its_decay():
    """A nonzero-init weight and a zero-init bias under one displacement: s = 1 and s = Delta."""
    d = derive_for(mlp(depth=0, zero_bias=True), ADAM)
    assert d.params["W_out"].sigma is not None and d.params["b_out"].sigma is None
    scale = replace(WEAK, displacement=DISPLACEMENT)
    unit, moved = (parameterize(d, ADAM, MultiplierFree(), ts) for ts in (WEAK, scale))
    point = {"batch": 16, "tokens": 4096}
    for name, trained in (("W_out", 1.0), ("b_out", DISPLACEMENT.value(point))):
        lr_wd = (moved[name].lr.value(point) * moved[name].weight_decay.value(point)
                 / (unit[name].lr.value(point) * unit[name].weight_decay.value(point)))
        assert lr_wd * trained == pytest.approx(DISPLACEMENT.value(point)), name


@pytest.mark.parametrize("displacement, determined", [(DISPLACEMENT, True), (Mono.of(batch="1/4", tokens="-1/2"), True),
                                                      (Mono.of(tokens="1/2"), False)])
def test_a_weight_relative_step_needs_the_displacement_below_its_init(displacement, determined):
    """`RELATIVE_WEIGHT_SCALE` reads RMS(W) at the init's scale: a displacement above it would move RMS(W)."""
    relative = Relative(Elementwise(memory_class="fixed"), normalised=False)
    unit, moved = (schedule(relative, replace(WEAK, displacement=delta), zero_init=False)
                   for delta in (Mono(), displacement))
    point = {"batch": 16, "tokens": 4096}
    if determined:
        assert moved.lr.value(point) == pytest.approx(unit.lr.value(point) * displacement.value(point))
    else:
        assert isinstance(moved.lr, Undetermined) and "RELATIVE_WEIGHT_SCALE" in moved.lr.reason


@pytest.mark.parametrize("transform", FAMILY_TRANSFORMS, ids=str)
def test_a_displacement_does_not_admit_a_fixed_force(transform):
    """The family condition 2 m - Gamma = h has no Delta (claim sde_horizon_response), so a fixed force stays refused."""
    displaced = ranged(displacement=DISPLACEMENT)
    assert schedule(transform, displaced).lr == Undetermined(NO_ISO_HORIZON_FAMILY)


@pytest.mark.parametrize("transform", [Identity(), Elementwise()], ids=str)
def test_one_step_at_fixed_force_is_refused(transform):
    """The fuzzer's one-step case (an unproved optimum): one step at fixed A gives eta* ~ B^((d+1)/2), a loss optimum
    off the iso-horizon family (K = 1 fixed); the engine gave B^1/2 (SGD) and B^0 (Adam)."""
    one_step = TrainingScale(Mono(), axis_ranges=(("batch", 1, 8), ("tokens", 1, 8)), mean_noise_ratio=0.05)
    assert one_step.mean_gradient != _family_mean(one_step)
    assert schedule(transform, one_step).lr == Undetermined(NO_ISO_HORIZON_FAMILY)


@pytest.mark.parametrize("transform", [Dual(kind="sign"), Orthogonal()], ids=str)
def test_a_slow_declaration_over_a_fixed_executed_filter_is_refused(transform):
    """M9: a rule-data override declaring slow memory while the step executes its fixed momentum (a tail at a constant
    0.95) has a first-moment memory that does not move with the slow clock B/D."""
    declared = transform_rule_data(transform, memory_class="slow")
    result = schedule(declared, WEAK)
    assert isinstance(result.lr, Undetermined)
    assert "has memory clock 1, but the declared slow first-moment clock is B D^-1" in result.lr.reason
    executed = replace(transform, memory_class="slow")      # the slow constructor executes beta1
    assert not isinstance(schedule(executed, WEAK).lr, Undetermined)


@pytest.mark.parametrize("shrink, derives", [(1.0, True), (1 - 1e-8, False)], ids=["beta1", "shrunk"])
def test_a_slow_tail_is_read_from_its_exact_gap(shrink, derives):
    """M9: an EMA decaying at r = shrink * beta1 has gap 1 - r -> 1 - shrink: fixed memory unless shrink = 1, however
    close (a power of 1 - beta fitted at numeric betas rounded 1 - 1e-8 to beta1's clock)."""
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):
        class Shrunk(Elementwise):
            def momentum_filter(self, betas):
                return Filter.geometric(1 - betas[0], 1 - betas[0], shrink * betas[0])
    result = schedule(Shrunk(memory_class="slow"), WEAK)
    assert isinstance(result.lr, Undetermined) != derives
    if not derives:
        assert "has memory clock 1, but the declared slow first-moment clock is B D^-1" in result.lr.reason
    else:
        assert result.lr == schedule(Elementwise(memory_class="slow"), WEAK).lr


def _tailed(ratio):
    """Adam whose first moment decays at r = ratio(beta1, beta2), on a registry copy (as `_sgd_filtered`)."""
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):
        class Tailed(Elementwise):
            def momentum_filter(self, betas):
                return Filter.geometric(1 - betas[0], 1 - betas[0], ratio(*betas))
    return Tailed(memory_class="slow")


def _memory_refusal(ratio, clocks, betas=None):
    data = transform_rule_data(_tailed(ratio), memory_clocks=clocks)
    lr = schedule(data, replace(WEAK, duration_exponent=None, **DECLARED), betas=betas).lr
    return lr.reason if isinstance(lr, Undetermined) else None


def _ratio_near_one(ratio, clocks, base, t=1e-8):
    """r at clocks g_i = base_i t^p_i (p = 0 on a fixed clock), t small: the independent numeric reading."""
    return ratio(*(1 - g * t ** float(clock.get("batch")) for g, clock in zip(base, clocks)))


def _probe(beta1, beta2):
    return beta1 + 2 * (1 - beta2)          # 1 - r = g1 - 2 g2: its sign depends on the clocks' powers


@pytest.mark.parametrize("second", [DRIFT, DRIFT / 2], ids=["unit", "half"])
def test_a_tails_sign_is_read_at_the_clocks_powers(second):
    """At base gaps (1/2, 1/10), 1 - r = g1 - 2 g2 is 0.3 t on equal clocks but -0.2 t^(1/2) on (t, t^(1/2)): r leaves
    (0, 1) there, which unit powers missed."""
    clocks = MemoryClocks(DRIFT, second)
    r = _ratio_near_one(_probe, (DRIFT, second), (0.5, 0.1))
    error = _memory_refusal(_probe, clocks, (0.5, 0.9))
    assert (error is None) == (0 < r < 1)
    if error:
        assert "is not certified in (0, 1) near beta = 1" in error


def test_off_path_clocks_set_the_tails_sign_at_their_actual_powers():
    off = Mono.of(tokens=-1)
    assert not 0 < _ratio_near_one(_probe, (DRIFT, DRIFT / 2), (0.5, 0.1)) < 1
    assert "is not certified in (0, 1)" in _memory_refusal(_probe, MemoryClocks(off, off / 2), (0.5, 0.9))
    assert _memory_refusal(_probe, MemoryClocks(off, off), (0.5, 0.9)) is None
    assert _memory_refusal(lambda beta1, beta2: beta1, MemoryClocks(off, off), (0.5, 0.9)) is None


@pytest.mark.parametrize("first, second", [(DRIFT, DRIFT), (DRIFT, Mono()), (Mono(), DRIFT)],
                         ids=["both", "beta1", "beta2"])
def test_a_mixed_tail_moves_iff_its_gap_vanishes(first, second):
    """r = beta1 beta2, whose gap is g1 + g2 - g1 g2: it moves iff both clocks move; a moving tail is required by a
    moving first clock and refused on a fixed one (read numerically from r near t = 0)."""
    ratio = (lambda beta1, beta2: beta1 * beta2)
    moves = 1 - _ratio_near_one(ratio, (first, second), (0.1, 0.01)) < 1e-6
    filt = _tailed(ratio).momentum_filter(Gaps.betas())
    report = core.filter_report((first, second), (0.9, 0.99), filt)
    assert report.moves == (moves,)


def test_the_memory_check_refusals():
    """g1 - 2 g2 at base gaps (1/2, 1/4) on equal clocks has a vanishing leading part; r = -beta1 is outside (0, 1)."""
    assert "is not certified in (0, 1)" in _memory_refusal(_probe, MemoryClocks(DRIFT, DRIFT), (0.5, 0.75))
    error = _memory_refusal(lambda beta1, beta2: -beta1, MemoryClocks(DRIFT, DRIFT))
    assert "is not certified in (0, 1) near beta = 1" in error


def test_a_removable_pole_cancels():
    """r = beta1 (1 - beta1) / (1 - beta1) is beta1 in lowest terms: no pole, the same schedule as beta1's."""
    cancelled = (lambda beta1, beta2: beta1 * (1 - beta1) / (1 - beta1))
    assert _memory_refusal(cancelled, MemoryClocks(DRIFT, DRIFT)) is None
    assert schedule(_tailed(cancelled), WEAK) == schedule(_tailed(lambda beta1, beta2: beta1), WEAK)


def _quotient(beta1, beta2):
    return 1 - (1 - beta1) ** 2 / (1 - beta2)        # 1 - r = g1^2 / g2: its denominator vanishes with g2


def _split(beta1, beta2):
    g1, g2 = 1 - beta1, 1 - beta2
    return 1 - g1 / (2 * (g1 + g2))                  # 1 - r = g1 / (2 (g1 + g2)): order max(0, p1 - p2)


@pytest.mark.parametrize("ratio", [_quotient, _split])
@pytest.mark.parametrize("second", [DRIFT, DRIFT / 2], ids=["unit", "half"])
def test_a_tail_gap_with_a_vanishing_denominator_is_read_by_its_orders(ratio, second):
    """Where 1 - r's denominator vanishes too, it moves iff its numerator's order exceeds its denominator's at the
    clocks' powers (read numerically from r near t = 0): a slow first clock requires the move."""
    clocks = MemoryClocks(DRIFT, second)
    moves = 1 - _ratio_near_one(ratio, (DRIFT, second), (0.1, 0.01)) < 1e-3
    error = _memory_refusal(ratio, clocks, (0.9, 0.99))
    assert (error is None) == moves
    if error:
        assert "memory clock 1" in error


def test_a_tail_gap_on_equal_off_path_clocks_is_read_at_that_pair():
    """On g_i = c_i/D the split stays fixed and the quotient vanishes."""
    off = Mono.of(tokens=-1)
    assert "memory clock 1" in _memory_refusal(_split, MemoryClocks(off, off), (0.9, 0.99))
    assert _memory_refusal(_quotient, MemoryClocks(off, off), (0.9, 0.99)) is None


@pytest.mark.parametrize("root", [math.sqrt, lambda beta: beta ** 0.5, np.sqrt, lambda beta: np.exp(beta - 1),
                                  lambda beta: np.where(True, beta, 1 - beta),
                                  lambda beta: np.sqrt(np.array([beta], dtype=object))[0],
                                  lambda beta: np.where([beta - beta], [beta], 0.5)[0],
                                  lambda beta: beta if beta - beta else 0.5],
                         ids=["sqrt", "power", "numpy-sqrt", "numpy-exp", "numpy-where", "object-array-sqrt",
                              "where-over-containers", "branch"])
def test_a_filter_not_rational_in_the_betas_is_refused(root):
    """A coefficient sqrt(beta) or exp(beta - 1) has no exact order on the clocks, nor one branching on the betas' truth
    (numerically 0.5, symbolically beta): a stated refusal, not a TypeError or a silent symbolic branch."""
    assert "not evaluated at symbolic betas" in _memory_refusal(lambda beta1, beta2: root(beta1),
                                                                MemoryClocks(DRIFT, DRIFT))
    gain = schedule(_sgd_filtered(lambda beta: (1.0, root(beta))), WEAK).gain
    assert isinstance(gain, Undetermined) and "not evaluated at symbolic betas" in gain.reason
    lr = schedule(_tailed(lambda beta1, beta2: root(beta1)), WEAK).lr
    assert isinstance(lr, Undetermined) and "not evaluated at symbolic betas" in lr.reason


def test_a_filter_bug_is_raised_not_stated():
    """A plain division by zero in a filter is the filter's bug, not a symbolic gap vanishing: it propagates."""
    with pytest.raises(ZeroDivisionError):
        _memory_refusal(lambda beta1, beta2: beta1 + 1 / 0, MemoryClocks(DRIFT, DRIFT))


@pytest.mark.parametrize("memory", ["fixed", "hybrid"])
def test_a_fixed_or_hybrid_declaration_over_a_beta_filter_is_the_declared_classs_rule(memory):
    """M9 reverse: the declared clocks say how the betas are set, so a filter that reads them (slow Adam's EMA at beta1)
    under fixed clocks is a constant-beta filter, O(1) memory, and derives the native class's rule (the forward
    refusal needs a constant-tail filter whose memory does not move, which a clock check can see only where one moves)."""
    adam = Elementwise(memory_class="slow")
    declared = schedule(transform_rule_data(adam, memory_class=memory), WEAK)
    native = schedule(Elementwise(memory_class=memory), WEAK)
    assert not isinstance(declared.lr, Undetermined)
    assert (declared.lr, declared.update) == (native.lr, native.update)


def test_slow_lion_memory_follows_its_beta2_clock():
    """M9: slow Lion's sign argument decays at beta2, so its memory is the second clock's: a declared clock, read on
    its own clock where a clock pair splits them (alpha = min(2 p1, p2), unproved)."""
    lion = Elementwise(damped=False, memory_class="slow")
    assert [r for _, r in lion.momentum_filter((0.99, 0.999)).tails] == [0.999]
    H = Mono.of(batch=1, tokens=-1)
    assert ref.at_matched_horizon(lion, WEAK).lr == H      # lr = horizon - response, response degree 0
    split = transform_rule_data(lion, memory_clocks=MemoryClocks(H, H / 2))
    assert ref.at_matched_horizon(split, WEAK).lr == JOINT_CLOCK_ALGEBRA.exponent(kappa=H / 2, unit=H)[0]


def test_iso_horizon_is_each_parameter_family_at_its_exposure():
    """`schedule` reads the stated A at the parameter's own tokens D E: one weak force puts an expert on its family
    A ~ (D E)^-1/2 = its step noise (B E)^-1/2 times (B/D)^1/2, where slow Adam's lr is h - (a - b) = h / 2."""
    exposure = Exposure(Mono.of(experts=-1), Fraction(1, 4))
    weak = TrainingScale.noise_dominated("experts", duration_exponent=MATCHED)
    routed = schedule(Elementwise(), weak, exposure=exposure)
    assert routed.lr == Mono.of(batch=1, tokens=-1) * Fraction(1, 2)
    stated = TrainingScale(Mono.of(tokens="-1/2", experts="1/2"), axis_ranges=weak.axis_ranges, mean_noise_ratio=0.5)
    assert schedule(Elementwise(), stated, exposure=exposure).lr == Undetermined(NO_ISO_HORIZON_FAMILY)


# ----- the readout's accumulated covariance alpha at the weak force -----

def _clocked(transform, first, second=None):
    """``transform`` in the class its clocks (B/D)^first, (B/D)^second need, declaring them."""
    second = first if second is None else second
    memory = MemoryClass.FIXED if first == second == 0 else MemoryClass.SLOW
    return transform_rule_data(replace(transform, memory_class=memory),
                               memory_clocks=MemoryClocks(DRIFT * first, DRIFT * second))


QUARTERS = [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1), Fraction(2)]


@pytest.mark.parametrize("a1, a2", [(a, a) for a in QUARTERS] + [
    (Fraction(1, 4), Fraction(1)), (Fraction(1, 2), Fraction(1, 4)), (Fraction(1, 12), Fraction(1, 12)),
    # mixed with a clock slower than the run, whose tail the run truncates
    (Fraction(1, 4), Fraction(5, 4)), (Fraction(1, 2), Fraction(5, 4)), (Fraction(1), Fraction(2)),
    (Fraction(5, 4), Fraction(2))], ids=str)
@pytest.mark.parametrize("transform, alpha", [
    # an EMA and heavy ball: (1 - beta)^2 + (1 - beta)^2 min(K, 1/(1 - beta)) over (1 + ...)^2, alpha = min(a1, 1)
    (Elementwise(), lambda a1, a2: min(a1, 1)),
    (Identity(), lambda a1, a2: min(a1, 1)),
], ids=["ema", "heavy_ball"])
def test_the_squared_weight_ratio_reads_each_filters_alpha(transform, alpha, a1, a2):
    """v = alpha B/D, capped at the run (B/D), from the executed filter's closed-form ratio; the weights' signs are
    certified with no base betas. Every executed filter is checked against the exact truncated ratio in
    tests/test_symbolic_betas.py."""
    filt = _clocked(transform, a1, a2).momentum_filter(Gaps.betas())
    report = core.filter_report((DRIFT * a1, DRIFT * a2), None, filt)
    assert report.nonneg is True and report.ratio == DRIFT * alpha(a1, a2)


def test_a_fixed_clock_has_no_accumulated_covariance_and_reads_its_taps_at_the_executed_betas():
    for transform in (Elementwise(), Elementwise(damped=False), Orthogonal(), Identity()):
        filt = _clocked(transform, 0).momentum_filter(Gaps.betas())
        for betas in ((0.9, 0.99), None):
            report = core.filter_report((Mono(), Mono()), betas, filt)
            assert report.nonneg is True and report.ratio == Mono()
    # MARS-Lion's second weight is negative at (0.9, 0.99), positive at (0.95, 0.95).
    mars = Corrected(Elementwise(damped=False)).momentum_filter(Gaps.betas())
    assert [core.filter_report((Mono(), Mono()), base, mars).nonneg
            for base in ((0.9, 0.99), (0.95, 0.95), None)] == [False, True, None]


@pytest.mark.parametrize("a", [Fraction(1, 12), Fraction(5, 12), Fraction(7, 9)], ids=str)
def test_the_reading_is_exact_off_the_probes_asymptotics(a):
    """A slow gap read off two probes by a slope misreads small clocks; the leading monomials do not: Lion's argument
    on (B/D)^a has alpha = min(2 a, a) = a (unproved), lr = (B/D)^((1 + a)/2)."""
    rule = ref.at_matched_horizon(_clocked(Elementwise(damped=False), a), WEAK, betas=(0.9, 0.999))
    assert rule.lr == JOINT_CLOCK_ALGEBRA.exponent(kappa=DRIFT * a, unit=DRIFT)[0]


def test_a_filter_that_ignores_its_declared_clock_is_refused():
    # A moving tail on beta2 alone passes the memory check but ignores beta1.
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):
        class OtherClock(Elementwise):
            def momentum_filter(self, betas):
                return Filter.geometric(1, 1, betas[1])
    lr = schedule(OtherClock(), WEAK).lr
    assert isinstance(lr, Undetermined) and "does not follow its declared first-moment clock" in lr.reason


DEGREE_ZERO = [Elementwise(damped=False), Dual(kind="sign"), Dual(kind="rows"), Dual(kind="columns"),
               Orthogonal(orthogonaliser="exact_polar")]


@pytest.mark.parametrize("a", [Fraction(0)] + QUARTERS, ids=str)
@pytest.mark.parametrize("transform", DEGREE_ZERO, ids=lambda t: getattr(t, "kind", t.name))
def test_a_degree_zero_readout_follows_the_joint_clock_algebra(transform, a):
    """lr = (1 + alpha)/2 in B/D (claim post_filter_joint_clock_algebra at kappa = alpha), alpha = min(a, 1) for the
    EMA-type filters of sign, Lion and Muon's Nesterov momentum; for sign it rests on an unverified derivation."""
    rule = ref.at_matched_horizon(_clocked(transform, a), WEAK)
    kappa = DRIFT * min(a, 1)
    assert rule.lr == JOINT_CLOCK_ALGEBRA.exponent(kappa=kappa, unit=DRIFT)[0]
    assert rule.weight_decay == DRIFT - rule.lr
    if kappa != DRIFT:
        # a filter faster than the run: the response's integrated covariance carries the step noise, response
        # Gamma / 2 = -v / 2 for a degree-0 readout, no lifetime gain; the coupled-L2 balance is for slow memory only
        response = kappa * Fraction(-1, 2)
        assert rule.step_diffusion == SDE_STEP_DIFFUSION.exponent(lr=rule.lr, response=response, gain=Mono())[0]
        coupled = schedule(_clocked(transform, a), WEAK, parameter_scale=Mono()).weight_decay_gradient_coupled
        assert isinstance(coupled, Undetermined) and "fast-clock" in coupled.reason


@pytest.mark.parametrize("a", QUARTERS, ids=str)
def test_a_linear_readout_reads_its_gain_not_its_alpha(a):
    """p_a = 1: Gamma is the DC gain squared, so alpha drops out. Adam over a concentrated sqrt(v): lr = (B/D)^1/2 at
    every clock; heavy ball (gain (1 - beta)^-1 = (D/B)^min(a, 1), noise B^-1/2): u = -alpha/2,
    lr = B^1/2 (B/D)^((1 + alpha)/2 + alpha/2)."""
    alpha = min(a, 1)
    assert schedule(_clocked(Elementwise(), a), WEAK).lr == HALF
    assert schedule(_clocked(Identity(), a), WEAK).lr == Mono.of(batch="1/2") + DRIFT * ((1 + alpha) / 2 + alpha / 2)


@pytest.mark.parametrize("transform", [PostSecondMoment(Orthogonal(), block="rows", beta=None),
                                       PostSecondMoment(SignOrthogonal(), beta=None)], ids=str)
def test_a_nonlinear_hybrid_readout_needs_the_certificate(transform):
    """NorMuon / AdaMuon at a hybrid override: the readout's first moment is fast (alpha = 0), so its response needs
    the certificate the fixed class needs, gated on the filter, not the class; neither declares a monotone map."""
    rule = schedule(transform_rule_data(transform, memory_class="hybrid"), WEAK)
    assert isinstance(rule.lr, Undetermined) and "fixed-beta1 stationary response" in rule.lr.reason
    assert rule.response_source == "underived" and FAST_STATE_DIFFUSION_LIMIT in rule.assumes


def test_a_fixed_memory_sign_rests_on_its_certificate():
    rule = schedule(LION.transform, WEAK, betas=(0.9, 0.99))
    assert rule.response_source == "transform_declared"
    names = {s.name for s in rule.assumes}
    assert {FAST_STATE_DIFFUSION_LIMIT, NONDEGENERATE_INNOVATIONS, SIGN_SUSCEPTIBILITY,
            SIGN_MONOTONICITY.why} <= set(rule.assumes)
    assert "Mehler covariance sandwich" in names and "fixed-memory offset condition" in names
    for transform in (Dual(kind="rows"), Orthogonal(orthogonaliser="exact_polar")):
        rule = schedule(transform, WEAK)
        assert NORM_GRADIENT_SUSCEPTIBILITY in rule.assumes and SIGN_SUSCEPTIBILITY not in rule.assumes


def _long_run(rule) -> str:
    (stated,) = [s for s in rule.assumes if s.name == "nonzero long-run covariance"]
    return stated.statement


def test_a_fixed_filter_states_a_nonzero_long_run_covariance_where_its_taps_are_negative_or_unchecked():
    # MARS-Lion's corrected argument at base betas (0.9, 0.99): its second tap is negative
    mars = Corrected(Elementwise(damped=False))
    assert min(mars.momentum_filter((0.9, 0.99)).taps) < 0
    fixed = schedule(mars, WEAK, betas=(0.9, 0.99))
    assert fixed.lr == JOINT_CLOCK_ALGEBRA.exponent(kappa=Mono(), unit=DRIFT)[0]
    assert "a negative part at the executed base betas (0.9, 0.99)" in _long_run(fixed)
    # The joint sum of heads and fixed tails is one, even when individual signs remain open.
    unknown = schedule(mars, WEAK)
    assert unknown.lr == fixed.lr
    assert "a part whose sign is not certified" in _long_run(unknown)
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):
        class Mixed(Elementwise):
            def momentum_filter(self, betas):
                x = betas[0] - betas[1]
                return Filter((1, x, -x))

    # Uncertain signs but a certain sum: only the long-run covariance needs stating.
    mixed = Mixed(damped=False, memory_class="fixed")
    assert "a part whose sign is not certified" in _long_run(schedule(mixed, WEAK))
    assert "Mehler covariance sandwich" in {s.name for s in schedule(LION.transform, WEAK).assumes}


@pytest.mark.parametrize("a1, a2, betas, outcome", [
    (1, 1, None, DRIFT),                                   # the run's filter (v = B/D): no certificate needed
    (1, Fraction(1, 2), None, DRIFT * Fraction(3, 4)),     # h_1 led by +(1 + g) (1 - b2): weights nonnegative
    (Fraction(1, 4), Fraction(1, 2), None, "a negative part"),     # h_1 led by -g (1 - b1)
    (Fraction(1, 2), Fraction(1, 2), None, "a part whose sign is not certified"),  # the constants set the sign
    (Fraction(1, 2), Fraction(1, 2), (0.95, 0.95), DRIFT * Fraction(3, 4)),   # and positive at these
], ids=["slow", "fast_first", "negative", "open", "open_at_betas"])
def test_mars_lions_second_weight_is_read_per_clock(a1, a2, betas, outcome):
    """MARS-Lion's corrected argument, h_1 = (1 + g) b1 (1 - b2) - g (1 - b1): lr = (B/D)^((1 + alpha)/2) where its
    weights are nonnegative at leading order, refused where one is negative or its sign needs base betas."""
    slow = replace(Corrected(Elementwise(damped=False)), inner=Elementwise(damped=False, memory_class="slow"))
    clocks = MemoryClocks(DRIFT * a1, DRIFT * a2)
    rule = ref.at_matched_horizon(transform_rule_data(slow, memory_clocks=clocks), WEAK, betas=betas)
    if isinstance(outcome, Mono):
        assert rule.lr == outcome
    else:
        assert isinstance(rule.lr, Undetermined) and outcome in rule.lr.reason


def test_a_negative_tap_between_fixed_and_the_run_is_refused():
    """A sign readout whose filter's second weight h_1 = -2 (1 - b1) + (1 - b1) b1 is a negative monomial: Mehler's
    lower bound fails."""
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):
        @dataclasses.dataclass(frozen=True)
        class Dipped(Elementwise):
            def momentum_filter(self, betas):
                gap = 1 - betas[0]
                return Filter((gap, -2 * gap), ((gap, betas[0]),))
    rule = schedule(_clocked(Dipped(damped=False), Fraction(1, 2)), WEAK)
    assert isinstance(rule.lr, Undetermined) and "a negative part" in rule.lr.reason
    assert rule.response_source == "underived"


@pytest.mark.parametrize("data, refutation", [
    # the shipped quintic Newton-Schulz is not monotone (`newton_schulz.QUINTIC_MONOTONICITY`, a witness)
    (transform_rule_data(Orthogonal()), "newton-schulz quintic not monotone"),
    # an even readout (|m| / ||m||: J_1 T = 0, no drift), declared not monotone
    (dataclasses.replace(transform_rule_data(Elementwise(damped=False)), monotonicity=Monotonicity(False, Stated(
        "even readout", "T(-m) = T(m), so E[T(R) R] = 0: J_1 T = 0 and the mean response has no linear part."))),
     "even readout"),
], ids=["quintic", "even"])
def test_a_readout_without_a_positive_susceptibility_is_refused(data, refutation):
    """Refused as underived, its refutation (`Monotonicity.why`) stated."""
    rule = schedule(data, WEAK)
    assert isinstance(rule.lr, Undetermined) and "stationary response and integrated covariance are underived" in \
        rule.lr.reason
    assert rule.response_source == "underived"
    assert data.monotonicity.why in rule.assumes and data.monotonicity.why.name == refutation


@pytest.mark.parametrize("law, why", [("sign_symmetric", "only a sign-symmetric law is stated"),
                                      (None, "no law is declared")])
def test_the_susceptibility_certificate_needs_declared_gaussian_innovations(law, why):
    rule = schedule(LION.transform, replace(WEAK, innovations=law))
    assert isinstance(rule.lr, Undetermined) and f"needs Gaussian innovations, and {why}" in rule.lr.reason
    assert all("Gaussian" not in item.name for item in rule.assumes)


def test_hybrid_memory_refuses_a_first_moment_tail_on_the_moving_beta2_clock():
    """Lion's sign argument decays at beta2, so on hybrid memory (first clock fixed, second moving) its first moment
    moves; the declaration is refused, the slow class (both clocks move) derives."""
    transform = Elementwise(damped=False)
    hybrid = schedule(transform_rule_data(transform, memory_class="hybrid", keeps_second_moment=True), WEAK)
    assert isinstance(hybrid.lr, Undetermined) and "first-moment clock" in hybrid.lr.reason
    slow = schedule(transform_rule_data(transform, memory_class="slow"), WEAK)
    assert not isinstance(slow.lr, Undetermined)


@pytest.mark.parametrize("variant, sibling", [
    (Kronecker(block=(Mono(), Mono())), Kronecker()),
    (Rotated(left=False, rank="one"), Rotated()),
    (Rotated(block=(Mono(), Mono())), Rotated()),
], ids=["blocked_shampoo", "one_sided_soap", "blocked_soap"])
def test_a_non_executed_variant_derives_its_executed_siblings_schedule(variant, sibling):
    """The declared EMA(beta1) filter of a non-executed variant gives the schedule of the executed one, stating that
    the filter is declared (`DECLARED_MOMENTUM_FILTER`); the executed sibling's is checked, not stated."""
    assert not variant.executable and sibling.executable
    derived, executed = schedule(variant, WEAK), schedule(sibling, WEAK)
    assert not isinstance(derived.lr, Undetermined)
    assert derived.lr == executed.lr
    assert DECLARED_MOMENTUM_FILTER in derived.assumes and DECLARED_MOMENTUM_FILTER not in executed.assumes


def test_clock_domains_and_memory_are_checked_on_the_wire():
    from tensor_engine.sde import B, D, CUSTOM_LIMIT

    def scaled(first):
        return schedule(transform_rule_data(Identity(), memory_clocks=MemoryClocks(first, DRIFT)), WEAK)

    assert "batch-only" in scaled(-B).lr.reason
    assert "moves with batch alone" in _memory_refusal(_split, MemoryClocks(-D, DRIFT), (0.9, 0.99))
    result = scaled(-D)
    assert {OWN_BATCH, CUSTOM_LIMIT} <= set(result.assumes)
    assert result.gain == D - B and result.weight_decay == -B + D / 2
    assert result.augmented_state is None


def test_offset_outside_the_product_comparators_domain_is_not_a_pass():
    scale = replace(ROUTED, innovations=None, rho3=1, eps_bias=1, stationary_response="centred")
    result = schedule(FIXED_ADAM, scale, betas=(0.9, 0.99), exposure=Exposure(Mono.of(experts=1 << 4099)))
    assert result.offset_certificate_status.value == "unchecked"
    (stated,) = assumption(result, "fixed-memory offset condition")
    assert "product comparison is undecided" in stated.statement


def test_declared_response_reads_the_step_size_but_not_an_unused_sum():
    with mock.patch.object(Elementwise, "momentum_filter", return_value=Filter((1, -1))):
        sign = Elementwise(damped=False)
        declared = replace(WEAK, duration_exponent=None, **DECLARED)
        assert schedule(sign, declared).lr == HALF
        incomplete = replace(declared, integrated_covariance=None)
        assert schedule(sign, incomplete).lr == Undetermined(
            "fixed-memory stationary response and integrated covariance are underived")
        assert "vanishes identically" in schedule(FIXED_ADAM, declared).lr.reason


def test_response_premises_and_refusals_cross_the_schedule_boundary():
    direction = Orthogonal(memory_class="slow", form=Momentum.EMA)
    eps = schedule(Grafted(Identity(), direction), WEAK).eps
    assert isinstance(eps, Undetermined) and "no common step-scale filter" in eps.reason
    refused = schedule(Identity(), WEAK, exposure=Exposure(Mono.of(tokens="-1/2")))
    assert isinstance(refused.lr, Undetermined) and "token-dependent exposure" in refused.lr.reason
    hybrid = Elementwise(memory_class="hybrid")
    general = schedule(hybrid, WEAK, eps=0)
    assert HYBRID_LIMIT not in general.assumes and assumption(general, "general hybrid limit")
    declared = schedule(FIXED_ADAM, replace(WEAK, duration_exponent=None, **DECLARED))
    assert ISO_HORIZON not in declared.assumes and assumption(declared, "declared response convergence")


def test_a_zero_base_eps_cannot_supply_positive_damping():
    dominant = replace(WEAK, epsilon_response="fixed_dominant")
    optimizer = Chain(Elementwise(memory_class="hybrid"))
    zero = schedule(optimizer.transform, dominant, eps=0)
    assert zero.lr == zero.eps == Undetermined("zero eps cannot dominate a damped quantity")
    graph = mlp(biases=False)
    d = derive_for(graph, optimizer)
    for training in (WEAK, dominant):
        rules = parameterize(d, optimizer, training=training)

        def groups(eps):
            return param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, rules,
                                {"width": 1, "batch": 4, "tokens": 16}, 1, optimizer=optimizer,
                                graph=graph, base_eps=eps, base_betas=(0.9, 0.99))

        with pytest.raises(ValueError, match="positive base_eps"):
            groups(0)
        assert groups(1e-8)[0]["eps"] > 0
        assert groups(1e-6)[0]["eps"] > 0


def test_polar_steps_transmit_no_first_moment_gain():
    for method in ("exact_polar", "newton_schulz"):
        step = Orthogonal(memory_class="slow", form=Momentum.HEAVY_BALL, orthogonaliser=method)
        result = schedule(step, WEAK, eps=0)
        assert result.gain == -DRIFT and result.lr == Mono.of(batch=1, tokens="-1/2")
        assert matched_horizon(schedule(step, replace(WEAK, duration_exponent=None), eps=0).lr) == -1


@pytest.mark.parametrize("wrapper", [
    AdEMAMix(), Corrected(), Corrected(Elementwise(damped=False)), Corrected(Grafted(Elementwise(), Identity())),
], ids=["ademamix", "mars", "mars_lion", "corrected_graft"])
def test_a_filtering_wrappers_step_scale_filter_applies_its_filter_to_the_inners(wrapper):
    """The step's scale reads the inner's scale filter through the wrapper's own filter (the slow EMA added, the
    correction convolved); where the inner's scale and direction filters agree it is the executed filter."""
    betas, lags = (0.9, 0.99), np.arange(40)
    inner = wrapper.inner
    if isinstance(wrapper, AdEMAMix):
        alpha, beta3 = wrapper.mixture(wrapper.warmup, betas[0])
        expected = inner.step_scale_filter(betas) + Filter.ema(beta3).scaled(alpha)
    else:
        expected = inner.step_scale_filter(betas).convolved((1 + wrapper.gain, -wrapper.gain))
    np.testing.assert_allclose(wrapper.step_scale_filter(betas)(lags), expected(lags), rtol=1e-12)
    if not isinstance(inner, Grafted):
        np.testing.assert_allclose(wrapper.step_scale_filter(betas)(lags), wrapper.momentum_filter(betas)(lags),
                                   rtol=1e-12)


@pytest.mark.parametrize("axis, name", TRAINING_PLANTS)
def test_emitted_training_factors_keep_the_run_iso_horizon(axis, name):
    """Along batch over fixed data and along tokens at a fixed batch, each parameter moves as far and decays its init
    as far at every ratio under the emitted factors, and each planted coefficient fails its row on its parameter only,
    with power against what that run reads."""
    checks = training_run(name, axis)
    assert [(c.quantity, c.name, c.engine) for c in checks] == [
        (quantity, param, 0) for param in TRAINING_PARAMS for quantity in ("displacement", "decay")]
    allowance = conformance.POINTS[axis].allowance
    assert gate(checks, allowance) == ([], []), [str(c) for c in checks]
    level = ERROR_RATE / n_tests(checks)
    for plant in TRAINING_PLANTS[axis, name]:
        field, param, _ = plant
        wrong = training_run(name, axis, plant)
        row = next(c for c in wrong if (c.quantity, c.name) == (READS[field], param))
        failing = fired(wrong, allowance)
        assert str(row) in failing and set(failing) <= {str(c) for c in wrong if c.name == param}, (
            plant, [str(c) for c in wrong])
        assert row.power(abs(row.error) - allowance, level) >= POWER, (plant, str(row))


def test_an_engine_side_schedule_error_fails_the_run(monkeypatch):
    """A wrong schedule, the rules emitted from it, fails its rows rather than passing or being refused: the run's
    predictions read the training scale and `sde.ISO_HORIZON`, not the schedule under test."""
    faults = {"W_in": ("lr", Mono.of(batch=Fraction(1, 2))), "W_out": ("weight_decay", Mono.of(batch=Fraction(1, 2)))}
    derived = sde.parameter_schedules

    def wrong(*args, **kwargs):
        schedules = derived(*args, **kwargs)
        return schedules | {name: replace(schedules[name], **{field: getattr(schedules[name], field) + shift})
                            for name, (field, shift) in faults.items()}

    for module in (parameterization, conformance):
        monkeypatch.setattr(module, "parameter_schedules", wrong)
    checks = training_run("sgd", "batch")
    failing = fired(checks, conformance.POINTS["batch"].allowance)
    assert {(c.quantity, c.name) for c in checks if str(c) in failing} == {
        ("displacement", "W_in"), ("decay", "W_in"), ("decay", "W_out")}, [str(c) for c in checks]
