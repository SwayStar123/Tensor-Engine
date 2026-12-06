"""Two-moment batch/duration rule."""

import dataclasses
import itertools
import json
import math
from dataclasses import replace
from fractions import Fraction
from unittest import mock

import numpy as np
import pytest
import torch

from tensor_engine import (ADAM, LION, MUON, EngineOptimizer, Exposure, Mono,
                           SGD, Sphere, MultiplierFree, TrainingScale, UnitInit,
                           derive_for, export_rules, load_rules, parameterize)
from tensor_engine import calculus, sde
from tensor_engine.assumptions import (NORMALISED_DESCENT, ROW_NORMALISED_DESCENT, ExactRank, Monotonicity,
                                       Stated)
from tensor_engine.calculus import (DECLARED_MOMENTUM_FILTER, MOMENTUM, SIGN_MONOTONICITY, Chain, Elementwise,
                                    Grafted, Identity, MemoryClass, Kronecker, MemoryClocks, Momentum, Orthogonal,
                                    Rotated, TransformRuleData, executed_transforms, horizon_power,
                                    transform_rule_data)
from tensor_engine.claims import JOINT_CLOCK_ALGEBRA, SDE_STEP_DIFFUSION
from tensor_engine.dual import Dual
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE, is_mono
from tensor_engine.graph import Graph
from tensor_engine.filter_transforms import AdEMAMix, Corrected
from tensor_engine.grades import CONSTANT, MARK, Grade, State
from tensor_engine.linear_filter import Filter
from tensor_engine.model_zoo.models import mlp
from tensor_engine.newton_schulz import Orthogonaliser
from tensor_engine.param_geometry import Share
from tensor_engine.relative import Relative
from tensor_engine.sde import (CENTRED_RESPONSE_LAW, CENTRED_RESPONSE_SUSCEPTIBILITY, CO_SCALED_EPS, DOMINANT_EPS,
                               NO_JOINT_DRIFT_DIFFUSION_SCALING, EpsilonResponse,
                               FAST_STATE_DIFFUSION_LIMIT, DISPLACEMENT_READING, FILTERED_RMS, FIXED_MEAN_DRIFT,
                               FORGETTING_CONDITION, ISOTROPIC_INNOVATIONS,
                               HYBRID_LIMIT, ISO_HORIZON,
                               NO_ISO_HORIZON_FAMILY, NONDEGENERATE_INNOVATIONS, NORM_GRADIENT_SUSCEPTIBILITY,
                               OPTIMUM_TRANSFER, SIGN_SUSCEPTIBILITY, SPECTRAL_MEAN_INSIDE_NOISE, Innovations,
                               Undetermined, _filter_gain,
                               _memory_error, _squared_weight_ratio, _trained_scale, momentum_filter_tau,
                               eps_premise, parameter_schedules, schedule)
from tensor_engine.torch_bridge import param_groups
from tensor_engine.update_norms import PostSecondMoment, SignOrthogonal
from tensor_engine.torch_optim import DEFAULT_EPS
from tests import bands
from tests import references as ref
from tests.fixed_filter import filtered_noise, swept, threshold


MATCHED = Fraction(-1, 2)       # the matched horizon's gamma_D for Adam and SGD
WEAK = TrainingScale.noise_dominated(duration_exponent=MATCHED)    # A ~ D^-1/2, noise dominant: a = -D/2, b = -B/2


def ranged(A=Mono(), sigma=Mono(), duration_exponent=MATCHED, **kwargs):
    return TrainingScale(A, sigma, axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                         mean_noise_ratio=1, duration_exponent=duration_exponent, **kwargs)


SIGNAL = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                       mean_noise_ratio=100)      # mean-dominated on the family: gamma_D unasserted, lr drift-only
BASE = {"batch": 16, "tokens": 4096}       # the base build `ranged` rules render from: its ranges' low corner


def built(batch=1, tokens=1) -> dict:
    """`param_groups`' ``base_axis_sizes`` and ``axis_sizes`` of a build at these ratios to `BASE`."""
    return {"base_axis_sizes": BASE, "axis_sizes": {"batch": BASE["batch"] * batch, "tokens": BASE["tokens"] * tokens}}


def test_schedule_uses_parameter_exposure_scaling():
    exposure = Exposure(Mono.of(experts=-1), Fraction(1, 4))
    scale = TrainingScale(Mono.of(tokens="-1/2"),       # read at the expert's D e: its family
                          axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384), ("experts", 1, 4)),
                          mean_noise_ratio=1)
    result = schedule(Elementwise(), scale, exposure=exposure)
    assert result.exposure == exposure
    assert result.eps == Mono.of(batch="-1/2", experts="1/2")


def test_exposure_moves_sgd_lr_and_decay_but_not_the_betas():
    # the first moment a ~ (D e)^-1/2 (A read at the expert's tokens) is not degree 0 under (B, D) -> (B + e, D + e),
    # e = experts^-1: lr and decay shift by e^(1/2) and e^(-1/2); the horizon B/D and the steps D/B cancel e, so the
    # beta clocks stay put
    scale = TrainingScale(Mono.of(tokens="-1/2"),
                          axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384), ("experts", 1, 4)),
                          mean_noise_ratio=1, duration_exponent=MATCHED)
    exposure = Exposure(Mono.of(experts=-1), Fraction(1, 4))
    unit = schedule(Identity(), scale, exposure=Exposure())
    result = schedule(Identity(), scale, exposure=exposure)
    assert result.lr == unit.lr + Mono.of(experts="-1/2")
    assert result.weight_decay == unit.weight_decay + Mono.of(experts="1/2")
    assert result.weight_decay_decoupled == unit.weight_decay_decoupled
    assert (result.one_minus_beta1, result.one_minus_beta2, result.steps) == (
        unit.one_minus_beta1, unit.one_minus_beta2, unit.steps)


def test_exposure_moves_a_declared_clock_that_is_not_a_horizon_power():
    # a clock B^p D^q is read at (B + e, D + e): it moves by e^(p + q), so only a power of the horizon B/D stays put
    h = Mono.of(batch=1, tokens=-1)
    clocks = MemoryClocks(Mono.of(batch=1, tokens="-1/2"), h)
    e = Mono.of(experts=-1)
    scale = TrainingScale(Mono.of(tokens=-1), stationary_mean_response=Mono(), integrated_covariance=-h,
                          axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384), ("experts", 1, 4)),
                          mean_noise_ratio=1)
    data = _clock_data(Elementwise(), MemoryClass.SLOW, clocks)
    result = schedule(data, scale, exposure=Exposure(e, Fraction(1, 4)))
    assert (result.one_minus_beta1, result.one_minus_beta2) == (clocks.first + e * Fraction(1, 2), clocks.second)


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
                             mean_noise_ratio=ratio)._dominant("x", Mono())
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
    """lambda theta ~ A at theta of scale init * trained (`_trained_scale`), not the init's alone."""
    a, init = Mono.of(tokens="-1/2"), Mono.of(width="-1/2")
    trained = _trained_scale(DISPLACEMENT, zero_init)
    result = schedule(Elementwise(), ranged(a, displacement=DISPLACEMENT), parameter_scale=init, zero_init=zero_init)
    expected = trained if isinstance(trained, Undetermined) else a - init - trained
    assert result.weight_decay_gradient_coupled == expected
    assert zero_init is not True or trained == DISPLACEMENT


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
                          {"width": 2, "batch": 2, "tokens": 2}, 0.1,
                          optimizer=optimizer, graph=graph, base_eps=DEFAULT_EPS, base_weight_decay=0.01,
                          base_betas=(0.9, 0.99), **built(2, 2))
    assert groups[0]["gradient_coupled_l2"] is True


def test_a_clock_bound_record_must_match_the_rendered_betas_and_eps():
    """A rule carrying `schedule`'s moving-beta decision (`sde.clock_bound_record`) certifies only the base betas and
    eps it was decided at: `param_groups` renders those, and refuses others."""
    from dataclasses import replace

    from tensor_engine.sde import clock_bound_record
    optimizer = Chain(Elementwise())
    graph = mlp(biases=False)
    rule = parameterize(derive_for(graph, optimizer), optimizer, training=ranged(Mono.of(tokens="-1/2")))["W_h1"]
    rule = replace(rule, decided=(clock_bound_record((0.9, 0.95), 1e-8),))

    def groups(betas, eps):
        return param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule},
                            {"width": 2, "batch": 2, "tokens": 2}, 0.1, optimizer=optimizer, graph=graph,
                            base_eps=eps, base_betas=betas, **built(2, 2))
    assert groups((0.9, 0.95), 1e-8)[0]["betas"]
    for betas, eps in (((0.9, 0.99), 1e-8), ((0.9, 0.95), 1e-6)):
        with pytest.raises(ValueError, match="moving-beta step bound was decided at other betas or eps"):
            groups(betas, eps)


def test_a_fixed_filter_s_side_binds_the_groups_to_the_betas_it_was_read_at():
    """The library path reads a fixed filter's side at `parameterize`'s ``base_betas``. Lion at per-step A/sigma in
    [1/8, 1/2], gamma_D unasserted: refused without betas, the mean side's drift-only lr at (0.9, 0.99) (lift 8.43),
    the noise side (which needs gamma_D) at (0.5, 0.5) (lift 1.73); `param_groups` renders only the betas read."""
    from tensor_engine.sde import base_betas_record
    graph = mlp(biases=False)
    d = derive_for(graph, LION)
    training = replace(ranged(Mono.of(tokens="-1/2"), duration_exponent=None), mean_noise_ratio=4)

    def rule(base_betas=None):
        return parameterize(d, LION, training=training, base_betas=base_betas)["W_h1"]
    assert "base betas not given" in rule().lr.reason
    mean = rule((0.9, 0.99))
    assert Mono.of(batch=mean.lr.get("batch"), tokens=mean.lr.get("tokens")) == schedule(
        LION.transform, SIGNAL, betas=(0.9, 0.99)).lr       # the per-step mean side's
    assert "duration exponent not asserted" in rule((0.5, 0.5)).lr.reason
    assert mean.decided == (base_betas_record((0.9, 0.99)),)

    def groups(betas):
        return param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": mean},
                            {"width": 2, "batch": 2, "tokens": 2}, 0.1, optimizer=LION, graph=graph,
                            base_betas=betas, **built(2, 2))
    assert groups((0.9, 0.99))[0]["betas"] == (0.9, 0.99)
    with pytest.raises(ValueError, match="derived at base betas 0.9, 0.99, not at the groups' base_betas"):
        groups((0.9, 0.95))
    mean = parameterize(d, LION, training=replace(training, duration_exponent=MATCHED), base_betas=(0.9, 0))["W_h1"]
    assert groups((0.9, 0.0))[0]["betas"] == (0.9, 0.0)        # the betas are bound as numbers: 0 is 0.0
    with pytest.raises(ValueError, match="base_betas are read by the batch/duration factors only"):
        parameterize(d, LION, base_betas=(0.9, 0.99))


def test_a_side_compared_over_ranges_renders_only_inside_them():
    """`param_groups` places the base build's and the build's sizes in the ranges a rule's side was compared over, on
    each axis its A/sigma moves along. Lion's mean side over B in [1, 2] refuses 4 B. Muon's over a swept duration
    with the batch held renders inside the sweep and refuses a moved batch, a build past the sweep (its exported rule
    too) and a base build or a build outside it or not given. A side compared at one point renders that build only.
    An asserted side records none; nor does a base point checked under an asserted transfer (`noise_dominated`),
    which renders at a longer run of the same batch."""
    graph, unit = mlp(biases=False), {"batch": 1, "tokens": 1}

    def derived(optimizer, betas, ranges, ratio):
        training = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=ranges, mean_noise_ratio=ratio)
        d = derive_for(graph, optimizer)
        return d, training, parameterize(d, optimizer, training=training, base_betas=betas)

    def groups(optimizer, betas, rule, base=unit, sizes=unit):
        ratios = {"width": 1} | {axis: (sizes or unit)[axis] / (base or unit)[axis] for axis in unit}
        return param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule}, ratios, 0.1, 1e-8,
                            optimizer=optimizer, graph=graph, base_betas=betas, base_axis_sizes=base, axis_sizes=sizes)
    lion = derived(LION, (0.9, 0.99), (("batch", 1, 2), ("tokens", 1, 1)), 4)[2]["W_h1"]
    assert lion.checked_ranges == (("batch", 1, 2), ("tokens", 1, 1))
    twice = {"batch": 2, "tokens": 1}
    assert groups(LION, (0.9, 0.99), lion, sizes=twice)[0]["lr"] == lion.lr.value({"width": 1} | twice, 0.1)
    with pytest.raises(DerivationError, match=r"compared over batch in \[1, 2\] only, and the build's batch is 4"):
        groups(LION, (0.9, 0.99), lion, sizes={"batch": 4, "tokens": 1})

    betas = (0.95, 0.95)
    d, training, rules = derived(MUON, betas, (("batch", 1, 1), ("tokens", 1, 2)), 0.5)
    held, longer = rules["W_h1"], {"batch": 1, "tokens": 2}
    assert held.lr.get("tokens") == -1      # the filtered mean's drift-only lr
    assert groups(MUON, betas, held, sizes=longer)[0]["lr"] == held.lr.value({"width": 1} | longer, 0.1)
    with pytest.raises(DerivationError, match=r"compared over batch in \[1, 1\] only, and the build's batch is 2"):
        groups(MUON, betas, held, sizes=twice)
    with pytest.raises(DerivationError, match="the base build's tokens is 4"):
        groups(MUON, betas, held, {"batch": 1, "tokens": 4})
    with pytest.raises(DerivationError, match="the base build's batch .`base_axis_sizes`. is not given"):
        groups(MUON, betas, held, None)
    with pytest.raises(DerivationError, match="the build's batch .`axis_sizes`. is not given"):
        groups(MUON, betas, held, sizes=None)
    loaded = load_rules(json.loads(json.dumps(export_rules(d, rules, optimizer=MUON, training=training,
                                                           base_sizes={"width": 32} | unit, base_betas=betas))))
    assert loaded.rules["W_h1"].checked_ranges == held.checked_ranges
    with pytest.raises(DerivationError, match="the build's tokens is 4"):
        groups(MUON, betas, loaded.rules["W_h1"], loaded.base_sizes, {"batch": 1, "tokens": 4})
    adam = derive_for(graph, ADAM)
    based = TrainingScale.noise_dominated(duration_exponent=MATCHED, mean_noise_ratio=0.125)
    assert parameterize(d, MUON, training=WEAK)["W_h1"].checked_ranges == ()
    assert parameterize(adam, ADAM, training=based)["W_h1"].checked_ranges == ()
    point = parameterize(adam, ADAM, training=replace(based, transfer_asserted=False))["W_h1"]
    assert point.checked_ranges == (("batch", 1, 1), ("tokens", 1, 1))
    assert groups(ADAM, (0.9, 0.99), point)[0]["lr"] == point.lr.value({"width": 1} | unit, 0.1)
    with pytest.raises(DerivationError, match=r"compared over batch in \[1, 1\] only, and the build's batch is 2"):
        groups(ADAM, (0.9, 0.99), point, sizes=twice)
    asserted = parameterize(d, MUON, training=based, base_betas=betas)["W_h1"]     # 1/8 is 0.72 filtered: the noise's
    assert asserted.checked_ranges == () and asserted.lr == parameterize(d, MUON, training=WEAK)["W_h1"].lr
    four = {"width": 1, "batch": 1, "tokens": 4}
    assert groups(MUON, betas, asserted, None, {"batch": 1, "tokens": 4})[0]["lr"] == asserted.lr.value(four, 0.1)


def test_a_build_at_a_range_s_end_renders_whatever_its_float_ratio():
    """The sizes are compared as given: a build of batch 10 from a base of 3 is inside [3, 10], though 3 times the
    float 10 / 3 is not 10."""
    graph, training = mlp(biases=False), TrainingScale(Mono.of(tokens="-1/2"), mean_noise_ratio=4,
                                                       axis_ranges=(("batch", 3, 10), ("tokens", 1, 1)))
    rule = parameterize(derive_for(graph, LION), LION, training=training, base_betas=(0.9, 0.99))["W_h1"]
    assert rule.checked_ranges == training.axis_ranges and Fraction(3) * Fraction(10 / 3) != 10
    ratios = {"width": 1, "batch": 10 / 3, "tokens": 1}
    (group,) = param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule}, ratios, 0.1,
                            optimizer=LION, graph=graph, base_betas=(0.9, 0.99),
                            base_axis_sizes={"batch": 3, "tokens": 1}, axis_sizes={"batch": 10, "tokens": 1})
    assert group["lr"] == rule.lr.value(ratios, 0.1)


def test_a_horizon_bound_record_needs_its_betas_eps_and_rendered_betas_above_half():
    """A rule carrying `sde.horizon_bound_record` certifies its base betas and eps, both clocks on B/D, and only the
    sizes whose rendered betas stay in [1/2, 1) (`adam_horizon_bound`: c_i h <= 1/2): `param_groups` refuses the rest."""
    from tensor_engine.sde import horizon_bound_record
    optimizer = Chain(Elementwise())
    graph = mlp(biases=False)
    rule = parameterize(derive_for(graph, optimizer), optimizer, training=ranged(Mono.of(tokens="-1/2")))["W_h1"]
    assert rule.one_minus_beta1 == rule.one_minus_beta2 == Mono.of(batch=1, tokens=-1)
    rule = replace(rule, decided=(horizon_bound_record((0.9, 0.85), 1e-8),))

    def groups(betas, eps, batch):
        return param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule},
                            {"width": 2, "batch": batch, "tokens": 1}, 0.1, optimizer=optimizer, graph=graph,
                            base_eps=eps, base_betas=betas, **built(batch))
    assert groups((0.9, 0.85), 1e-8, 2)[0]["betas"] == pytest.approx((0.8, 0.7))
    with pytest.raises(DerivationError, match="needs rendered betas >= 1/2"):
        groups((0.9, 0.85), 1e-8, 4)        # a 4x shorter run: 1 - beta2 = 0.6
    for betas, eps in (((0.9, 0.8), 1e-8), ((0.9, 0.85), 1e-6)):
        with pytest.raises(ValueError, match="moving-beta step bound was decided at other betas or eps"):
            groups(betas, eps, 2)
    rule = replace(rule, one_minus_beta1=Mono())        # a fixed b1: c1 grows with the run
    with pytest.raises(DerivationError, match="needs both beta clocks on the run's step clock"):
        groups((0.9, 0.85), 1e-8, 2)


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
                          base_weight_decay=0.0, **built(1, 4))
    assert groups[0]["betas"] == pytest.approx((0.9, 0.975))


def test_gradient_coupled_l2_one_step_is_gauge_invariant():
    optimizer = Chain(Identity(), gradient_coupled_l2=True)
    graph = mlp(biases=False)
    derivation = derive_for(graph, optimizer)
    training = ranged(Mono.of(tokens="-1/2"))
    rules = [parameterize(derivation, optimizer, gauge=gauge, training=training)
             for gauge in (MultiplierFree(), UnitInit())]
    ratios = {"width": 16, "batch": 2, "tokens": 2}
    effective = torch.full((4, 4), 0.25)
    effective_grad = torch.full((4, 4), 0.125)
    results = []
    for rendered in rules:
        rule = rendered["W_h1"]
        multiplier = rule.multiplier.value(ratios)
        parameter = torch.nn.Parameter(effective.clone() / multiplier)
        parameter.grad = effective_grad.clone() * multiplier
        groups = param_groups({"W_h1": parameter}, {"W_h1": rule}, ratios, 0.01,
                              optimizer=optimizer, graph=graph, base_weight_decay=0.1, base_betas=(0.9, 0.99),
                              **built(ratios["batch"], ratios["tokens"]))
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
    derived = schedule(transform, WEAK)
    stated = schedule(transform, TrainingScale(axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                                                mean_noise_ratio=1,
                                                stationary_mean_response=Mono.of(batch="1/2", tokens="-1/2"),
                                                integrated_covariance=Mono()))
    undeclared = replace(transform_rule_data(Orthogonal()), invariant_descent=None)
    underived = schedule(undeclared, filtered_noise(Orthogonal()))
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
    # noise-dominated over the ranges (A / sigma_B <= 1/8), also through each filter read (`threshold` > 1/8)
    assert all(threshold(t, betas=(0.9, 0.99)) > 1 / 8 for t in (Identity(memory_class="fixed"), Orthogonal()))
    passing = ranged(Mono.of(tokens="-1/2"), rho3=1e-9, eps_bias=1, stationary_response="centred", innovations=None)
    failing = ranged(Mono.of(tokens="-1/2"), rho3=1, eps_bias=1e-9, stationary_response="centred", innovations=None)
    passed = schedule(Identity(memory_class="fixed"), passing, betas=(0.9, 0.99))
    failed = schedule(Identity(memory_class="fixed"), failing, betas=(0.9, 0.99))
    assert passed.offset_certificate_status.value == "passed"
    assert failed.offset_certificate_status.value == "failed"
    passed_text = next(a.statement for a in passed.assumes if a.name == "fixed-memory offset condition")
    failed_text = next(a.statement for a in failed.assumes if a.name == "fixed-memory offset condition")
    assert "passes over the stated ranges" in passed_text
    assert "fails over the stated ranges" in failed_text

    unchecked = schedule(Identity(memory_class="fixed"), ranged(Mono.of(tokens="-1/2"), stationary_response="centred"))
    assert unchecked.offset_certificate_status.value == "unchecked"
    unchecked_text = next(a.statement for a in unchecked.assumes if a.name == "fixed-memory offset condition")
    assert "unchecked because the executed filter is not known" in unchecked_text

    joint = schedule(Orthogonal(), ranged(Mono.of(tokens="-1/2"), stationary_response="centred"), betas=(0.9, 0.99))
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
    assert "Paper proofs only" in response.statement and "(C5" in response.statement
    assert "Var M_K asymptotics" in response.statement and "Lemma N" not in response.statement
    for gap in ("beta-clock exponents", "frozen model is indifferent to the clocks", "moving-parameter SDE limit",
                "non-Gaussian innovations"):
        assert gap in scope.gaps, gap
    window = "uniform over the window when beta2 > 0 (betas not given, so not checked)"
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


UNDETERMINED_FIXED_SCALE = TrainingScale(Mono.of(tokens="-1/4"), mean_noise_ratio=0.25,
                                         axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)))
STRONG_FORCE = TrainingScale(axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)), mean_noise_ratio=2)


def test_an_undetermined_gaussian_schedule_is_not_called_derived_nor_proved():
    scale = UNDETERMINED_FIXED_SCALE
    result = schedule(FIXED_ADAM, scale)
    stated_only = schedule(FIXED_ADAM, with_innovations(scale, None))
    assert result.lr == Undetermined(NO_ISO_HORIZON_FAMILY)       # off the family: the joint scaling fails with it
    assert exponents(result) == exponents(stated_only)
    assert result.response_source == "transform_declared"
    assert not assumption(result, "iid Gaussian innovations, frozen parameter")
    assert CENTRED_RESPONSE_LAW in result.assumes
    (stays,) = assumption(result, "Gaussian response not derived")
    assert "violate 2 * mean_response - integrated_covariance = batch/tokens" in stays.statement
    assert "proved weak-force class does not apply" in stays.statement


def test_a_strong_force_reads_the_deterministic_step_off_the_family():
    """A fixed force dominates the per-step noise: the mean-dominated drift-only reading, refused off the family."""
    result = schedule(FIXED_ADAM, STRONG_FORCE)
    assert result.lr == Undetermined(NO_ISO_HORIZON_FAMILY)
    assert result.response_source == "transform" and FIXED_MEAN_DRIFT in result.assumes
    assert not assumption(result, "Gaussian response not derived")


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
    fixed = transform_rule_data(Elementwise(), memory_class=MemoryClass.FIXED, **records)
    assert slow.eps == (a if damping.first else b)
    assert schedule(fixed, scale, betas=(0.9, 0.99)).eps == b       # its filtered first moment noise-dominated too
    unread = schedule(fixed, scale).eps        # a first-grade damped quantity reads the filter's side: betas needed
    assert (unread == b) == (not damping.first)
    assert damping.first == (isinstance(unread, Undetermined) and "base betas not given" in unread.reason)


def test_forgetting_condition_all_memory_classes():
    result = schedule(Identity(), TrainingScale(axis_ranges=(("batch", 1, 2), ("tokens", 1, 2)), regime_change=True))
    assert FORGETTING_CONDITION in result.assumes


def test_tau_w_closed_form_matches_sum():
    transform = Identity()
    got = momentum_filter_tau(transform, (0.9, 0.99))
    weights = [1.0] + [0.9 ** k for k in range(1, 10000)]
    brute = sum(abs(x) ** 3 for x in weights) / sum(x * x for x in weights) ** 1.5
    assert got == pytest.approx(brute)


def test_parameterize_passes_transform_data():
    optimizer = Chain(Elementwise(memory_class=MemoryClass.HYBRID))
    rule = parameterize(derive_for(mlp(biases=False), optimizer), optimizer, training=ranged())["W_h1"]
    assert rule.one_minus_beta1 == Mono()
    assert rule.one_minus_beta2 == Mono.of(batch=1, tokens=-1)


@pytest.mark.parametrize("training", [ranged, lambda: TrainingScale.noise_dominated(duration_exponent=None)])
@pytest.mark.parametrize("inner", [ADAM, LION, Chain(Elementwise(damped=False), "sign"), MUON])
def test_parameterize_passes_normalised_sphere_rule_data(inner, training):
    """The engine derives fixed memory for a normalised sphere step: no beta clock moves, also under the execution
    convention (`TrainingScale.noise_dominated`); its schedule is its rule data's."""
    optimizer = Sphere(inner)
    derivation = derive_for(mlp(biases=False), optimizer)
    rule = parameterize(derivation, optimizer, training=training())["W_h1"]
    assert rule.memory_class == "fixed"
    assert rule.one_minus_beta1 == Mono()
    assert rule.one_minus_beta2 == Mono()
    r = derivation.params["W_h1"]
    data = optimizer.rule_data_for(r.param, r.geometry)
    assert rule.response_source == schedule(data, training(), exposure=rule.exposure).response_source


def _sphere_data(inner, per="matrix", step="normalized"):
    optimizer = Sphere(inner, per=per, step=step)
    r = derive_for(mlp(biases=False), optimizer).params["W_h1"]
    return optimizer.rule_data_for(r.param, r.geometry)


@pytest.mark.parametrize("per", ["matrix", "row"])
def test_a_sphere_normalised_muon_keeps_its_invariant_descent(per):
    """Muon over its own norm per matrix or per row keeps the quintic's equivariance and positivity: it derives at the
    weak force below its filter's threshold and at a dominant mean; a tangent step is no function of its state alone."""
    data = _sphere_data(MUON, per)
    assert data.monotonicity is None
    assert data.invariant_descent == MUON.transform.invariant_descent.normalised(per == "row")
    for scale in (filtered_noise(data), SIGNAL):     # the unconstrained step's rules
        assert schedule(data, scale).lr == schedule(MUON.transform, scale).lr
    weak = schedule(data, filtered_noise(data))
    kept = ROW_NORMALISED_DESCENT if per == "row" else NORMALISED_DESCENT
    assert data.invariant_descent.premises == (MUON.transform.invariant_descent.why, kept)
    assert is_mono(weak.lr) and {*data.invariant_descent.premises, ISOTROPIC_INNOVATIONS} <= set(weak.assumes)
    assert _sphere_data(MUON, step="tangent").invariant_descent is None


@pytest.mark.parametrize("rank", ["one", Mono.of(width="1/2")], ids=str)
@pytest.mark.parametrize("orthogonaliser", list(Orthogonaliser), ids=str)
def test_a_spectral_step_with_a_capped_rank_is_refused_at_the_weak_force_only(rank, orthogonaliser):
    """Both susceptibility certificates read Gaussian innovations nondegenerate over the entries, which a per-step
    gradient of counted rank below the fans is not (executed: tests/test_orthogonaliser.py): a cap is refused where
    it leaves the counted rank below the parameter's fans, and without a geometry or base counts to read them. The
    deterministic step at a dominant mean reads no noise law and keeps the full-rank rule."""
    from tests.derivation_grid import _rank_graph
    capped, full = (Orthogonal(rank=r, orthogonaliser=orthogonaliser) for r in (rank, "full"))
    assert capped.cap is not None and full.cap is None
    weak = schedule(capped, filtered_noise(capped))
    assert isinstance(weak.lr, Undetermined) and "cap binds its counted gradient rank" in weak.lr.reason
    counted = _rank_graph("dense", 256, Mono.of(width=2))       # W: 64 x 64 along the width, 256 uses along width^2
    # the hidden weight's fans are the width; the MLP declares no base counts, so a cap of the fans' exponent binds
    for graph, name, cap, binds in ((mlp(biases=False), "W_h1", rank, True),
                                    (mlp(biases=False), "W_h1", Mono.of(width=1), True),
                                    (counted, "W", Mono.of(width=1), False)):
        optimizer = Chain(Orthogonal(rank=cap, orthogonaliser=orthogonaliser))
        r = derive_for(graph, optimizer).params[name]
        data = optimizer.rule_data_for(r.param, r.geometry)
        assert data.rank_capped == binds and transform_rule_data(data.transform).rank_capped
        assert isinstance(schedule(data, filtered_noise(data)).lr, Undetermined) == binds
    rows = Dual(kind="rows")       # a vector block's one direction is its full rank
    assert rows.cap is not None and not rows.spectral and is_mono(schedule(rows, filtered_noise(rows)).lr)
    assert is_mono(schedule(full, filtered_noise(full)).lr)
    assert schedule(capped, SIGNAL).lr == schedule(full, SIGNAL).lr and is_mono(schedule(full, SIGNAL).lr)


def test_a_counted_rank_below_the_fans_caps_an_auto_rank():
    """A rank "auto" resolves the counted uses into the cap `cap_binds` reads: it binds exactly where the counted
    rank (`read_rank`) is below the read fans on some ray (16 fixed uses: W's, not the unit-fan layers')."""
    from tensor_engine.calculus import read_rank
    from tests.derivation_grid import rank_cases
    make, auto = next((make, optimizer) for label, make, optimizer in rank_cases()
                      if label == "rank auto dense R=16 (fixed) / muon")
    binds = {}
    for name, r in derive_for(make(), auto).params.items():
        below = not r.geometry.read_fan_in.min(r.geometry.fan_out).le(read_rank(r.geometry, None).size)
        binds[name] = auto.rule_data_for(r.param, r.geometry).rank_capped
        assert binds[name] == below
    assert set(binds.values()) == {True, False}


@pytest.mark.parametrize("orthogonaliser", list(Orthogonaliser), ids=str)
def test_a_counted_rank_below_fixed_fans_is_capped_at_the_base(orthogonaliser):
    """Fixed 128 x 128 fans and a fixed use count share an exponent (none), so only the base counts tell a rank-8
    gradient from a full one: eight outer products a step refuse the noise side, 128 or more derive it. A declared
    fixed rank states no base value and reads the same counts; a declared rank one they contradict is refused, and
    uses at different routed shares read no count, so a declared cap binds there."""
    def derived(rank, uses):
        optimizer = Chain(Orthogonal(rank=rank, orthogonaliser=orthogonaliser))
        graph = Graph(uses=Mono())
        d = graph.dim("d", base_size=128)
        hidden = graph.act(graph.linear(graph.input("x", d, encoding="dense"), d, "W", base_uses=uses), "tanh")
        graph.loss(graph.linear(hidden, d, "head", base_uses=uses))
        return optimizer, derive_for(graph, optimizer).params["W"]

    def data(rank, uses):
        optimizer, r = derived(rank, uses)
        return optimizer.rule_data_for(r.param, r.geometry)
    for rank, (uses, capped) in itertools.product(("auto", ExactRank(ONE)), ((8, True), (128, False), (512, False))):
        counted = data(rank, uses)
        lr = schedule(counted, filtered_noise(counted)).lr
        assert counted.rank_capped == capped == isinstance(lr, Undetermined)
        assert not capped or "along an axis or at the base build" in lr.reason
    with pytest.raises(DerivationError, match="rank 'one'.*the declared counts read a gradient of rank 8 at the base"):
        data("one", 8)
    optimizer, r = derived(ExactRank(ONE), 512)
    mixed = replace(r.geometry, routed=(Share(Mono(), Fraction(1, 2)), None))
    assert optimizer.rule_data_for(r.param, mixed).rank_capped


def test_a_sphere_normalised_adam_is_refused_at_the_weak_force_and_derives_at_a_dominant_mean():
    data = _sphere_data(ADAM)
    assert data.invariant_descent is None
    weak = schedule(data, filtered_noise(data))
    assert isinstance(weak.lr, Undetermined) and "reads a running second moment of its own" in weak.lr.reason
    assert schedule(data, SIGNAL).lr == schedule(transform_rule_data(Elementwise(damped=False, memory_class="slow")),
                                                 SIGNAL).lr     # degree 0 at a dominant mean: the drift-only rule


def test_innovations_do_not_reach_a_sphere_normalised_step():
    optimizer = Sphere(ADAM)
    derivation = derive_for(mlp(biases=False), optimizer)
    training = [ranged(Mono.of(tokens="-1/2"), stationary_response="centred", innovations=law)
                for law in (None, "gaussian")]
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
    # the run-noise comparison a fixed clock drops binds no build: only the step's, which moves along the batch
    assert result.checked_ranges == (("batch", 1 / 16, 16),)
    assert schedule(Identity(), replace(scale, axis_ranges=(("batch", 1 / 16, 1 / 8), ("tokens", 1, 1)))
                    ).checked_ranges == (("batch", 1 / 16, 1 / 8), ("tokens", 1, 1))
    graph, optimizer = mlp(biases=False), Chain(Identity(memory_class="fixed"))
    rule = parameterize(derive_for(graph, optimizer), optimizer, training=scale)["W_h1"]
    longer = {"width": 1, "batch": 1, "tokens": 2}
    (group,) = param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule}, longer, 0.1,
                            optimizer=optimizer, graph=graph, base_betas=(0.9, 0.99),
                            base_axis_sizes={"batch": 1, "tokens": 1}, axis_sizes={"batch": 1, "tokens": 2})
    assert group["lr"] == rule.lr.value(longer, 0.1)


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
    (Elementwise(memory_class="fixed"), replace(WEAK, stationary_response="centred"), HALF, HALF),
])
def test_step_rms_hand_derived(transform, scale, lr, update):
    exps = schedule(transform, scale)
    assert (exps.lr, exps.update) == (lr, update)


def test_fixed_adam_centred_at_a_stated_ratio():
    """A stated A/sigma under a stated centred response: at base betas, on a tokens sweep below the filter's
    threshold, lr and step RMS are the asserted side's; without betas its linear readout keeps the lr and its step RMS
    is undetermined."""
    adam, centred = Elementwise(memory_class="fixed"), replace(WEAK, stationary_response="centred")
    asserted = schedule(adam, centred)
    stated = filtered_noise(adam, (0.9, 0.999), centred)
    assert stated.mean_noise_ratio is not None and not stated.noise_asserted
    decided = schedule(adam, stated, betas=(0.9, 0.999))
    assert (decided.lr, decided.update) == (asserted.lr, asserted.update) and is_mono(decided.update)
    unread = schedule(adam, stated)
    assert unread.lr == asserted.lr and "side is not decided" in unread.update.reason


def test_heavy_ball_decay_carries_its_gain():
    # slow SGD: decay matches the drift's response, its first moment a + D - B = B^-1 D^(1/2) (heavy ball's gain);
    # executed in `test_heavy_ball_decay_equilibrium_is_iso_horizon`
    assert schedule(Identity(), WEAK).weight_decay == Mono.of(batch=-1, tokens="1/2")


def test_step_rms_undetermined():
    # no fixed-memory matching with the mean dominant: lr and step both undetermined, with the same reason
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
    # a clock 1/B is not a power of B/D: with constants dropped it compares with 1/steps only up to Theta(1)
    other = transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(Mono.of(batch=-1), DRIFT))
    exps = schedule(other, slow_scale)
    assert exps.lr == HALF and isinstance(exps.update, Undetermined)
    assert "is not a power of B/D" in exps.update.reason
    assert FILTERED_RMS not in exps.assumes


def _geometric(transform) -> bool:
    filt = transform.momentum_filter((0.9, 0.99))
    return len(filt.taps) == len(filt.tails) == 1


# every executed transform whose step scales with one geometric first-moment filter (the flag sets `sde._filter_gain`),
# plus grafts, whose scale is the norm's (a mixture's flag is its inner's: docs/todo.md)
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
    assert _filter_gain(transform_rule_data(filtered), (DRIFT, DRIFT), None) == ((-DRIFT) if lasting else Mono(), None)


@pytest.mark.parametrize("coefficients, gain", [
    # h_0 = a, h_j = c beta^j on the clock B/D: the gain is the least of a's order and c's minus the run's K steps
    (lambda beta: (1.0, (1 - beta) ** 2), Mono()),          # a = 1 leads c K = (B/D)^1
    (lambda beta: ((1 - beta) ** 2, (1 - beta) ** 2), DRIFT),   # c K = B/D leads a = (B/D)^2
    (lambda beta: (-1.0, 1.0), -DRIFT),                     # c K = D/B leads the negative tap
    (lambda beta: (0.0, 1.0), -DRIFT),                      # no head tap
], ids=["mixed", "squared", "negative", "zero"])
def test_a_filters_gain_is_read_from_its_exact_leading_parts(coefficients, gain):
    assert _filter_gain(transform_rule_data(_sgd_filtered(coefficients)), (DRIFT, DRIFT), None) == (gain, None)


def test_a_gain_whose_leading_parts_may_cancel_is_refused():
    # h_0 = -1 against c K = beta / (1 - beta) (1 - beta) = Theta(1): the sum -(1 - beta) cancels at leading order
    gain, error = _filter_gain(transform_rule_data(_sgd_filtered(lambda beta: (-1.0, 1 - beta))), (DRIFT, DRIFT),
                               None)
    assert gain is None and "may cancel" in error
    assert isinstance(schedule(_sgd_filtered(lambda beta: (-1.0, 1 - beta)), WEAK).lr, Undetermined)


def test_a_gain_whose_sign_the_base_betas_set_is_read_at_the_given_betas():
    """h_0 = 1, h_j = c beta1^j with c = (beta2 - beta1) / (1 - beta1), order 0 on equal clocks: c K = D/B leads, its
    sign set by the base betas, so the gain is read at given betas (as `_squared_weight_ratio` reads v) and refused
    without them."""
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):
        class Constructed(Identity):
            def step_scale_filter(self, betas):
                return Filter.geometric(1.0, (betas[1] - betas[0]) / (1 - betas[0]), betas[0])
    data = transform_rule_data(Constructed())
    assert _filter_gain(data, (DRIFT, DRIFT), (0.9, 0.99)) == (-DRIFT, None)
    gain, error = _filter_gain(data, (DRIFT, DRIFT), (0.99, 0.9))
    assert gain is None and "not positive" in error
    gain, error = _filter_gain(data, (DRIFT, DRIFT), None)
    assert gain is None and "may cancel (signs ['None'])" in error


POINTS = ((16, 2048), (64, 2048), (16, 8192), (64, 32768))      # B, D: k = D/B from 32 to 512 steps


FIXED_CENTRED = {"stationary_response": "centred", "duration_exponent": MATCHED}
ASSERTED = {"duration_exponent": MATCHED}
DECLARED = dict(stationary_mean_response=HALF, integrated_covariance=Mono())


@pytest.mark.parametrize("data, extra, power, mean", [
    (Elementwise(memory_class="fixed"), FIXED_CENTRED | {"betas": (0.9, 1 - 1e-6)}, 0, 0.01),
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
    extra = dict(extra)
    betas = extra.pop("betas", None)       # a fixed filter's side is read at its executed betas over the run points
    ranges = tuple((axis, min(point[i] for point in POINTS), max(point[i] for point in POINTS))
                   for i, axis in enumerate(("batch", "tokens")))
    exps = schedule(data, TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=ranges, mean_noise_ratio=mean, **extra),
                    betas=betas)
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
    ball's gain (master's wd D^-1/2), the rendered wd times the rendered 1 - beta1 ratio."""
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
    Without the gain (master's wd D^-1/2) the run follows the same relaxation at lr wd k moved by B/D, so it misses the
    base for the predicted reason."""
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


@pytest.mark.parametrize("transform", [Identity(), Elementwise(), LION.transform], ids=str)
@pytest.mark.parametrize("zero_init", [False, True])
def test_decay_moves_the_weight_by_the_displacement(transform, zero_init):
    """Decay the size of the update: lr wd moves a weight of trained scale s by s K lr wd = Delta over the run, s the
    larger of the init's (Theta(1) along batch and tokens) and Delta, so s = 1 for a nonzero init and Delta for a zero
    one; wd = (lr wd) / lr. (At an expert's data Delta grows with experts at fixed tokens: it crosses the init.)"""
    unit, moved = (schedule(transform, replace(WEAK, displacement=delta), zero_init=zero_init)
                   for delta in (Mono(), DISPLACEMENT))
    for point in ({"batch": 16, "tokens": 4096}, {"batch": 64, "tokens": 2048}):
        delta = DISPLACEMENT.value(point)
        trained = delta if zero_init else 1.0
        moved_by = moved.weight_decay_decoupled.value(point) / unit.weight_decay_decoupled.value(point) * trained
        assert moved_by == pytest.approx(delta)
        assert moved.weight_decay.value(point) == pytest.approx(
            moved.weight_decay_decoupled.value(point) / moved.lr.value(point))


def test_decay_at_an_expert_refuses_where_the_displacement_crosses_the_init():
    """At an expert's data Delta grows with experts at fixed tokens, so it crosses the init's scale."""
    _, moved = _displaced(Identity(), zero_init=False)
    assert isinstance(moved.weight_decay, Undetermined) and "cross" in moved.weight_decay.reason


def test_decay_under_a_displacement_needs_the_init_and_comparable_scales():
    no_init = schedule(Identity(), replace(WEAK, displacement=DISPLACEMENT))
    assert isinstance(no_init.lr, Mono) and isinstance(no_init.weight_decay, Undetermined)
    assert "whether the parameter starts at zero" in no_init.weight_decay_decoupled.reason
    crossing = schedule(Identity(), replace(WEAK, displacement=Mono.of(batch="1/4", tokens="-1/2")),
                        zero_init=False)
    assert "cross" in crossing.weight_decay.reason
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


@pytest.mark.parametrize("displacement, determined", [(DISPLACEMENT, True), (Mono.of(tokens="1/2"), False)])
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
    """p11 Thm 5.1 (fuzzer case "p11 one step"): one step at fixed A gives eta* ~ B^((d+1)/2), a loss optimum off the
    iso-horizon family (K = 1 fixed); the engine gave B^1/2 (SGD) and B^0 (Adam)."""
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
    return _memory_error(transform_rule_data(_tailed(ratio), memory_clocks=clocks), clocks, betas)


def _ratio_near_one(ratio, clocks, base, t=1e-8):
    """r at clocks g_i = base_i t^p_i (p = 0 on a fixed clock), t small: the independent numeric reading."""
    return ratio(*(1 - g * t ** float(horizon_power(clock)) for g, clock in zip(base, clocks)))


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
        assert "is not in (0, 1) near beta = 1" in error


def test_off_path_clocks_need_the_tails_sign_at_every_positive_powers():
    """Clocks 1/B are not powers of B/D: a sign must hold at all positive powers, which (1, 1/2) breaks for the probe;
    a plain EMA at beta1 holds everywhere."""
    off = Mono.of(batch=-1)
    assert not 0 < _ratio_near_one(_probe, (DRIFT, DRIFT / 2), (0.5, 0.1)) < 1
    assert "is not in (0, 1) near beta = 1" in _memory_refusal(_probe, MemoryClocks(off, off), (0.5, 0.9))
    assert _memory_refusal(lambda beta1, beta2: beta1, MemoryClocks(off, off), (0.5, 0.9)) is None


@pytest.mark.parametrize("first, second", [(DRIFT, DRIFT), (DRIFT, Mono()), (Mono(), DRIFT)],
                         ids=["both", "beta1", "beta2"])
def test_a_mixed_tail_moves_iff_its_gap_vanishes(first, second):
    """r = beta1 beta2, gap g1 + g2 - g1 g2: it moves iff both clocks move; a moving tail is required by a moving first
    clock and refused on a fixed one (read numerically from r near t = 0)."""
    ratio = (lambda beta1, beta2: beta1 * beta2)
    moves = 1 - _ratio_near_one(ratio, (first, second), (0.1, 0.01)) < 1e-6
    error = _memory_refusal(ratio, MemoryClocks(first, second), (0.9, 0.99))
    assert (error is None) == (moves == (first != Mono()))


def test_the_memory_check_refusals():
    """g1 - 2 g2 at base gaps (1/2, 1/4) on equal clocks has a vanishing leading part; r = -beta1 is outside (0, 1)."""
    assert "vanishes at the given betas" in _memory_refusal(_probe, MemoryClocks(DRIFT, DRIFT), (0.5, 0.75))
    assert "is not in (0, 1) near beta = 1" in _memory_refusal(lambda beta1, beta2: -beta1, MemoryClocks(DRIFT, DRIFT))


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


def test_a_tail_gap_whose_move_depends_on_off_path_powers_is_refused():
    """Off B/D clocks 1/B, 1 - r = g1 / (2 (g1 + g2)) vanishes at powers p1 > p2 only: undecidable, a stated refusal;
    g1^2 / g2 vanishes wherever r stays in (0, 1) near beta = 1, which fails at p2 > 2 p1."""
    off = Mono.of(batch=-1)
    assert "depends on the moving gaps' powers" in _memory_refusal(_split, MemoryClocks(off, off), (0.9, 0.99))
    assert "is not in (0, 1) near beta = 1" in _memory_refusal(_quotient, MemoryClocks(off, off), (0.9, 0.99))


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
    gain, error = _filter_gain(transform_rule_data(_sgd_filtered(lambda beta: (1.0, root(beta)))), (DRIFT, DRIFT),
                               None)
    assert gain is None and "not evaluated at symbolic betas" in error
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
    its own clock where a clock pair splits them (alpha = min(2 p1, p2), p15 (7.20))."""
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


# ----- the readout's accumulated covariance alpha at the weak force (docs/research/optimizer_calculus.md) -----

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
    v, negative, error = _squared_weight_ratio(_clocked(transform, a1, a2), (DRIFT * a1, DRIFT * a2), None)
    assert error is None and negative is False
    assert v == DRIFT * alpha(a1, a2)


def test_a_fixed_clock_has_no_accumulated_covariance_and_reads_its_taps_at_the_executed_betas():
    for transform in (Elementwise(), Elementwise(damped=False), Orthogonal(), Identity()):
        data = _clocked(transform, 0)
        assert _squared_weight_ratio(data, (Mono(), Mono()), (0.9, 0.99)) == (Mono(), False, None)
        assert _squared_weight_ratio(data, (Mono(), Mono()), None) == (Mono(), False, None)     # signed on (0, 1)
    # MARS-Lion's second weight (1 + g) b1 (1 - b2) - g (1 - b1) is negative at (0.9, 0.99), positive at (0.95, 0.95)
    mars = transform_rule_data(Corrected(Elementwise(damped=False)))
    assert [_squared_weight_ratio(mars, (Mono(), Mono()), betas)[1] for betas in ((0.9, 0.99), (0.95, 0.95), None)] \
        == [True, False, None]


@pytest.mark.parametrize("a", [Fraction(1, 12), Fraction(5, 12), Fraction(7, 9)], ids=str)
def test_the_reading_is_exact_off_the_probes_asymptotics(a):
    """A slow gap read off two probes by a slope misreads small clocks; the leading monomials do not: Lion's argument
    on (B/D)^a has alpha = min(2 a, a) = a (p15 (7.20)), lr = (B/D)^((1 + a)/2)."""
    rule = ref.at_matched_horizon(_clocked(Elementwise(damped=False), a), WEAK, betas=(0.9, 0.999))
    assert rule.lr == JOINT_CLOCK_ALGEBRA.exponent(kappa=DRIFT * a, unit=DRIFT)[0]


def test_a_filter_that_ignores_its_declared_clock_is_refused():
    # Muon's fixed momentum under a slow override: the executed filter does not move with 1 - beta1 = B/D
    data = transform_rule_data(Orthogonal(), memory_class="slow")
    v, _, error = _squared_weight_ratio(data, (DRIFT, DRIFT), None)
    assert v is None and "does not follow its declared first-moment clock" in error


DEGREE_ZERO = [Elementwise(damped=False), Dual(kind="sign"), Dual(kind="rows"), Dual(kind="columns"),
               Orthogonal(orthogonaliser="exact_polar")]


@pytest.mark.parametrize("a", [Fraction(0)] + QUARTERS, ids=str)
@pytest.mark.parametrize("transform", DEGREE_ZERO, ids=lambda t: getattr(t, "kind", t.name))
def test_a_degree_zero_readout_follows_the_joint_clock_algebra(transform, a):
    """lr = (1 + alpha)/2 in B/D (claim post_filter_joint_clock_algebra at kappa = alpha), alpha = min(a, 1) for the
    EMA-type filters of sign, Lion and Muon's Nesterov momentum; p16 section 10 for sign (unverified). A fixed filter
    is read below its threshold, its first moment noise-dominated."""
    scale = filtered_noise(_clocked(transform, a))
    rule = ref.at_matched_horizon(_clocked(transform, a), scale)
    kappa = DRIFT * min(a, 1)
    assert rule.lr == JOINT_CLOCK_ALGEBRA.exponent(kappa=kappa, unit=DRIFT)[0]
    assert rule.weight_decay == DRIFT - rule.lr
    if kappa != DRIFT:
        # a filter faster than the run: the response's integrated covariance carries the step noise, response
        # Gamma / 2 = -v / 2 for a degree-0 readout, no lifetime gain; the coupled-L2 balance is for slow memory only
        response = kappa * Fraction(-1, 2)
        assert rule.step_diffusion == SDE_STEP_DIFFUSION.exponent(lr=rule.lr, response=response, gain=Mono())[0]
        coupled = schedule(_clocked(transform, a), scale, parameter_scale=Mono()).weight_decay_gradient_coupled
        assert isinstance(coupled, Undetermined) and "fast-clock" in coupled.reason


@pytest.mark.parametrize("a", QUARTERS, ids=str)
def test_a_linear_readout_reads_its_gain_not_its_alpha(a):
    """p_a = 1: Gamma is the DC gain squared, so alpha drops out. Adam over a concentrated sqrt(v): lr = (B/D)^1/2 at
    every clock; heavy ball (gain (1 - beta)^-1 = (D/B)^min(a, 1), noise B^-1/2): p15 (4.6) with u = -alpha/2,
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
    rule = schedule(LION.transform, filtered_noise(LION.transform, (0.9, 0.99)), betas=(0.9, 0.99))
    assert rule.response_source == "transform_declared"
    names = {s.name for s in rule.assumes}
    assert {FAST_STATE_DIFFUSION_LIMIT, NONDEGENERATE_INNOVATIONS, SIGN_SUSCEPTIBILITY,
            SIGN_MONOTONICITY.why} <= set(rule.assumes)
    assert "Mehler covariance sandwich" in names and "fixed-memory offset condition" in names
    for transform in (Dual(kind="rows"), Orthogonal(orthogonaliser="exact_polar")):
        rule = schedule(transform, filtered_noise(transform))
        assert NORM_GRADIENT_SUSCEPTIBILITY in rule.assumes and SIGN_SUSCEPTIBILITY not in rule.assumes


def _long_run(rule) -> str:
    (stated,) = [s for s in rule.assumes if s.name == "nonzero long-run covariance"]
    return stated.statement


def test_a_fixed_filter_states_a_nonzero_long_run_covariance_where_its_taps_are_negative_or_unchecked():
    # MARS-Lion's corrected argument at base betas (0.9, 0.99): its second tap is negative
    mars = Corrected(Elementwise(damped=False))
    assert min(mars.momentum_filter((0.9, 0.99)).taps) < 0
    fixed = schedule(mars, filtered_noise(mars, (0.9, 0.99)), betas=(0.9, 0.99))
    assert fixed.lr == JOINT_CLOCK_ALGEBRA.exponent(kappa=Mono(), unit=DRIFT)[0]
    assert "a negative weight at the executed base betas (0.9, 0.99)" in _long_run(fixed)
    assert "depends on base betas not given" in _long_run(schedule(mars, WEAK))
    assert "Mehler covariance sandwich" in {s.name for s in schedule(LION.transform, WEAK).assumes}


@pytest.mark.parametrize("a1, a2, betas, outcome", [
    (1, 1, None, DRIFT),                                   # the run's filter (v = B/D): no certificate needed
    (1, Fraction(1, 2), None, DRIFT * Fraction(3, 4)),     # h_1 led by +(1 + g) (1 - b2): weights nonnegative
    (Fraction(1, 4), Fraction(1, 2), None, "a negative weight"),     # h_1 led by -g (1 - b1)
    (Fraction(1, 2), Fraction(1, 2), None, "depends on base betas"),  # one order: the sign is the constants'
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
    assert isinstance(rule.lr, Undetermined) and "a negative weight" in rule.lr.reason
    assert rule.response_source == "underived"


@pytest.mark.parametrize("data, refutation", [
    # the shipped quintic Newton-Schulz is not monotone (`newton_schulz.QUINTIC_MONOTONICITY`, a witness), here
    # without its invariant descent
    (dataclasses.replace(transform_rule_data(Orthogonal()), invariant_descent=None),
     "newton-schulz quintic not monotone"),
    # an even readout (|m| / ||m||: J_1 T = 0, no drift), declared not monotone and of no invariant descent
    (dataclasses.replace(transform_rule_data(Elementwise(damped=False)), invariant_descent=None,
                         monotonicity=Monotonicity(False, Stated(
                             "even readout",
                             "T(-m) = T(m), so E[T(R) R] = 0: J_1 T = 0 and the mean response has no linear part."))),
     "even readout"),
], ids=["quintic", "even"])
def test_a_readout_without_a_positive_susceptibility_is_refused(data, refutation):
    """Refused as underived, its refutation (`Monotonicity.why`) stated, and what is missing named."""
    rule = schedule(data, filtered_noise(data))
    assert isinstance(rule.lr, Undetermined) and "stationary response and integrated covariance are underived: its " \
        "readout is not declared monotone, and it declares no invariant descent" in rule.lr.reason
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


UNASSERTED = TrainingScale.noise_dominated(duration_exponent=None)


def at_ratio(x, duration_exponent=None, axis="tokens"):
    """`noise_dominated` at a stated base A/sigma with the transfer compared (``transfer_asserted`` off) over a sweep
    of ``axis`` (`swept`): tokens for a ratio below the filter's threshold, batch for one above it."""
    based = TrainingScale.noise_dominated(duration_exponent=duration_exponent, mean_noise_ratio=x)
    return swept(replace(based, transfer_asserted=False), axis)


REGIME_CASES = [(Orthogonal(), None), (Orthogonal(orthogonaliser="exact_polar"), None),
                (Orthogonal(branch="linear"), None), (LION.transform, (0.9, 0.99))]


@pytest.mark.parametrize("transform, betas", REGIME_CASES, ids=str)
def test_a_fixed_filter_reads_its_first_moment_s_side_at_its_exact_constants(transform, betas):
    """Below the filter's threshold sqrt(S2) / |S1| the joint weak-force law; between it and 1 at every corner (per-step
    noise, the filtered mean dominant) and at a dominant mean the deterministic step, the slow-memory drift-only rule
    of its grade. A side checked at one point is that build's; an asserted transfer's (`noise_dominated`) must be the
    noise's there, and a base the filter lifts to its mean's side is refused (lengthening the run would cross back
    unchecked). An axis held at a point beside a swept one is a checked sweep."""
    below = threshold(transform, betas)
    assert below < 1 / 4      # the corners' (B/D)^1/2 span 1/32 .. 1/8: a ratio in (32 below, 8) is lifted at each
    noise = schedule(transform, at_ratio(below / 2), betas=betas)
    asserted = schedule(transform, UNASSERTED, betas=betas)      # the assertion covers the filtered read, unchecked
    assert asserted.lr == noise.lr and FIXED_MEAN_DRIFT not in asserted.assumes
    (stated,) = assumption(asserted, "filtered first-moment dominance")
    assert f"mean-dominated above A/sigma = {below:.4g}; the caller asserts A/sigma below it" in stated.statement
    assert "not checked" in stated.statement
    lifted = schedule(transform, replace(SIGNAL, mean_noise_ratio=16 * below ** 0.5), betas=betas)
    assert lifted.one_minus_beta1 == Mono() and FIXED_MEAN_DRIFT in lifted.assumes
    for x, side in ((below / 2, noise), (below ** 0.5, lifted)):
        based = TrainingScale.noise_dominated(duration_exponent=None, mean_noise_ratio=x)
        asserted, point = (schedule(transform, scale, betas=betas)
                           for scale in (based, replace(based, transfer_asserted=False)))
        assert point.lr == side.lr and (FIXED_MEAN_DRIFT in point.assumes) == (side is lifted)
        assert asserted.checked_ranges == () and point.checked_ranges == based.axis_ranges
        if side is noise:
            assert asserted.lr == noise.lr
        else:
            assert "mean-dominated at the base point, against the noise side asserted" in asserted.lr.reason
    for axis in (0, 1):
        ranges = tuple((name, low, high if i == axis else low) for i, (name, low, high) in enumerate(SIGNAL.axis_ranges))
        partial = schedule(transform, replace(SIGNAL, mean_noise_ratio=16 * below ** 0.5, axis_ranges=ranges),
                           betas=betas)
        assert partial.lr == lifted.lr and FIXED_MEAN_DRIFT in partial.assumes
    mean = schedule(transform, SIGNAL, betas=betas)
    drift = schedule(replace(transform, memory_class="slow"), SIGNAL, betas=betas)
    assert noise.response_source == "transform_declared" and sde.matched_horizon(noise.lr) == MATCHED
    assert FIXED_MEAN_DRIFT not in noise.assumes
    for rule in (lifted, mean):
        assert FIXED_MEAN_DRIFT in rule.assumes and is_mono(rule.lr) and rule.lr == drift.lr
        assert isinstance(rule.step_diffusion, Undetermined) and "not linear" in rule.step_diffusion.reason
    assert mean.weight_decay == drift.weight_decay      # eps differs where the slow filter's gain moves it


def test_unread_filter_sums_decide_no_side():
    """Lion's filter reads its betas. Without them a stated ratio decides no side: refused, where the same ratio at
    betas (0.9, 0.99) is the mean's; the assertion derives, naming the threshold as not evaluated; a dominant per-step
    mean keeps its side, the filter's taps nonnegative at every beta."""
    lion, betas = LION.transform, (0.9, 0.99)
    unread = "(base betas not given, and its filter reads them)"
    scale = at_ratio(threshold(lion, betas) ** 0.5, axis="batch")      # between Lion's threshold and 1 at each corner
    rule = schedule(lion, scale)
    assert rule.lr == Undetermined(f"transform lion: its fixed filter's side is not decided {unread}: it is read from "
                                   "its exact sums or the caller's assertion (`TrainingScale.noise_dominated`)")
    (dominance,) = assumption(rule, "filtered first-moment dominance")
    assert f"a threshold not evaluated {unread}: its side is not decided" in dominance.statement
    assert FIXED_MEAN_DRIFT not in rule.assumes
    read = schedule(lion, scale, betas=betas)
    assert FIXED_MEAN_DRIFT in read.assumes and is_mono(read.lr)
    asserted = schedule(lion, UNASSERTED)
    (dominance,) = assumption(asserted, "filtered first-moment dominance")
    assert f"a threshold not evaluated {unread}; the caller asserts" in dominance.statement
    assert asserted.lr == schedule(lion, UNASSERTED, betas=betas).lr and FIXED_MEAN_DRIFT not in asserted.assumes
    mean = schedule(lion, SIGNAL)
    (dominance,) = assumption(mean, "filtered first-moment dominance")
    assert "its taps are nonnegative at every base beta" in dominance.statement
    assert mean.lr == schedule(lion, SIGNAL, betas=betas).lr and FIXED_MEAN_DRIFT in mean.assumes


def test_a_side_checked_at_one_point_is_that_build_s_and_an_asserted_transfer_s():
    """Muon's lift is 5.74: A/sigma = 1/8 at the base is 0.72 filtered, the noise's, and 1.43 at four times the batch.
    The base point decides its own build (the range `param_groups` holds it to); under `noise_dominated` the
    transfer's side is asserted and no range binds. A range that crosses is refused, one that stays below derives,
    and a batch held at a point beside a swept duration is a checked sweep (A/sigma = 1/2, filtered mean
    throughout)."""
    muon, weak = Orthogonal(), Mono.of(tokens="-1/2")
    based = TrainingScale.noise_dominated(duration_exponent=MATCHED, mean_noise_ratio=0.125)
    asserted, point = schedule(muon, based), schedule(muon, replace(based, transfer_asserted=False))
    assert asserted.lr == point.lr == schedule(muon, WEAK).lr and FIXED_MEAN_DRIFT not in point.assumes
    assert asserted.checked_ranges == () and point.checked_ranges == (("batch", 1, 1), ("tokens", 1, 1))
    (dominance,) = assumption(asserted, "filtered first-moment dominance")
    assert "the transferred run's side is asserted (`transfer_asserted`)" in dominance.statement

    def ranged_to(batch, tokens, ratio, gamma=MATCHED):
        return schedule(muon, TrainingScale(weak, axis_ranges=(("batch", 1, batch), ("tokens", 1, tokens)),
                                            mean_noise_ratio=ratio, duration_exponent=gamma))
    assert "A and noise cross inside the stated axis ranges" in ranged_to(4, 1, 0.125).lr.reason
    assert ranged_to(1.5, 1, 0.125).lr == schedule(muon, WEAK).lr
    held = ranged_to(1, 2, 0.5, None)
    assert held.lr == DRIFT and FIXED_MEAN_DRIFT in held.assumes
    (dominance,) = assumption(held, "filtered first-moment dominance")
    assert "a range of one point is that build alone" in dominance.statement


def test_four_equal_taps_meet_the_noise_exactly_at_half():
    """S1 = 1, S2 = 1/4: the lift is exactly 2, so A/sigma = 1/2 at the unit point meets the filtered noise there. A
    batch range starting at it is refused for the sign readout; the linear one keeps its joint law's lr and has no
    step RMS. Ranges wholly below or above the meeting decide the side."""
    sign, linear = _fixed_filtered((0.25,) * 4)
    assert threshold(sign) == 0.5

    def over(low, high, gamma=MATCHED):
        return TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", low, high), ("tokens", 1, 1)),
                             mean_noise_ratio=0.5, duration_exponent=gamma)
    below = [schedule(t, over(0.25, 0.5)) for t in (sign, linear)]
    assert all(is_mono(rule.lr) and is_mono(rule.update) and FIXED_MEAN_DRIFT not in rule.assumes for rule in below)
    assert FIXED_MEAN_DRIFT in schedule(sign, over(2, 3, None)).assumes
    above = schedule(linear, over(2, 3))        # the joint law's lr, its step RMS at the mean's scale
    assert above.lr == below[1].lr and is_mono(above.update) and above.update != below[1].update
    meets = "filtered first moment: A and noise meet at a boundary of the stated axis ranges"
    assert schedule(sign, over(1, 2)).lr == Undetermined(f"transform lion: {meets}")
    met = schedule(linear, over(1, 2))
    assert met.lr == below[1].lr and FILTERED_RMS not in met.assumes
    assert met.update == Undetermined("step RMS: its fixed filter's side is not decided "
                                      "(`filtered first-moment dominance`)")


def test_an_asserted_duration_exponent_refuses_a_step_mean_dominated_through_its_filter():
    """A/sigma = 1/2 over a checked sweep with Muon's momentum 0.95: the per-step noise dominates, the filtered mean
    above sqrt(S2) / S1; the refusal says so. The unstated-ratio assertion covers the filtered read."""
    assert threshold(Orthogonal()) < 1 / 2
    assert is_mono(schedule(Orthogonal(), WEAK).lr)
    rule = schedule(Orthogonal(), at_ratio(0.5, MATCHED))
    (dominance,) = assumption(rule, "filtered first-moment dominance")
    lifted = (f": the per-step noise dominates, but its fixed filter multiplies A/sigma by "
              f"{1 / threshold(Orthogonal()):.4g}, so its filtered mean dominates (`{dominance.name}`)")
    assert rule.lr == Undetermined(sde.UNREAD_DURATION_EXPONENT + lifted)
    assert f"mean-dominated above A/sigma = {threshold(Orthogonal()):.4g}" in dominance.statement
    assert "compared exactly at the corners of the stated ranges" in dominance.statement
    ranges = replace(SIGNAL, mean_noise_ratio=16 * threshold(Orthogonal()) ** 0.5, duration_exponent=MATCHED)
    assert schedule(Orthogonal(), ranges).lr == Undetermined(sde.UNREAD_DURATION_EXPONENT + lifted)
    asserted = replace(SIGNAL, duration_exponent=MATCHED)    # mean-dominated per step too: nothing to add
    assert schedule(Orthogonal(), asserted).lr == Undetermined(sde.UNREAD_DURATION_EXPONENT)


@pytest.mark.parametrize("transform", [Orthogonal(), Orthogonal(orthogonaliser="exact_polar"), Dual(kind="sign")],
                         ids=str)
def test_an_asserted_noise_side_derives_each_fixed_readout_and_names_its_unchecked_threshold(transform):
    """With A/sigma unstated the assertion covers what the readout reads, its filtered first moment at its own
    threshold: the weak-force rule, with the threshold stated as the caller's, not checked; the same rule as a ratio
    checked below the threshold over a sweep, where a ratio above it (0.5 here) is the mean's."""
    below = threshold(transform)
    assert below < 1 / 2
    asserted = schedule(transform, WEAK)
    assert is_mono(asserted.lr) and FIXED_MEAN_DRIFT not in asserted.assumes
    assert asserted.lr == schedule(transform, at_ratio(below / 2, MATCHED)).lr
    (dominance,) = assumption(asserted, "filtered first-moment dominance")
    assert f"mean-dominated above A/sigma = {below:.4g}; the caller asserts A/sigma below it" in dominance.statement
    assert "not checked" in dominance.statement
    assert "its filtered mean dominates" in schedule(transform, at_ratio(0.5, MATCHED)).lr.reason
    # a spectral step's certificate, the polar factor's monotone one too, states the mean inside the noise spectrum
    assert (SPECTRAL_MEAN_INSIDE_NOISE in asserted.assumes) == transform.spectral
    assert SPECTRAL_MEAN_INSIDE_NOISE not in schedule(transform, SIGNAL).assumes


def test_lion_at_beta2_zero_reads_its_two_taps():
    """Lion's m at beta2 = 0 is the previous gradient: its argument's filter is the two taps (1 - beta1, beta1), as
    executed, and its schedule is the one of any other beta2."""
    lion, betas = LION.transform, (0.9, 0.0)
    assert lion.momentum_filter(betas) == Filter((1 - betas[0], betas[0]))
    state, steps = {}, []
    for t, g in enumerate((1.0, -0.05, 0.01), 1):      # 0.9 g_1 + 0.1 g_2 > 0 > 0.9 g_2 + 0.1 g_3: g_1 has left
        steps.append(lion.execute(torch.tensor([g], dtype=torch.float64), state, t, betas, 0.0).item())
    assert steps == [1.0, 1.0, -1.0]
    assert threshold(lion, betas) == pytest.approx((0.1 ** 2 + 0.9 ** 2) ** 0.5)
    for scale in (UNASSERTED, WEAK, at_ratio(threshold(lion, betas) / 2, MATCHED), SIGNAL):
        rule = schedule(lion, scale, betas=betas)
        assert exponents(rule) == exponents(schedule(lion, scale, betas=(0.9, 0.5)))
    assert is_mono(schedule(lion, WEAK, betas=betas).lr)


def test_a_stated_ratio_below_one_is_compared_and_an_asserted_one_cannot_be_stated():
    """`noise_dominated` takes a base A/sigma below 1 (compared at the base, the transfer's side asserted); a ratio
    of 1 or more is no noise dominance, and `noise_asserted` with a ratio would assert and state at once."""
    stated = TrainingScale.noise_dominated(duration_exponent=None, mean_noise_ratio=0.99)
    assert not stated.noise_asserted and stated.transfer_asserted and stated.mean_noise_ratio == 0.99
    assert TrainingScale.noise_dominated(duration_exponent=None).noise_asserted
    for ratio in (1, 2.5):
        with pytest.raises(ValueError, match="mean_noise_ratio must be below 1"):
            TrainingScale.noise_dominated(duration_exponent=None, mean_noise_ratio=ratio)
    with pytest.raises(ValueError, match="noise_asserted leaves A/sigma unstated"):
        replace(WEAK, mean_noise_ratio=0.5)
    with pytest.raises(ValueError, match="noise_asserted leaves A/sigma unstated"):
        TrainingScale(noise_asserted=True, mean_noise_ratio=0.5)
    assert replace(WEAK, noise_asserted=False, mean_noise_ratio=0.5).mean_noise_ratio == 0.5


@pytest.mark.parametrize("stated", ("centred", "skewed"))
def test_a_stated_response_is_refused_where_the_filtered_mean_dominates(stated):
    """A stated centred or skewed response is a noise-dominated state's: where the engine's exact side contradicts it
    the statement is refused by name, never dropped; below the filter's threshold it stands."""
    law = dict(stationary_response=stated, **({"innovations": None, "skew_batch_regime": "above_sqrt_duration"}
                                              if stated == "skewed" else {}))
    rule = schedule(Orthogonal(), replace(at_ratio(0.5, MATCHED), **law))
    assert isinstance(rule.lr, Undetermined)
    assert f"the stated {stated} stationary response" in rule.lr.reason and "multiplies A/sigma by" in rule.lr.reason
    assert f"the stated {stated} stationary response" in schedule(Orthogonal(), replace(SIGNAL, **law)).lr.reason
    if stated == "centred":
        below = at_ratio(threshold(Orthogonal()) / 2, MATCHED)
        stands = schedule(Orthogonal(), replace(below, **law)).lr
        assert stands == schedule(Orthogonal(), below).lr and not isinstance(stands, Undetermined)
        asserted = schedule(Orthogonal(), replace(WEAK, **law)).lr     # the assertion covers the filtered read
        assert asserted == schedule(Orthogonal(), WEAK).lr and not isinstance(asserted, Undetermined)


def test_a_linear_readout_keeps_the_joint_law_when_its_filter_lifts_the_mean():
    betas = (0.9, 0.99)
    below = threshold(FIXED_ADAM, betas)
    quiet, lifted = (schedule(FIXED_ADAM, at_ratio(x, MATCHED), betas=betas) for x in (below / 2, below ** 0.5))
    assert exponents(lifted) == exponents(quiet) and is_mono(lifted.lr)
    assert exponents(schedule(FIXED_ADAM, WEAK, betas=betas)) == exponents(quiet)
    assert (lifted.step_diffusion, lifted.response_source) == (quiet.step_diffusion, quiet.response_source)
    assert FIXED_MEAN_DRIFT not in lifted.assumes
    mean, drift = (schedule(t, SIGNAL, betas=betas) for t in (FIXED_ADAM, Elementwise()))
    assert FIXED_MEAN_DRIFT in mean.assumes
    assert (mean.lr, mean.eps, mean.weight_decay, mean.step_diffusion) == \
        (drift.lr, drift.eps, drift.weight_decay, drift.step_diffusion)


def test_a_step_rms_reads_the_side_its_fixed_filter_decided():
    """A linear readout's lr keeps the joint law, but its step RMS reads the side its fixed filter decided: the noise
    below the filter's threshold (also asserted), the mean's where the filter lifts it, over a stated range or at one
    point, and undetermined wherever no side is decided: where the filtered sides cross between the stated corners,
    at a lifted base under an asserted transfer, or without the betas its filter reads."""
    betas = (0.9, 0.99)
    below = threshold(FIXED_ADAM, betas)
    undecided = Undetermined("step RMS: its fixed filter's side is not decided (`filtered first-moment dominance`)")
    quiet = schedule(FIXED_ADAM, at_ratio(below / 2, MATCHED), betas=betas)
    based = TrainingScale.noise_dominated(duration_exponent=MATCHED, mean_noise_ratio=below ** 0.5)
    asserted, point = (schedule(FIXED_ADAM, scale, betas=betas)
                       for scale in (based, replace(based, transfer_asserted=False)))
    unread = schedule(FIXED_ADAM, at_ratio(below / 2, MATCHED))
    assert (unread.lr, unread.update) == (quiet.lr, undecided)
    ranged = schedule(FIXED_ADAM, replace(SIGNAL, mean_noise_ratio=16 * below ** 0.5, duration_exponent=MATCHED),
                      betas=betas)
    mean = schedule(FIXED_ADAM, SIGNAL, betas=betas)
    assert quiet.update == schedule(FIXED_ADAM, WEAK, betas=betas).update == quiet.lr
    assert quiet.update != mean.update and ranged.lr == quiet.lr
    assert ranged.update == mean.update and FILTERED_RMS in ranged.assumes
    assert (point.lr, point.update) == (quiet.lr, mean.update) and FILTERED_RMS in point.assumes
    assert (asserted.lr, asserted.update) == (quiet.lr, undecided)
    # filtered A/sigma runs over [1/2, 2] at the corners, the per-step one stays below 1
    crossing = schedule(FIXED_ADAM, replace(SIGNAL, mean_noise_ratio=16 * below, duration_exponent=MATCHED),
                        betas=betas)
    assert crossing.lr == quiet.lr
    assert crossing.update == undecided
    assert FILTERED_RMS not in crossing.assumes


def test_cancelling_taps_and_a_crossing_filtered_ratio_are_undetermined():
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):
        @dataclasses.dataclass(frozen=True)
        class Cancelling(Elementwise):
            def momentum_filter(self, betas):
                return Filter((1.0, -0.9))

        cancelling = Cancelling(damped=False, memory_class="fixed")
    assert threshold(cancelling) > 1
    rule = schedule(cancelling, SIGNAL)
    assert isinstance(rule.lr, Undetermined) and "its filtered first moment is noise-dominated" in rule.lr.reason
    # Muon's filtered ratio crosses 1 between the corners (B/D)^1/2 = 1/32 .. 1/8 while the per-step one stays below
    scale = replace(ranged(Mono.of(tokens="-1/2"), duration_exponent=None),
                    mean_noise_ratio=16 * threshold(Orthogonal()))
    crossing = schedule(Orthogonal(), scale)
    crosses = "filtered first moment: A and noise cross inside the stated axis ranges"
    assert crossing.lr == Undetermined(f"transform muon: {crosses}")
    # a readout linear in its first moment at a noise-dominated per-step side reads no filtered side: its joint law
    betas = (0.9, 0.95)
    linear = replace(scale, mean_noise_ratio=16 * threshold(FIXED_ADAM, betas), duration_exponent=MATCHED)
    assert assumption(schedule(FIXED_ADAM, linear, betas=betas), "filtered first-moment dominance")
    assert schedule(FIXED_ADAM, linear, betas=betas).lr == schedule(FIXED_ADAM, WEAK, betas=betas).lr
    assert crosses in schedule(LION.transform, replace(linear, mean_noise_ratio=16 * threshold(LION.transform, betas)),
                               betas=betas).lr.reason


def _fixed_filtered(taps):
    """Elementwise steps (undamped and damped, fixed memory) reading a filter with the given taps (or their function
    of the betas)."""
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):
        @dataclasses.dataclass(frozen=True)
        class Tapped(Elementwise):
            def momentum_filter(self, betas):
                return Filter(taps(betas) if callable(taps) else taps)

        return [Tapped(damped=damped, memory_class="fixed") for damped in (False, True)]


def test_a_filter_without_dc_gain_has_no_rule():
    """S1 = 0 (the mean cancels in the filter): no first-order drift at the weak force or at a dominant mean, for a
    linear readout too; an EMA at momentum 1 never moves (S1 = S2 = 0)."""
    transforms = _fixed_filtered((1.0, -1.0))
    for transform in (*transforms, Orthogonal(form="ema", momentum=1.0)):
        for scale in (WEAK, SIGNAL):
            assert "DC gain is zero" in schedule(transform, scale).lr.reason


def test_an_asserted_noise_side_needs_a_dc_gain_certified_positive():
    """Taps (1, -2 beta1), S1 = 1 - 2 beta1: without betas its sign is not certified, so the asserted side is refused
    too; read at betas it derives (S1 = 1/2) or is refused as ascending (S1 = -4/5)."""
    for transform in _fixed_filtered(lambda betas: (1, -2 * betas[0])):
        assert not sde._dc_gain_positive(transform_rule_data(transform))
        assert "DC gain is not certified positive (base betas not given" in schedule(transform, WEAK).lr.reason
        assert is_mono(schedule(transform, WEAK, betas=(0.25, 0.5)).lr)
        assert "DC gain is negative" in schedule(transform, WEAK, betas=(0.9, 0.5)).lr.reason
    assert all(sde._dc_gain_positive(transform_rule_data(t)) for t in (LION.transform, Orthogonal(), FIXED_ADAM))


def test_a_filter_with_a_negative_dc_gain_has_no_rule():
    """S1 < 0: the step ascends the mean gradient, so no rule at the weak force or at a dominant mean, for every
    readout; a positive gain (checked through `sde._filter_sums`) with the same squared weights derives."""
    reversed_, forward = _fixed_filtered((1.0, -2.0)), _fixed_filtered((-1.0, 2.0))
    assert all(sde._filter_sums(transform_rule_data(t), None)[0] < 0 for t in reversed_)
    assert all(sde._filter_sums(transform_rule_data(t), None)[0] > 0 for t in forward)
    for transform in reversed_:
        for scale in (WEAK, SIGNAL, at_ratio(0.01, MATCHED)):
            assert "its fixed filter's DC gain is negative, so its step ascends the mean gradient" in \
                schedule(transform, scale).lr.reason
    for transform in forward:
        assert is_mono(schedule(transform, WEAK).lr)
