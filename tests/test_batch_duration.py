"""Two-moment batch/duration rule."""

import dataclasses
import math
from dataclasses import replace
from fractions import Fraction
from unittest import mock

import numpy as np
import pytest
import torch

from tensor_engine import (ADAM, LION, EpsilonResponse, MUON, EngineOptimizer, Exposure, Graph, Mono,
                           NO_JOINT_DRIFT_DIFFUSION_SCALING, SGD, Sphere, MultiplierFree, TrainingScale, UnitInit,
                           derive_for, parameterize)
from tensor_engine import calculus
from tensor_engine.assumptions import Monotonicity, Stated
from tensor_engine.newton_schulz import QUINTIC_MONOTONICITY, positive_on_unit
from tensor_engine.calculus import (DECLARED_MOMENTUM_FILTER, MOMENTUM, NORMALISED_STEP_RESPONSE, SIGN_MONOTONICITY,
                                    Chain, Elementwise,
                                    Grafted, Identity, MemoryClass, Kronecker, MemoryClocks, Momentum, Orthogonal,
                                    Rotated, TransformRuleData, executed_transforms, horizon_power,
                                    transform_rule_data)
from tensor_engine.claims import JOINT_CLOCK_ALGEBRA, SDE_STEP_DIFFUSION
from tensor_engine.dual import Dual
from tensor_engine.errors import DerivationError
from tensor_engine.exponents import ONE
from tensor_engine.filter_transforms import AdEMAMix, Corrected
from tensor_engine.grades import CONSTANT, Grade, State
from tensor_engine.linear_filter import Filter
from tensor_engine.model_zoo.models import mlp
from tensor_engine.relative import Relative
from tensor_engine.run_dominance import RUN_LONG_DOMINANCE
from tensor_engine.sde import (CENTRED_RESPONSE_LAW, CENTRED_RESPONSE_SUSCEPTIBILITY, FAST_STATE_DIFFUSION_LIMIT,
                               FIXED_MEAN_DOMINATED_RESPONSE, NORMALISED_MEAN_DOMINATED_RESPONSE,
                               SPECTRAL_MEAN_DOMINATED_RESPONSE,
                               DISPLACEMENT_READING, FILTERED_RMS, FORGETTING_CONDITION, HYBRID_LIMIT, ISO_HORIZON,
                               NO_ISO_HORIZON_FAMILY, NONDEGENERATE_INNOVATIONS, NORM_GRADIENT_SUSCEPTIBILITY,
                               OPTIMUM_TRANSFER, SIGN_SUSCEPTIBILITY, Innovations, Undetermined, _filter_constant,
                               _filter_gain, _rule_data,
                               _memory_error, _squared_weight_ratio, _trained_scale, momentum_filter_tau,
                               parameter_schedules, schedule)
from tensor_engine.torch_bridge import param_groups
from tensor_engine.update_norms import PostSecondMoment, SignOrthogonal
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS
from tests import references as ref


def ranged(A=Mono(), sigma=Mono(), **kwargs):
    return TrainingScale(A, sigma, axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                         mean_noise_ratio=1, **kwargs)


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
                          mean_noise_ratio=1)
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


def test_complete_d_p_schedule_keeps_paper_claim_separate_from_engine_result():
    result = schedule(Elementwise(), ranged(Mono.of(tokens="-1/2")))
    engine = {
        "lr": result.lr,
        "weight_decay": result.weight_decay,
        "one_minus_beta1": result.one_minus_beta1,
        "one_minus_beta2": result.one_minus_beta2,
        "eps": result.eps,
        "steps": result.steps,
    }
    for quantity, paper_claim in ref.COMPLETE_D_P_SCHEDULE.items():
        key = ("COMPLETE_D_P_SCHEDULE", quantity)
        if key in ref.KNOWN_DISAGREEMENTS:
            assert engine[quantity] != paper_claim
        else:
            assert engine[quantity] == paper_claim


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
    crossing = schedule(Elementwise(), TrainingScale(
        Mono.of(batch="-1/4"), Mono(), axis_ranges=(("batch", 1 / 16, 16), ("tokens", 1, 1)),
        mean_noise_ratio=1))
    assert isinstance(crossing.lr, Undetermined)
    assert "cross" in crossing.lr.reason

    boundary = schedule(Elementwise(), TrainingScale(
        Mono.of(tokens="-1/2"), Mono(), axis_ranges=(("batch", 1, 1), ("tokens", 1, 1)),
        mean_noise_ratio=1))
    assert isinstance(boundary.lr, Undetermined)
    assert boundary.lr.reason == "root second moment b: A and noise meet at a boundary of the stated axis ranges"


def test_fractional_power_corner_is_a_dominance_boundary():
    fractional_boundary = TrainingScale(
        Mono.of(batch="1/3"), axis_ranges=(("batch", 1, 1000),), mean_noise_ratio=0.1
    )._dominant("x", Mono())
    assert fractional_boundary == (None, "x: A and noise meet at a boundary of the stated axis ranges")


def test_dominance_uses_the_stated_relative_constant():
    equal = TrainingScale(Mono(), Mono.of(tokens="1/2"), mean_noise_ratio=3)
    a, _, assumption, error = equal.moments()
    assert a == Mono()
    assert error is not None  # b still has distinct, unranged candidates
    assert "A/sigma = 3" in assumption.statement

    crossover = TrainingScale(Mono.of(batch=1), Mono.of(tokens="1/2"),
                              axis_ranges=(("batch", 1, 20), ("tokens", 1, 1)),
                              mean_noise_ratio=0.1)
    result = schedule(Elementwise(), crossover)
    assert isinstance(result.lr, Undetermined)
    assert result.lr.reason == "first moment a: A and noise cross inside the stated axis ranges"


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
                      ranged(Mono.of(tokens="-1/2"), stationary_mean_response=m,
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
    result = schedule(data, ranged(stationary_mean_response=mean_response,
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
    declared = schedule(data, ranged(stationary_mean_response=m, integrated_covariance=m * 2 - h))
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
                 ranged(stationary_mean_response=Mono(), integrated_covariance=Mono()))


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
        schedule(data, ranged(stationary_mean_response=Mono(), integrated_covariance=Mono()))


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
    scale = ranged(a, stationary_mean_response=m, integrated_covariance=m * 2 - h)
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
    training = ranged(Mono.of(tokens=-1), stationary_mean_response=Mono(), integrated_covariance=-h)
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
    eps it was decided at: `param_groups` renders those, and refuses others."""
    from dataclasses import replace

    from tensor_engine.sde import clock_bound_record
    optimizer = Chain(Elementwise())
    graph = mlp(biases=False)
    rule = parameterize(derive_for(graph, optimizer), optimizer, training=ranged(Mono.of(tokens="-1/2")))["W_h1"]
    rule = replace(rule, decided=(clock_bound_record((0.9, 0.95), 1e-8),))

    def groups(betas, eps):
        return param_groups({"W_h1": torch.nn.Parameter(torch.ones(2, 2))}, {"W_h1": rule},
                            {"width": 2, "batch": 16, "tokens": 4096}, 0.1, optimizer=optimizer, graph=graph,
                            base_eps=eps, base_betas=betas)
    assert groups((0.9, 0.95), 1e-8)[0]["betas"]
    for betas, eps in (((0.9, 0.99), 1e-8), ((0.9, 0.95), 1e-6)):
        with pytest.raises(ValueError, match="moving-beta step bound was decided at other betas or eps"):
            groups(betas, eps)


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
                            base_eps=eps, base_betas=betas)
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
    training = ranged(Mono.of(tokens=-1), stationary_mean_response=Mono(), integrated_covariance=-h)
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
    derived = schedule(transform, TrainingScale.weak_force(), betas=NOISE_BETAS)
    stated = schedule(transform, TrainingScale(axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                                                mean_noise_ratio=1,
                                                stationary_mean_response=Mono.of(batch="1/2", tokens="-1/2"),
                                                integrated_covariance=Mono()))
    underived = schedule(PREMISE_FREE_QUINTIC, TrainingScale.weak_force())
    assert derived.response_source == "transform_declared"
    assert stated.response_source == "stated"
    assert isinstance(underived.lr, Undetermined)
    assert "underived" in underived.lr.reason


def test_fixed_response_uses_mean_gradient_not_linear_moment_scale():
    scale = ranged(Mono.of(tokens=-1))
    linear_moment, _, _, error = scale.moments()
    assert error is None
    assert linear_moment == Mono.of(tokens="-1/2")
    result = schedule(Identity(memory_class="fixed"), scale, betas=NOISE_BETAS)
    assert isinstance(result.lr, Undetermined)
    assert result.lr.reason == NO_JOINT_DRIFT_DIFFUSION_SCALING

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
NOISE_BETAS = (0.5, 0.5)     # base betas whose filter keeps the weak force's filtered state noise dominated
LOW_MOMENTUM = Orthogonal(momentum=0.5)    # its fixed filter keeps the weak force's filtered state noise dominated
PREMISE_FREE_QUINTIC = dataclasses.replace(transform_rule_data(LOW_MOMENTUM),
                                           monotonicity=dataclasses.replace(QUINTIC_MONOTONICITY, premise=None))
EXPERT_EXPOSURE = Exposure(Mono.of(experts=-1), Fraction(1, 4))
DETERMINED_SCALES = [  # (scale, exposure) with a determined fixed-memory schedule
    (TrainingScale.weak_force(), Exposure()), (ranged(Mono.of(tokens="-1/2")), Exposure()),
    (TrainingScale.weak_force("experts"), EXPERT_EXPOSURE)]     # A read at the expert's own tokens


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
    assert TrainingScale.weak_force().innovations is Innovations.GAUSSIAN
    assert with_innovations(TrainingScale(), None).innovations is None


@pytest.mark.parametrize("scale,exposure", DETERMINED_SCALES)
def test_default_gaussian_innovations_derive_the_fixed_adam_response_without_moving_an_exponent(scale, exposure):
    stated = schedule(FIXED_ADAM, with_innovations(scale, None), exposure=exposure, betas=NOISE_BETAS)
    default = schedule(FIXED_ADAM, scale, exposure=exposure, betas=NOISE_BETAS)
    symmetric = schedule(FIXED_ADAM, with_innovations(scale, Innovations.SIGN_SYMMETRIC), exposure=exposure,
                         betas=NOISE_BETAS)
    gaussian = schedule(FIXED_ADAM, with_innovations(scale, Innovations.GAUSSIAN), exposure=exposure, betas=NOISE_BETAS)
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
    gaussian = schedule(FIXED_ADAM, scale, exposure=exposure, betas=NOISE_BETAS)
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
    window = f"uniform over the window when beta2 > 0 (checked at betas {NOISE_BETAS})"
    assert window in response.statement.lower()
    assert scope.window_why in response.statement and "adam_sde_ema_linear_response_efree" in scope.window_why
    assert not assumption(gaussian, "Gaussian response not derived")


@pytest.mark.parametrize("law", [Innovations.GAUSSIAN, Innovations.SIGN_SYMMETRIC])
@pytest.mark.parametrize("scale,exposure", DETERMINED_SCALES)
def test_the_offset_read_states_only_sign_symmetry(scale, exposure, law):
    result = schedule(FIXED_ADAM, with_innovations(scale, law), exposure=exposure, betas=NOISE_BETAS)
    offset = next(item for item in result.assumes if item.name == "independent sign-symmetric innovations")
    assert "gaussian" not in offset.statement.lower()
    assert "adam_sde_centring" in offset.statement and "adam_sde_executed_tie" in offset.statement
    assert "constant betas" in offset.statement
    assert "E|xi| < infinity" in offset.statement
    assert result.offset_certificate_status.value == "passed"


WEAK_OFF_FAMILY = TrainingScale(Mono.of(tokens="-1/4"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                                mean_noise_ratio=0.25)
STRONG_FORCE = TrainingScale(axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)), mean_noise_ratio=2)


def test_an_undetermined_gaussian_schedule_is_not_called_derived_nor_proved():
    scale = WEAK_OFF_FAMILY
    result = schedule(FIXED_ADAM, scale, betas=NOISE_BETAS)
    stated_only = schedule(FIXED_ADAM, with_innovations(scale, None), betas=NOISE_BETAS)
    assert isinstance(result.lr, Undetermined) and result.lr.reason == NO_JOINT_DRIFT_DIFFUSION_SCALING
    assert exponents(result) == exponents(stated_only)
    assert result.response_source == "transform_declared"
    assert not assumption(result, "iid Gaussian innovations, frozen parameter")
    assert CENTRED_RESPONSE_LAW in result.assumes
    (stays,) = assumption(result, "Gaussian response not derived")
    assert "violate 2 * mean_response - integrated_covariance = batch/tokens" in stays.statement
    assert "proved weak-force class does not apply" in stays.statement


@pytest.mark.parametrize("scale, determined", [(STRONG_FORCE, False), (dataclasses.replace(
    STRONG_FORCE, mean_gradient=Mono.of(tokens="-1/2"), mean_noise_ratio=100), True)], ids=["fixed force", "iso-horizon"])
def test_a_mean_dominated_fixed_readout_is_linearised_at_the_mean(scale, determined):
    """With the mean dominant, fixed-memory Adam is read at its filtered mean (`FIXED_MEAN_DOMINATED_RESPONSE`), and
    Muon's spectral readout, quintic or polar, at it in its own geometry (`SPECTRAL_MEAN_DOMINATED_RESPONSE`, unchecked
    until `validate.spectral_mean_dominance`): m = r and Gamma = 2 (sigma_step - A + r), so each derives slow memory's
    drift-only lr on the iso-horizon family and is refused off it, as slow memory is; no susceptibility certificate is
    read. A readout coupling entries with no singular-value map (unit-norm rows) or declared not monotone is refused."""
    slow = schedule(Elementwise(), scale)
    for transform, premise in ((FIXED_ADAM, FIXED_MEAN_DOMINATED_RESPONSE),
                               (Orthogonal(), SPECTRAL_MEAN_DOMINATED_RESPONSE),
                               (Orthogonal(orthogonaliser="exact_polar"), SPECTRAL_MEAN_DOMINATED_RESPONSE)):
        result = schedule(transform, scale)
        assert premise in result.assumes and CENTRED_RESPONSE_LAW not in result.assumes
        assert result.response_source == "transform"
        assert [c.name for c in result.response_status] == (
            [] if premise is not SPECTRAL_MEAN_DOMINATED_RESPONSE else
            [premise.name, RUN_LONG_DOMINANCE.name] if determined else [premise.name])
        if determined:
            assert (result.lr, result.weight_decay_decoupled) == (slow.lr, slow.weight_decay_decoupled) == (
                DRIFT, DRIFT)
        else:
            assert isinstance(result.lr, Undetermined) and result.lr.reason == NO_ISO_HORIZON_FAMILY
    rows = schedule(Dual(kind="rows"), scale)
    assert isinstance(rows.lr, Undetermined) and "couples entries" in rows.lr.reason
    assert rows.response_source == "underived" and SPECTRAL_MEAN_DOMINATED_RESPONSE not in rows.assumes
    even = Monotonicity(False, Stated("even readout", "T(-m) = T(m): its value at the mean ignores the force's sign."))
    refused = schedule(dataclasses.replace(transform_rule_data(FIXED_ADAM), monotonicity=even), scale)
    assert isinstance(refused.lr, Undetermined) and "not monotone" in refused.lr.reason
    assert even.why in refused.assumes and FIXED_MEAN_DOMINATED_RESPONSE not in refused.assumes


@dataclasses.dataclass(frozen=True)
class _NegativeSpectral(Orthogonal):
    """Muon whose declared singular-value map is -1: its value at a mean descends nowhere."""

    def singular_value_rules(self):
        return dataclasses.replace(super().singular_value_rules(), singular_value_map=lambda s: -np.ones_like(s))


def test_a_spectral_readout_not_proved_positive_is_refused_at_a_dominant_mean():
    """The spectral reading needs f > 0 on (0, 1], proved for the executed map (`positive_on_unit`): the shipped
    quintic's from claim newton_schulz_band, the polar factor's by construction; a map with no such proof (here
    f = -1, whose drift ascends) is refused, not derived."""
    scale = replace(STRONG_FORCE, mean_gradient=Mono.of(tokens="-1/2"), mean_noise_ratio=100)
    rules = Orthogonal().singular_value_rules()
    assert positive_on_unit(rules.singular_value_map) and positive_on_unit(
        Orthogonal(orthogonaliser="exact_polar").singular_value_rules().singular_value_map)
    refused = schedule(_NegativeSpectral(), scale)
    assert isinstance(refused.lr, Undetermined) and "not shown positive" in refused.lr.reason
    assert refused.response_source == "underived" and SPECTRAL_MEAN_DOMINATED_RESPONSE not in refused.assumes


@pytest.mark.parametrize("inner, premise", [(ADAM, FIXED_MEAN_DOMINATED_RESPONSE),
                                            (MUON, SPECTRAL_MEAN_DOMINATED_RESPONSE)], ids=["adam", "muon"])
def test_a_mean_dominated_normalised_sphere_step_is_its_inner_readout_at_the_mean(inner, premise):
    """HyperP's step R T(X) / ||T(X)|| at a dominant filtered mean (the parameter's rule data from `Sphere`): its inner
    readout T, Adam's entrywise or Muon's spectral, is linearised there and the rescale keeps its exponents, so
    lr = h - r with r the step's own scale (update / lr), the inner readout's reading. A tangent step, the LMO over
    the tangent space (Muon's: Adam's step is the LMO of no ball), is no rescale of a readout and is refused. The
    normalised premise is stated on the tangent space, its radial share assumed."""
    scale = replace(STRONG_FORCE, mean_gradient=Mono.of(tokens="-1/2"), mean_noise_ratio=100)
    rules = {}
    for step in ("normalized", "tangent") if inner is MUON else ("normalized",):
        optimizer = Sphere(inner, step=step)
        w = derive_for(mlp(biases=False), optimizer).params["W_h1"]
        data = optimizer.rule_data_for(w.param, w.geometry)
        rules[step] = data, schedule(data, scale)
    data, rule = rules.pop("normalized")
    assert {premise, NORMALISED_MEAN_DOMINATED_RESPONSE} <= set(rule.assumes)
    assert all(term in NORMALISED_MEAN_DOMINATED_RESPONSE.statement for term in ("<P_w T(M), M>", "radial share"))
    assert rule.lr == Mono.of(batch=1) - Mono.of(tokens=1) - (rule.update - rule.lr) == schedule(data.normalised,
                                                                                                    scale).lr
    for _, tangent in rules.values():
        assert isinstance(tangent.lr, Undetermined) and "couples entries" in tangent.lr.reason
        assert premise not in tangent.assumes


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
    result = schedule(FIXED_ADAM, scale, betas=NOISE_BETAS)
    assert result.response_source == "transform_declared"
    assert CENTRED_RESPONSE_LAW in result.assumes
    assert result.offset_certificate_status.value == "passed"
    assert "co-scaled" in assumption(result, "Gaussian response not derived")[0].statement


@pytest.mark.parametrize("scale,exposure", DETERMINED_SCALES)
def test_sign_symmetric_innovations_certify_the_offset_but_keep_the_response_stated(scale, exposure):
    stated = schedule(FIXED_ADAM, with_innovations(scale, None), exposure=exposure, betas=NOISE_BETAS)
    symmetric = schedule(FIXED_ADAM, with_innovations(scale, Innovations.SIGN_SYMMETRIC), exposure=exposure,
                         betas=NOISE_BETAS)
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
    factor, _ = _filter_constant(_rule_data(mixture), betas)      # its slow EMA's: the noise side needs a lower A
    scale = replace(GAUSSIAN_SCALE, mean_noise_ratio=GAUSSIAN_SCALE.mean_noise_ratio / factor)
    stated = schedule(mixture, with_innovations(scale, None), betas=betas)
    result = schedule(mixture, scale, betas=betas)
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


def test_epsilon_constant_offset_is_derived():
    result = schedule(Elementwise(), ranged(Mono.of(tokens="-1/2"), epsilon_response="fixed_dominant"))
    assert result.eps == Mono()
    assert result.lr == Mono.of(batch=1, tokens="-1/2")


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
    fixed = schedule(transform_rule_data(Elementwise(), memory_class=MemoryClass.FIXED, **records), scale,
                     betas=NOISE_BETAS)
    assert slow.eps == (a if damping.first else b)
    assert fixed.eps == b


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


@pytest.mark.parametrize("inner", [ADAM, LION, Chain(Elementwise(damped=False), "sign"), MUON])
def test_parameterize_passes_normalised_sphere_rule_data(inner):
    """The engine derives fixed memory for a normalised sphere step: no beta clock moves. With the mean dominant its
    readout is the inner readout's, linearised at the mean, rescaled (`NORMALISED_MEAN_DOMINATED_RESPONSE`): refused
    off the iso-horizon family (the fixed force), derived on it. At the execution convention
    (`TrainingScale.weak_force`) its filtered state's dominance reads the filter's factor: a filter reading the betas
    leaves it open without base betas; a fixed one (Muon's) is mean dominated above the factor's threshold and derives
    under the stated susceptibility premise below it."""
    optimizer = Sphere(inner)
    derivation = derive_for(mlp(biases=False), optimizer)
    w = derivation.params["W_h1"]
    low, high = _filter_constant(optimizer.rule_data_for(w.param, w.geometry), None)
    weak = TrainingScale.weak_force()
    scales = {"mean": ranged(), "weak": weak}
    if low == high:
        scales["noise"] = replace(weak, mean_noise_ratio=1 / (2 * low))
    for name, scale in scales.items():
        rule = parameterize(derivation, optimizer, training=scale)["W_h1"]
        assert rule.memory_class == "fixed"
        assert rule.one_minus_beta1 == Mono()
        assert rule.one_minus_beta2 == Mono()
        noise = name == "noise" or (name == "weak" and weak.mean_noise_ratio * high < 1)
        assert (NORMALISED_STEP_RESPONSE.premise in rule.assumes) == noise
        if name == "weak" and low < high:
            assert "none given" in rule.lr.reason
        elif not noise:
            assert NORMALISED_MEAN_DOMINATED_RESPONSE in rule.assumes
            assert isinstance(rule.lr, Undetermined) == (name == "mean")
            if name == "mean":
                assert rule.lr.reason == NO_ISO_HORIZON_FAMILY
        else:
            assert not isinstance(rule.lr, Undetermined)


def _muon_head(out_base: int | None):
    """A ReLU MLP whose head maps the width to a fixed ``out`` dim of base size ``out_base``, its rules at the weak force
    with Muon's filtered state noise dominated (base ratio half the inverse of its filter's factor)."""
    g = Graph()
    d_in, n = g.dim("in", base_size=8), g.dim("hidden", width=1, base_size=16)
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu")
    h = g.act(g.linear(h, n, "W_h"), "relu")
    g.loss(g.linear(h, g.dim("out", base_size=out_base), "W_out"))
    d = derive_for(g, MUON)
    factor = max(_filter_constant(MUON.rule_data_for(r.param, r.geometry), DEFAULT_BETAS)[1] for r in d.params.values())
    noise = replace(WEAK, mean_noise_ratio=1 / (2 * factor))     # every filtered state noise dominated
    return parameterize(d, MUON, training=noise, base_betas=DEFAULT_BETAS)


@pytest.mark.parametrize("out_base, vector", [(1, True), (2, False), (None, False)])
def test_a_matrix_with_a_unit_dimension_derives_the_quintics_vector_susceptibility(out_base, vector):
    """A head whose fan-out is 1 at every scale (no axis, base 1) is a vector to Newton-Schulz: its fixed-memory rule
    rests on the proved vector susceptibility (`QUINTIC_MONOTONICITY.unit_dimension`, P82 (2.1)) and carries no
    premise; a fixed fan of base 2, or of unknown base, keeps the stated, checked premise, as the growing matrices do."""
    rules = _muon_head(out_base)
    general, unit = QUINTIC_MONOTONICITY, QUINTIC_MONOTONICITY.unit_dimension
    assert not unit.premise.check and unit.premise.name != general.premise.name
    assert {unit.why, unit.premise}.isdisjoint(rules["W_h"].assumes)
    assert {general.why, general.premise} <= set(rules["W_h"].assumes)
    head = set(rules["W_out"].assumes)
    assert ({unit.why, unit.premise} <= head) == vector and (general.premise in head) != vector
    assert not isinstance(rules["W_out"].lr, Undetermined)


def test_the_quintics_premise_names_what_is_proved_premised_and_refuted():
    """The premise states the proved cases (vectors, one-sided Kronecker, iid, eps0 >= 301), premises the rest per
    layer, refutes independent-entry and two-sided Kronecker laws (P91-P93), and reads the check at the executed eps."""
    text = QUINTIC_MONOTONICITY.premise.statement
    proved, rest = text.split("Everything else is premised, per layer.", 1)
    refuted, checked = rest.split("Checked per layer", 1)
    for case in ("vectors, any Sigma and eps", "one-sided Kronecker", "iid isotropic entries",
                 "post_filter_muon_susceptibility_trace", ">= 301"):
        assert case in proved, case
    assert "two-sided Kronecker" not in proved and "independent" not in proved
    for case in ("independent entries", "two-sided Kronecker", "K-FAC", "(-0.003, -0.002)", "-0.112 +- 0.019",
                 "37.6", "quintic_h_deriv_rational", "34/34", "13/34", "154/154", "quaternion", "octonion",
                 "(0, 0.011)", "(0.21, 0.71)", "(2.36, 10.7)", "(48.3, 66.7)", "Thm 9"):
        assert case in refuted, case
    assert "executed eps" in checked and "flags" in checked and "301" in checked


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
              for rule in (schedule(Elementwise(memory_class=memory), TrainingScale.weak_force(), betas=(0.9, 0.99))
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


WEAK = TrainingScale.weak_force()      # A ~ D^-1/2, noise dominant at the base: a = -D/2, b = -B/2
MEAN = TrainingScale(Mono(), axis_ranges=(("batch", 1, 1), ("tokens", 1, 1)), mean_noise_ratio=4)    # a = b = A = 0
HALF = Mono.of(batch="1/2", tokens="-1/2")
DRIFT = Mono.of(batch=1, tokens=-1)
SIGNAL = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                       mean_noise_ratio=100)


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
                                                      mean_noise_ratio=0.5, stationary_response="centred"),
     HALF, HALF),
])
def test_step_rms_hand_derived(transform, scale, lr, update):
    exps = schedule(transform, scale, betas=NOISE_BETAS)
    assert (exps.lr, exps.update) == (lr, update)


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
    assert schedule(fast, slow_scale, betas=NOISE_BETAS).update == Mono.of(batch="3/4", tokens="-3/4")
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


FIXED_CENTRED = {"stationary_response": "centred"}
DECLARED = dict(stationary_mean_response=HALF, integrated_covariance=Mono())


@pytest.mark.parametrize("data, extra, power, mean", [
    (Elementwise(memory_class="fixed"), FIXED_CENTRED, 0, 0.01),
    (Elementwise(memory_class="hybrid"), {}, 0, 100.0),       # the mean branch (fixed first clock): output 0
    (transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(DRIFT / 2, DRIFT)), DECLARED, Fraction(1, 2), 0.01),
    (Elementwise(), {}, 1, 0.01),
    (transform_rule_data(Elementwise(), memory_clocks=MemoryClocks(DRIFT * 2, DRIFT)), DECLARED, 2, 0.01),
    (Identity(), {}, 1, 0.01),          # heavy ball: the filter's partial sum, output B^-1 D^1/2
], ids=["adam_fixed", "adam_hybrid_mean", "adam_faster", "adam_slow", "adam_slower", "heavy_ball_slow"])
def test_first_moment_step_rms_executed(data, extra, power, mean, one_thread):
    # the shipped `execute` of the transform, run for the k = D/B steps of each (B, D) on gradients of mean `mean` D^-1/2 plus
    # noise of variance 1/B, first clock 1 - beta1 = (B/D)^power (0.1 when fixed). Its last step over lr is the
    # transform output, whose exponent is update - lr. Tolerance 10%: the factor (1 + beta^k)/(1 - beta^k) moves the RMS
    # by about 3.5% between k = 32 and 512 at beta = 0.9, 1/(1 + beta) by at most 4%, v's spread sqrt(2/k) biases
    # 1/sqrt(v) by about (3/4)/k <= 2.5%, and N = 4000 coordinates give about 1% per point. Adam's beta2 is 1 - 1e-6,
    # not the declared clock: any beta2 with k (1 - beta2) <= 1 keeps v at the mean of g^2, the scale b
    base = (0.9 if power == 0 else 0.0, 1 - 1e-6)       # the executed betas at B = D = 1
    exps = schedule(data, TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=WEAK.axis_ranges, mean_noise_ratio=mean,
                                        **extra), betas=base)
    output = exps.update - exps.lr
    gen = torch.Generator().manual_seed(7)
    rms = []
    for batch, tokens in POINTS:
        transform = data.transform if isinstance(data, TransformRuleData) else data
        betas, state = (base[0] if power == 0 else 1 - (batch / tokens) ** float(power), base[1]), {}
        for t in range(1, tokens // batch + 1):
            g = mean / tokens ** 0.5 + torch.randn(4000, generator=gen, dtype=torch.float64) / batch ** 0.5
            out = transform.execute(g, state, t, betas, 1e-12)
        rms.append(out.square().mean().sqrt().item())
    for (batch, tokens), measured in zip(POINTS[1:], rms[1:]):
        predicted = output.value({"batch": batch / POINTS[0][0], "tokens": tokens / POINTS[0][1]})
        assert measured / rms[0] == pytest.approx(predicted, rel=0.1), (batch, tokens)


HEAVY_BALL = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=WEAK.axis_ranges, mean_noise_ratio=0.5)


def _heavy_ball_run(batch, tokens, init, base_weight_decay=None, ungained=False):
    """The final weights of a W_h1 (20000 entries, all ``init``) after the k = D/B steps of shipped SGD
    (`EngineOptimizer` on `param_groups` of the rendered rule, base lr 0.01 and betas (0.9, 0.99) at B, D = 16, 2048),
    on gradients of mean 0.5 D^-1/2 plus noise of variance 1/B, and its param group. ``ungained``: decay without heavy
    ball's gain (master's wd D^-1/2), the rendered wd times the rendered 1 - beta1 ratio."""
    graph = mlp(biases=False)
    rule = parameterize(derive_for(graph, SGD), SGD, training=HEAVY_BALL)["W_h1"]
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
    family = TrainingScale(_family_mean(fixed), axis_ranges=fixed.axis_ranges, mean_noise_ratio=0.5)
    assert not isinstance(schedule(transform, family).lr, Undetermined)


DISPLACEMENT = Mono.of(tokens="-1/2")       # below the init's scale on every ray: a nonzero init's decay is determined
EXPERT_POINTS = ({"batch": 16, "tokens": 4096, "experts": 4}, {"batch": 64, "tokens": 2048, "experts": 2})


def _at_expert_data(mono: Mono, point: dict) -> float:
    """``mono`` evaluated where the expert's data is: its batch and tokens times its exposure e = experts^-1."""
    e = 1 / point["experts"]
    return mono.value({"batch": point["batch"] * e, "tokens": point["tokens"] * e})


def _displaced(transform, displacement=DISPLACEMENT, zero_init=False):
    """(Delta = 1 schedule, displaced schedule) for an expert's parameter under the weak force."""
    unit_scale = TrainingScale.weak_force("experts")
    return tuple(schedule(transform, replace(unit_scale, displacement=delta), exposure=EXPERT_EXPOSURE,
                          zero_init=zero_init, betas=NOISE_BETAS) for delta in (Mono(), displacement))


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
    unit, moved = (schedule(transform, replace(TrainingScale.weak_force(), displacement=delta), zero_init=zero_init,
                            betas=NOISE_BETAS) for delta in (Mono(), DISPLACEMENT))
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
    no_init = schedule(Identity(), replace(TrainingScale.weak_force(), displacement=DISPLACEMENT))
    assert isinstance(no_init.lr, Mono) and isinstance(no_init.weight_decay, Undetermined)
    assert "whether the parameter starts at zero" in no_init.weight_decay_decoupled.reason
    crossing = schedule(Identity(), replace(TrainingScale.weak_force(), displacement=Mono.of(batch="1/4",
                                                                                            tokens="-1/2")),
                        zero_init=False)
    assert "cross" in crossing.weight_decay.reason
    unit = TrainingScale.weak_force()       # at Delta = 1 the init is not read
    assert schedule(Identity(), unit).weight_decay == schedule(Identity(), unit, zero_init=False).weight_decay


def test_parameterize_reads_each_parameters_init_for_its_decay():
    """A nonzero-init weight and a zero-init bias under one displacement: s = 1 and s = Delta."""
    d = derive_for(mlp(depth=0, zero_bias=True), ADAM)
    assert d.params["W_out"].sigma is not None and d.params["b_out"].sigma is None
    scale = replace(TrainingScale.weak_force(), displacement=DISPLACEMENT)
    unit, moved = (parameterize(d, ADAM, MultiplierFree(), ts) for ts in (TrainingScale.weak_force(), scale))
    point = {"batch": 16, "tokens": 4096}
    for name, trained in (("W_out", 1.0), ("b_out", DISPLACEMENT.value(point))):
        lr_wd = (moved[name].lr.value(point) * moved[name].weight_decay.value(point)
                 / (unit[name].lr.value(point) * unit[name].weight_decay.value(point)))
        assert lr_wd * trained == pytest.approx(DISPLACEMENT.value(point)), name


@pytest.mark.parametrize("displacement, determined", [(DISPLACEMENT, True), (Mono.of(tokens="1/2"), False)])
def test_a_weight_relative_step_needs_the_displacement_below_its_init(displacement, determined):
    """`RELATIVE_WEIGHT_SCALE` reads RMS(W) at the init's scale: a displacement above it would move RMS(W)."""
    relative = Relative(Elementwise(memory_class="fixed"), normalised=False)
    unit, moved = (schedule(relative, replace(TrainingScale.weak_force(), displacement=delta), zero_init=False,
                            betas=NOISE_BETAS) for delta in (Mono(), displacement))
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
    result = schedule(declared, TrainingScale.weak_force())
    assert isinstance(result.lr, Undetermined)
    assert "has memory clock 1, but the declared slow first-moment clock is B D^-1" in result.lr.reason
    executed = replace(transform, memory_class="slow")      # the slow constructor executes beta1
    assert not isinstance(schedule(executed, TrainingScale.weak_force()).lr, Undetermined)


@pytest.mark.parametrize("shrink, derives", [(1.0, True), (1 - 1e-8, False)], ids=["beta1", "shrunk"])
def test_a_slow_tail_is_read_from_its_exact_gap(shrink, derives):
    """M9: an EMA decaying at r = shrink * beta1 has gap 1 - r -> 1 - shrink: fixed memory unless shrink = 1, however
    close (a power of 1 - beta fitted at numeric betas rounded 1 - 1e-8 to beta1's clock)."""
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):
        class Shrunk(Elementwise):
            def momentum_filter(self, betas):
                return Filter.geometric(1 - betas[0], 1 - betas[0], shrink * betas[0])
    result = schedule(Shrunk(memory_class="slow"), TrainingScale.weak_force())
    assert isinstance(result.lr, Undetermined) != derives
    if not derives:
        assert "has memory clock 1, but the declared slow first-moment clock is B D^-1" in result.lr.reason
    else:
        assert result.lr == schedule(Elementwise(memory_class="slow"), TrainingScale.weak_force()).lr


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
    declared = schedule(transform_rule_data(adam, memory_class=memory), TrainingScale.weak_force(), betas=NOISE_BETAS)
    native = schedule(Elementwise(memory_class=memory), TrainingScale.weak_force(), betas=NOISE_BETAS)
    assert not isinstance(declared.lr, Undetermined)
    assert (declared.lr, declared.update) == (native.lr, native.update)


def test_slow_lion_memory_follows_its_beta2_clock():
    """M9: slow Lion's sign argument decays at beta2, so its memory is the second clock's: a declared clock, read on
    its own clock where a clock pair splits them (alpha = min(2 p1, p2), p15 (7.20))."""
    lion = Elementwise(damped=False, memory_class="slow")
    assert [r for _, r in lion.momentum_filter((0.99, 0.999)).tails] == [0.999]
    H = Mono.of(batch=1, tokens=-1)
    assert schedule(lion, TrainingScale.weak_force()).lr == H      # lr = horizon - response, response degree 0
    split = transform_rule_data(lion, memory_clocks=MemoryClocks(H, H / 2))
    assert schedule(split, TrainingScale.weak_force()).lr == JOINT_CLOCK_ALGEBRA.exponent(kappa=H / 2, unit=H)[0]


def test_weak_force_is_each_parameter_family_at_its_exposure():
    """`schedule` reads the stated A at the parameter's own tokens D E: one weak force puts an expert on its family
    A ~ (D E)^-1/2 = its step noise (B E)^-1/2 times (B/D)^1/2, where slow Adam's lr is h - (a - b) = h / 2."""
    exposure = Exposure(Mono.of(experts=-1), Fraction(1, 4))
    weak = TrainingScale.weak_force("experts")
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
    rule = schedule(_clocked(Elementwise(damped=False), a), WEAK, betas=(0.9, 0.999))
    assert rule.lr == JOINT_CLOCK_ALGEBRA.exponent(kappa=DRIFT * a, unit=DRIFT)[0]


def test_a_filter_that_ignores_its_declared_clock_is_refused():
    # Muon's fixed momentum under a slow override: the executed filter does not move with 1 - beta1 = B/D
    data = transform_rule_data(Orthogonal(), memory_class="slow")
    v, _, error = _squared_weight_ratio(data, (DRIFT, DRIFT), None)
    assert v is None and "does not follow its declared first-moment clock" in error


def _noise_dominated(transform, betas=NOISE_BETAS):
    """WEAK with its filtered state's A/sigma at 1/2: the base ratio over ``transform``'s filter factor at ``betas``."""
    low, high = _filter_constant(_rule_data(transform), betas)
    assert low == high
    return replace(WEAK, mean_noise_ratio=1 / (2 * low))


DEGREE_ZERO = [Elementwise(damped=False), Dual(kind="sign"), Dual(kind="rows"), Dual(kind="columns"),
               Orthogonal(orthogonaliser="exact_polar")]


@pytest.mark.parametrize("a", [Fraction(0)] + QUARTERS, ids=str)
@pytest.mark.parametrize("transform", DEGREE_ZERO, ids=lambda t: getattr(t, "kind", t.name))
def test_a_degree_zero_readout_follows_the_joint_clock_algebra(transform, a):
    """lr = (1 + alpha)/2 in B/D (claim post_filter_joint_clock_algebra at kappa = alpha), alpha = min(a, 1) for the
    EMA-type filters of sign, Lion and Muon's Nesterov momentum; p16 section 10 for sign (unverified)."""
    data = _clocked(transform, a)
    rule = schedule(data, WEAK if a else _noise_dominated(data), betas=None if a else NOISE_BETAS)
    kappa = DRIFT * min(a, 1)
    assert rule.lr == JOINT_CLOCK_ALGEBRA.exponent(kappa=kappa, unit=DRIFT)[0]
    assert rule.weight_decay == DRIFT - rule.lr
    if kappa != DRIFT:
        # a filter faster than the run: the response's integrated covariance carries the step noise, response
        # Gamma / 2 = -v / 2 for a degree-0 readout, no lifetime gain; the coupled-L2 balance is for slow memory only
        response = kappa * Fraction(-1, 2)
        assert rule.step_diffusion == SDE_STEP_DIFFUSION.exponent(lr=rule.lr, response=response, gain=Mono())[0]
        coupled = schedule(data, WEAK if a else _noise_dominated(data), betas=None if a else NOISE_BETAS,
                           parameter_scale=Mono()).weight_decay_gradient_coupled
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
    rule = schedule(LION.transform, WEAK, betas=NOISE_BETAS)
    assert rule.response_source == "transform_declared"
    names = {s.name for s in rule.assumes}
    assert {FAST_STATE_DIFFUSION_LIMIT, NONDEGENERATE_INNOVATIONS, SIGN_SUSCEPTIBILITY,
            SIGN_MONOTONICITY.why} <= set(rule.assumes)
    assert "Mehler covariance sandwich" in names and "fixed-memory offset condition" in names
    for transform in (Dual(kind="rows"), Orthogonal(orthogonaliser="exact_polar")):
        rule = schedule(transform, _noise_dominated(transform))
        assert NORM_GRADIENT_SUSCEPTIBILITY in rule.assumes and SIGN_SUSCEPTIBILITY not in rule.assumes


def _long_run(rule) -> str:
    (stated,) = [s for s in rule.assumes if s.name == "nonzero long-run covariance"]
    return stated.statement


def test_a_fixed_filter_states_a_nonzero_long_run_covariance_where_its_taps_are_negative_or_unchecked():
    # MARS-Lion's corrected argument at base betas (0.9, 0.99): its second tap is negative
    mars = Corrected(Elementwise(damped=False))
    assert min(mars.momentum_filter((0.9, 0.99)).taps) < 0
    fixed = schedule(mars, _noise_dominated(mars, (0.9, 0.99)), betas=(0.9, 0.99))
    assert fixed.lr == JOINT_CLOCK_ALGEBRA.exponent(kappa=Mono(), unit=DRIFT)[0]
    assert "a negative weight at the executed base betas (0.9, 0.99)" in _long_run(fixed)
    assert "[0, inf] over every base beta (none given)" in schedule(mars, WEAK).lr.reason     # its taps' signs open
    lion = schedule(LION.transform, WEAK, betas=NOISE_BETAS)
    assert "Mehler covariance sandwich" in {s.name for s in lion.assumes}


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
    rule = schedule(transform_rule_data(slow, memory_clocks=clocks), WEAK, betas=betas)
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
    # the shipped quintic Newton-Schulz is not monotone (`newton_schulz.QUINTIC_MONOTONICITY`, a witness), its
    # susceptibility premise withdrawn
    (PREMISE_FREE_QUINTIC, "newton-schulz quintic not monotone"),
    # an even readout (|m| / ||m||: J_1 T = 0, no drift), declared not monotone
    (dataclasses.replace(transform_rule_data(Elementwise(damped=False)), monotonicity=Monotonicity(False, Stated(
        "even readout", "T(-m) = T(m), so E[T(R) R] = 0: J_1 T = 0 and the mean response has no linear part."))),
     "even readout"),
], ids=["quintic", "even"])
def test_a_readout_without_a_positive_susceptibility_is_refused(data, refutation):
    """Refused as underived, its refutation (`Monotonicity.why`) stated."""
    rule = schedule(data, WEAK, betas=NOISE_BETAS)
    assert isinstance(rule.lr, Undetermined) and "stationary response and integrated covariance are underived" in \
        rule.lr.reason
    assert rule.response_source == "underived"
    assert data.monotonicity.why in rule.assumes and data.monotonicity.why.name == refutation


@pytest.mark.parametrize("law, why", [("sign_symmetric", "only a sign-symmetric law is stated"),
                                      (None, "no law is declared")])
def test_the_susceptibility_certificate_needs_declared_gaussian_innovations(law, why):
    rule = schedule(LION.transform, replace(WEAK, innovations=law), betas=NOISE_BETAS)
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


def _mean_noise_factor(filt: Filter) -> float:
    """sum h / sqrt(sum h^2), summed directly (independent of `Filter.amplification`'s closed form)."""
    return filt.dc_gain / math.sqrt(float(np.sum(filt(np.arange(20000)) ** 2)))


def test_the_filtered_ratio_decides_fixed_memory_dominance():
    """The same scale between the two momenta's thresholds: the low momentum's filtered state is noise dominated and
    Muon derives under its susceptibility premise; the high one's is mean dominated and derives read at the mean in its
    own geometry. At the high threshold itself the ratio meets 1 and is refused."""
    low, high = (Orthogonal(momentum=mu) for mu in (0.5, 0.95))
    factors = [_mean_noise_factor(t.momentum_filter(None)) for t in (low, high)]
    between = replace(TrainingScale.weak_force(), mean_noise_ratio=1 / math.sqrt(factors[0] * factors[1]))
    derived, mean = (schedule(t, between) for t in (low, high))
    assert derived.response_source == "transform_declared" and QUINTIC_MONOTONICITY.premise in derived.assumes
    assert derived.lr == schedule(low, TrainingScale.weak_force()).lr
    assert SPECTRAL_MEAN_DOMINATED_RESPONSE in mean.assumes and QUINTIC_MONOTONICITY.premise not in mean.assumes
    assert mean.lr == DRIFT
    boundary = schedule(high, replace(between, mean_noise_ratio=1 / factors[1]))
    assert "meet at a boundary" in boundary.lr.reason


def test_a_beta_dependent_filter_reads_its_factor_at_the_base_betas():
    """Lion's sign argument: without base betas its nonnegative filter bounds the factor below by 1 only, which leaves
    A/sigma = 1/2 undecided; at base betas the factor decides it either way."""
    lion = Elementwise(damped=False)
    weak = TrainingScale.weak_force()
    assert "not on one side of 1" in schedule(lion, weak).lr.reason
    for betas in ((0.5, 0.5), (0.9, 0.99)):
        mean = weak.mean_noise_ratio * _mean_noise_factor(lion.momentum_filter(betas)) > 1
        rule = schedule(lion, weak, betas=betas)
        assert (FIXED_MEAN_DOMINATED_RESPONSE in rule.assumes) == mean
        assert (SIGN_SUSCEPTIBILITY in rule.assumes) != mean
        assert not isinstance(rule.lr, Undetermined)
