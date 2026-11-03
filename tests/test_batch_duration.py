"""Two-moment batch/duration rule."""

from dataclasses import replace
from fractions import Fraction

import pytest
import torch

from tensor_engine import (ADAM, LION, EpsilonResponse, MUON, EngineOptimizer, Exposure, Mono,
                           NO_JOINT_DRIFT_DIFFUSION_SCALING, Sphere, MultiplierFree, TrainingScale, UnitInit,
                           derive_for, parameterize)
from tensor_engine.calculus import (Chain, Elementwise, Identity, MemoryClass, MemoryClocks, Orthogonal,
                                    TransformRuleData, transform_rule_data)
from tensor_engine.exponents import ONE
from tensor_engine.filter_transforms import AdEMAMix
from tensor_engine.model_zoo.models import mlp
from tensor_engine.sde import (CENTRED_RESPONSE_LAW, CENTRED_RESPONSE_SUSCEPTIBILITY, FORGETTING_CONDITION,
                               HYBRID_LIMIT, ISO_HORIZON, Innovations, Undetermined, momentum_filter_tau, schedule)
from tensor_engine.torch_bridge import param_groups
from tensor_engine.torch_optim import DEFAULT_EPS
from tests import references as ref


def ranged(A=Mono(), sigma=Mono(), **kwargs):
    return TrainingScale(A, sigma, axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                         mean_noise_ratio=1, **kwargs)


def test_schedule_uses_parameter_exposure_scaling():
    exposure = Exposure(Mono.of(experts=-1), Fraction(1, 4))
    scale = TrainingScale(Mono.of(tokens=-1),
                          axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384), ("experts", 1, 4)),
                          mean_noise_ratio=1)
    result = schedule(Elementwise(), scale, exposure=exposure)
    assert result.exposure == exposure
    assert result.eps == Mono.of(batch="-1/2", experts="1/2")


def test_exposure_moves_sgd_lr_and_decay_but_not_the_betas():
    # lr ~ B D^(-1/2) and decay ~ D^(-1/2) are not degree 0 under (B, D) -> (B + e, D + e), e = experts^-1: the shifts
    # are e^(1/2) and e^(-1/2); the horizon B/D and the steps D/B cancel e, so the beta clocks stay put
    scale = TrainingScale(Mono.of(tokens=-1),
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


@pytest.mark.parametrize("scale, expected", [
    (ranged(Mono.of(tokens=-1)), (Mono.of(batch="1/2", tokens="-1/2"), Mono.of(batch="-1/2"), Mono.of(batch="1/2", tokens="-1/2"))),
    (TrainingScale(Mono.of(tokens="-1/4"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                   mean_noise_ratio=0.25),
     (Mono.of(batch="1/2", tokens="-3/4"), Mono.of(batch="-1/2"), Mono.of(batch="1/2", tokens="-1/4"))),
    (ranged(Mono()), (Mono.of(batch=1, tokens=-1), Mono(), Mono())),
])
def test_adam_regime_rows_are_derived(scale, expected):
    result = schedule(Elementwise(), scale)
    assert (result.lr, result.eps, result.weight_decay) == expected


def test_complete_d_p_schedule_keeps_paper_claim_separate_from_engine_result():
    result = schedule(Elementwise(), ranged(Mono.of(tokens=-1)))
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


def test_power_lines_claim_is_separate_from_computed_engine_exponents():
    engine = ref.engine_iso_horizon_adamw(schedule(Elementwise(), ranged()))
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
    assert "A/sigma=3" in assumption.statement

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
    data = TransformRuleData(base, MemoryClass.SLOW, (0, 0), None, False, 0, False,
                             MemoryClocks(delta, delta))
    result = schedule(data, ranged(stationary_mean_response=mean_response,
                                   integrated_covariance=covariance))
    assert result.lr == (h + delta) * Fraction(1, 2)
    assert result.weight_decay == (h - delta) * Fraction(1, 2)
    assert result.one_minus_beta1 == delta


def test_nonstandard_clocks_need_a_declared_response():
    h = Mono.of(batch=1, tokens=-1)
    delta = h * 2
    base = Elementwise()
    data = _clock_data(base, MemoryClass.SLOW, MemoryClocks(delta, delta))
    missing = schedule(data, ranged(Mono.of(tokens="-1/2")))
    assert missing.one_minus_beta1 == delta
    assert isinstance(missing.lr, Undetermined)
    assert base.name in missing.lr.reason
    m = h * Fraction(1, 4)
    declared = schedule(data, ranged(Mono.of(tokens="-1/2"), stationary_mean_response=m,
                                     integrated_covariance=m * 2 - h))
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
    data = TransformRuleData(base, memory, base.output_homogeneity, base.damping_homogeneity, True,
                             base.stationary_response_degree, True, clocks(h))
    with pytest.raises(ValueError, match="contradicts"):
        schedule(data, ranged(stationary_mean_response=Mono(), integrated_covariance=Mono()))


def test_gradient_coupled_l2_tracks_force_over_parameter_scale():
    result = schedule(Elementwise(), ranged(Mono.of(tokens="-1/2")),
                      parameter_scale=Mono.of(width="-1/2"))
    assert result.weight_decay_gradient_coupled == Mono.of(tokens="-1/2", width="1/2")
    assert any(item.name == "coupled L2 force balance" for item in result.assumes)


@pytest.mark.parametrize("mean, ratio, expected", [
    (Mono.of(tokens=-1), 1, Mono.of(tokens="-1/2")),
    (Mono.of(tokens="-1/4"), 100, Mono.of(tokens="-1/4")),
])
def test_gradient_coupled_l2_uses_resolved_first_moment(mean, ratio, expected):
    result = schedule(Elementwise(), TrainingScale(
        mean, axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)), mean_noise_ratio=ratio
    ), parameter_scale=Mono())
    assert result.weight_decay_gradient_coupled == expected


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
    training = ranged(Mono.of(tokens=-1))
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


def test_declared_clocks_reach_anytime_beta_updates():
    h = Mono.of(batch=1, tokens=-1)
    clocks = MemoryClocks(h * Fraction(1, 2), h * 2)
    optimizer = Chain(Elementwise(), memory_clocks=clocks)
    graph = mlp(biases=False)
    training = ranged(Mono.of(tokens=-1), stationary_mean_response=Mono(), integrated_covariance=-h)
    rules = parameterize(derive_for(graph, optimizer), optimizer, training=training)
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    groups = param_groups({"W_h1": parameter}, {"W_h1": rules["W_h1"]},
                          {"width": 1, "batch": 1, "tokens": 1}, 1.0,
                          optimizer=optimizer, graph=graph, base_eps=DEFAULT_EPS, base_betas=(0.8, 0.6),
                          base_weight_decay=0.0)
    anchor = torch.nn.Parameter(torch.eye(2))
    groups.append({"params": [anchor], "lr": 1.0, "transform": Elementwise(),
                   "sphere": True, "step": "normalized", "betas": (0.8, 0.6)})
    engine = EngineOptimizer(groups, lr_free=True, anytime=True,
                             window=2, check_every=1)

    assert (engine.beta_duration_rules[0].one_minus_beta1,
            engine.beta_duration_rules[0].one_minus_beta2) == (clocks.first, clocks.second)
    engine.t0 = 1
    engine.t = 3
    engine.eta0 = 0.01
    parameter.grad = torch.ones_like(parameter)
    anchor.grad = torch.ones_like(anchor)
    engine.step()
    assert engine.param_groups[0]["betas"] == pytest.approx((0.9, 0.975))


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

    expected = effective - 0.0025 * (effective_grad + 0.1 * 4096**-0.5 * 16**-0.5 * effective)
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
EXPERT_EXPOSURE = Exposure(Mono.of(experts=-1), Fraction(1, 4))
DETERMINED_SCALES = [  # (scale, exposure) with a determined fixed-memory schedule
    (TrainingScale.weak_force(), Exposure()), (ranged(Mono.of(tokens="-1/2")), Exposure()),
    (TrainingScale(Mono.of(tokens="-1/2", experts="1/2"), axis_ranges=(("batch", 1, 1), ("tokens", 1, 1),
                                                                         ("experts", 1, 1)),
                   mean_noise_ratio=0.5), EXPERT_EXPOSURE)]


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


UNDETERMINED_FIXED_SCALES = [
    TrainingScale(Mono.of(tokens="-1/4"), axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)),
                  mean_noise_ratio=0.25),
    TrainingScale(axis_ranges=(("batch", 16, 64), ("tokens", 4096, 16384)), mean_noise_ratio=2),      # strong force
]


@pytest.mark.parametrize("scale", UNDETERMINED_FIXED_SCALES)
def test_an_undetermined_gaussian_schedule_is_not_called_derived_nor_proved(scale):
    result = schedule(FIXED_ADAM, scale)
    stated_only = schedule(FIXED_ADAM, with_innovations(scale, None))
    assert isinstance(result.lr, Undetermined) and result.lr.reason == NO_JOINT_DRIFT_DIFFUSION_SCALING
    assert exponents(result) == exponents(stated_only)
    assert result.response_source == "transform_declared"
    assert not assumption(result, "iid Gaussian innovations, frozen parameter")
    assert CENTRED_RESPONSE_LAW in result.assumes
    (stays,) = assumption(result, "Gaussian response not derived")
    assert "violate 2 * mean_response - integrated_covariance = batch/tokens" in stays.statement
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
    assert gaussian.assumes == none.assumes + (cited,)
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
    sphere = transform_rule_data(FIXED_ADAM, normalised_after_filter=True)
    assert (sphere.centring_claims, sphere.response_claims, sphere.response_scope) == ((), (), None)


@pytest.mark.parametrize("transform", NO_CLAIMS_FIXED + [transform_rule_data(FIXED_ADAM, normalised_after_filter=True)])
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
    result = schedule(Elementwise(), ranged(Mono.of(tokens=-1), epsilon_response="fixed_dominant"))
    assert result.eps == Mono()
    assert result.lr == Mono.of(batch=1, tokens="-1/2")


@pytest.mark.parametrize("field", ["rho3", "eps_bias"])
def test_offset_certificate_inputs_are_nonnegative(field):
    with pytest.raises(ValueError, match=field + " must be nonnegative"):
        TrainingScale(**{field: -1})
    TrainingScale(innovations=None, **{field: 0})


@pytest.mark.parametrize("damping", [(1, 0), (0, 1)])
def test_damping_homogeneity_uses_declared_filter_moment_scales(damping):
    scale = ranged(Mono.of(tokens="-1/2"))
    a, b, _, error = scale.moments()
    assert error is None and a != b
    base = Elementwise()
    common = dict(transform=base, output_homogeneity=base.output_homogeneity,
                  damping_homogeneity=damping, second_moment_normalised=True,
                  stationary_response_degree=base.stationary_response_degree, entrywise=True)
    slow = schedule(TransformRuleData(memory_class=MemoryClass.SLOW, **common), scale)
    fixed = schedule(TransformRuleData(memory_class=MemoryClass.FIXED, **common), scale)
    assert slow.eps == (a if damping == (1, 0) else b)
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
    optimizer = Sphere(inner)
    rule = parameterize(derive_for(mlp(biases=False), optimizer), optimizer,
                        training=ranged())["W_h1"]
    assert rule.memory_class == "fixed"
    assert rule.one_minus_beta1 == Mono()
    assert rule.one_minus_beta2 == Mono()
    assert rule.response_source == "underived"


def test_innovations_do_not_reach_a_sphere_normalised_step():
    optimizer = Sphere(ADAM)
    derivation = derive_for(mlp(biases=False), optimizer)
    training = [ranged(stationary_response="centred", innovations=law) for law in (None, "gaussian")]
    rules = [parameterize(derivation, optimizer, training=scale)["W_h1"] for scale in training]
    assert rules[0].offset_certificate_status.value == rules[1].offset_certificate_status.value == "unchecked"
    assert rules[0].assumes == rules[1].assumes
    assert rules[0].response_source == rules[1].response_source == "stated"


@pytest.mark.parametrize("transform", [ADAM.transform, LION.transform,
                                        Elementwise(damped=False), MUON.transform])
def test_engine_optimizer_schedules_normalised_sphere_rule_data(transform):
    parameter = torch.nn.Parameter(torch.ones(4, 4))
    optimizer = EngineOptimizer([{"betas": (0.9, 0.99), "params": [parameter], "lr": 0.1, "transform": transform,
                                  "sphere": True, "step": "normalized"}])
    rule = optimizer.beta_duration_rules[0]
    assert optimizer.param_groups[0]["memory_class"] == "fixed"
    assert rule.one_minus_beta1 == Mono()
    assert rule.one_minus_beta2 == Mono()
    assert rule.response_source == "underived"


def test_engine_optimizer_anytime_uses_explicit_weak_force_scale():
    parameter = torch.nn.Parameter(torch.ones(4, 4))
    optimizer = EngineOptimizer([{"betas": (0.9, 0.99), "params": [parameter], "lr": 0.1, "transform": Elementwise(),
                                  "sphere": True, "step": "normalized"}],
                                lr_free=True, anytime=True, window=10, check_every=5)
    assert optimizer.duration_rules.lr == Mono.of(batch="1/2", tokens="-1/2")
    optimizer.t0 = 1000
    optimizer.t = 3999
    optimizer.eta0 = 0.3
    assert optimizer.angle / optimizer.eta0 == pytest.approx(0.5)


def test_engine_optimizer_beta_duration_rules_cover_memory_classes():
    parameters = [torch.nn.Parameter(torch.ones(2, 2)) for _ in range(3)]
    optimizer = EngineOptimizer([
        {"betas": (0.9, 0.99), "params": [parameters[0]], "lr": 0.1, "transform": Elementwise()},
        {"betas": (0.9, 0.99), "params": [parameters[1]], "lr": 0.1, "transform": Elementwise(memory_class="hybrid")},
        {"betas": (0.9, 0.99), "params": [parameters[2]], "lr": 0.1, "transform": Elementwise(memory_class="fixed")},
    ])
    h = Mono.of(batch=1, tokens=-1)
    clocks = [(rule.one_minus_beta1, rule.one_minus_beta2) for rule in optimizer.beta_duration_rules]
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
