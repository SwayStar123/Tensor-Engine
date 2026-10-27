"""Two-moment batch/duration rule."""

from fractions import Fraction

import pytest
import torch

from tensor_engine import (ADAM, LION, EpsilonResponse, MUON, EngineOptimizer, Exposure, Mono,
                           NO_JOINT_DRIFT_DIFFUSION_SCALING, Sphere, MultiplierFree, TrainingScale, UnitInit,
                           derive_for, parameterize)
from tensor_engine.calculus import (Chain, Elementwise, Grafted, Identity, Kronecker, MemoryClass, MemoryClocks,
                                    Orthogonal, Rotated, TransformRuleData, transform_rule_data)
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo.models import mlp
from tensor_engine.sde import (FILTERED_RMS, FORGETTING_CONDITION, HYBRID_LIMIT, ISO_HORIZON, Undetermined,
                               momentum_filter_tau, schedule)
from tensor_engine.torch_bridge import param_groups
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
        rho3=1, eps_bias=0.3, mean_noise_ratio=0.001, stationary_response="centred")
    base_experts = TrainingScale(
        axis_ranges=(("batch", 100, 100), ("tokens", 100, 100), ("experts", 1, 1)),
        rho3=1, eps_bias=0.3, mean_noise_ratio=0.001, stationary_response="centred")

    assert schedule(transform, base_experts, betas=(0.9, 0.99),
                    exposure=exposure).offset_certificate_status.value == "passed"
    assert schedule(transform, ranged_experts, betas=(0.9, 0.99),
                    exposure=exposure).offset_certificate_status.value == "failed"

    constant_threshold = TrainingScale(
        axis_ranges=ranged_experts.axis_ranges, rho3=1, eps_bias=0.7,
        mean_noise_ratio=0.001, stationary_response="centred")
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
    return TransformRuleData(base, memory, base.output_homogeneity, base.damping_homogeneity, True,
                             base.stationary_response_degree, True, clocks)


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
    assert str(base) in missing.lr.reason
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
                          optimizer=optimizer, graph=graph, base_weight_decay=0.01)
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
                          optimizer=optimizer, graph=graph, base_betas=(0.8, 0.6), base_weight_decay=0.0)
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
                              optimizer=optimizer, graph=graph, base_weight_decay=0.1)
        EngineOptimizer(groups, momentum=None).step()
        results.append(parameter.detach() * multiplier)

    lr = 0.01 * 16**2 * 4096**-1.5     # B^2 D^-3/2: the slow heavy-ball lr absorbs its gain 1/(1 - beta1) = D/B
    expected = effective - lr * (effective_grad + 0.1 * 4096**-0.5 * 16**-0.5 * effective)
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
    passing = ranged(rho3=1e-9, eps_bias=1, stationary_response="centred")
    failing = ranged(rho3=1, eps_bias=1e-9, stationary_response="centred")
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


def test_epsilon_constant_offset_is_derived():
    result = schedule(Elementwise(), ranged(Mono.of(tokens=-1), epsilon_response="fixed_dominant"))
    assert result.eps == Mono()
    assert result.lr == Mono.of(batch=1, tokens="-1/2")


@pytest.mark.parametrize("field", ["rho3", "eps_bias"])
def test_offset_certificate_inputs_are_nonnegative(field):
    with pytest.raises(ValueError, match=field + " must be nonnegative"):
        TrainingScale(**{field: -1})
    TrainingScale(**{field: 0})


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


@pytest.mark.parametrize("transform", [ADAM.transform, LION.transform,
                                        Elementwise(damped=False), MUON.transform])
def test_engine_optimizer_schedules_normalised_sphere_rule_data(transform):
    parameter = torch.nn.Parameter(torch.ones(4, 4))
    optimizer = EngineOptimizer([{"params": [parameter], "lr": 0.1, "transform": transform,
                                  "sphere": True, "step": "normalized"}])
    rule = optimizer.beta_duration_rules[0]
    assert optimizer.param_groups[0]["memory_class"] == "fixed"
    assert rule.one_minus_beta1 == Mono()
    assert rule.one_minus_beta2 == Mono()
    assert rule.response_source == "underived"


def test_engine_optimizer_anytime_uses_explicit_weak_force_scale():
    parameter = torch.nn.Parameter(torch.ones(4, 4))
    optimizer = EngineOptimizer([{"params": [parameter], "lr": 0.1, "transform": Elementwise(),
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
        {"params": [parameters[0]], "lr": 0.1, "transform": Elementwise()},
        {"params": [parameters[1]], "lr": 0.1, "transform": Elementwise(memory_class="hybrid")},
        {"params": [parameters[2]], "lr": 0.1, "transform": Elementwise(memory_class="fixed")},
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


WEAK = TrainingScale.weak_force()      # A ~ D^-1/2, noise dominant at the base: a = -D/2, b = -B/2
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
    # with the mean dominant a = b = 0, so drift and RMS agree: update = lr = h
    (Elementwise(memory_class="hybrid"), MEAN, DRIFT, DRIFT),
    (Elementwise(), MEAN, DRIFT, DRIFT),
    # fixed Adam, centred: lr = h - (A - b) = B/2 - D/2; both states at b: update = lr
    (Elementwise(memory_class="fixed"), TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=WEAK.axis_ranges,
                                                      mean_noise_ratio=0.5, stationary_response="centred"),
     HALF, HALF),
])
def test_step_rms_hand_derived(transform, scale, lr, update):
    exps = schedule(transform, scale)
    assert (exps.lr, exps.update) == (lr, update)


def test_heavy_ball_decay_carries_its_gain():
    # slow SGD: decay matches the drift's response, its first moment a + D - B = B^-1 D^(1/2) (heavy ball's gain)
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


@pytest.mark.parametrize("transform", [Identity(), Elementwise(), Kronecker(), Rotated(),
                                       Grafted(Elementwise(), Elementwise()), Grafted(Identity(), Elementwise())],
                         ids=str)
def test_bias_corrected_flag_matches_execution(transform):
    # on a constant gradient a bias-corrected first moment equals it whatever beta1; an uncorrected geometric filter
    # carries its partial sum, which depends on beta1
    outputs = []
    for beta1 in (0.5, 0.9):
        state, g = {}, torch.ones(6, 4, dtype=torch.float64)
        for t in range(1, 4):
            out = transform.execute(g, state, t, (beta1, 0.99), 1e-12)
        outputs.append(out)
    assert torch.allclose(outputs[0], outputs[1]) == transform.bias_corrected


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
    exps = schedule(data, TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=WEAK.axis_ranges, mean_noise_ratio=mean,
                                        **extra))
    output = exps.update - exps.lr
    gen = torch.Generator().manual_seed(7)
    rms = []
    for batch, tokens in POINTS:
        transform = data.transform if isinstance(data, TransformRuleData) else data
        betas, state = (0.9 if power == 0 else 1 - (batch / tokens) ** float(power), 1 - 1e-6), {}
        for t in range(1, tokens // batch + 1):
            g = mean / tokens ** 0.5 + torch.randn(4000, generator=gen, dtype=torch.float64) / batch ** 0.5
            out = transform.execute(g, state, t, betas, 1e-12)
        rms.append(out.square().mean().sqrt().item())
    for (batch, tokens), measured in zip(POINTS[1:], rms[1:]):
        predicted = output.value({"batch": batch / POINTS[0][0], "tokens": tokens / POINTS[0][1]})
        assert measured / rms[0] == pytest.approx(predicted, rel=0.1), (batch, tokens)


@pytest.mark.parametrize("batch, tokens", [(64, 2048), (16, 8192), (16, 32768)])
def test_heavy_ball_displacement_is_iso_horizon(batch, tokens, one_thread):
    # the shipped heavy ball (`Identity.execute`) at the engine's rendered lr and beta1 (base 0.01 and 1 - beta1 = 0.1
    # at B, D = 16, 2048) moves the weights by O(1) over the run, as at the base: its lr absorbs the gain 1/(1 - beta1).
    # Tolerance 10%: beta1^k = (1 - 0.1 B/D)^(D/B) is e^-0.1 up to O(B/D), and 2000 coordinates give about 2% per run
    exps = schedule(Identity(), TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=WEAK.axis_ranges,
                                              mean_noise_ratio=0.5))

    def displacement(b, d):
        ratios = {"batch": b / 16, "tokens": d / 2048}
        lr, betas = 0.01 * exps.lr.value(ratios), (1 - 0.1 * exps.one_minus_beta1.value(ratios), 0.99)
        gen, x, state = torch.Generator().manual_seed(0), torch.zeros(2000, dtype=torch.float64), {}
        for t in range(1, d // b + 1):
            g = 0.5 / d ** 0.5 + torch.randn(2000, generator=gen, dtype=torch.float64) / b ** 0.5
            x -= lr * Identity().execute(g, state, t, betas, 0.0)
        return x.square().mean().sqrt().item()

    assert displacement(batch, tokens) / displacement(16, 2048) == pytest.approx(1.0, rel=0.1)
