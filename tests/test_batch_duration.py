"""Two-moment batch/duration rule."""

from fractions import Fraction

import pytest
import torch

from tensor_engine import (ADAM, LION, MUON, EngineOptimizer, Exposure, Mono, NO_JOINT_DRIFT_DIFFUSION_SCALING, Sphere,
                           TrainingScale, derive_for, parameterize)
from tensor_engine.calculus import Chain, Elementwise, Identity, MemoryClass, Orthogonal, TransformRuleData
from tensor_engine.exponents import ONE
from tensor_engine.model_zoo.models import mlp
from tensor_engine.sde import (FORGETTING_CONDITION, HYBRID_LIMIT, ISO_HORIZON, Undetermined,
                               momentum_filter_tau, schedule)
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
