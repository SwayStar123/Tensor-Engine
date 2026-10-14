"""Batch-size and training-duration rules from the SDE-matching principle."""
from fractions import Fraction

import pytest

from tensor_engine import SGD, ADAM, Mono, MUON, TrainingScale, derive, parameterize
from tensor_engine.calculus import (Grafted, Identity, Kronecker, MemoryClass, Rotated,
                                    Elementwise)
from tensor_engine.sde import (CENTRED_RESPONSE_SUSCEPTIBILITY, FIXED_MEMORY_RESPONSE, HYBRID_LIMIT,
                               SLOW_MEMORY_RESPONSE, Undetermined, schedule)
from tensor_engine.update_norms import UnitRMS

from . import references as ref
from tensor_engine.model_zoo.models import deep_transformer


def _centred_fixed_scale(**kwargs):
    return TrainingScale(stationary_response="centred",
                         stationary_mean_response=Mono.of(batch="1/2", tokens="-1/2"),
                         integrated_covariance=Mono(), **kwargs)


def test_complete_d_p_schedule_factors():
    s = schedule(normalises_gradient=True)
    for quantity, claimed in ref.COMPLETE_D_P_SCHEDULE.items():
        got = getattr(s, quantity)
        if ("COMPLETE_D_P_SCHEDULE", quantity) in ref.KNOWN_DISAGREEMENTS:
            assert got != claimed and got.get("batch") == claimed.get("batch"), quantity
            continue
        assert got == claimed, f"{quantity}: engine {got}, paper {claimed}"


def test_default_two_moment_rule_is_the_previous_weak_force_rule():
    s = schedule(normalises_gradient=True)
    assert s.steps == Mono.of(batch=-1, tokens=1)
    assert s.lr == s.weight_decay == Mono.of(batch="1/2", tokens="-1/2")
    assert s.eps == Mono.of(batch="-1/2")
    assert s.weight_decay_decoupled == s.one_minus_beta1 == Mono.of(batch=1, tokens=-1)
    assert s.one_minus_beta2 == s.one_minus_beta1


def test_memory_classes_have_separate_clocks_and_hybrid_keeps_weak_force_factors():
    from tensor_engine import MemoryClass

    h = Mono.of(batch=1, tokens=-1)
    slow = schedule(True, memory_class=MemoryClass.SLOW)
    hybrid = schedule(True, memory_class=MemoryClass.HYBRID)
    fixed = schedule(False, memory_class=MemoryClass.FIXED,
                     normalises_after_filter=True)
    assert (slow.one_minus_beta1, slow.one_minus_beta2) == (h, h)
    assert (hybrid.one_minus_beta1, hybrid.one_minus_beta2) == (Mono(), h)
    assert (fixed.one_minus_beta1, fixed.one_minus_beta2) == (Mono(), Mono())
    weak = Mono.of(batch="1/2", tokens="-1/2")
    assert hybrid.lr == hybrid.weight_decay == weak
    assert hybrid.eps == Mono.of(batch="-1/2")


def test_fixed_filter_matching_uses_stated_response_and_covariance():
    from tensor_engine import CorrectorStatus

    weak = schedule(False, TrainingScale(stationary_response="centred",
                                         stationary_mean_response=Mono.of(batch="1/2", tokens="-1/2"),
                                         integrated_covariance=Mono(), epsilon_response="co_scaled",
                                         corrector_status="zero"), memory_class="fixed",
                    normalises_after_filter=True, damping_homogeneity=None)
    signal = schedule(False, TrainingScale(first_moment="signal", stationary_response="centred",
                                           stationary_mean_response=Mono(),
                                           integrated_covariance=Mono.of(batch=-1, tokens=1),
                                           epsilon_response="co_scaled"),
                      memory_class="fixed", normalises_after_filter=True, damping_homogeneity=None)
    horizon = schedule(False, TrainingScale(epsilon_response="co_scaled"), memory_class="slow",
                       normalises_after_filter=True, damping_homogeneity=None)
    assert weak.lr == weak.weight_decay == Mono.of(batch="1/2", tokens="-1/2")
    assert weak.corrector_status is CorrectorStatus.ZERO
    assert signal.lr == horizon.lr == Mono.of(batch=1, tokens=-1)
    assert signal.weight_decay == horizon.weight_decay == Mono()
    assert horizon.augmented_state == "integrated Ornstein-Uhlenbeck filter state"
    assert FIXED_MEMORY_RESPONSE in weak.assumes
    assert SLOW_MEMORY_RESPONSE not in weak.assumes
    assert SLOW_MEMORY_RESPONSE in horizon.assumes
    assert FIXED_MEMORY_RESPONSE not in horizon.assumes


@pytest.mark.parametrize("homogeneity", [(0, 0), (7, -3), None])
def test_fixed_filter_matching_rejects_missing_or_incompatible_scalings(homogeneity):
    missing = schedule(scale=TrainingScale(first_moment="signal", stationary_response="centred"),
                       normalises_after_filter=True, memory_class="fixed",
                       output_homogeneity=homogeneity)
    incompatible = schedule(
        scale=TrainingScale(first_moment="signal", stationary_response="centred",
                            stationary_mean_response=Mono(), integrated_covariance=Mono()),
        normalises_after_filter=True, memory_class="fixed", output_homogeneity=homogeneity)

    assert isinstance(missing.lr, Undetermined)
    assert missing.lr.reason == "fixed-filter response and integrated covariance scalings are unstated"
    assert isinstance(incompatible.lr, Undetermined)
    assert "violate 2 * mean_response - integrated_covariance" in incompatible.lr.reason


def test_default_training_scale_leaves_fixed_memory_exponents_undetermined():
    unresolved = schedule(True, TrainingScale(), memory_class="fixed")

    for coefficient in (unresolved.lr, unresolved.eps, unresolved.weight_decay,
                        unresolved.weight_decay_decoupled):
        assert coefficient == Undetermined("fixed-beta stationary response centring is undetermined")


def test_asymmetric_fixed_beta_reports_centring_and_bias_instead_of_new_exponent():
    critical = schedule(True, TrainingScale(stationary_response="skewed",
                                            skew_batch_regime="sqrt_duration"),
                        memory_class="fixed")
    assert critical.lr == Mono.of(batch="1/2", tokens="-1/2")
    assert critical.biased_drift == "finite skew-induced stationary drift"
    centred = schedule(True, TrainingScale(stationary_response="skewed",
                                           skew_batch_regime="above_sqrt_duration"),
                       memory_class="fixed")
    assert centred.biased_drift is None
    below = schedule(True, TrainingScale(stationary_response="skewed",
                                         skew_batch_regime="below_sqrt_duration"),
                     memory_class="fixed")
    assert isinstance(below.lr, Undetermined)
    assert "no scalar transfer rule" in below.lr.reason
    assert below.biased_drift == "diverging skew-induced stationary drift"
    with pytest.raises(ValueError, match=r"requires the stated B versus sqrt\(D\) regime"):
        schedule(True, TrainingScale(stationary_response="skewed"), memory_class="fixed")


def test_epsilon_crossover_requires_fixed_response_ratio():
    mean_response = Mono.of(tokens="-1/2")
    covariance = Mono.of(batch=-1)
    fixed = schedule(True, TrainingScale(
        epsilon_response="fixed_dominant",
        fixed_dominant_mean_response=mean_response,
        fixed_dominant_integrated_covariance=covariance,
    ))
    assert fixed.lr == Mono.of(batch=1, tokens="-1/2")
    assert fixed.eps == Mono()
    assert fixed.weight_decay == Mono.of(tokens="-1/2")
    horizon = Mono.of(batch=1, tokens=-1)
    assert fixed.lr + mean_response == horizon
    assert 2 * fixed.lr + covariance == horizon
    assert fixed.weight_decay == mean_response
    assert fixed.weight_decay_decoupled == horizon
    unknown = schedule(True, TrainingScale(epsilon_response="undetermined"))
    assert isinstance(unknown.lr, Undetermined)
    assert unknown.lr.reason == "J/sqrt(Gamma) response ratio is not fixed"


def test_post_filter_epsilon_crossover_uses_changed_degree():
    fixed = schedule(True, _centred_fixed_scale(
        epsilon_response="fixed_dominant",
        fixed_dominant_mean_response=Mono.of(tokens="-1/2"),
        fixed_dominant_integrated_covariance=Mono.of(batch=-1),
    ),
                     memory_class="fixed", normalises_after_filter=True)
    assert fixed.lr == Mono.of(batch=1, tokens="-1/2")
    assert fixed.eps == Mono()
    assert fixed.weight_decay == Mono.of(tokens="-1/2")
    co_scaled_only = schedule(True, _centred_fixed_scale(epsilon_response="fixed_dominant"),
                              memory_class="fixed", normalises_after_filter=True)
    assert isinstance(co_scaled_only.lr, Undetermined)
    assert co_scaled_only.lr.reason == \
        "fixed-dominant response and integrated covariance scalings are unstated"
    unknown = schedule(True, _centred_fixed_scale(epsilon_response="undetermined"),
                       memory_class="fixed", normalises_after_filter=True)
    assert isinstance(unknown.lr, Undetermined)
    assert unknown.lr.reason == "J/sqrt(Gamma) response ratio is not fixed"


@pytest.mark.parametrize("first_moment,second_moment", [
    ("signal", "noise"),
    ("signal", "signal"),
])
def test_hybrid_memory_rejects_nonweak_regimes(first_moment, second_moment):
    scale = TrainingScale(first_moment=first_moment, second_moment=second_moment)
    regime = f"{first_moment}/{second_moment}"
    with pytest.raises(
            ValueError,
            match=rf"hybrid memory class.*weak-force noise/noise regime.*{regime} regime"):
        schedule(True, scale, memory_class=MemoryClass.HYBRID)


def test_fixed_post_filter_parameterization_uses_stated_matching_rule():
    from tensor_engine import LION, derive_for
    from tensor_engine.model_zoo.models import mlp

    rule = parameterize(derive_for(mlp(biases=False), LION), LION,
                        training=TrainingScale(first_moment="signal", stationary_response="centred",
                                               stationary_mean_response=Mono(),
                                               integrated_covariance=Mono.of(batch=-1, tokens=1)))["W_h1"]
    assert rule.lr.get("batch") == 1
    assert rule.lr.get("tokens") == -1
    assert rule.weight_decay.get("batch") == 0


def test_fixed_post_filter_parameterization_reports_absent_response_data():
    from tensor_engine import LION, derive_for
    from tensor_engine.model_zoo.models import mlp

    rule = parameterize(derive_for(mlp(biases=False), LION), LION,
                        training=TrainingScale(first_moment="signal"))["W_h1"]
    expected = Undetermined("fixed-filter response and integrated covariance scalings are unstated")
    assert rule.lr == expected
    assert rule.weight_decay == expected
    assert rule.eps is None


def test_memory_class_is_transform_configuration():
    import torch
    from tensor_engine import EngineOptimizer, LION, MemoryClass, derive_for
    from tensor_engine.calculus import Chain, Elementwise, Identity
    from tensor_engine.model_zoo.models import mlp

    model = mlp(biases=False)
    configs = (
        (Elementwise(), MemoryClass.SLOW),
        (Elementwise(memory_class="fixed"), MemoryClass.FIXED),
        (Elementwise(memory_class="hybrid"), MemoryClass.HYBRID),
        (Identity(), MemoryClass.SLOW),
        (Identity(memory_class="fixed"), MemoryClass.FIXED),
    )
    for transform, memory in configs:
        optimizer = Chain(transform)
        training = _centred_fixed_scale() if memory is MemoryClass.FIXED else TrainingScale()
        rule = parameterize(derive_for(model, optimizer), optimizer, training=training)["W_h1"]
        engine = EngineOptimizer([{"params": [torch.nn.Parameter(torch.ones(2, 2))],
                                   "lr": 1.0, "transform": transform}])
        assert engine.param_groups[0]["memory_class"] == memory.value
        engine_rule = engine.beta_duration_rules[0]
        assert (engine_rule.one_minus_beta1, engine_rule.one_minus_beta2) == \
               (rule.one_minus_beta1, rule.one_minus_beta2)
        if memory is not MemoryClass.FIXED:
            assert engine_rule.assumes == tuple(a for a in rule.assumes if a in engine_rule.assumes)
        if memory is MemoryClass.SLOW:
            assert rule.one_minus_beta1 == rule.one_minus_beta2 == Mono.of(batch=1, tokens=-1)
        elif memory is MemoryClass.HYBRID:
            assert rule.one_minus_beta1 == Mono()
            assert rule.one_minus_beta2 == Mono.of(batch=1, tokens=-1)
            assert HYBRID_LIMIT in rule.assumes
        else:
            assert rule.one_minus_beta1 == rule.one_minus_beta2 == Mono()
            assert FIXED_MEMORY_RESPONSE in rule.assumes
            assert (CENTRED_RESPONSE_SUSCEPTIBILITY in rule.assumes) is isinstance(transform, Elementwise)

    assert Elementwise(damped=False, memory_class="slow").memory_class is MemoryClass.SLOW
    with pytest.raises(ValueError, match="transform sgd cannot use hybrid memory"):
        Identity(memory_class="hybrid")
    with pytest.raises(ValueError, match="memory_class is configured on its transform"):
        EngineOptimizer([{"params": [torch.nn.Parameter(torch.ones(2, 2))], "lr": 1.0,
                          "transform": Elementwise(), "memory_class": "fixed"}])


@pytest.mark.parametrize("transform,memory", [
    pytest.param(Grafted(Elementwise(), Elementwise()), MemoryClass.SLOW, id="grafted-slow"),
    pytest.param(Grafted(Elementwise(memory_class="hybrid"),
                         Elementwise(memory_class="hybrid")), MemoryClass.HYBRID,
                 id="grafted-hybrid"),
    pytest.param(Grafted(Identity(memory_class="fixed"), Identity(memory_class="fixed")),
                 MemoryClass.FIXED, id="grafted-fixed"),
    pytest.param(Rotated(memory_class="slow"), MemoryClass.SLOW, id="rotated-slow"),
    pytest.param(Rotated(memory_class="hybrid"), MemoryClass.HYBRID, id="rotated-hybrid"),
    pytest.param(Rotated(memory_class="fixed"), MemoryClass.FIXED, id="rotated-fixed"),
    pytest.param(Kronecker(memory_class="slow"), MemoryClass.SLOW, id="kronecker-slow"),
    pytest.param(Kronecker(memory_class="fixed"), MemoryClass.FIXED, id="kronecker-fixed"),
    pytest.param(UnitRMS(Identity(memory_class="fixed"), by="actual"), MemoryClass.FIXED,
                 id="unit-rms-fixed"),
])
def test_composite_memory_class_matches_parameterization_and_execution(transform, memory):
    import torch
    from tensor_engine import EngineOptimizer, derive_for
    from tensor_engine.calculus import Chain, Grafted, Identity, Kronecker, Rotated
    from tensor_engine.model_zoo.models import mlp

    optimizer = Chain(transform)
    rule = parameterize(derive_for(mlp(biases=False), optimizer), optimizer,
                        training=TrainingScale())["W_h1"]
    engine = EngineOptimizer([{"params": [torch.nn.Parameter(torch.ones(2, 2))],
                               "lr": 1.0, "transform": transform}])
    rendered = engine.beta_duration_rules[0]
    assert transform.memory_class is memory
    assert engine.param_groups[0]["memory_class"] == memory.value
    assert (rule.one_minus_beta1, rule.one_minus_beta2) == \
           (rendered.one_minus_beta1, rendered.one_minus_beta2)
    assert rendered.assumes == tuple(a for a in rule.assumes if a in rendered.assumes)
    if memory is MemoryClass.SLOW:
        assert rule.one_minus_beta1 == rule.one_minus_beta2 == Mono.of(batch=1, tokens=-1)
    elif memory is MemoryClass.HYBRID:
        assert (rule.one_minus_beta1, rule.one_minus_beta2) == \
               (Mono(), Mono.of(batch=1, tokens=-1))
        assert HYBRID_LIMIT in rule.assumes
    else:
        assert rule.one_minus_beta1 == rule.one_minus_beta2 == Mono()
        assert FIXED_MEMORY_RESPONSE in rule.assumes


@pytest.mark.parametrize("transform,memory", [
    pytest.param(Kronecker(memory_class="slow"), MemoryClass.SLOW, id="shampoo-slow"),
    pytest.param(Kronecker(memory_class="fixed"), MemoryClass.FIXED, id="shampoo-fixed"),
    pytest.param(Rotated(memory_class="slow"), MemoryClass.SLOW, id="soap-slow"),
    pytest.param(Rotated(memory_class="hybrid"), MemoryClass.HYBRID, id="soap-hybrid"),
    pytest.param(Rotated(memory_class="fixed"), MemoryClass.FIXED, id="soap-fixed"),
])
def test_matrix_transform_vector_rules_keep_the_configured_memory_class(transform, memory):
    from tensor_engine import EngineOptimizer, derive_for
    from tensor_engine.calculus import Chain
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.torch_model import GraphModel, Shape, param_groups

    graph = mlp()
    optimizer = Chain(transform)
    derivation = derive_for(graph, optimizer)
    training = _centred_fixed_scale() if memory is MemoryClass.FIXED else TrainingScale()
    rules = parameterize(derivation, optimizer, training=training)
    expected = {
        MemoryClass.SLOW: (Mono.of(batch=1, tokens=-1), Mono.of(batch=1, tokens=-1)),
        MemoryClass.HYBRID: (Mono(), Mono.of(batch=1, tokens=-1)),
        MemoryClass.FIXED: (Mono(), Mono()),
    }[memory]
    for name in ("W_h1", "b_h1"):
        assert (rules[name].one_minus_beta1, rules[name].one_minus_beta2) == expected

    model = GraphModel(graph, derivation, rules,
                       Shape({"in": 2, "hidden": 4, "out": 2},
                             {"width": 1.0, "batch": 1.0, "tokens": 1.0}, {}))
    engine = EngineOptimizer(param_groups(model, 1.0, 1e-8, optimizer=optimizer))
    groups = {group["name"]: group for group in engine.param_groups}
    matrix = next(name for name in groups if name.startswith("W_h1__"))
    bias = next(name for name in groups if name.startswith("b_h1__"))
    assert groups[matrix]["transform"].memory_class is memory
    assert groups[bias]["transform"].memory_class is memory
    assert groups[matrix]["memory_class"] == groups[bias]["memory_class"] == memory.value
    assert groups[matrix]["transform"] is transform
    assert groups[bias]["transform"] is not transform
    clocks = {group["name"]: rule for group, rule in zip(engine.param_groups,
                                                          engine.beta_duration_rules)}
    assert (clocks[matrix].one_minus_beta1, clocks[matrix].one_minus_beta2) == expected
    assert (clocks[bias].one_minus_beta1, clocks[bias].one_minus_beta2) == expected


def test_rendered_beta_clocks_drive_ordinary_adam_execution():
    """The shipped group renderer's non-unit clocks are the betas used by an ordinary optimizer step."""
    import math
    import torch

    from tensor_engine import EngineOptimizer, derive_for
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.torch_model import GraphModel, Shape, param_groups

    graph = mlp(biases=False)
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM, training=TrainingScale())
    base_betas = (0.8, 0.6)

    def run(batch_ratio):
        model = GraphModel(graph, derivation, rules,
                           Shape({"in": 2, "hidden": 2, "out": 2},
                                 {"width": 1.0, "batch": batch_ratio, "tokens": 1.0}, {}))
        groups = param_groups(model, 1.0, 0.0, optimizer=ADAM, base_betas=base_betas)
        optimizer = EngineOptimizer(groups)
        group = next(group for group in optimizer.param_groups if group["name"].startswith("W_h1__"))
        parameter = group["params"][0]
        parameter.data.zero_()
        for gradient in (1.0, 3.0):
            parameter.grad = torch.full_like(parameter, gradient)
            optimizer.step()
        return group["betas"], group["lr"], parameter.detach().clone()

    unit_betas, unit_lr, unit_parameter = run(1.0)
    scaled_betas, scaled_lr, scaled_parameter = run(2.0)
    assert unit_betas == base_betas
    assert scaled_betas == pytest.approx((0.6, 0.2))
    assert scaled_betas != unit_betas

    def expected(beta1, beta2, lr):
        first = (1 - beta1) * (beta1 + 3) / (1 - beta1 ** 2)
        second = (1 - beta2) * (beta2 + 9) / (1 - beta2 ** 2)
        return -lr * (1 + first / math.sqrt(second))

    torch.testing.assert_close(unit_parameter, torch.full_like(unit_parameter, expected(*unit_betas, unit_lr)))
    torch.testing.assert_close(scaled_parameter,
                               torch.full_like(scaled_parameter, expected(*scaled_betas, scaled_lr)))
    assert not torch.allclose(scaled_parameter,
                              torch.full_like(scaled_parameter, expected(*unit_betas, scaled_lr)))
    assert not torch.equal(unit_parameter, scaled_parameter)


def test_composite_memory_configuration_rejects_unsupported_clock_compositions():
    with pytest.raises(ValueError, match="transform adam#sgd: incompatible memory classes hybrid, slow"):
        Grafted(Elementwise(memory_class="hybrid"), Identity()).memory_class
    with pytest.raises(ValueError, match="transform adam#sgd: incompatible memory classes fixed, slow"):
        Grafted(Elementwise(memory_class="fixed"), Identity()).memory_class
    with pytest.raises(ValueError, match="transform sgd_rms: incompatible memory classes slow, fixed"):
        UnitRMS(Identity(), by="actual").memory_class


def test_shampoo_executes_variable_beta2_with_product_bias_correction():
    import torch

    gradients = (
        torch.tensor([[1.0, 0.2], [-0.4, 0.7]], dtype=torch.float64),
        torch.tensor([[0.1, -0.8], [1.2, 0.3]], dtype=torch.float64),
        torch.tensor([[-0.5, 1.1], [0.6, -0.2]], dtype=torch.float64),
    )

    def run(gradients, beta1s, beta2s):
        transform = Kronecker(every=1)
        state = {}
        updates = []
        for step, (gradient, beta1, beta2) in enumerate(zip(gradients, beta1s, beta2s), 1):
            updates.append(transform.execute(gradient, state, step, (beta1, beta2), 1e-8))
        return state, updates

    beta1s = (0.1, 0.8, 0.3)
    beta2s = (0.2, 0.7, 0.4)
    state, updates = run(gradients, beta1s, beta2s)
    expected_l = (
        0.8 * 0.7 * 0.4 * gradients[0] @ gradients[0].T
        + 0.3 * 0.4 * gradients[1] @ gradients[1].T
        + 0.6 * gradients[2] @ gradients[2].T
    ) / (1 - 0.2 * 0.7 * 0.4)
    expected_r = (
        0.8 * 0.7 * 0.4 * gradients[0].T @ gradients[0]
        + 0.3 * 0.4 * gradients[1].T @ gradients[1]
        + 0.6 * gradients[2].T @ gradients[2]
    ) / (1 - 0.2 * 0.7 * 0.4)
    expected_m = (
        0.9 * 0.8 * 0.3 * gradients[0]
        + 0.2 * 0.3 * gradients[1]
        + 0.7 * gradients[2]
    ) / (1 - 0.1 * 0.8 * 0.3)

    def inverse_fourth_root(stat):
        values, vectors = torch.linalg.eigh(stat + 1e-8 * torch.eye(2, dtype=stat.dtype))
        return (vectors * values.clamp_min(1e-8).pow(-0.25)) @ vectors.T

    expected_pl = inverse_fourth_root(expected_l)
    expected_pr = inverse_fourth_root(expected_r)
    torch.testing.assert_close(state["PL"], expected_pl)
    torch.testing.assert_close(state["PR"], expected_pr)
    torch.testing.assert_close(state["m"] / (1 - 0.1 * 0.8 * 0.3), expected_m)
    torch.testing.assert_close(updates[-1], expected_pl @ expected_m @ expected_pr)

    constant_gradient = gradients[0]
    constant_gradients = (constant_gradient,) * 3
    first, first_updates = run(constant_gradients, beta1s, (0.2, 0.7, 0.4))
    second, second_updates = run(constant_gradients, beta1s, (0.6, 0.1, 0.9))
    gram_l = constant_gradient @ constant_gradient.T
    gram_r = constant_gradient.T @ constant_gradient
    for repeated, beta2_product in ((first, 0.2 * 0.7 * 0.4),
                                    (second, 0.6 * 0.1 * 0.9)):
        torch.testing.assert_close(repeated["L"] / (1 - beta2_product), gram_l)
        torch.testing.assert_close(repeated["R"] / (1 - beta2_product), gram_r)
    torch.testing.assert_close(first_updates[-1], second_updates[-1])


@pytest.mark.parametrize("transform", [Kronecker(every=1), Rotated(every=1)])
def test_matrix_second_moments_execute_the_rendered_clock(transform):
    import torch

    ratios = {"batch": 4.0, "tokens": 1.0}
    base_beta2 = 0.9
    slow = schedule(True, memory_class="slow").one_minus_beta2.value(ratios)
    fixed = schedule(True, memory_class="fixed").one_minus_beta2.value(ratios)
    beta2s = (1 - (1 - base_beta2) * slow, 1 - (1 - base_beta2) * fixed)
    assert beta2s[0] != beta2s[1]
    gradients = (
        torch.tensor([[1.0, 0.2], [-0.4, 0.7]], dtype=torch.float64),
        torch.tensor([[0.1, -0.8], [1.2, 0.3]], dtype=torch.float64),
        torch.tensor([[-0.5, 1.1], [0.6, -0.2]], dtype=torch.float64),
    )

    results = []
    for beta2 in beta2s:
        state = {}
        updates = [transform.execute(g, state, step, (0.9, beta2), 1e-8)
                   for step, g in enumerate(gradients, 1)]
        results.append((state, updates[-1]))
    (slow_state, slow_update), (fixed_state, fixed_update) = results
    assert not torch.allclose(slow_state["L"], fixed_state["L"])
    assert not torch.allclose(slow_state["R"], fixed_state["R"])
    assert not torch.allclose(slow_update, fixed_update)


def test_two_moment_cases_fall_out_of_independent_dominance_statements():
    coherent = schedule(True, TrainingScale(first_moment="signal", second_moment="noise"))
    assert coherent.lr == Mono.of(batch="1/2", tokens=-1)
    assert coherent.eps == Mono.of(batch="-1/2")
    assert coherent.weight_decay == Mono.of(batch="1/2")
    signal = schedule(True, TrainingScale(first_moment="signal", second_moment="signal"))
    assert signal.lr == signal.weight_decay_decoupled == Mono.of(batch=1, tokens=-1)
    assert signal.eps == signal.weight_decay == Mono()


def test_two_moment_crossing_is_not_selected_silently():
    import pytest

    scale = TrainingScale(mean_gradient=Mono.of(batch=-1), first_moment="noise",
                          axis_ranges=(("batch", 0.25, 4),))
    with pytest.raises(ValueError, match="first moment a.*cross"):
        schedule(True, scale)


def test_raw_adamw_is_conjugate_to_the_normalised_recursion():
    import math
    import torch

    gradients = torch.tensor([[0.7, -1.2], [-0.3, 0.9], [1.1, 0.2]], dtype=torch.float64)
    rhos = (1.0, 0.8, 0.35)
    c, damping, decay = 0.17, 0.08, 0.23
    for batch, tokens, a, b in ((4.0, 1024.0, 0.4, 0.7), (25.0, 2500.0, 1.3, 0.2)):
        h = batch / tokens
        eta, eps, weight_decay = c * h * b / a, damping * b, decay * a / b
        beta1, beta2 = math.exp(-0.9 * h), math.exp(-1.7 * h)
        theta = torch.tensor([0.4, -0.2], dtype=torch.float64)
        theta_n = theta.clone()
        m = torch.zeros_like(theta)
        v = torch.zeros_like(theta)
        M = torch.zeros_like(theta)
        V = torch.zeros_like(theta)
        for step, (gradient, rho) in enumerate(zip(gradients, rhos), 1):
            m = beta1 * m + (1 - beta1) * gradient
            v = beta2 * v + (1 - beta2) * gradient.square()
            M = beta1 * M + (1 - beta1) * gradient / a
            V = beta2 * V + (1 - beta2) * gradient.square() / b ** 2
            gamma1, gamma2 = 1 - beta1 ** step, 1 - beta2 ** step
            theta = ((1 - eta * rho * weight_decay) * theta
                     - eta * rho * (m / gamma1) / ((v / gamma2).sqrt() + eps))
            theta_n = ((1 - c * decay * h * rho) * theta_n
                       - c * h * rho * (M / gamma1) / ((V / gamma2).sqrt() + damping))
            torch.testing.assert_close(m / a, M, rtol=0, atol=8e-16)
            torch.testing.assert_close(v / b ** 2, V, rtol=0, atol=8e-16)
            torch.testing.assert_close(theta, theta_n, rtol=0, atol=8e-16)


def test_power_lines_reference_is_separate_from_engine_iso_horizon():
    s = schedule(normalises_gradient=True)
    timescale = Mono.of(batch=1, tokens=-1) - s.lr - s.weight_decay
    assert timescale == ref.ENGINE_ISO_HORIZON_ADAMW["timescale_tpp"]
    assert timescale != ref.POWER_LINES_ADAMW["timescale_tpp"]

    # At fixed eta, the decay exponent follows from eta * lambda, rather than from
    # either schedule factor alone.
    decay_at_fixed_eta = s.lr + s.weight_decay
    assert Mono.from_dict({"tokens": decay_at_fixed_eta.get("tokens")}) == (
        ref.ENGINE_ISO_HORIZON_ADAMW["weight_decay_at_fixed_n_b_eta"]
    )
    paper_decay = Mono.of(batch=1, tokens=-1) - ref.POWER_LINES_ADAMW["timescale_tpp"]
    assert Mono.from_dict({"tokens": paper_decay.get("tokens")}) == (
        ref.POWER_LINES_ADAMW["weight_decay_at_fixed_n_b_eta"]
    )

    # Width/depth parameterization adds mutually inverse model-size factors to lr
    # and decay, so their product, and hence the timescale, remains invariant.
    d = derive(deep_transformer(), init_independent_of=("depth",))
    rules = parameterize(d, ADAM, training=TrainingScale())
    for rule in rules.values():
        assert rule.lr is not None and rule.weight_decay is not None
        parameter_timescale = Mono.of(batch=1, tokens=-1) - rule.lr - rule.weight_decay
        assert parameter_timescale == ref.ENGINE_ISO_HORIZON_ADAMW["timescale_tpp"]


def at_fixed_data(m):
    return Mono.from_dict({"batch": m.get("batch")})


def test_prior_sgd_linear_rule_at_fixed_data():
    # SGD linear scaling (Krizhevsky 2014; Goyal et al. 2017; Jastrzebski et al. 2017;
    # no reference files, not checked; recalled at `docs/papers/adaptive_sde.md:113-115`).
    assert at_fixed_data(schedule(False).lr) == Mono.of(batch=1)


def test_malladi_adam_square_root_rule_at_fixed_data():
    assert at_fixed_data(schedule(True).lr) == Mono.of(batch="1/2")


def test_complete_d_p_adamlh_weight_decay_rule():
    # Complete(d)P: decoupled AdamLH weight decay has m_lambda = m_eta^2.
    assert schedule(True).weight_decay_decoupled == schedule(True).lr * 2


def test_signal_denominator_uses_the_clock_rule():
    s = schedule(True, TrainingScale(first_moment="signal", second_moment="signal"))
    assert s.lr == s.one_minus_beta1 == Mono.of(batch=1, tokens=-1)
    assert s.eps == s.weight_decay == Mono()
    assert s.steps == Mono.of(batch=-1, tokens=1)


def test_full_table_multiplies_width_depth_and_schedule():
    d = derive(deep_transformer(), init_independent_of=("depth",))
    rules = parameterize(d, ADAM, training=TrainingScale())
    sq = Mono.of(batch="1/2", tokens="-1/2")
    assert rules["W_up"].lr == Mono.of(width=-1) + sq
    assert rules["W_up"].weight_decay == Mono.of(width=1) + sq       # Complete(d)P: hidden wd x m_N
    assert rules["unembed"].weight_decay == Mono.of(width=1) + sq
    assert rules["embed"].weight_decay == sq
    assert rules["W_up"].eps == Mono.of(width=-1, depth=-1, batch="-1/2")
    assert rules["q_norm"].one_minus_beta1 == Mono.of(batch=1, tokens=-1)
    # Muon's matrix eps damps its normalisation by ||G||_F; its vector rule preserves fixed memory.
    muon = parameterize(d, MUON, training=_centred_fixed_scale())
    assert muon["W_up"].eps == Mono.of(depth=-1, batch="-1/2") and muon["ln_f"].eps == rules["ln_f"].eps
    assert muon["W_up"].one_minus_beta1 == Mono()       # post-filter normalisation requires fixed momentum
    assert muon["ln_f"].one_minus_beta1 == Mono()


def test_parameter_groups_can_state_distinct_moment_scalings():
    d = derive(deep_transformer(), init_independent_of=("depth",))
    scales = {name: TrainingScale() for name in d.params}
    scales["W_up"] = TrainingScale(first_moment="signal", second_moment="noise")
    rules = parameterize(d, ADAM, training=scales)
    assert rules["W_up"].lr.get("tokens") == -1
    assert rules["W_down"].lr.get("tokens") == Mono.of(tokens="-1/2").get("tokens")
    del scales["embed"]
    import pytest
    with pytest.raises(ValueError, match="embed: missing batch/duration assumptions"):
        parameterize(d, ADAM, training=scales)


def test_post_filter_normalisation_is_a_transform_fact_and_fixes_beta():
    from tensor_engine import derive_for
    from tensor_engine.calculus import (LION, Assignment, Chain, Grafted, Identity, Orthogonal,
                                        POST_FILTER_NORMALISATION_MEMORY, Sphere)
    from tensor_engine.param_geometry import is_vector
    from tensor_engine.update_norms import Balanced, UnitRMS

    from tensor_engine.model_zoo.models import mlp

    fixed_sgd_rms = UnitRMS(Identity(memory_class="fixed"), by="actual")
    d = derive_for(mlp(biases=False), Chain(fixed_sgd_rms))
    assert POST_FILTER_NORMALISATION_MEMORY in d.stated
    for transform in (Orthogonal(), Balanced(), fixed_sgd_rms,
                      Grafted(Orthogonal(), Orthogonal())):
        rule = parameterize(derive_for(mlp(biases=False), Chain(transform)), Chain(transform),
                            training=_centred_fixed_scale())["W_h1"]
        assert rule.one_minus_beta1 == Mono()
        assert rule.lr.get("batch") == Mono.of(batch="1/2").get("batch")

    adam = parameterize(derive_for(mlp(biases=False), ADAM), ADAM, training=TrainingScale())["W_h1"]
    assert adam.one_minus_beta1 == Mono.of(batch=1, tokens=-1)
    for name in ("W_h1", "b_h1"):
        lion = parameterize(derive_for(mlp(), LION), LION,
                            training=_centred_fixed_scale())[name]
        assert lion.one_minus_beta1 == Mono()
    assert POST_FILTER_NORMALISATION_MEMORY in derive_for(mlp(), LION).stated

    assigned = Assignment([(is_vector, ADAM, None), (lambda geometry: True, MUON, None)], "mixed")
    assigned_rules = parameterize(derive_for(mlp(), assigned), assigned,
                                  training=_centred_fixed_scale())
    assert assigned_rules["W_h1"].one_minus_beta1 == Mono()
    assert assigned_rules["b_h1"].one_minus_beta1 == Mono.of(batch=1, tokens=-1)

    scaled = Mono.of(batch=1, tokens=-1)
    for inner in (SGD, ADAM):
        normalized, raw = Sphere(inner), Sphere(inner, step="raw")
        assert parameterize(derive_for(mlp(), normalized), normalized,
                            training=_centred_fixed_scale())["W_h1"].one_minus_beta1 == Mono()
        assert parameterize(derive_for(mlp(), raw), raw,
                            training=TrainingScale())["W_h1"].one_minus_beta1 == scaled
        assert POST_FILTER_NORMALISATION_MEMORY in derive_for(mlp(), normalized).stated
    raw_muon = Sphere(MUON, step="raw")
    assert parameterize(derive_for(mlp(), raw_muon), raw_muon,
                        training=_centred_fixed_scale())["W_h1"].one_minus_beta1 == Mono()


def test_anytime_rejects_undetermined_schedules():
    from tensor_engine.sde import anytime

    crossover = schedule(True, TrainingScale(epsilon_response="undetermined"))
    below = schedule(True, TrainingScale(stationary_response="skewed", skew_batch_regime="below_sqrt_duration"),
                     memory_class="fixed")
    for unresolved in (crossover, below):
        with pytest.raises(ValueError, match="undetermined schedule"):
            anytime(unresolved, 4000, 1000)


def test_anytime_rendering_of_the_duration_rules():
    """No planned length: lr ~ t^-1/2 (noise regime; also SGD at fixed batch: the total injected noise
    is held fixed, not Robbins-Monro's 1/t), 1 - beta ~ 1/t (growing-window average); nothing moves
    in the signal regime."""
    import pytest

    from tensor_engine.sde import anytime, schedule

    f = anytime(schedule(True), 4000, 1000)
    assert f["lr"] == pytest.approx(0.5) and f["one_minus_beta1"] == pytest.approx(0.25)
    assert anytime(schedule(True), 500, 1000)["lr"] == 1.0                     # before the start: unchanged
    assert anytime(schedule(False), 4000, 1000)["lr"] == pytest.approx(0.5)
    assert anytime(schedule(True, TrainingScale(first_moment="signal", second_moment="signal")), 4000, 1000)["lr"] == 0.25


def test_batch_rules_come_from_the_optimizer_calculus():
    """The update ~ g^e and the damping on g^p are read off each transform (audit): Adafactor and Shampoo
    damp g^2 (eps ~ B^-1); Shampoo^2's update ~ 1/g (lr ~ D^-1/2, no batch factor)."""
    from tensor_engine import derive_for
    from tensor_engine.calculus import ADAFACTOR, SHAMPOO, SHAMPOO2

    from tensor_engine.model_zoo.models import mlp

    def w_h1(opt):
        return parameterize(derive_for(mlp(biases=False), opt), opt, training=TrainingScale())["W_h1"]

    assert w_h1(ADAM).eps.get("batch") == Mono.of(batch="-1/2").get("batch")
    for opt in (ADAFACTOR, SHAMPOO, SHAMPOO2):
        assert w_h1(opt).eps.get("batch") == -1, opt.name
    assert w_h1(SHAMPOO2).lr.get("batch") == 0
    assert w_h1(SHAMPOO2).lr.get("tokens") == Mono.of(tokens="-1/2").get("tokens")
    assert w_h1(SGD).lr.get("batch") == 1


def test_every_second_moment_transform_uses_its_primitive_homogeneity():
    """Mixed and signal dominance expose denominator powers that the default noise/noise case cancels."""
    from tensor_engine import derive_for
    from tensor_engine.calculus import Chain, Elementwise, Grafted, Kronecker, Rotated
    from tensor_engine.model_zoo.models import mlp

    # These are independent algebraic expectations, not values read back from the descriptors.  In particular,
    # L^-1/4 G R^-1/2 has gradient degree 1 - 2(1/4 + 1/2) = -1/2, represented as (1, -3/2).
    cases = (
        (ADAM, (1, -1), Mono.of(batch="1/2", tokens=-1)),
        (Chain(Kronecker(0.25, 0.5), "shampoo_3_4"), (1, Fraction(-3, 2)),
         Mono.of(batch="1/4", tokens=-1)),
        (Chain(Rotated(), "rotated"), (1, -1), Mono.of(batch="1/2", tokens=-1)),
        (Chain(Grafted(Elementwise(), Elementwise()), "adam#adam"), (1, -1),
         Mono.of(batch="1/2", tokens=-1)),
    )
    mixed = TrainingScale(first_moment="signal", second_moment="noise")
    for optimizer, expected_homogeneity, expected_lr_factor in cases:
        derivation = derive_for(mlp(biases=False), optimizer)
        base = parameterize(derivation, optimizer)["W_h1"]
        rendered = parameterize(derivation, optimizer, training=mixed)["W_h1"]
        assert rendered.lr - base.lr == expected_lr_factor, optimizer.name
        assert rendered.weight_decay - base.weight_decay == Mono.of(batch=1, tokens=-1) - expected_lr_factor
        assert optimizer.transform.output_homogeneity == expected_homogeneity


@pytest.mark.parametrize("second,expected", [
    pytest.param("noise", Mono.of(batch="-1/2"), id="signal-noise"),
    pytest.param("signal", Mono(), id="signal-signal"),
])
def test_mixed_graft_uses_the_damped_components_scale(second, expected):
    """A graft's epsilon follows its damped component, independently of the norm's output scale."""
    import torch

    from tensor_engine import EngineOptimizer, derive_for
    from tensor_engine.calculus import Chain
    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.torch_model import GraphModel, Shape, param_groups

    transform = Grafted(Identity(), Elementwise())
    optimizer = Chain(transform, "sgd#adam")
    graph = mlp(biases=False)
    derivation = derive_for(graph, optimizer)
    scale = TrainingScale(first_moment="signal", second_moment=second)
    base = parameterize(derivation, optimizer)["W_h1"]
    rules = parameterize(derivation, optimizer, training=scale)
    assert rules["W_h1"].eps - base.eps == expected
    assert transform.output_homogeneity == (1, 0)
    assert transform.damping_homogeneity == (0, 1)

    ratios = {"width": 1.0, "batch": 4.0, "tokens": 16.0}
    model = GraphModel(graph, derivation, rules,
                       Shape({"in": 2, "hidden": 2, "out": 2}, ratios, {}))
    engine = EngineOptimizer(param_groups(model, 1.0, 0.1, optimizer=optimizer))
    group = next(group for group in engine.param_groups if group["name"].startswith("W_h1__"))
    assert group["eps"] == pytest.approx(0.1 * expected.value(ratios))
    parameter = group["params"][0]
    parameter.grad = torch.ones_like(parameter)
    before = parameter.detach().clone()
    engine.step()
    assert not torch.equal(parameter, before)


@pytest.mark.parametrize("first,second", [("noise", "noise"), ("signal", "noise"),
                                             ("signal", "signal")])
def test_two_moment_recurrence_matches_non_adam_rendering(first, second):
    """Rendered Shampoo2 coefficients preserve its normalised stochastic trajectory."""
    import torch
    from tensor_engine import SHAMPOO2, derive_for
    from tensor_engine.model_zoo.models import mlp

    scale = TrainingScale(first_moment=first, second_moment=second)
    derivation = derive_for(mlp(biases=False), SHAMPOO2)
    base = parameterize(derivation, SHAMPOO2)["W_h1"]
    rendered = parameterize(derivation, SHAMPOO2, training=scale)["W_h1"]
    ratios = {"batch": 4.0, "tokens": 16.0}
    beta1_factor = rendered.one_minus_beta1.value(ratios)
    beta2_factor = rendered.one_minus_beta2.value(ratios)
    lr_factor = (rendered.lr - base.lr).value(ratios)
    eps_factor = (rendered.eps - base.eps).value(ratios)
    assert beta1_factor == beta2_factor == pytest.approx(0.25)

    batch, tokens = 64, 3200
    mean = 0.04 if second == "noise" else 0.5
    paths = 2000
    phase = torch.linspace(0, 2 * torch.pi, paths, dtype=torch.float64)

    def trajectory(batch_size, duration, beta1_complement, beta2_complement, learning_rate,
                   damping, step_factor):
        a = duration ** -0.5 if first == "noise" else mean
        b = batch_size ** -0.5 if second == "noise" else mean
        m = torch.zeros(paths, dtype=torch.float64)
        v = torch.zeros_like(m)
        position = torch.zeros_like(m)
        result = []
        checkpoints = {50 * step_factor, 100 * step_factor, 200 * step_factor}
        for step in range(1, 200 * step_factor + 1):
            time = step / step_factor
            first_forcing = a * (1 + 0.2 * torch.sin(phase + time / 30))
            second_forcing = b ** 2 * (1 + 0.2 * torch.cos(phase + time / 25))
            m += beta1_complement * (first_forcing - m)
            v += beta2_complement * (second_forcing - v)
            position += learning_rate * m / (v + damping)
            if step in checkpoints:
                normalised_m = m / a
                result.append((normalised_m.mean().item(), normalised_m.std().item(),
                               (v / b ** 2).mean().item(), position.mean().item(), position.std().item()))
        return result

    damping = 0.1 * (batch ** -0.5 if second == "noise" else mean) ** 2
    reference = trajectory(batch, tokens, 0.02, 0.02, 1.0, damping, 1)
    rescaled = trajectory(batch * 4, tokens * 16,
                          0.02 * beta1_factor, 0.02 * beta2_factor,
                          lr_factor, damping * eps_factor, 4)
    # The remaining discrepancy is the finite-step Euler error at the two clock resolutions.
    for reference_point, rescaled_point in zip(reference, rescaled):
        assert rescaled_point[2] == pytest.approx(reference_point[2], abs=0.03)
        assert rescaled_point[3] == pytest.approx(reference_point[3], rel=0.03, abs=0.1)
        assert rescaled_point[4] == pytest.approx(reference_point[4], rel=0.03, abs=0.1)
        assert rescaled_point[0] == pytest.approx(reference_point[0], abs=0.03)
        assert rescaled_point[1] == pytest.approx(reference_point[1], abs=0.03)
