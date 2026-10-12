"""Batch-size and training-duration rules from the SDE-matching principle."""
from fractions import Fraction

import pytest

from tensor_engine import SGD, ADAM, Mono, MUON, TrainingScale, derive, parameterize
from tensor_engine.calculus import MemoryClass
from tensor_engine.sde import schedule

from . import references as ref
from tensor_engine.model_zoo.models import deep_transformer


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
    slow = schedule(True, TrainingScale(memory_class=MemoryClass.SLOW))
    hybrid = schedule(True, TrainingScale(memory_class=MemoryClass.HYBRID))
    fixed = schedule(False, TrainingScale(memory_class=MemoryClass.FIXED),
                     normalises_after_filter=True)
    assert (slow.one_minus_beta1, slow.one_minus_beta2) == (h, h)
    assert (hybrid.one_minus_beta1, hybrid.one_minus_beta2) == (Mono(), h)
    assert (fixed.one_minus_beta1, fixed.one_minus_beta2) == (Mono(), Mono())
    weak = Mono.of(batch="1/2", tokens="-1/2")
    assert hybrid.lr == hybrid.weight_decay == weak
    assert hybrid.eps == Mono.of(batch="-1/2")


def test_fixed_memory_nonweak_response_is_explicitly_undetermined():
    import pytest
    from tensor_engine import LION, derive_for
    from tensor_engine.model_zoo.models import mlp

    with pytest.raises(Exception, match="W_.*:.*undetermined for fixed memory"):
        parameterize(derive_for(mlp(biases=False), LION), LION,
                     training=TrainingScale(first_moment="signal"))


def test_memory_override_must_be_supported_by_the_transform():
    import pytest
    from tensor_engine import LION, MemoryClass, derive_for
    from tensor_engine.model_zoo.models import mlp

    model = mlp(biases=False)
    with pytest.raises(Exception, match="transform .*requires fixed memory, not slow"):
        parameterize(derive_for(model, LION), LION,
                     training=TrainingScale(memory_class=MemoryClass.SLOW))
    with pytest.raises(Exception, match="transform .*no running second moment.*hybrid"):
        parameterize(derive_for(model, SGD), SGD,
                     training=TrainingScale(memory_class=MemoryClass.HYBRID))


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
    # Muon's matrix eps damps its normalisation by ||G||_F (width-independent here); vectors use Adam's
    muon = parameterize(d, MUON, training=TrainingScale())
    assert muon["W_up"].eps == Mono.of(depth=-1, batch="-1/2") and muon["ln_f"].eps == rules["ln_f"].eps
    assert muon["W_up"].one_minus_beta1 == Mono()       # post-filter normalisation requires fixed momentum
    assert muon["ln_f"].one_minus_beta1 == Mono.of(batch=1, tokens=-1)  # Muon vectors run Adam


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
                                        POST_FILTER_NORMALISATION_FIXED_BETA, Sphere)
    from tensor_engine.param_geometry import is_vector
    from tensor_engine.update_norms import Balanced, UnitRMS

    from tensor_engine.model_zoo.models import mlp

    d = derive_for(mlp(biases=False), Chain(UnitRMS(Identity(), by="actual")))
    assert POST_FILTER_NORMALISATION_FIXED_BETA in d.stated
    for transform in (Orthogonal(), Balanced(), UnitRMS(Identity(), by="actual"),
                      Grafted(Orthogonal(), Orthogonal())):
        rule = parameterize(derive_for(mlp(biases=False), Chain(transform)), Chain(transform),
                            training=TrainingScale())["W_h1"]
        assert rule.one_minus_beta1 == Mono()
        assert rule.lr.get("batch") == Mono.of(batch="1/2").get("batch")

    adam = parameterize(derive_for(mlp(biases=False), ADAM), ADAM, training=TrainingScale())["W_h1"]
    assert adam.one_minus_beta1 == Mono.of(batch=1, tokens=-1)
    grafted = Chain(Grafted(Identity(), Orthogonal()))
    grafted_rule = parameterize(derive_for(mlp(biases=False), grafted), grafted,
                                training=TrainingScale())["W_h1"]
    assert grafted_rule.one_minus_beta1 == Mono.of(batch=1, tokens=-1)

    for name in ("W_h1", "b_h1"):
        lion = parameterize(derive_for(mlp(), LION), LION, training=TrainingScale())[name]
        assert lion.one_minus_beta1 == Mono()
    assert POST_FILTER_NORMALISATION_FIXED_BETA in derive_for(mlp(), LION).stated

    assigned = Assignment([(is_vector, ADAM, None), (lambda geometry: True, MUON, None)], "mixed")
    assigned_rules = parameterize(derive_for(mlp(), assigned), assigned, training=TrainingScale())
    assert assigned_rules["W_h1"].one_minus_beta1 == Mono()
    assert assigned_rules["b_h1"].one_minus_beta1 == Mono.of(batch=1, tokens=-1)

    scaled = Mono.of(batch=1, tokens=-1)
    for inner in (SGD, ADAM):
        normalized, raw = Sphere(inner), Sphere(inner, step="raw")
        assert parameterize(derive_for(mlp(), normalized), normalized,
                            training=TrainingScale())["W_h1"].one_minus_beta1 == Mono()
        assert parameterize(derive_for(mlp(), raw), raw,
                            training=TrainingScale())["W_h1"].one_minus_beta1 == scaled
        assert POST_FILTER_NORMALISATION_FIXED_BETA in derive_for(mlp(), normalized).stated
    raw_muon = Sphere(MUON, step="raw")
    assert parameterize(derive_for(mlp(), raw_muon), raw_muon,
                        training=TrainingScale())["W_h1"].one_minus_beta1 == Mono()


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
    from tensor_engine.calculus import (ADAFACTOR, SHAMPOO, SHAMPOO2, SOAP, Chain, Elementwise, Grafted,
                                        Kronecker)

    transforms = (ADAM, ADAFACTOR, SHAMPOO, SHAMPOO2, Chain(Kronecker(0.25, 0.5), "shampoo_3_4"), SOAP,
                  Chain(Grafted(Elementwise(), Kronecker()), "adam#shampoo"))
    mixed = TrainingScale(first_moment="signal", second_moment="noise")
    h = Mono.of(batch=1, tokens=-1)
    for optimizer in transforms:
        transform = optimizer.transform
        first_power, root_second_power = transform.output_homogeneity
        expected_output = Mono.of(batch=-Fraction(root_second_power) / 2)
        got = schedule(update_power=0, scale=mixed, eps_power=1,
                       second_moment_normalised=transform.second_moment_normalised,
                       memory_class=transform.memory_class,
                       output_homogeneity=transform.output_homogeneity)
        assert first_power == 1
        assert got.lr == h - expected_output, optimizer.name
        assert got.weight_decay == expected_output, optimizer.name

        signal = schedule(update_power=0, scale=TrainingScale(first_moment="signal", second_moment="signal"),
                          eps_power=1,
                          second_moment_normalised=transform.second_moment_normalised,
                          memory_class=transform.memory_class,
                          output_homogeneity=transform.output_homogeneity)
        assert signal.lr == h, optimizer.name
        assert signal.weight_decay == Mono(), optimizer.name


@pytest.mark.parametrize("first,second", [("noise", "noise"), ("signal", "noise"),
                                             ("signal", "signal")])
def test_two_moment_recurrence_matches_non_adam_rendering(first, second):
    """A Shampoo^2 recurrence (output m/v, not Adam's m/sqrt(v)) matches the rendered concrete factors."""
    scale = TrainingScale(first_moment=first, second_moment=second)
    exps = schedule(scale=scale, update_power=-1, eps_power=2, second_moment_normalised=True,
                    memory_class=MemoryClass.SLOW, output_homogeneity=(1, -2))
    ratios = {"batch": 4.0, "tokens": 16.0}
    a = 1.0 if first == "signal" else ratios["tokens"] ** -0.5
    b = 1.0 if second == "signal" else ratios["batch"] ** -0.5
    beta = 0.9
    m = v = 0.0
    for _ in range(400):
        m = beta * m + (1 - beta) * a
        v = beta * v + (1 - beta) * b ** 2
    output = m / v
    horizon = ratios["batch"] / ratios["tokens"]
    assert m == pytest.approx(a)
    assert v == pytest.approx(b ** 2)
    assert exps.lr.value(ratios) * output == pytest.approx(horizon)
    assert exps.weight_decay.value(ratios) == pytest.approx(output)
