"""Batch-size and training-duration rules from the SDE-matching principle."""
from tensor_engine import SGD, ADAM, Mono, MUON, TrainingScale, derive, parameterize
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


def test_signal_regime_has_no_batch_benefit():
    s = schedule(True, TrainingScale("signal"))
    assert s.lr == s.eps == s.one_minus_beta == Mono()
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
    assert rules["q_norm"].one_minus_beta == Mono.of(batch=1, tokens=-1)
    # Muon's matrix eps damps its normalisation by ||G||_F (width-independent here); vectors use Adam's
    muon = parameterize(d, MUON, training=TrainingScale())
    assert muon["W_up"].eps == Mono.of(depth=-1, batch="-1/2") and muon["ln_f"].eps == rules["ln_f"].eps
    assert muon["W_up"].one_minus_beta == Mono()       # post-filter normalisation requires fixed momentum
    assert muon["ln_f"].one_minus_beta == Mono.of(batch=1, tokens=-1)  # Muon vectors run Adam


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
        assert rule.one_minus_beta == Mono()
        assert rule.lr.get("batch") == Mono.of(batch="1/2").get("batch")

    adam = parameterize(derive_for(mlp(biases=False), ADAM), ADAM, training=TrainingScale())["W_h1"]
    assert adam.one_minus_beta == Mono.of(batch=1, tokens=-1)
    grafted = Chain(Grafted(Identity(), Orthogonal()))
    grafted_rule = parameterize(derive_for(mlp(biases=False), grafted), grafted,
                                training=TrainingScale())["W_h1"]
    assert grafted_rule.one_minus_beta == Mono.of(batch=1, tokens=-1)

    for name in ("W_h1", "b_h1"):
        lion = parameterize(derive_for(mlp(), LION), LION, training=TrainingScale())[name]
        assert lion.one_minus_beta == Mono()
    assert POST_FILTER_NORMALISATION_FIXED_BETA in derive_for(mlp(), LION).stated

    assigned = Assignment([(is_vector, ADAM, None), (lambda geometry: True, MUON, None)], "mixed")
    assigned_rules = parameterize(derive_for(mlp(), assigned), assigned, training=TrainingScale())
    assert assigned_rules["W_h1"].one_minus_beta == Mono()
    assert assigned_rules["b_h1"].one_minus_beta == Mono.of(batch=1, tokens=-1)

    scaled = Mono.of(batch=1, tokens=-1)
    for inner in (SGD, ADAM):
        normalized, raw = Sphere(inner), Sphere(inner, step="raw")
        assert parameterize(derive_for(mlp(), normalized), normalized,
                            training=TrainingScale())["W_h1"].one_minus_beta == Mono()
        assert parameterize(derive_for(mlp(), raw), raw,
                            training=TrainingScale())["W_h1"].one_minus_beta == scaled
        assert POST_FILTER_NORMALISATION_FIXED_BETA in derive_for(mlp(), normalized).stated
    raw_muon = Sphere(MUON, step="raw")
    assert parameterize(derive_for(mlp(), raw_muon), raw_muon,
                        training=TrainingScale())["W_h1"].one_minus_beta == Mono()


def test_anytime_rendering_of_the_duration_rules():
    """No planned length: lr ~ t^-1/2 (noise regime; also SGD at fixed batch: the total injected noise
    is held fixed, not Robbins-Monro's 1/t), 1 - beta ~ 1/t (growing-window average); nothing moves
    in the signal regime."""
    import pytest

    from tensor_engine.sde import anytime, schedule

    f = anytime(schedule(True), 4000, 1000)
    assert f["lr"] == pytest.approx(0.5) and f["one_minus_beta"] == pytest.approx(0.25)
    assert anytime(schedule(True), 500, 1000)["lr"] == 1.0                     # before the start: unchanged
    assert anytime(schedule(False), 4000, 1000)["lr"] == pytest.approx(0.5)
    assert anytime(schedule(True, TrainingScale("signal")), 4000, 1000)["lr"] == 1.0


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
    assert w_h1(SHAMPOO2).lr.get("batch") == 0 and w_h1(SHAMPOO2).lr.get("tokens") == Mono.of(tokens="-1/2").get("tokens")
    assert w_h1(SGD).lr.get("batch") == 1
