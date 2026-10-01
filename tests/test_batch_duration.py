"""Batch-size and training-duration rules from the SDE-matching principle."""
from tensor_engine import SGD, ADAM, Mono, MUON, TrainingScale, derive, parameterize
from tensor_engine.sde import schedule

from . import references as ref
from .models import deep_transformer


def test_complete_d_p_schedule_factors():
    s = schedule(normalises_gradient=True)
    for quantity, claimed in ref.COMPLETE_D_P_SCHEDULE.items():
        got = getattr(s, quantity)
        if ("COMPLETE_D_P_SCHEDULE", quantity) in ref.KNOWN_DISAGREEMENTS:
            assert got != claimed and got.get("batch") == claimed.get("batch"), quantity
            continue
        assert got == claimed, f"{quantity}: engine {got}, paper {claimed}"


def test_malladi_rules_at_fixed_data():
    at_fixed_data = lambda m: Mono.from_dict({"batch": m.get("batch")})  # noqa: E731
    assert at_fixed_data(schedule(False).lr) == Mono.of(batch=1)         # SGD: linear scaling
    assert at_fixed_data(schedule(True).lr) == Mono.of(batch="1/2")      # Adam: square-root scaling
    assert schedule(True).weight_decay_decoupled == schedule(True).lr * 2   # AdamLH: m_lambda = m_eta^2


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
