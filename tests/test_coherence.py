"""Adam's update coherence: the engine derives lr ~ min(n^-1/2, sqrt(P_eff)/n) from the sign-update
semantics alone (rules.update_gains), matching the Stein's-lemma formula in docs/findings.md. The joint rule is
sampled (certificate-checked on the sampled rays), not exact."""
import math
from fractions import Fraction

from tensor_engine import SGD, ADAM, Assumptions, Envelope, Graph, Mono, derive_for, parameterize
from tensor_engine.assumptions import VALUE_CHANGE_COHERENCE
from tensor_engine.rules import value_change_gains, value_change_stated


def mlp_with_positions() -> Graph:
    g = Graph(positions=Mono.of(positions=1))
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu")
    h = g.act(g.linear(h, n, "W_h"), "relu")
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def test_engine_derives_adam_coherence_law():
    d = derive_for(mlp_with_positions(), ADAM)
    lr = parameterize(d, ADAM)["W_h"].lr
    assert (isinstance(lr, Envelope)
            and d.coupled["mu[W_h]"].startswith("certified for fixed-support component"))
    for n, p_eff in ((64, 16), (64, 4096), (1024, 16), (1024, 4096), (8192, 256)):
        expected = min(n ** -0.5, math.sqrt(p_eff) / n)
        assert abs(lr.value({"width": n, "positions": p_eff}) - expected) < 1e-12 * expected


def test_fixed_positions_recover_mup():
    g = mlp_with_positions()
    g.positions = Mono()
    for op in g.ops:
        if op.kind == "linear":
            op.attrs["positions"] = Mono()
    d = derive_for(g, ADAM)
    assert d.coupled == {} and parameterize(d, ADAM)["W_h"].lr == Mono.of(width=-1)


def test_sgd_updates_are_not_sign_like():
    assert derive_for(mlp_with_positions(), SGD).coupled == {}


def test_sum_gains_special_cases():
    from tensor_engine.rules import sum_gains
    K = Mono.of(width=1)
    assert sum_gains(K, "aligned") == [K]
    assert sum_gains(K, "independent") == [K / 2]
    assert sum_gains(K, "1/2") == [K * Fraction(3, 4)]          # K^beta independent: K^(1 - beta/2)



def _value_change(size, align, beta):
    a = Assumptions(activation_alignment=align, value_independence=beta)
    return value_change_gains(size, a), value_change_stated(size, a)


def test_value_change_gains_take_the_more_coherent_reading():
    K = Mono.of(seq=1)
    assert _value_change(K, "aligned", "1/2") == _value_change(K, "aligned", "1") == ([K], ())  # aligned dominates
    assert _value_change(K, "independent", "1") == ([K / 2], ())                               # beta = 1: the CLT
    assert _value_change(K, "independent", "1/2") == ([K * Fraction(3, 4)], (VALUE_CHANGE_COHERENCE,))
    assert _value_change(K, "independent", "0") == ([K], (VALUE_CHANGE_COHERENCE,))             # beta = 0: aligned


def test_value_change_is_stated_only_where_beta_changes_the_gain():
    assert _value_change(Mono(), "independent", "1/2") == ([Mono()], ())      # one position: nothing to average
    assert _value_change(Mono.of(seq=1), "independent", "1")[1] == ()        # beta = 1 is the CLT reading
