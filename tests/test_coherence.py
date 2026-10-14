"""Adam's update coherence on coordinate axes and the uncertified coupled candidate."""
from fractions import Fraction

from tensor_engine import SGD, ADAM, Graph, Mono, derive_for, parameterize


def mlp_with_positions() -> Graph:
    g = Graph(positions=Mono.of(positions=1))
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu")
    h = g.act(g.linear(h, n, "W_h"), "relu")
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def test_engine_keeps_the_coordinate_axis_rule_without_a_cone_certificate():
    d = derive_for(mlp_with_positions(), ADAM)
    assert parameterize(d, ADAM)["W_h"].lr == Mono.of(width=-1)
    assert any("joint optimality is not checked" in note and "uncertified candidate" in note for note in d.joint_optimality_unchecked)


def test_fixed_positions_recover_mup():
    g = mlp_with_positions()
    g.positions = Mono()
    for op in g.ops:
        if op.kind == "linear":
            op.attrs["positions"] = Mono()
    d = derive_for(g, ADAM)
    assert d.joint_optimality_unchecked == [] and parameterize(d, ADAM)["W_h"].lr == Mono.of(width=-1)


def test_sgd_updates_are_not_sign_like():
    assert derive_for(mlp_with_positions(), SGD).joint_optimality_unchecked == []


def test_sum_gains_special_cases():
    from tensor_engine.rules import sum_gains
    K = Mono.of(width=1)
    assert sum_gains(K, "aligned") == [K]
    assert sum_gains(K, "independent") == [K / 2]
    assert sum_gains(K, "1/2") == [K * Fraction(3, 4)]          # K^beta independent: K^(1 - beta/2)
