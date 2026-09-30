"""Adam's update coherence: the engine derives lr ~ min(n^-1/2, sqrt(P_eff)/n) from the sign-update
semantics alone (rules.update_gains), matching the Stein's-lemma formula in docs/findings.md."""
import math

from tensor_engine import SGD, Adam, Envelope, Graph, Mono, derive_for, parameterize


def mlp_with_positions() -> Graph:
    g = Graph(positions=Mono.of(positions=1))
    d_in, n, d_out = g.dim("in"), g.dim("hidden", width=1), g.dim("out")
    h = g.act(g.linear(g.input("x", d_in), n, "W_in"), "relu")
    h = g.act(g.linear(h, n, "W_h"), "relu")
    g.loss(g.linear(h, d_out, "W_out"))
    return g


def test_engine_derives_adam_coherence_law():
    d = derive_for(mlp_with_positions(), Adam())
    lr = parameterize(d, Adam())["W_h"].lr
    assert isinstance(lr, Envelope)
    for n, p_eff in ((64, 16), (64, 4096), (1024, 16), (1024, 4096), (8192, 256)):
        expected = min(n ** -0.5, math.sqrt(p_eff) / n)
        assert abs(lr.value({"width": n, "positions": p_eff}) - expected) < 1e-12 * expected


def test_fixed_positions_recover_mup():
    g = mlp_with_positions()
    g.positions = Mono()
    for op in g.ops:
        if op.kind == "linear":
            op.attrs["positions"] = Mono()
    d = derive_for(g, Adam())
    assert d.coupled == [] and parameterize(d, Adam())["W_h"].lr == Mono.of(width=-1)


def test_sgd_updates_are_not_sign_like():
    assert derive_for(mlp_with_positions(), SGD()).coupled == []
