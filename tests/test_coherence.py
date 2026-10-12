"""Adam's update coherence: the engine derives lr ~ min(n^-1/2, sqrt(P_eff)/n) from the sign-update
semantics alone (rules.update_gains), matching the Stein's-lemma formula in docs/findings.md."""
import math
from fractions import Fraction

from tensor_engine import SGD, ADAM, Envelope, Graph, Mono, derive_for, parameterize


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
    d = derive_for(g, ADAM)
    assert d.coupled == [] and parameterize(d, ADAM)["W_h"].lr == Mono.of(width=-1)


def test_sgd_updates_are_not_sign_like():
    assert derive_for(mlp_with_positions(), SGD).coupled == []


def test_diluted_depth_coherence_gives_alpha_envelope():
    """Blocks' updates share a direction of relative size K^-1/2: they add like max(L/sqrt(K), sqrt(L)),
    so the maximal residual multiplier is min(L^-1/2, sqrt(K)/L): alpha = 1/2 (Complete(d)P) while
    L < K, alpha = 1 (CompleteP) beyond. With K fixed it is CompleteP's L^-1 (test_depth.py)."""
    from tensor_engine.model_zoo.models import deep_transformer
    d = derive_for(deep_transformer(depth_dilution=Mono.of(dilution=1)), ADAM, init_independent_of=("depth",))
    assert d.issues == []
    for name in ("res_attn", "res_mlp"):
        factor = d.factors[name]
        assert isinstance(factor, Envelope)
        for L, k in ((4, 256), (64, 256), (256, 256), (1024, 256), (64, 8)):
            expected = min(L ** -0.5, k ** 0.5 / L)
            assert abs(factor.value({"depth": L, "dilution": k}) - expected) < 1e-12 * expected


def test_sum_gains_special_cases():
    from tensor_engine.rules import sum_gains
    K, P = Mono.of(width=1), Mono.of(positions=1)
    assert sum_gains(K, "aligned") == [K]
    assert sum_gains(K, "independent") == [K / 2]
    assert sum_gains(K, "diluted", P) == [K - P / 2, K / 2]
    assert sum_gains(K, "diluted") == [K]                       # dilution fixed: coherent
    assert sum_gains(K, "1/2") == [K * Fraction(3, 4)]          # K^beta independent: K^(1 - beta/2)


def test_gradient_rules_follow_the_envelopes_jointly():
    """Adam's epsilon tracks the gradient, which inherits both envelopes: the residual multiplier's
    (depth x dilution) and the updates' (width x positions). With one quantity diluting both, the
    three axes are extracted jointly; with separate ones, the two groups' rules are combined."""
    from tensor_engine.model_zoo.models import deep_transformer
    P = Mono.of(positions=1)
    d = derive_for(deep_transformer(positions=P, depth_dilution=P), ADAM, init_independent_of=("depth",))
    eps = parameterize(d, ADAM)["W_q"].eps
    for L, p_eff, n in ((4, 256, 64), (64, 16, 1024), (1024, 256, 4096), (16, 4096, 512)):
        expected = min(L ** -0.5, p_eff ** 0.5 / L) * min(n ** -0.5, p_eff ** 0.5 / n)
        assert abs(eps.value({"depth": L, "positions": p_eff, "width": n}) - expected) < 1e-12 * expected
    d = derive_for(deep_transformer(positions=P, depth_dilution=Mono.of(dilution=1)), ADAM,
                   init_independent_of=("depth",))
    eps = parameterize(d, ADAM)["W_q"].eps
    for L, k, p_eff, n in ((4, 30, 256, 64), (64, 30, 16, 1024), (1024, 8, 256, 4096)):
        expected = min(L ** -0.5, k ** 0.5 / L) * min(n ** -0.5, p_eff ** 0.5 / n)
        assert abs(eps.value({"depth": L, "dilution": k, "positions": p_eff, "width": n}) - expected) < 1e-12 * expected
