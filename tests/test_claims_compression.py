"""Area Compression: the claims in tensor_engine/claims/compression.py (block softmax, convex pooling, sink, masking).

(a) the claims' exponent readings;
(b) the identities numerically (finite differences, exact enumeration, Monte Carlo with fixed seeds);
(c) the rules compute from the claims: patch a claim, the pool / keymask / sink_softmax rules change with it;
(d) the Lean templates fill.
"""
import itertools
import math
from dataclasses import replace
import re
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, Assumptions, Graph, Mono, derive_for, parameterize, rules
from tensor_engine.errors import DerivationError
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.claims import compression as C
from tensor_engine.claims import routing
from tensor_engine.claims.routing import ROUTED_EFFECTIVE_POSITIONS
from tensor_engine.claims.compression import (AREA, BLOCK_SOFTMAX_DERIVATIVE, BLOCK_SOFTMAX_WEIGHTS, CLAIMS,
                                              CONVEX_MEAN_PLUS_NOISE, KEYMASK_ATTENDING_COUNTS, KEYMASK_RESTRICTION,
                                              KEYMASK_VISIBLE_COUNTS, SINK_SOFTMAX_NORMALISATION)
from tensor_engine.solve import resolve_assumptions

from .patching import patch_claim

F = Fraction
DT = torch.float64


class _Ctx:
    channel = "shared"

    def __init__(self, a=Assumptions()):
        self.assumptions = a

    def factor(self, op):
        return Mono()

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass


def _with_terms(claim, terms):
    return replace(claim, terms=terms)


# ---------------------------------------------------------------- (a) exponent readings

def test_area_and_claim_names():
    assert AREA == "Compression"
    assert [c.name for c in CLAIMS] == ["block_softmax_weights", "block_softmax_derivative", "convex_mean_plus_noise",
                                        "pooled_base_lower", "sink_softmax_normalisation", "keymask_restriction",
                                        "keymask_hidden_diagonal", "keymask_visible_counts", "keymask_attending_counts"]


def test_readings():
    n, v, k = Mono.of(compression=1), Mono.of(width=F(-1, 2)), Mono.of(seq=1)
    assert BLOCK_SOFTMAX_WEIGHTS.exponent(size=n) == [-n]
    assert BLOCK_SOFTMAX_DERIVATIVE.exponent(v=v, size=n) == [v - n]
    assert CONVEX_MEAN_PLUS_NOISE.exponent(size=n, mean=v, noise=v) == [v, v - n / 2]
    assert SINK_SOFTMAX_NORMALISATION.exponent(keys=k) == [-k]
    assert KEYMASK_RESTRICTION.exponent(x=v) == [v]
    assert C.KEYMASK_HIDDEN_DIAGONAL.exponent(x=k, overlap=v) == [k + v]
    assert KEYMASK_VISIBLE_COUNTS.exponent(seq=k, ratio=n) == [k - n]
    assert KEYMASK_ATTENDING_COUNTS.exponent(window=n, queries=k) == [n, k]


# ---------------------------------------------------------------- (b) the identities

def _softmax(z):
    e = torch.exp(z - z.max())
    return e / e.sum()


def test_block_softmax_weights_bounds():
    g = torch.Generator().manual_seed(0)
    for n in (1, 2, 5, 17):
        z = 1.5 * torch.randn(n, generator=g, dtype=DT)
        p = _softmax(z)
        M = float(z.max() - z.min()) / 2
        assert (p > 0).all() and (p <= 1).all() and math.isclose(float(p.sum()), 1.0, rel_tol=1e-12)
        assert (p >= math.exp(-2 * M) / n - 1e-15).all() and (p <= math.exp(2 * M) / n + 1e-15).all()
        assert torch.allclose(_softmax(torch.full((n,), 0.7, dtype=DT)), torch.full((n,), 1 / n, dtype=DT))


def test_block_softmax_derivative_by_finite_differences():
    g = torch.Generator().manual_seed(1)
    n, h = 6, 1e-6
    z, v = torch.randn(n, generator=g, dtype=DT), torch.randn(n, generator=g, dtype=DT)
    p = _softmax(z)
    D = float((p * v).sum())
    for k in range(n):
        e = torch.zeros(n, dtype=DT)
        e[k] = h
        fd = float(((_softmax(z + e) * v).sum() - (_softmax(z - e) * v).sum()) / (2 * h))
        assert math.isclose(fd, float(p[k]) * (float(v[k]) - D), abs_tol=1e-8)
        fd_v = float(((p * (v + e)).sum() - (p * (v - e)).sum()) / (2 * h))
        assert math.isclose(fd_v, float(p[k]), abs_tol=1e-8)
    dz = p * (v - D)
    assert abs(float(dz.sum())) < 1e-12
    assert float((dz ** 2).sum()) <= float(p.max()) ** 2 * float((v ** 2).sum()) + 1e-15
    u = torch.full((n,), 1 / n, dtype=DT)
    assert torch.allclose(u * (v - (u * v).sum()), (v - v.mean()) / n)


def test_block_softmax_derivative_is_bounded_below_by_the_centred_signal_at_spread_weights():
    """The bound the conditional ATTAINS reading (`SPREAD_MEMBERS`, `SPREAD_POOLING`) rests on, through the shipped
    feature_softmax op: with every weight >= a / n (logits of range <= 2M, a = e^-2M) its map J (weights' change from a
    logit change, logits' gradient from the weights' cotangent: J is symmetric) has |J v| >= (a / n) |v - mean v|, so
    |J v| >= (a eps / n) |v| for |v - mean v| >= eps |v|. Controls: a constant v gives J v = 0 at any weights; a sharp
    softmax (no spread) takes |J v| below (c / n) |v - mean v| for any fixed c."""
    from tensor_engine.primitives import of
    graph = Graph()
    n = 8
    experts = graph.dim("experts", base_size=n)
    op = graph.feature_softmax(graph.input("x", experts, encoding="dense"), experts, "p").producer
    softmax = lambda z: of(op).run(op, [z], None, None)     # noqa: E731
    gen = torch.Generator().manual_seed(3)
    for M in (0.0, 0.5, 2.0):
        for _ in range(50):
            z = (torch.rand(n, generator=gen, dtype=DT) * 2 - 1) * M
            v = torch.randn(n, generator=gen, dtype=DT)
            _, jv = torch.func.jvp(softmax, (z,), (v,))
            _, vjp = torch.func.vjp(softmax, z)
            (jtv,) = vjp(v)
            assert torch.allclose(jv, jtv)
            centred = float(((v - v.mean()) ** 2).sum())
            assert float((jv ** 2).sum()) >= (math.exp(-2 * M) / n) ** 2 * centred * (1 - 1e-12)
            assert float((jv ** 2).sum()) <= float(softmax(z).max()) ** 2 * centred * (1 + 1e-12)
    z = torch.randn(n, generator=gen, dtype=DT)
    assert torch.allclose(torch.func.jvp(softmax, (z,), (torch.full((n,), 0.3, dtype=DT),))[1],
                          torch.zeros(n, dtype=DT), atol=1e-15)
    v = torch.randn(n, generator=gen, dtype=DT)
    sharp = torch.zeros(n, dtype=DT)
    sharp[0] = 40.0
    jv = torch.func.jvp(softmax, (sharp,), (v,))[1]
    assert float((jv ** 2).sum()) < (1e-6 / n) ** 2 * float(((v - v.mean()) ** 2).sum())


def test_a_logit_rms_rate_does_not_give_the_spread_derivative():
    """Why `SPREAD_MEMBERS` states per-weight bounds, not a logit RMS rate: logits (2 ln N, 0, ..., 0) have RMS
    2 ln N / sqrt(N) -> 0, yet the other weights are Theta(N^-2), and a centred v on them has |J v| = Theta(N^-2) |v|,
    below (c / N) |v| for any fixed c."""
    from tensor_engine.primitives import of
    for n in (64, 256, 1024):
        graph = Graph()
        members = graph.dim("members", base_size=n)
        op = graph.feature_softmax(graph.input("x", members, encoding="dense"), members, "p").producer
        z = torch.zeros(n, dtype=DT)
        z[0] = 2 * math.log(n)
        v = torch.zeros(n, dtype=DT)
        v[1], v[2] = 1.0, -1.0
        jv = torch.func.jvp(lambda x: of(op).run(op, [x], None, None), (z,), (v,))[1]
        assert float(z.square().mean().sqrt()) == pytest.approx(2 * math.log(n) / math.sqrt(n))
        assert float(jv.norm() / v.norm()) * n ** 2 == pytest.approx(1, rel=2 / n)


def _pool_logit_gradient(live: torch.Tensor) -> torch.Tensor:
    """The shipped pool's (r = 4, overlap) first output's gradient in its block's logits (at 0: each live slot 1/r),
    its values ``live`` on that block's second channel half; its other r slots are padding (values 0, logits -inf)."""
    from tensor_engine.primitives.pool import pool
    values = torch.zeros(1, 8, 2, dtype=DT)
    values[0, :4, 1] = live
    logits = torch.zeros(1, 8, 2, dtype=DT, requires_grad=True)
    pool(values, logits, 4, overlap=True)[0, 0, 0].backward()
    return logits.grad[0, :4, 1]


def test_the_pools_spread_derivative_centres_on_its_live_slots():
    """`SPREAD_POOLING`'s noncancellation is over the live slots: through the shipped pool with overlap, the first
    output's padded slots (weight 0) count neither way. Values constant on every live slot while varying across the
    padded ones (0 there) give a zero logit gradient; varying live values give |J v| = (1/r) |v - mean v| over them."""
    assert torch.equal(_pool_logit_gradient(torch.full((4,), 0.7, dtype=DT)), torch.zeros(4, dtype=DT))
    live = torch.tensor([0.3, -1.0, 2.0, 0.5], dtype=DT)
    assert torch.allclose(_pool_logit_gradient(live), (live - live.mean()) / 4)


def _pool_graph(block: dict, overlap: bool, seq=Mono(), compressed: bool = False, read=None):
    """h -> W_v (values), W_z (logits) pooled over ``block`` (``overlap``: the output halves its channels), read out by
    W_out, over a sequence growing as ``seq``; ``compressed``: h first pooled over blocks growing with the sequence;
    ``read``: the output positions the loss reads (an index or slice, or a tuple of them taken in turn; None: every
    one)."""
    g = Graph(seq=seq)
    d = g.dim("d", width=1)
    h = g.linear(g.input("h", g.dim("vocab")), d, "W_h")
    if compressed:
        h = g.pool(h, h, g.dim("first", seq=1), "first", bias=False)
    values, logits = (g.linear(h, d, f"W_{m}") for m in "vz")
    out = g.pool(values, logits, g.dim("block", **block), "pooled", overlap=overlap,
                 out=g.dim("half", width=1) if overlap else None)
    read_out = out
    for k, index in enumerate(() if read is None else read if isinstance(read, tuple) else (read,)):
        read_out = g.slice(read_out, read_out.dims, f"read{k}", position_index=(1, index))
    g.loss(g.linear(read_out, g.dim("classes"), "W_out"), CROSS_ENTROPY)
    return g, out


SLOT_CASES = {"block 4": ({"base_size": 4}, False, Mono(), False, None, True),
              "overlap, growing sequence": ({"base_size": 1}, True, Mono.of(seq=1), False, None, True),
              "overlap, last output read": ({"base_size": 1}, True, Mono.of(seq=1), False, -1, True),
              "overlap, first output read": ({"base_size": 1}, True, Mono.of(seq=1), False, 0, False),
              "overlap, outputs past the first read": ({"base_size": 1}, True, Mono.of(seq=1), False, slice(1, None),
                                                       True),
              "overlap, first output past the first read": ({"base_size": 1}, True, Mono.of(seq=1), False,
                                                            (slice(1, None), 0), True),
              "overlap, fixed sequence": ({"base_size": 1}, True, Mono(), False, None, False),
              "overlap, fixed output count": ({"base_size": 1}, True, Mono.of(seq=1), True, None, False),
              "one slot": ({"base_size": 1}, False, Mono(), False, None, False),
              "untraced": ({}, False, Mono(), False, None, False)}
# a block shrinking along the width is withheld; read here only (its derivation refuses a count below one, pinned
# in `test_a_pools_derivative_is_conditional_only_over_several_slots`)
READ_CASES = {**SLOT_CASES, "shrinking block": ({"width": -1, "base_size": 8}, False, Mono(), False, None, False)}


@pytest.mark.parametrize("case", READ_CASES)
def test_a_pools_derivative_is_conditional_only_over_several_slots(case):
    """Conditional on `SPREAD_POOLING_DERIVATIVE` where an output the loss reads has several live slots: a block of
    several, or overlap over growing output positions, one past the first read (the first's previous half is
    padding)."""
    from tensor_engine.assumptions import SPREAD_POOLING_DERIVATIVE
    from tensor_engine.claims import attainment
    from tensor_engine.onset import zero_at_init
    *built, several = READ_CASES[case]
    g, out = _pool_graph(*built)
    init = attainment.InitStructure(g, *zero_at_init(g), Assumptions())
    for key in C.READINGS:
        how, detail = C.ATTAINS_ENTRIES[key].split(": ", 1)
        assert attainment.gated(key, (how, detail), lambda: init.met(out.producer))[0] == (
            "conditional" if several else "upper_only"), key
    assert (out.producer in {op for _, op in init.charged().get(SPREAD_POOLING_DERIVATIVE, ())}) is several
    if case == "shrinking block":
        with pytest.raises(DerivationError, match="effective count"):
            derive_for(g, ADAM)


def test_a_pool_read_at_its_first_output_beside_another_part_read_later_is_not_charged():
    """cat([p, q]) along the features, p (block 1, overlap) read at position 0 through its half, q at position 1 through
    its own: no position past the first reaches p (its logits' and bias gradients are zero), so its derivative premise
    is not charged; joined positions and features never pair q's position with p's half."""
    from tensor_engine.assumptions import SPREAD_POOLING_DERIVATIVE
    from tensor_engine.claims import attainment
    from tensor_engine.index_maps import reads
    from tensor_engine.onset import zero_at_init
    g = Graph(seq=Mono.of(seq=1))
    d, half = g.dim("d", width=1), g.dim("half", width=1, base_size=8)
    h = g.linear(g.input("h", g.dim("vocab")), d, "W_h")
    p = g.pool(*(g.linear(h, d, f"W_{m}") for m in "vz"), g.dim("block", base_size=1), "pooled", overlap=True,
               out=half)
    cat = g.concat([p, g.linear(h, g.dim("other", width=1, base_size=8), "W_q")],
                   (g.dim("both", width=1, base_size=16),), "cat")
    for name, k, lo in (("p", 0, Fraction(0)), ("q", 1, Fraction(1, 2))):
        part = g.slice(cat, (g.dim(f"{name}_half", width=1, base_size=8),), f"{name}_part",
                       select={0: (lo, lo + Fraction(1, 2))})
        g.loss(g.linear(g.slice(part, part.dims, f"{name}_at", position_index=(1, k)), g.dim(f"{name}_classes"),
                        f"W_{name}_out"), CROSS_ENTROPY)
    assert reads(g)[0][p].must == frozenset({0})
    init = attainment.InitStructure(g, *zero_at_init(g), Assumptions())
    assert p.producer not in {op for _, op in init.charged().get(SPREAD_POOLING_DERIVATIVE, ())}


@pytest.mark.parametrize("positions", [1, 4, 16])
def test_an_overlapped_pools_first_output_has_one_live_slot(positions):
    """The control for the withheld overlap cases: r = 1 with overlap, the shipped pool's first output pools one live
    slot (its previous half is padding), so a loss reading it alone gives the logits no gradient (J = 0); reading the
    last output, every output past the first, or the first of those (two live slots each), gives them one."""
    from tensor_engine.primitives.pool import pool
    values = torch.randn(1, positions, 2, dtype=DT, generator=torch.Generator().manual_seed(0))
    for read, live in ((0, False), (-1, positions > 1), (slice(1, None), positions > 1),
                       ((slice(1, None), slice(0, 1)), positions > 1)):
        logits = torch.zeros(1, positions, 2, dtype=DT, requires_grad=True)
        out = pool(values, logits, 1, overlap=True)
        for index in read if isinstance(read, tuple) else (read,):
            out = out[:, index]
        out.sum().backward()
        assert bool(logits.grad.abs().max() > 1e-6) is live, read


@pytest.mark.parametrize("case", SLOT_CASES)
def test_the_pools_spread_premises_are_exported_on_the_rules_reading_its_rows(case):
    """`SPREAD_POOLING` and `PRODUCT_CHANGE_MOMENTS` are on every rule reading the pool's rows; the derivative premise
    too where charged (several live slots, or a compressed graph's first pool)."""
    from tensor_engine.assumptions import PRODUCT_CHANGE_MOMENTS, SPREAD_POOLING, SPREAD_POOLING_DERIVATIVE
    block, overlap, seq, compressed, read, several = SLOT_CASES[case]
    found = parameterize(derive_for(_pool_graph(block, overlap, seq, compressed, read)[0], ADAM), ADAM)
    for name in ("W_h", "W_v", "W_out"):
        assert {SPREAD_POOLING, PRODUCT_CHANGE_MOMENTS} <= set(found[name].assumes), name
    for name in ("W_h", "W_v", "W_z", "W_out"):
        assert (SPREAD_POOLING_DERIVATIVE in found[name].assumes) is (several or compressed), name


def test_values_pooled_by_fixed_logits_rest_on_the_weight_bound_alone():
    """Fixed logits and no bias: no derivative row of the pool is live (no logits' change, no bias), so W_v's rule
    carries the weight bound (`SPREAD_POOLING`) and not the derivative premise."""
    from tensor_engine.assumptions import SPREAD_POOLING, SPREAD_POOLING_DERIVATIVE
    g = Graph()
    d = g.dim("d", width=1)
    values = g.linear(g.linear(g.input("h", g.dim("vocab")), d, "W_h"), d, "W_v")
    pooled = g.pool(values, g.input("z", d, encoding="dense"), g.dim("block", base_size=4), "pooled", bias=False)
    g.loss(g.linear(pooled, g.dim("classes"), "W_out"), CROSS_ENTROPY)
    found = parameterize(derive_for(g, ADAM), ADAM)
    for name in ("W_h", "W_v", "W_out"):
        assert SPREAD_POOLING in found[name].assumes and SPREAD_POOLING_DERIVATIVE not in found[name].assumes, name


def test_convex_mean_plus_noise_exactly_on_a_finite_space():
    """Rademacher noise (pairwise independent, mean 0, second moment s^2) over all sign patterns, exact rationals."""
    w = [F(1, 2), F(1, 3), F(1, 6)]
    m, s = F(3, 4), F(2)
    total = F(0)
    for signs in itertools.product((-1, 1), repeat=3):
        total += sum(wj * (m + sj * s) for wj, sj in zip(w, signs)) ** 2
    assert total / 8 == sum(w) ** 2 * m ** 2 + sum(x * x for x in w) * s ** 2
    assert F(1, 3) <= sum(x * x for x in w) <= 1
    assert sum(F(1, 4) ** 2 for _ in range(4)) == F(1, 4)


def test_convex_bounds_and_sum_of_squares():
    g = torch.Generator().manual_seed(2)
    for n in (1, 3, 9):
        w = torch.rand(n, generator=g, dtype=DT)
        w = w / w.sum()
        v = torch.randn(n, generator=g, dtype=DT)
        out = float((w * v).sum())
        assert float(v.min()) - 1e-12 <= out <= float(v.max()) + 1e-12
        assert 1 / n - 1e-12 <= float((w ** 2).sum()) <= 1 + 1e-12


def test_sink_normalisation_and_derivative():
    g = torch.Generator().manual_seed(3)
    s, v, b = torch.randn(5, generator=g, dtype=DT), torch.randn(5, generator=g, dtype=DT), 0.4
    S = float(s.exp().sum()) + math.exp(b)
    p, p_sink = s.exp() / S, math.exp(b) / S
    assert math.isclose(float(p.sum()), 1 - p_sink, rel_tol=1e-12) and 0 < p_sink <= 1
    assert abs(float((p * v).sum())) <= (1 - p_sink) * float(v.abs().max()) + 1e-15
    h = 1e-6
    for k in range(5):
        fd = (math.exp(s[k]) / (float(s.exp().sum()) + math.exp(b + h))
              - math.exp(s[k]) / (float(s.exp().sum()) + math.exp(b - h))) / (2 * h)
        assert math.isclose(fd, -float(p[k]) * p_sink, abs_tol=1e-8)
    assert math.isclose(math.exp(0.3) / (5 * math.exp(0.3) + math.exp(0.3)), 1 / 6)


def test_masked_softmax_is_the_limit_of_large_negative_scores():
    s = torch.tensor([0.3, -1.0, 2.0, 0.5], dtype=DT)
    V = [0, 2]
    restricted = torch.zeros(4, dtype=DT)
    restricted[V] = torch.softmax(s[V], dim=0)
    for L in (10.0, 40.0):
        full = torch.softmax(torch.where(torch.tensor([k in V for k in range(4)]), s, torch.tensor(-L, dtype=DT)), 0)
        assert torch.allclose(full, restricted, atol=4 * math.exp(-L) * math.exp(2))
    assert math.isclose(float(restricted.sum()), 1.0)


def test_visible_counts_by_brute_force():
    for t, w in itertools.product(range(9), range(6)):
        assert sum(1 for s in range(t + 1) if t < s + w) == min(t + 1, w)
    for T, r in itertools.product(range(1, 20), range(1, 6)):
        for t in range(T):
            assert sum(1 for i in range(T // r) if i < t // r) == t // r


def test_attending_counts_by_brute_force():
    for T, w in itertools.product(range(1, 12), range(6)):
        for s in range(T):
            assert sum(1 for t in range(T) if s <= t < s + w) == min(w, T - s)
    for T, r in itertools.product(range(1, 20), range(1, 6)):
        for i in range(T // r):
            assert sum(1 for t in range(T) if i < t // r) == T - r * (i + 1)


# ---------------------------------------------------------------- (c) the rules compute from the claims

def _pool_op():
    g = Graph()
    d, block = g.dim("d", width=1), g.dim("block", compression=1)
    x = g.input("x", d, encoding="dense")
    out = g.pool(x, g.input("z", d, encoding="dense"), block, "pooled")
    g.loss(out, CROSS_ENTROPY)
    return out.producer


def _sink_op():
    g = Graph(seq=Mono.of(seq=1))
    heads, hd = g.dim("heads", width=1), g.dim("hd")
    x = g.input("x", (heads, hd), encoding="dense")
    return g, g.sink_softmax(g.contract(x, x, over=hd, name="s"), "p").producer


def test_pool_rules_read_their_claims(monkeypatch):
    op = _pool_op()
    p = rules.ParamScales(Mono(), Mono())
    r = Mono.of(compression=1)
    assert rules.forward(op, [Mono(), Mono()], p, _Ctx()) == [-r / 2]
    patch_claim(monkeypatch, C, "CONVEX_MEAN_PLUS_NOISE",
                _with_terms(CONVEX_MEAN_PLUS_NOISE, ((("mean", F(1)),), (("noise", F(1)), ("size", F(1))))))
    assert rules.forward(op, [Mono(), Mono()], p, _Ctx()) == [r]
    G = Mono.of(width=-1)
    assert rules.backward(op, [Mono(), Mono()], G, p, None, Assumptions()) == [G - r, G - r]
    patch_claim(monkeypatch, C, "BLOCK_SOFTMAX_WEIGHTS", _with_terms(BLOCK_SOFTMAX_WEIGHTS, ((("size", F(-2)),),)))
    patch_claim(monkeypatch, C, "BLOCK_SOFTMAX_DERIVATIVE",
                _with_terms(BLOCK_SOFTMAX_DERIVATIVE, ((("v", F(1)), ("size", F(-3))),)))
    assert rules.backward(op, [Mono(), Mono()], G, p, None, Assumptions()) == [G - 2 * r, G - 3 * r]
    assert rules.param_activation(op, [Mono(), Mono()], Assumptions()) == -3 * r


def test_sink_rules_read_their_claims(monkeypatch):
    graph, op = _sink_op()
    keys = Mono.of(seq=1)
    p = rules.ParamScales(None, Mono(), Mono())
    assert rules.forward(op, [Mono()], p, _Ctx()) == [-keys]
    patch_claim(monkeypatch, C, "SINK_SOFTMAX_NORMALISATION",
                _with_terms(SINK_SOFTMAX_NORMALISATION, ((("keys", F(-2)),),)))
    assert rules.forward(op, [Mono()], p, _Ctx()) == [-2 * keys]
    assert rules.param_activation(op, [Mono()], resolve_assumptions(graph, Assumptions())) == -2 * keys
    assert rules.delta(op, [Mono()], [None], p, _Ctx()) == [-4 * keys]


def test_keymask_reads_its_claims(monkeypatch):
    g = Graph(seq=Mono.of(seq=1))
    d, block = g.dim("d", width=1), g.dim("block", compression=1)
    x = g.input("x", d, encoding="dense")
    s = g.contract(x, x, over=d, name="s")
    op = g.keymask(s, "m", "blocks", block=block).producer
    assert op.attrs["keys"] == Mono.of(seq=1, compression=-1)
    X = Mono.of(width=F(1, 2))
    assert rules.forward(op, [X], None, _Ctx()) == [X]
    patch_claim(monkeypatch, C, "KEYMASK_RESTRICTION", _with_terms(KEYMASK_RESTRICTION, ((("x", F(2)),),)))
    assert rules.forward(op, [X], None, _Ctx()) == [2 * X]
    patch_claim(monkeypatch, C, "KEYMASK_VISIBLE_COUNTS",
                _with_terms(KEYMASK_VISIBLE_COUNTS, ((("seq", F(1)), ("ratio", F(-2))),)))
    assert g.keymask(s, "m2", "blocks", block=block).producer.attrs["keys"] == Mono.of(seq=1, compression=-2)
    patch_claim(monkeypatch, C, "KEYMASK_ATTENDING_COUNTS",
                _with_terms(KEYMASK_ATTENDING_COUNTS, ((("window", F(1, 2)),), (("queries", F(1, 2)),))))
    fresh = g.contract(x, x, over=d, name="s2")
    blocked = g.keymask(fresh, "m3", "blocks", block=block).producer
    g.loss(blocked.output)
    assert blocked.attrs["queries"] == fresh.producer.attrs["queries"] == Mono.of(seq=F(1, 2))
    # top-k reads the routed count max(1, Q k / K) (claims.ROUTED_EFFECTIVE_POSITIONS): Q = K = seq, k = seq^1/2
    patch_claim(monkeypatch, routing, "ROUTED_EFFECTIVE_POSITIONS",
                _with_terms(ROUTED_EFFECTIVE_POSITIONS, ((), (("positions", F(1)), ("top", F(1, 2)),
                                                              ("members", F(-1))))))
    fresh = g.contract(x, x, over=d, name="s3")
    picked = g.keymask(fresh, "m4", "topk", selector=fresh, count=g.dim("k", seq=F(1, 2))).producer
    g.loss(picked.output)
    assert picked.attrs["queries"] == fresh.producer.attrs["queries"] == Mono.of(seq=F(1, 4))

# ---------------------------------------------------------------- (d) Lean templates

@pytest.mark.parametrize("claim", CLAIMS, ids=lambda c: c.name)
def test_lean_templates_fill(claim):
    templates = [claim.lean_identity] + ([claim.lean_scaling] if claim.lean_scaling is not None else [])
    for template in templates:
        filled = claim._fill(template)
        assert "{c" not in filled and "{k_" not in filled
    # Mathlib statements, or on executed ops bridged to the reals (`OpsReal`), imported with the area
    used = set(re.findall(r"\bOps\.(\w+)", claim.lean_identity))
    assert used <= {"contract", "linear"} and (not used or "TensorEngine.Ops" in C.LEAN_IMPORTS), used
    assert claim.lean_identity.count("(") == claim.lean_identity.count(")")
    for i, term in enumerate(claim.terms):
        for name, _ in term:
            assert f"{{c{i}_{name}}}" in claim.lean_scaling


def test_scaling_templates_are_exact_power_identities():
    import random
    rng = random.Random(0)
    for _ in range(20):
        N = rng.uniform(1.5, 9.0)
        a, b, k = (rng.uniform(-1.5, 1.5) for _ in range(3))
        assert math.isclose(N ** -a, N ** (-1 * a))                                       # weights, sink
        assert math.isclose(N ** a / N ** b, N ** (a - b))                                 # derivative, counts
        assert math.isclose(N ** (2 * a) + N ** (2 * b) / N ** k, N ** (2 * a) + N ** (2 * (b - k / 2)))   # convex


@pytest.mark.parametrize("mode", ["window", "blocks", "topk"])
def test_a_counting_mask_states_its_typical_counts(mode):
    """A window or block mask reads its counts at a typical query and key (`TYPICAL_MASK_COUNTS`); top-k reads its
    balanced exposure instead."""
    from tensor_engine import ADAM, derive_for
    from tensor_engine.primitives.keymask import TYPICAL_MASK_COUNTS
    from tests.models_coverage import self_masked_attention
    assert (TYPICAL_MASK_COUNTS in derive_for(self_masked_attention(mode), ADAM).stated) is (mode != "topk")
    from tensor_engine.claims import CLAIMS as ALL_CLAIMS
    assert {c.name for c in ALL_CLAIMS.values() if TYPICAL_MASK_COUNTS in c.rests} == {KEYMASK_VISIBLE_COUNTS.name,
                                                                                    KEYMASK_ATTENDING_COUNTS.name}
