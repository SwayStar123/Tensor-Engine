"""Grown-map operator norms (P44): the engine's tested update gains are operator bounds only where
claims.NORMALIZED_UPDATE_OPERATOR certifies them; elsewhere the operator reading is stated per structure or, where the
deterministic floor exceeds every tested gain, reported as refuted."""
import math
from fractions import Fraction

import numpy as np

from tensor_engine import ADAM, MUON, SGD, Assumptions, Graph, Mono, derive, derive_for, rules
from tensor_engine.assumptions import (FRACTIONAL_UPDATE_OPERATOR, GROWN_MAP_NEAR_IDENTITY, INDEPENDENT_UPDATE_OPERATOR,
                                       SIGN_UPDATE_OPERATOR, Structure)
from tensor_engine.claims import GROWN_BLOCK_JACOBIAN
from tensor_engine.exponents import mono_max
from tensor_engine.graph import DENSE
from tensor_engine.model_zoo.models import prenorm_mlp_stack

N = Mono.of(width=1)


def _rms_operator(u: np.ndarray) -> float:
    """||U||_R = sqrt(fan_in / fan_out) ||U||_op for U of shape (fan_out, fan_in)."""
    m, n = u.shape
    return math.sqrt(n / m) * np.linalg.norm(u, 2)


def _zero_init_stack(optimizer):
    return derive_for(prenorm_mlp_stack(Mono.of(depth="-1/2")), optimizer, init_independent_of=("depth",),
                      init={"W_b": "zero"})


def test_rank_one_sign_update_exceeds_its_tested_gain_and_stays_stated():
    """The reconciliation's counterexample: in the Gaussian sign model S_ij = sign(g_i^T Sigma^1/2 h_j) with Sigma = v v^T,
    v uniform over P = n positions, every position has P_eff(e_p) = P while P_* = 1 and S is rank one: ||S||_R = n
    against the engine's tested gain n / sqrt(P_eff) = sqrt(n). The fans do not decide it: the reading stays stated."""
    rng = np.random.default_rng(0)
    n = 128
    v = np.ones(n) / math.sqrt(n)
    root = np.outer(v, v)                                 # Sigma^1/2 = Sigma for the projection v v^T
    g, h = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    u = g @ root
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    q = u.T @ u / n                                       # E[u u^T] over the rows: the regression coherence matrix
    assert np.allclose(1 / np.diag(q), n) and math.isclose(1 / np.linalg.eigvalsh(q).max(), 1.0)
    s = np.sign(g @ root @ h.T)
    assert np.linalg.matrix_rank(s) == 1 and math.isclose(_rms_operator(s), n, rel_tol=1e-9)
    gain = mono_max(rules.update_gains(N, N, Structure.SIGN, positions=N))
    assert gain == N * Fraction(1, 2)
    assert rules.grown_operator(N, N, Structure.SIGN) == (SIGN_UPDATE_OPERATOR,)
    assert SIGN_UPDATE_OPERATOR in _zero_init_stack(ADAM).stated


def test_aligned_and_flat_gains_are_certified_operator_bounds():
    """Every normalised update has n / sqrt(min) <= ||U||_R <= n with n attained by rank one, and a flat rank-r update
    has ||U||_R = n / sqrt(r): SGD's aligned and Muon's flat grown maps state no operator reading."""
    rng = np.random.default_rng(1)
    m, n = 24, 96
    for u in (rng.standard_normal((m, n)), rng.choice([-1.0, 1.0], (m, n)),
              np.outer(rng.standard_normal(m), rng.standard_normal(n))):
        u *= math.sqrt(m * n) / np.linalg.norm(u)
        assert max(math.sqrt(n), n / math.sqrt(m)) - 1e-9 <= _rms_operator(u) <= n + 1e-9
    assert math.isclose(_rms_operator(u), n)              # the rank-one one attains n
    r = 6
    left, _ = np.linalg.qr(rng.standard_normal((m, r)))
    right, _ = np.linalg.qr(rng.standard_normal((n, r)))
    flat = math.sqrt(m * n / r) * left @ right.T
    assert math.isclose(_rms_operator(flat), n / math.sqrt(r))
    assert rules.grown_operator(N, N, Structure.ALIGNED) == rules.grown_operator(N, N, Structure.FLAT) == ()
    for optimizer in (SGD, MUON):
        d = _zero_init_stack(optimizer)
        assert GROWN_MAP_NEAR_IDENTITY in d.stated
        assert not set(d.stated) & {SIGN_UPDATE_OPERATOR, INDEPENDENT_UPDATE_OPERATOR, FRACTIONAL_UPDATE_OPERATOR}


def _contraction_branch() -> Graph:
    """A residual branch d -> f -> d with f growing faster than d: its second matrix has fan_in > fan_out."""
    graph = Graph()
    d_in, width, wide, d_out = graph.dim("in"), graph.dim("d", width=1), graph.dim("f", width=2), graph.dim("out")
    stream = graph.stream(graph.linear(graph.input("x", d_in, encoding=DENSE), width, "W_e"), "stream",
                          depth=Mono.of(depth=1))
    hidden = graph.act(graph.linear(graph.norm(stream, "ln"), wide, "W_a"), "relu", name="act")
    out = graph.residual(stream, graph.linear(hidden, width, "W_b"), "res", scale=Mono.of(depth="-1/2"))
    graph.loss(graph.linear(graph.norm(out, "ln_f"), d_out, "W_out"))
    return graph


def test_independent_update_on_a_contraction_is_refuted_as_its_operator_scale():
    """An independent update's tested gain sqrt(n) is below the floor n / sqrt(m) every normalised update has when
    fan_in outgrows fan_out: reported as refuted there, stated where fan_in = O(fan_out)."""
    rng = np.random.default_rng(2)
    m, n = 8, 512
    u = rng.choice([-1.0, 1.0], (m, n))
    assert _rms_operator(u) >= n / math.sqrt(m) > 4 * math.sqrt(n)
    d = derive(_contraction_branch(), Assumptions(update_alignment=Structure.INDEPENDENT))
    refuted = [i for i in d.issues if "outgrows its tested gain" in i]
    assert len(refuted) == 1 and refuted[0].startswith("W_b:")
    assert INDEPENDENT_UPDATE_OPERATOR in d.stated            # W_a: fan_in = O(fan_out)
    aligned = derive(_contraction_branch(), Assumptions(update_alignment=Structure.ALIGNED))
    assert not [i for i in aligned.issues if "outgrows its tested gain" in i]


def test_gate_change_is_first_order():
    """claims.GROWN_BLOCK_JACOBIAN's witness: for phi = sin the omitted gate term w2 (cos(w1 + e) - cos w1) w1 has slope
    -w2 w1 sin w1 at e = 0 (the reconciliation's -0.5862 at w1 = 0.7, w2 = 1.3), not o(e)."""
    w1, w2, e = 0.7, 1.3, 1e-7
    slope = w2 * (math.cos(w1 + e) - math.cos(w1)) * w1 / e
    assert math.isclose(slope, -w2 * w1 * math.sin(w1), rel_tol=1e-5)
    assert math.isclose(-w2 * w1 * math.sin(w1), -0.5862380954, rel_tol=1e-9)
    assert "-(w2 * w1 * Real.sin w1)" in GROWN_BLOCK_JACOBIAN.lean_identity


def test_inverse_depth_update_gain_budget_leaves_the_full_jacobian_change_order_one():
    """P44 open answer: balanced Gaussian blocks, tanh, an aligned rank-one update whose engine gain (fan_in) times lr is
    1/L at N = L^2 keep ||J_full|| >= (sech^2(1/4) - sech^2(1)) / 4 > 0.13 through the sandwiched gate term, while the
    gate-omitting J stays <= 3/L: an L^-1 update-gain budget does not give the near-identity."""
    big_l = 12
    n = big_l ** 2
    assert mono_max(rules.update_gains(N, N, Structure.ALIGNED)) == N      # lr 1 / (L n) makes gain * lr = 1/L
    x = np.ones(n)
    v = x / math.sqrt(n)
    update = n * np.outer(np.eye(n)[0], v)
    assert math.isclose(np.linalg.norm(update), n) and math.isclose(_rms_operator(update), n)
    sech2 = lambda z: 1 / np.cosh(z) ** 2                  # noqa: E731  (tanh')
    c0 = sech2(0.25) - sech2(1.0)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        w1, w2 = (rng.standard_normal((n, n)) / math.sqrt(n) for _ in range(2))
        pre = w1 @ x
        i = int(np.flatnonzero((pre >= 0) & (pre <= 0.25))[0])
        step = np.roll(update, i, axis=0) / (big_l * n)   # the update on row i
        d, d0 = np.diag(sech2((w1 + step) @ x)), np.diag(sech2(pre))
        full = w2 @ d @ (w1 + step) - w2 @ d0 @ w1
        assert max(np.linalg.norm(w1, 2), np.linalg.norm(w2, 2)) <= 3
        assert np.linalg.norm(full - w2 @ (d - d0) @ w1, 2) <= 3 / big_l
        assert np.linalg.norm(full, 2) >= c0 / 4 > 0.13
    assert GROWN_MAP_NEAR_IDENTITY in _zero_init_stack(SGD).stated
