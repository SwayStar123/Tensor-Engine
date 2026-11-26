"""Area RuleBundles (tensor_engine/claims/rule_bundles.py): the rule-level per-op bundles `AttendClaims` (attention with
random weights) and `ResidualClaims` (the residual stack over L blocks with its depth sums), derived from claims.

float64, CPU, on the executed ops (`attend`, `causal_softmax`, `residual`, `norm`):
  * the deterministic bounds hold on every draw, for random and for trained weights: ms(attend(a, b)) <= T^2 ms(a)
    avgMs(b), ms(P) >= 1/T^2, the exact product rule of the change, ms(sum_l y_l) <= L sum_l ms(y_l), and the
    attainment of both;
  * the second-moment bounds hold in expectation (Monte Carlo over independent draws): the forward of attention with
    random weights independent of the values, the change with independent random mean squares, the spread-attention
    product bound for a dependent Y, the residual forward identity and the orthogonality of branches ending in a random
    matrix;
  * the depth readings: coherent L^2 always (also for trained blocks), the incoherent L reading of the prop channel
    holds for independent random perturbations (GIA) and fails by up to the factor L for a coherent (gradient-like)
    perturbation; the engine's `sum_gains` reads the channels as the Lean `Deep.ods`;
  * the Lean objects are the executed ops: `Ops.attend` is `attend`, the residual stack is
    `torch_ops.residual` applied block by block.
"""
from __future__ import annotations


from tensor_engine.primitives.softmax import causal_softmax
from tensor_engine.primitives.attend import attend as primitive_attend

import math
import re
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tensor_engine import Mono, rules, torch_ops
from tensor_engine.assumptions import Assumptions, Beta, Coherence
from tensor_engine.claims import (ATTEND_CLAIMS_REAL, ATTEND_CLAIMS_SPREAD, ATTEND_COHERENT_BOUND,
                                  ATTEND_RANDOM_WEIGHTS, ATTEND_SPREAD_PRODUCT, RESIDUAL_BRANCH_ORTHOGONAL,
                                  RESIDUAL_CLAIMS_LAST_MATRIX, RESIDUAL_CLAIMS_REAL, RESIDUAL_DEPTH_SUMS,
                                  RESIDUAL_STACK_FORWARD_REAL, FORCED_RESPONSE_EXACT, FORCED_RESPONSE_NEAR_IDENTITY)
from tests import bands

D = torch.float64
ROOT = Path(__file__).resolve().parent.parent


pytestmark = pytest.mark.usefixtures("one_thread")


def ms(x: torch.Tensor) -> torch.Tensor:
    """Mean square over the last dim."""
    return x.pow(2).mean(-1)


def avg_ms(v: torch.Tensor) -> torch.Tensor:
    """avgMs of (..., T, d) values: the average over the keys of the per-key mean squares."""
    return ms(v).mean(-1)


def attend(p: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """The executed attention: p (B, Tq, Tk), v (B, Tk, d) -> (B, Tq, d)."""
    return primitive_attend(p, v)


def probs(scores: torch.Tensor) -> torch.Tensor:
    return causal_softmax(scores)


def softmax_jvp(p: torch.Tensor, ds: torch.Tensor) -> torch.Tensor:
    """The row Jacobian of the causal softmax applied to a score change: P (ds - sum_j P_j ds_j)."""
    return p * (ds - (p * ds).sum(-1, keepdim=True))


# ----- the claims are registered -------------------------------------------------------------------------------------

def test_claims_registered():
    for claim in (ATTEND_COHERENT_BOUND, ATTEND_RANDOM_WEIGHTS, ATTEND_SPREAD_PRODUCT, ATTEND_CLAIMS_REAL,
                  ATTEND_CLAIMS_SPREAD, RESIDUAL_DEPTH_SUMS, FORCED_RESPONSE_EXACT,
                  RESIDUAL_BRANCH_ORTHOGONAL, RESIDUAL_STACK_FORWARD_REAL,
                  RESIDUAL_CLAIMS_REAL, RESIDUAL_CLAIMS_LAST_MATRIX):
        assert claim.theorems() == [f"{claim.name}_identity_holds"]
        assert claim.statement and claim.used_by
    assert FORCED_RESPONSE_NEAR_IDENTITY.theorems() == [
        "forced_response_near_identity_identity_holds",
        "forced_response_near_identity_scaling_holds",
    ]


def test_forced_response_is_on_the_root_build_path():
    root = (ROOT / "formal/TensorEngine.lean").read_text()
    axioms = (ROOT / "formal/TensorEngine/Axioms/RuleBundles.lean").read_text()
    proofs = (ROOT / "formal/TensorEngine/Proofs/RuleBundles.lean").read_text()
    generated = (ROOT / "formal/TensorEngine/Generated/RuleBundles.lean").read_text()

    assert "import TensorEngine.Axioms.RuleBundles" in root
    assert "import TensorEngine.Proofs.RuleBundles" in axioms
    assert "import TensorEngine.Generated.RuleBundles" in proofs
    assert "import TensorEngine.Proofs.HDepth.ForcedResponse" in generated
    assert "HDepth.forced_response_power_uniform" in proofs
    assert "‖A L l - 1‖ ≤ K * (L : ℝ) ^ p" in generated


# ----- attention: deterministic bounds on every draw -----------------------------------------------------------------

def _random_attention(g, B, T, d, score_scale, common, corr):
    """Scores, values with a common part and cross-key correlation (any joint law: the bound needs none)."""
    s = torch.randn(B, T, T, dtype=D, generator=g) * score_scale
    base = torch.randn(B, 1, d, dtype=D, generator=g)
    noise = torch.randn(B, T, d, dtype=D, generator=g)
    shared = torch.randn(B, 1, d, dtype=D, generator=g)
    v = common * base + (1 - corr) * noise + corr * shared
    return s, v


@pytest.mark.parametrize("score_scale", [0.0, 1.0, 6.0])
@pytest.mark.parametrize("corr", [0.0, 0.7, 1.0])
def test_attend_coherent_bound_every_draw(score_scale, corr):
    """ms_j(attend(a, b)) <= T^2 ms(a) avgMs(b): any weights (here softmax rows), any values."""
    g = torch.Generator().manual_seed(0)
    B, T, d = 64, 12, 9
    s, v = _random_attention(g, B, T, d, score_scale, 1.0, corr)
    p = probs(s)
    z = attend(p, v)
    lhs = ms(z)                                                    # (B, Tq)
    rhs = T ** 2 * ms(p) * avg_ms(v).unsqueeze(-1)
    assert (lhs <= rhs * (1 + 1e-12)).all()
    # P is a probability row, ms(P) >= 1/T^2, every weight <= 1 (the deterministic facts the forward bound uses)
    assert torch.allclose(p.sum(-1), torch.ones(B, T, dtype=D))
    assert (p >= 0).all() and (p <= 1 + 1e-15).all()
    assert (ms(p) >= 1 / T ** 2 * (1 - 1e-12)).all()


def test_attend_coherent_bound_attained():
    """Uniform weights 1/T on identical values: equality (the coherent end of the claim)."""
    T, d = 7, 5
    v = torch.randn(d, dtype=D)
    p = torch.full((1, 1, T), 1 / T, dtype=D)
    z = attend(p, v.expand(1, T, d))
    lhs = ms(z)[0, 0]
    rhs = T ** 2 * ms(p)[0, 0] * avg_ms(v.expand(T, d))
    assert torch.allclose(lhs, rhs, rtol=1e-12)


def test_attend_product_rule_exact():
    """The executed change of attention is dP V + P dV + dP dV, exactly (the bundle's change)."""
    g = torch.Generator().manual_seed(1)
    B, T, d = 5, 8, 6
    p = probs(torch.randn(B, T, T, dtype=D, generator=g))
    dp = probs(torch.randn(B, T, T, dtype=D, generator=g)) - p
    v = torch.randn(B, T, d, dtype=D, generator=g)
    dv = torch.randn(B, T, d, dtype=D, generator=g)
    exact = attend(p + dp, v + dv) - attend(p, v)
    expand = attend(dp, v) + attend(p, dv) + attend(dp, dv)
    assert torch.allclose(exact, expand, atol=1e-13)


def test_attend_lean_op_is_the_executed_attend():
    """`Ops.attend p v` = sum_k p_k v_k per feature = attend (one query row, one feature)."""
    g = torch.Generator().manual_seed(2)
    p = torch.rand(1, 1, 6, dtype=D, generator=g)
    v = torch.randn(1, 6, 3, dtype=D, generator=g)
    z = attend(p, v)[0, 0]
    assert torch.allclose(z, torch.stack([(p[0, 0] * v[0, :, j]).sum() for j in range(3)]), atol=1e-14)


# ----- attention: second moments (Monte Carlo over independent draws) ------------------------------------------------

def _mc_attention(seed, B, T, d, mean, noise_sd, score_sd):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(B, T, T, dtype=D, generator=g) * score_sd
    v = mean + noise_sd * torch.randn(B, T, d, dtype=D, generator=g)         # independent of the scores
    return s, v


@pytest.mark.parametrize("mean", [0.0, 0.8])
@pytest.mark.parametrize("score_sd", [0.0, 1.5])
def test_attend_random_weights_forward(mean, score_sd):
    """E z^2 <= max(rho, 0) + sigma^2 E sum P^2 with rho = m^2, sigma^2 = m^2 + s^2 (V = m + xi, P independent), and the
    bundle's forward chain qz <= qm + qv E sum P^2 <= T^2 qw qm + T qw qv (n = T, c_T = 1)."""
    B, T, d, sd = 16000, 8, 6, 0.9
    s, v = _mc_attention(3, B, T, d, mean, sd, score_sd)
    p = probs(s)
    z = attend(p, v)
    q = T - 1                                                      # the last query attends to every key
    ms_z = ms(z[:, q])                                              # per draw: ms Z over the features
    sum_p2 = p[:, q].pow(2).sum(-1)
    qz, e_sum_p2 = ms_z.mean().item(), sum_p2.mean().item()         # E ms Z over the draws
    qm, qv = mean ** 2, mean ** 2 + sd ** 2
    qw = e_sum_p2 / T
    bound_chain = qm + qv * e_sum_p2
    engine = T ** 2 * qw * qm + T * qw * qv                         # AttendClaims' forward bound with K = 1
    # the B draws are independent: E z^2 - bound is the mean of the per-draw ms Z - qv sum P^2 - qm (paired with sum P^2)
    assert qz - bound_chain <= bands.mean((ms_z - qv * sum_p2).numpy(), tests=2)
    assert bound_chain <= engine * (1 + 1e-12)                      # since T E sum P^2 >= 1
    if mean == 0.0:                                                 # exact for mean-zero independent values
        band = bands.ratio(ms_z.numpy(), sum_p2.numpy(), sd ** 2, tests=2)    # the paired ratio E ms Z / E sum P^2 against sigma^2
        assert qz == pytest.approx(sd ** 2 * e_sum_p2, abs=band * e_sum_p2)


def test_attend_change_channels_independent():
    """chq qz <= 3 T^2 (E ms dP E avgMs V + E ms P E avgMs dV + E ms dP E avgMs dV) with independent mean squares
    (ProdBound with K = 1), on the exact executed change, the weights' change the softmax's first-order change."""
    B, T, d = 16000, 8, 6
    g = torch.Generator().manual_seed(4)
    s = torch.randn(B, T, T, dtype=D, generator=g)
    p = probs(s)
    dp = softmax_jvp(p, 0.3 * torch.randn(B, T, T, dtype=D, generator=g))
    v = torch.randn(B, T, d, dtype=D, generator=g)
    dv = 0.2 * torch.randn(B, T, d, dtype=D, generator=g)
    dz = attend(p + dp, v + dv) - attend(p, v)
    q = T - 1
    lhs = ms(dz[:, q]).mean().item()
    a, b = ms(dp[:, q]).mean().item(), avg_ms(v).mean().item()
    c, e = ms(p[:, q]).mean().item(), avg_ms(dv).mean().item()
    rhs = 3 * T ** 2 * (a * b + c * e + a * e)
    assert lhs <= rhs
    # every draw: ms(dz) <= 3 T^2 (ms dP avgMs V + ms P avgMs dV + ms dP avgMs dV)
    pointwise = 3 * T ** 2 * (ms(dp) * avg_ms(v).unsqueeze(-1) + ms(p) * avg_ms(dv).unsqueeze(-1)
                              + ms(dp) * avg_ms(dv).unsqueeze(-1))
    assert (ms(dz) <= pointwise * (1 + 1e-12)).all()


def test_attend_spread_product_dependent_y():
    """E[ms(P) Y] <= e^(4M) |c| E ms(P) E Y for a nonnegative Y that is strongly dependent on P (no independence)."""
    B, T = 8000, 16
    g = torch.Generator().manual_seed(5)
    s = torch.randn(B, T, T, dtype=D, generator=g) * 0.7
    p = probs(s)
    for q in (3, T - 1):
        row = s[:, q, : q + 1]
        two_m = (row.max(-1).values - row.min(-1).values).max().item()      # worst range over the draws: 2M
        M = two_m / 2
        c = T / (q + 1)
        x = ms(p[:, q])
        for y in (x ** 2, torch.exp(5 * x * T ** 2), 1 / x, (p[:, q].pow(2).sum(-1)) ** 3):   # dependent on P
            k = math.exp(4 * M) * abs(c)
            assert (x * y).mean().item() <= k * x.mean().item() * y.mean().item() * (1 + 1e-12)
        # the two deterministic facts behind it
        assert (x * T ** 2 <= math.exp(4 * M) * abs(c) * (1 + 1e-12)).all()
        assert x.mean().item() >= 1 / T ** 2 * (1 - 1e-12)



# ----- attention: the values as a linear map of the tokens (the value-independence assumption is a Gram condition) ----

def _tokens(kind, T, n, g):
    """Fixed tokens with |z_k|^2 = n (the RMS norm): independent random, sharing a component, or identical."""
    base = torch.randn(1, n, dtype=D, generator=g)
    own = torch.randn(T, n, dtype=D, generator=g)
    if kind == "random":
        z = own
    elif kind == "shared":
        z = 0.8 * base.expand(T, n) + 0.6 * own
    else:
        z = base.expand(T, n).clone()
    return z * (math.sqrt(n) / z.norm(dim=-1, keepdim=True))


@pytest.mark.parametrize("kind", ["random", "shared", "identical"])
def test_attend_linear_values_gram_and_exact_second_moment(kind):
    """V_kj = kv (W z_k)_j: E V_kj V_k'j = kv^2 sd^2 <z_k, z_k'>, E V^2 = kv^2 sd^2 zz (claims.LINEAR_INIT_FORWARD);
    P independent of W: E z^2 = sum_kk' E[P_k P_k'] E[V_k V_k'] exactly (`attend_random_weights` (1)); the value-independence
    reading (the P-weighted off-diagonal Gram mass is ~ |z|^2 / T) holds for independent random tokens and fails
    for tokens sharing a component."""
    T, n, d, B, kv = 16, 48, 4, 12000, 0.7
    g = torch.Generator().manual_seed(12)
    z = _tokens(kind, T, n, g)
    W = torch.randn(B, d, n, dtype=D, generator=g)                       # sd^2 = 1, independent entries
    v = kv * torch.einsum("bjc,kc->bkj", W, z)                           # (B, T, d)
    # the executed `torch_ops.linear` is this map (one token, one draw)
    assert torch.allclose(v[0, 3], torch_ops.linear(z[3], W[0], 1, 1, factor=kv), atol=1e-12)
    gram = z @ z.T                                                       # <z_k, z_k'>
    cov = torch.einsum("bkj,blj->kl", v, v) / (B * d)
    tol = 8 * kv ** 2 * n * math.sqrt(2.0 / (B * d))
    assert (cov - kv ** 2 * gram).abs().max() < tol
    assert cov.diagonal().mean().item() == pytest.approx(kv ** 2 * n, rel=bands.second_moment_rel(B * d, 3, tests=2))
    # the weights: softmax of scores independent of W (scores from their own draws), spread attention
    s = torch.randn(B, T, T, dtype=D, generator=g) * 0.8
    p = probs(s)
    q = T - 1
    z_out = attend(p, v)[:, q]                                          # (B, d)
    lhs = z_out.pow(2).mean().item()
    epp = torch.einsum("bk,bl->kl", p[:, q], p[:, q]) / B                # E[P_k P_k']
    rhs = (epp * kv ** 2 * gram).sum().item()                            # exact identity, sd^2 = 1
    var = kv ** 2 * torch.einsum("bk,kl,bl->b", p[:, q], gram, p[:, q])  # Var(z_out | p) per draw
    assert lhs == pytest.approx(rhs, abs=bands.mean((z_out.pow(2).mean(-1) - var).numpy(), tests=2))
    # the P-weighted off-diagonal mass relative to the second moment: the engine's common part qm / qv
    off = epp * (1 - torch.eye(T, dtype=D))
    common = (off * kv ** 2 * gram).sum().item() / (kv ** 2 * n)
    if kind == "random":
        assert common < 2.5 / T                                          # value independence holds with eff = keys
    elif kind == "shared":
        assert common > 0.3                                              # a Theta(1) common part: the reading fails
    else:
        assert common > 0.8
    # and the bound E ms z <= qm + qv E sum P^2 holds
    assert lhs <= (common * kv ** 2 * n + kv ** 2 * n * p[:, q].pow(2).sum(-1).mean().item()) * 1.04

# ----- attention: trained weights (the deterministic bounds survive training) ----------------------------------------

def _trained_attention(steps=6, T=8, d=12, width=16, seed=6):
    """A one-head attention on a fixed batch, trained by Adam on a regression loss through the executed ops; returns
    the (P, V, z) before and after the last step."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(4, T, width, dtype=D, generator=g)
    target = torch.randn(4, T, d, dtype=D, generator=g)
    w = [torch.randn(d, width, dtype=D, generator=g) / math.sqrt(width) for _ in range(3)]
    for t in w:
        t.requires_grad_(True)
    opt = torch.optim.Adam(w, lr=0.05)

    def run():
        q, k, v = (torch_ops.linear(x, wi, 1, 1) for wi in w)
        sc = torch_ops.contract(q, k, 1, 1 / math.sqrt(d))
        p = probs(sc)
        return p, v, attend(p, v)

    for _ in range(steps - 1):
        opt.zero_grad()
        ((run()[2] - target) ** 2).mean().backward()
        opt.step()
    before = [t.detach() for t in run()]
    opt.zero_grad()
    ((run()[2] - target) ** 2).mean().backward()
    opt.step()
    after = [t.detach() for t in run()]
    return before, after


def test_attend_deterministic_bounds_on_trained_weights():
    (p, v, z), (p2, v2, z2) = _trained_attention()
    T = p.shape[-1]
    # coherent bound and the probability facts on the trained P, V
    assert (ms(z) <= T ** 2 * ms(p) * avg_ms(v).unsqueeze(-1) * (1 + 1e-12)).all()
    assert (ms(p) >= 1 / T ** 2 * (1 - 1e-12)).all()
    # the executed change of one training step is the product rule, and its mean square obeys the bundle's bound
    dp, dv = p2 - p, v2 - v
    dz = z2 - z
    assert torch.allclose(dz, attend(dp, v) + attend(p, dv) + attend(dp, dv), atol=1e-12)
    pointwise = 3 * T ** 2 * (ms(dp) * avg_ms(v).unsqueeze(-1) + ms(p) * avg_ms(dv).unsqueeze(-1)
                              + ms(dp) * avg_ms(dv).unsqueeze(-1))
    assert (ms(dz) <= pointwise * (1 + 1e-12)).all()
    assert ms(dz).max() > 0                                         # a non-trivial step


# ----- the residual stack ---------------------------------------------------------------------------------------------

def _stack(x0, weights, factor, width, perturb=None):
    """Pre-norm blocks b_l = W_l norm(x_l) (the last op a random matrix), x_{l+1} = residual(x_l, b_l, factor);
    returns the branches and the streams entering each block. ``perturb``: per-block weight changes."""
    x = x0
    branches, streams = [], []
    for l, w in enumerate(weights):
        ww = w if perturb is None else w + perturb[l]
        h = torch_ops.norm(x, (-1,))
        b = torch.einsum("boi,bi->bo", ww, h) / math.sqrt(width)
        branches.append(b)
        streams.append(x)
        x = torch_ops.residual(x, b, factor)
    return branches, streams, x


def test_residual_stack_is_torch_ops_residual():
    """`Ops.residualStack factor x0 b` = x0 + factor sum b = the executed residual applied block by block."""
    g = torch.Generator().manual_seed(7)
    x0, bs = torch.randn(3, 10, dtype=D, generator=g), [torch.randn(3, 10, dtype=D, generator=g) for _ in range(5)]
    x = x0
    for b in bs:
        x = torch_ops.residual(x, b, 0.37)
    assert torch.allclose(x, x0 + 0.37 * sum(bs), atol=1e-13)
    # its change when the inputs move: dX + factor sum dB (the stack is linear)
    dx0, dbs = torch.randn(3, 10, dtype=D, generator=g), [torch.randn(3, 10, dtype=D, generator=g) for _ in range(5)]
    xm = x0 + dx0
    for b, db in zip(bs, dbs):
        xm = torch_ops.residual(xm, b + db, 0.37)
    assert torch.allclose(xm - x, dx0 + 0.37 * sum(dbs), atol=1e-13)


def _cross(a, b):
    """cross(a, b) = (sum_i a_i b_i) / n per draw (leading dim)."""
    return (a * b).mean(-1)


def test_residual_forward_and_orthogonality_at_init():
    """Branches ending in an independent mean-zero random matrix: orthogonal to the start and to each other, and
    E ms Z = E ms X + kf^2 sum_l E ms B_l (claims.RESIDUAL_FORWARD, the real stack)."""
    B, n, L, factor = 12000, 12, 5, 0.6
    g = torch.Generator().manual_seed(8)
    x0 = torch.randn(1, n, dtype=D, generator=g).expand(B, n)             # a fixed start (any law works)
    weights = [torch.randn(B, n, n, dtype=D, generator=g) for _ in range(L)]
    branches, streams, z = _stack(x0, weights, factor, n)
    tests = L + L * (L - 1) // 2 + 2                                      # the cross bands below, then the two means
    for l in range(L):
        cross = _cross(x0, branches[l])                                   # B independent draws, mean zero
        assert abs(cross.mean().item()) < bands.mean(cross.numpy(), tests)
        for l2 in range(l + 1, L):
            cross = _cross(branches[l], branches[l2])
            assert abs(cross.mean().item()) < bands.mean(cross.numpy(), tests)
    lhs = ms(z).mean().item()
    rhs = ms(x0).mean().item() + factor ** 2 * sum(ms(b).mean().item() for b in branches)
    cross = ms(z) - ms(x0) - factor ** 2 * sum(ms(b) for b in branches)      # zero-mean cross terms, one per draw
    assert lhs == pytest.approx(rhs, abs=bands.mean(cross.numpy(), tests))
    # the three depth-sum readings are consistent: orthogonal blocks give E ms(sum b) = sum E ms b
    off = ms(sum(branches)) - sum(ms(b) for b in branches)
    assert off.mean().item() == pytest.approx(0, abs=bands.mean(off.numpy(), tests))


def test_depth_sums_coherent_bound_every_draw():
    """ms(sum_l y_l) <= L sum_l ms(y_l) on every draw (any correlation): random blocks, identical blocks (attained),
    and the blocks of a trained stack."""
    g = torch.Generator().manual_seed(9)
    L, B, n = 6, 50, 14
    for y in ([torch.randn(B, n, dtype=D, generator=g) for _ in range(L)],
              [torch.ones(B, n, dtype=D) * 0.3] * L):
        lhs = ms(sum(y))
        rhs = L * sum(ms(t) for t in y)
        assert (lhs <= rhs * (1 + 1e-12)).all()
    same = torch.randn(B, n, dtype=D, generator=g)
    assert torch.allclose(ms(sum([same] * L)), L * sum(ms(same) for _ in range(L)), rtol=1e-12)


def _coherence(parts):
    """ms(sum_l y_l) / (L sum_l ms(y_l)) in [1/L, 1] (1: coherent, ~1/L: orthogonal)."""
    L = len(parts)
    return (ms(sum(parts)).mean() / (L * sum(ms(p).mean() for p in parts))).item()


def _block_changes(weights, d_weights, x0, factor, width):
    """Each block's change split as the engine does: `own` (its weights move, input held) and `prop` (its input
    moves, weights fixed), for a weight change `d_weights` applied to every block."""
    branches, streams, _ = _stack(x0, weights, factor, width)
    _, streams_m, _ = _stack(x0, weights, factor, width, perturb=d_weights)
    own, prop = [], []
    for l, w in enumerate(weights):
        h = torch_ops.norm(streams[l], (-1,))
        hm = torch_ops.norm(streams_m[l], (-1,))
        own.append(torch.einsum("boi,bi->bo", d_weights[l], h) / math.sqrt(width))
        prop.append(torch.einsum("boi,bi->bo", w, hm - h) / math.sqrt(width))
    return own, prop


def _sgd_step_directions(weights, x0, factor, width, lr, steps):
    """Train the stack by SGD on a squared loss through the executed ops; return the trained weights and the next
    step's weight changes (the gradient direction: the same output direction in every block)."""
    g = torch.Generator().manual_seed(11)
    r = torch.randn(width, dtype=D, generator=g)

    def grads(ws):
        ws = [w.clone().requires_grad_(True) for w in ws]
        _, _, z = _stack(x0, ws, factor, width)
        loss = (((z * r).mean(-1) - 1.0) ** 2).sum()
        return torch.autograd.grad(loss, ws)

    ws = [w.clone() for w in weights]
    for _ in range(steps):
        ws = [w - lr * gg for w, gg in zip(ws, grads(ws))]
    return ws, [-lr * gg for gg in grads(ws)]


def test_prop_channel_reading_needs_orthogonality():
    """The engine reads the blocks' own changes (shared / local) coherently, L^2 (a bound for any blocks), and the
    propagated changes (prop) incoherently, L, which needs the propagated changes of different blocks to have
    aggregate cross terms <= 0 (e.g. orthogonal). Measured as ms(sum_l y_l) / (L sum_l ms y_l) (1: coherent, 1/L:
    orthogonal): independent random weight changes give orthogonal changes in both channels (the GIA base point);
    gradient steps of a trained stack give coherent own changes and, in this stack, still nearly orthogonal
    propagated changes (blocks' last matrices independent random draws); blocks that SHARE their last matrix violate
    the hypothesis: the propagated changes are coherent, the factor ms(sum) / sum ms grows like ~0.65 L (measured 2.3,
    5.0, 10.6 at L = 4, 8, 16) while the own changes stay orthogonal. The coherent bound (<= 1) holds in every case."""
    B, n, L, factor = 300, 24, 8, 0.5
    g = torch.Generator().manual_seed(10)
    x0 = torch.randn(B, n, dtype=D, generator=g)
    weights = [torch.randn(B, n, n, dtype=D, generator=g) for _ in range(L)]
    independent = [0.05 * torch.randn(B, n, n, dtype=D, generator=g) for _ in range(L)]
    own, prop = _block_changes(weights, independent, x0, factor, n)
    assert _coherence(own) < 2.0 / L and _coherence(prop) < 2.5 / L
    trained, step = _sgd_step_directions(weights, x0, factor, n, lr=1.0, steps=3)
    own_t, prop_t = _block_changes(trained, step, x0, factor, n)
    assert _coherence(own_t) > 0.5                                   # own updates add coherently
    assert _coherence(prop_t) < 3.0 / L                              # propagated changes still ~ orthogonal here
    factors = []
    for depth in (4, 8, 16):
        gt = torch.Generator().manual_seed(10)
        x0t = torch.randn(B, n, dtype=D, generator=gt)
        w0 = torch.randn(B, n, n, dtype=D, generator=gt)
        for _ in range(depth):                              # keep the draws aligned with the untied stacks above
            torch.randn(B, n, n, dtype=D, generator=gt)
        tied = [w0] * depth
        indep = [0.05 * torch.randn(B, n, n, dtype=D, generator=gt) for _ in range(depth)]
        own_s, prop_s = _block_changes(tied, indep, x0t, factor, n)
        factors.append(depth * _coherence(prop_s))           # ms(sum) / sum ms
        assert 0.5 < _coherence(prop_s) < 0.8                # coherent propagated changes: ~ 0.6 - 0.7, not ~ 1 / L
        assert _coherence(own_s) < 1.5 / depth               # the own changes of independent steps stay orthogonal
        assert _coherence(prop_s) <= 1 + 1e-12 and _coherence(own_s) <= 1 + 1e-12
    assert factors[0] < factors[1] < factors[2]
    assert all(0.5 * depth < f < 0.8 * depth for f, depth in zip(factors, (4, 8, 16)))   # grows like ~ 0.65 L
    for parts in (own, prop, own_t, prop_t):
        assert _coherence(parts) <= 1 + 1e-12


# ----- the engine reads the depth sums as the Lean `Deep.ods` ---------------------------------------------------------

def test_engine_depth_readings_match_lean_ods():
    depth = Mono.of(depth=1)
    coherent = rules.sum_gains(depth, Coherence.ALIGNED)
    independent = rules.sum_gains(depth, Coherence.INDEPENDENT)
    assert coherent == [depth]                                      # second moment L^2: `upperSum_coherent`
    assert independent == [Mono.of(depth=Fraction(1, 2))]            # second moment L: `upperSum_orth`
    lean = (ROOT / "formal/TensorEngine/Proofs/RuleCheck/ConcreteDeepBasic.lean").read_text(encoding="utf8")
    block = re.search(r"def Deep\.ods.*?\n\n", lean, re.S).group(0)
    readings = dict(re.findall(r"\| (\d) => \[Deep\.depth (1|\(1/2\))\]", block))
    assert readings == {"0": "1", "1": "1", "2": "(1/2)", "3": "1"}    # shared, local, prop, prop_grown
    # stated depth-coherence policy: the update-built channels with `Assumptions.depth_coherence` (default aligned),
    # propagated changes independent; the graph-derived tied/untied selector makes every change channel aligned, while
    # per-block noise remains independent
    C, op = rules.Channel, SimpleNamespace(output=SimpleNamespace(name="res"))
    built, rest = (C.SHARED, C.LOCAL, C.DEVIATION, C.PROP_GROWN), (C.PROP, C.NOISE)
    for own in (Coherence.ALIGNED, Beta("1/2"), Coherence.INDEPENDENT):
        a = Assumptions(depth_coherence=own)
        assert [rules.depth_coherence(c, op, a) for c in built + rest] == [own] * 4 + [Coherence.INDEPENDENT] * 2
        tied = Assumptions(depth_coherence=own, depth_tied=("res",))
        assert [rules.depth_coherence(c, op, tied) for c in built + (C.PROP,)] == [Coherence.ALIGNED] * 5
        assert rules.depth_coherence(C.EXAMPLE_NOISE, op, tied) == Coherence.INDEPENDENT
