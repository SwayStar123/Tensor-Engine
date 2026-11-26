"""Area Blocks (tensor_engine/claims/blocks.py): the NETSOR⊤+ master theorem with several dimension classes
(rectangular matrices, MLP expansion) and with fixed-size per-head coordinate blocks (H ∝ n heads of fixed head_dim,
GQA with a fixed group size, MoE experts). The Lean theorems are checked by tests/test_claims.py (stale files, the axiom
scan); this file validates what they say against executed torch programs, the TP calculator and the engine's rules.

  * `test_adjoint_identity_exact`: the rectangular Ż witness (`block_zdot_ratio`): U (d m x m) iid N(0, 1), g1 = U 1/√m,
    g2 = Uᵀ g1/√m; the average of g2 is d · ms(g1) EXACTLY at every width (float64);
  * `test_ratio_limit_and_chebyshev`: E (ms(g1) − 1)² = 2/(d m) and the average of g2 → d, within the proved Chebyshev
    bound 2d/(ε² m); the gradient-independence prediction (fresh matrix for the transposed use) would be 0;
  * `test_tp_gaussian_matrix_ratio`: the TP calculator's `GaussianMatrix(rho)` (rho = n_out / n_in) reproduces the
    same Ż coefficient (mean rho, second moment rho + rho²) as the finite-width execution, for rho = 1/4, 1, 4;
  * `test_transpose_reuse_rectangular`: the engine's `TRANSPOSE_REUSE_ACTION` ratio m²/p + m (coherent + CLT) against
    the finite Wishart value for expansion and contraction, and its width exponents (a constant ratio does not change
    exponents: the engine is blind to rho only through constants, which the Lean ratio theorem pins down);
  * `test_class_adjoint_identity_exact_general_program`: the class-level adjoint identity of `block_class_zdot` on an
    executed block program with dO != dI (forward use of a dense matrix on a nonlinear input, transposed use on a
    nonlinear input): sum_j sum_b y~_k x~_t = sum_j sum_a x~_k y~_t to 1e-10;
  * `test_class_zdot_expansion_activation`: `block_class_zdot_expansion`: the executed head average of the transposed
    output of U^T act(U 1/√m)/√m converges to d E[ξ act(ξ)] = d E[act'(ξ)] (Gauss-Hermite) for several activations and d,
    and for the identity it is the engine's coherent term k² fan_in s² = d;
  * `test_rect_witness_attains_the_coherent_gain` (`block_rect_zdot_witness`, `propagation_zdot`): W used transposed on 1
    then forward, any dO / dI: the executed Ż term is 1 = kappa^2 n_in (n_in / n_out) ms(built part), the gain bound's constant;
    `test_rect_transposed_use_attains_the_coherent_gain`: the transposed use, factor dO / dI;
    `test_rect_mixed_input_stays_under_the_coherent_gain`: a non-uniformly scaled built part plus noise, strictly under it;
    `test_rect_ray_witness_on_inexact_sizes` (`block_ray_witness`): irrational n_O / n_I, exact identity and limit rho E[xi act(xi)];
  * `test_mqa_key_groups_random_limit`: multi-query attention with G key heads (`block_mqa_key_groups`): the executed head
    average equals the AVERAGE over the G key groups of the conditional limits at their own keys, and its spread across key
    draws is Var(h)/G (so it shrinks like 1/G but is positive for every fixed G);
  * `test_random_stream_matches_limit`: the REAL random-stream layer at initialisation (`block_random_stream`: stream vectors
    = embedding rows, queries and keys = fresh dense matrices applied to those random vectors): the executed head
    average of (w - 1/2)^2 equals the Gaussian expectation with the stream kernel (identity: the deterministic-stream
    value; a correlated stream with kernel [[1, rho], [rho, 1]]: N(0, G) rows with the Cholesky factor, which is the
    same theorem for a general kernel, validated here only), and the limit is a nonconstant function of the kernel;
  * `test_attention_witness_matches_limit`: `Blocks.attnWit`: m heads of fixed head_dim, two positions, deterministic
    orthogonal inputs; the executed head average of (w − 1/2)² equals the one-head Gaussian expectation (and the
    per-head Gaussian rows are iid N(0, 1)), positive for τ ≠ 0 and 0 for τ = 0 (the theorem's hypothesis τ ≠ 0 is sharp);
  * `test_mqa_random_limit`: multi-query attention (one shared key head, fixed head_dim, m query heads): the executed head
    average equals the Gaussian one-head expectation AT THE REALISED KEYS (`block_mqa_conditional_limit`, within the
    Chebyshev rate), and varies across key realisations by a Θ(1) amount, so no deterministic limit exists;
  * `test_backward_program_is_the_gradient`: the instruction structure of `Blocks.backSpec` (W_Oᵀ on the layer output, the
    per-head backward ops on the blocks, W_Qᵀ / W_Kᵀ / W_Vᵀ of the per-head gradients, summed over the group for the
    shared keys and values) reproduces torch autograd's gradient at the stream, for MHA and GQA;
    `test_backward_head_average_converges`: the head average of squared backward vectors stabilises as m grows;
  * `test_gqa_shared_keys`: grouped-query attention with a fixed group size g = 2, S = 2, iid stream vectors: the executed
    group average of (w_0 − 1/2)² (w_1 − 1/2)² of the two heads sharing a key head equals the one-group Gaussian
    expectation and differs from the multi-head (independent heads) prediction (E (w − 1/2)²)²;
  * `test_moe_expert_average`: m experts of fixed size, smooth gate: the executed expert average of a pseudo-Lipschitz
    statistic converges to its one-expert Gaussian expectation, with the dense down-projection reading ALL experts;
  * `test_moe_topk_selection_frequency` (`block_moe_topk`, `block_moe_topk_witness`): top-k routing per group of N experts
    through the shipped `torch_ops.route`: selection frequency k/N (strictly inside (0, 1); dense: 1), routed and output
    energies equal the one-group Gaussian expectation;
  * `test_moe_shared_router_random_limit` (`block_moe_shared_router`): a router shared by m tokens: token average = the
    conditional mean at the realised router, Theta(1) spread across router draws, values 1/2 and 0 at R*, R**;
  * `test_moe_expert_energy_positive` (`block_moe_expert_witness`): growing-expert output energy E gate² E act² > 0;
  * `test_moe_train_exec_matches_torch` (`block_moe_train_exec`, `block_moe_train_grad`): one torch-autograd SGD step of
    the top-k MoE layer equals the block-local step maps r1, u1, a1, f1 exactly; `test_moe_train_step_limit`
    (`block_moe_train_step`): the executed step-1 output tends to the one-group Gaussian expectation of f1v at the limit
    moments (c_x, f0) = (1, 0), and the trained router's selection frequency to its limit (k/N by exchangeability).
"""
from __future__ import annotations


from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.primitives.softmax import causal_softmax, mean_sum_p2
from tensor_engine.primitives.attend import attend

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine.gaussian_quadrature import normal_nodes

from tensor_engine import Mono, torch_ops
from tensor_engine.claims import (BLOCK_ATTENTION_BACKWARD, BLOCK_ATTENTION_HEADS, BLOCK_ATTENTION_WITNESS,
                                  BLOCK_EMBEDDING_EXACT, BLOCK_MASTER_FREE, BLOCK_MASTER_THEOREM, BLOCK_MOE_EXPERTS,
                                  BLOCK_MOE_GROUP, BLOCK_MOE_NORM, BLOCK_MOMENTS, BLOCK_MQA, BLOCK_RESAMPLE_LAW,
                                  BLOCK_SQUARE_CASE, BLOCK_CLASS_ZDOT, BLOCK_CLASS_ZDOT_EXPANSION, BLOCK_GQA_GROUPS, BLOCK_GQA_WITNESS, BLOCK_MQA_KEY_GROUPS, BLOCK_RANDOM_KERNEL, BLOCK_RANDOM_OUT, BLOCK_RANDOM_STREAM, BLOCK_RANDOM_STREAM_GENERAL, BLOCK_TRAIN_ALL_ONE, BLOCK_TRAIN_EXEC, BLOCK_TRAIN_GRAD, BLOCK_TRAIN_LIMIT, BLOCK_TRAIN_WITNESS, BLOCK_ZDOT_RATIO,
                                  BLOCK_ZDOT_STEIN, TRANSPOSE_REUSE_ACTION, BLOCK_MASTER_PIECEWISE, BLOCK_SINGLE_USE,
                                  BLOCK_TOPK_GATES, BLOCK_MOE_TOPK, BLOCK_MOE_TOPK_WITNESS, BLOCK_MOE_SHARED_ROUTER,
                                  BLOCK_MOE_EXPERT_WITNESS, BLOCK_MASTER_STAT_PIECEWISE, BLOCK_MOE_TRAIN_STEP,
                                  BLOCK_MOE_TRAIN_EXEC, BLOCK_MOE_TRAIN_GRAD, BLOCK_RAY_TRANSFER, BLOCK_RAY_WITNESS,
                                  BLOCK_RECT_ZDOT, BLOCK_RECT_ZDOT_WITNESS)
from tensor_engine.claims import blocks as blocks_area
from tensor_engine.tp.gaussian import GaussianMatrix

from . import bands
from .slope_null import LEVEL, Mean
from .gaussian_blocks import randn_blocks

pytestmark = pytest.mark.usefixtures("one_thread")
D = torch.float64
ALL = (BLOCK_EMBEDDING_EXACT, BLOCK_RESAMPLE_LAW, BLOCK_MASTER_THEOREM, BLOCK_MOMENTS, BLOCK_MASTER_FREE,
       BLOCK_SQUARE_CASE, BLOCK_ZDOT_RATIO, BLOCK_ATTENTION_HEADS, BLOCK_MOE_EXPERTS, BLOCK_ATTENTION_WITNESS,
       BLOCK_MQA, BLOCK_ATTENTION_BACKWARD, BLOCK_ZDOT_STEIN, BLOCK_TRAIN_EXEC, BLOCK_TRAIN_LIMIT, BLOCK_TRAIN_ALL_ONE, BLOCK_TRAIN_GRAD, BLOCK_TRAIN_WITNESS,
       BLOCK_MOE_GROUP, BLOCK_MOE_NORM, BLOCK_CLASS_ZDOT, BLOCK_CLASS_ZDOT_EXPANSION, BLOCK_GQA_WITNESS, BLOCK_GQA_GROUPS, BLOCK_MQA_KEY_GROUPS, BLOCK_RANDOM_STREAM,
       BLOCK_RANDOM_STREAM_GENERAL, BLOCK_RANDOM_KERNEL, BLOCK_RANDOM_OUT, BLOCK_MASTER_PIECEWISE, BLOCK_SINGLE_USE,
       BLOCK_TOPK_GATES, BLOCK_MOE_TOPK, BLOCK_MOE_TOPK_WITNESS, BLOCK_MOE_SHARED_ROUTER, BLOCK_MOE_EXPERT_WITNESS,
       BLOCK_MASTER_STAT_PIECEWISE, BLOCK_MOE_TRAIN_STEP, BLOCK_MOE_TRAIN_EXEC, BLOCK_MOE_TRAIN_GRAD,
       BLOCK_RECT_ZDOT, BLOCK_RECT_ZDOT_WITNESS, BLOCK_RAY_WITNESS, BLOCK_RAY_TRANSFER)


def gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_claims_present_and_honest():
    assert blocks_area.AREA == "Blocks"
    assert blocks_area.CLAIMS == ALL
    for claim in ALL:
        assert claim.terms == ()
        assert "sorry" not in claim.statement
        assert claim.lean_identity.strip().startswith("∀") or claim.lean_identity.strip().startswith("(")
    # what is not covered is named in the statements
    assert "NOT covered" in BLOCK_ATTENTION_HEADS.statement and "multi-query" in BLOCK_ATTENTION_HEADS.statement
    assert "top-k" in BLOCK_MOE_EXPERTS.statement and "softmax-normalised" in BLOCK_MOE_EXPERTS.statement
    assert "tau != 0" in BLOCK_ATTENTION_WITNESS.statement
    assert "NOT covered" in BLOCK_MOE_TOPK.statement and "shared" in BLOCK_MOE_TOPK.statement
    assert "not proved" in BLOCK_MOE_TOPK_WITNESS.statement            # the exact value k/N is numerical only
    assert "one step only" in BLOCK_MOE_TRAIN_STEP.statement and "selection held fixed" in BLOCK_MOE_TRAIN_STEP.statement
    assert "almost every initialisation" in BLOCK_MOE_TRAIN_GRAD.statement


# ---------------------------------------------------------------------------------------------------------------------
# rectangular Ż witness


def _expansion_run(d: int, m: int, g: torch.Generator):
    u = torch.randn(d * m, m, generator=g, dtype=D)
    g1 = u @ torch.ones(m, dtype=D) / math.sqrt(m)
    g2 = u.T @ g1 / math.sqrt(m)
    return g1, g2


@pytest.mark.parametrize("d", [1, 2, 4, 7])
@pytest.mark.parametrize("m", [3, 16, 100])
def test_adjoint_identity_exact(d, m):
    g1, g2 = _expansion_run(d, m, gen(1000 * d + m))
    assert g2.mean().item() == pytest.approx(d * (g1 ** 2).mean().item(), rel=1e-10)


@pytest.mark.parametrize("d", [1, 4])
def test_ratio_limit_and_chebyshev(d):
    m, trials = 64, 4000
    g = gen(7 + d)
    ms, avg = [], []
    for _ in range(trials):
        g1, g2 = _expansion_run(d, m, g)
        ms.append((g1 ** 2).mean().item())
        avg.append(g2.mean().item())
    ms, avg = np.array(ms), np.array(avg)
    # E (ms - 1)^2 = 2/(d m): the Lean statement `Limits.layer_concentration`, rectangular
    var = np.mean((ms - 1) ** 2)
    # ms - 1 is chi^2_k / k - 1, k = d m: kurtosis 3 + 12 / k, sixth moment ratio 15 + 260 / k + 480 / k^2 (chi^2's
    # cumulants); avg = d ms exactly, ms the mean of d m iid chi^2_1
    k = d * m
    band = bands.second_moment_rel(trials, 3 + 12 / k, tests=4, sixth=15 + 260 / k + 480 / k ** 2)
    assert var == pytest.approx(2 / k, rel=band)
    assert avg.mean() == pytest.approx(d, rel=bands.second_moment_rel(trials * d * m, 3, tests=4))  # not 0 (independent)
    for eps in (0.5, 1.0):
        bound = 2 * d / (eps ** 2 * m)                         # proved: P(|avg - d| >= eps) <= 2 d / (eps^2 m)
        assert np.mean(np.abs(avg - d) >= eps) <= bound + bands.proportion(trials, bound, tests=4)


@pytest.mark.parametrize("rho", [0.25, 1.0, 4.0])
def test_tp_gaussian_matrix_ratio(rho):
    n_in, seeds = 3000, 16
    n_out = int(rho * n_in)
    mean, second, hidden = [], [], []
    for s in range(seeds):
        w = GaussianMatrix("w", n_in, n_out, rho, gen(s))
        y, par = w.apply(torch.ones(n_in, 1, dtype=D), {})
        z, _ = w.apply_t(y, par)
        mean.append(z.mean().item())
        second.append((z ** 2).mean().item())
        hidden.append((y ** 2).mean().item())
    # finite execution of the same program: x = 1, y = W 1 (W n_out x n_in, N(0, 1/n_in)), z = W^T y
    fm, fs = [], []
    for s in range(seeds):
        w = torch.randn(n_out, n_in, generator=gen(100 + s), dtype=D).div_(math.sqrt(n_in))
        z = w.T @ (w @ torch.ones(n_in, dtype=D))
        del w
        fm.append(z.mean().item())
        fs.append((z ** 2).mean().item())
    # y has n_out iid N(0, 1) entries per seed; the other statistics' spread is read off the seeds (independent draws)
    assert np.mean(hidden) == pytest.approx(1.0, rel=bands.second_moment_rel(seeds * n_out, 3, tests=5))
    assert np.mean(mean) == pytest.approx(rho, rel=bands.mean_rel(np.array(mean), rho, tests=5))        # the Ż coefficient is the ratio
    # Ż part rho, Gaussian part rho (1 + rho) ...
    assert np.mean(second) == pytest.approx(rho + rho ** 2, rel=bands.mean_rel(np.array(second), rho + rho ** 2, tests=5))
    assert np.mean(fm) == pytest.approx(np.mean(mean), abs=bands.mean(np.array(fm) - np.array(mean), tests=5))
    assert np.mean(fs) == pytest.approx(np.mean(second), abs=bands.mean(np.array(fs) - np.array(second), tests=5))


@pytest.mark.parametrize("m,p", [(16, 64), (64, 16), (32, 32)])
def test_transpose_reuse_rectangular(m, p):
    # z = W W^T dy, W p x m iid N(0, 1): E ms(z) / ms(dx) = m^2/p + m + (mu4/s^4 - 2) m / p with mu4 = 3
    g = gen(m * 1000 + p)
    dy = torch.randn(p, generator=g, dtype=D)
    ms_z, ms_dx = [], []
    for _ in range(3000):
        w = torch.randn(p, m, generator=g, dtype=D)
        dx = w.T @ dy
        z = w @ dx
        ms_z.append((z ** 2).mean().item())
        ms_dx.append((dx ** 2).mean().item())
    # the ratio of the expectations: a mean of per-draw ratios carries the O(1/m) Jensen bias of the random ms(dx)
    ms_z, ms_dx, expected = np.array(ms_z), np.array(ms_dx), m * m / p + m + m / p
    assert ms_z.mean() / ms_dx.mean() == pytest.approx(expected, rel=bands.ratio_rel(ms_z, ms_dx, expected))
    # the engine's exponents: the coherent part fan_in - fan_out/2 and the CLT part fan_in/2 (one width axis n; the
    # ratio p/m is a constant and does not enter the exponent)
    n = Mono.of(n=1)
    coherent, clt = TRANSPOSE_REUSE_ACTION.exponent(sigma=Mono(), fan_in=n, fan_out=n, dx=Mono(), factor=Mono())
    assert coherent == Mono.of(n=1) + Mono.of(n=Fraction(-1, 2))
    assert clt == Mono.of(n=Fraction(1, 2))


@pytest.mark.parametrize("d_out,d_in", [(3, 2), (2, 5), (4, 4)])
def test_class_adjoint_identity_exact_general_program(d_out, d_in):
    m = 7
    g = gen(31 * d_out + d_in)
    w = torch.randn(m * d_out, m * d_in, generator=g, dtype=D)
    k = 1 / math.sqrt(m * d_in)                                  # the fused factor, used in both orientations
    x_t = torch.tanh(torch.randn(m, d_in, generator=g, dtype=D))  # forward input: a nonlinear function of earlier blocks
    forward = (k * (w @ x_t.reshape(-1))).reshape(m, d_out)       # x~ at the forward use (output side, dO channels)
    y_in = torch.sin(torch.randn(m, d_out, generator=g, dtype=D)) # transposed input of the later use
    backward = (k * (w.T @ y_in.reshape(-1))).reshape(m, d_in)    # y~ at the transposed use (input side, dI channels)
    left = (backward * x_t).sum().item()
    right = (y_in * forward).sum().item()
    assert left == pytest.approx(right, rel=1e-10, abs=1e-12)


def _gauss_expect(f) -> float:
    nodes, weights = normal_nodes(80)
    return float(np.sum(weights * f(nodes)))


def _torch_gauss_expect(f) -> float:
    return _gauss_expect(lambda x: f(torch.as_tensor(x)).numpy())


@pytest.mark.parametrize("name,act,dact", [
    ("identity", lambda x: x, lambda x: np.ones_like(x)),
    ("tanh", np.tanh, lambda x: 1 - np.tanh(x) ** 2),
    ("silu", lambda x: x / (1 + np.exp(-x)),
     lambda x: (1 + np.exp(-x) + x * np.exp(-x)) / (1 + np.exp(-x)) ** 2),
])
@pytest.mark.parametrize("d", [1, 3])
def test_class_zdot_expansion_activation(name, act, dact, d):
    m, trials = 200, 300
    g = gen(5 + d)
    avgs = []
    for _ in range(trials):
        u = torch.randn(d * m, m, generator=g, dtype=D)
        g1 = u @ torch.ones(m, dtype=D) / math.sqrt(m)
        hidden = torch.from_numpy(act(g1.numpy()))
        g2 = u.T @ hidden / math.sqrt(m)
        avgs.append(g2.mean().item())
    avgs = np.array(avgs)
    stein = d * _gauss_expect(dact)
    direct = d * _gauss_expect(lambda x: x * act(x))
    assert stein == pytest.approx(direct, rel=1e-9)               # Stein: E[xi act] = E[act']
    band = bands.mean(avgs, tests=2)                              # unbiased at every width: g1 is exactly N(0, 1)
    assert abs(avgs.mean() - stein) < band
    if name == "identity":
        # the engine's coherent coefficient k² fan_in s² dy at W = U^T (fan_in m d), k² = 1/m: exactly d at every width
        k2, fan_in, s2 = 1 / m, m * d, 1.0
        assert k2 * fan_in * s2 == pytest.approx(d, rel=1e-12)
        assert abs(avgs.mean() - d) < band


@pytest.mark.parametrize("d_out, d_in", [(3, 2), (1, 4), (5, 5)])
def test_rect_witness_attains_the_coherent_gain(d_out, d_in):
    """`block_rect_zdot_witness` (`rzSpec`): W ((m dO) x (m dI)) used transposed on 1, then forward on its output, both with
    factor kappa = 1/sqrt(m dI). The Ż term is 1 on every output coordinate, which is `propagation_zdot`'s gain bound
    kappa^2 n_in (n_in / n_out) ms(built part) with equality (the input is wholly built), at every ratio."""
    m, trials = 150, 40
    g = gen(11 * d_out + d_in)
    kappa = 1 / math.sqrt(m * d_in)
    means, built = [], []
    for _ in range(trials):
        w = torch.randn(m * d_out, m * d_in, generator=g, dtype=D)
        y = kappa * (w.T @ torch.ones(m * d_out, dtype=D))          # transposed use: input of the forward use
        z = kappa * (w @ y)                                          # forward use: fan_in m dI, fan_out m dO
        means.append(z.mean().item())
        built.append((y ** 2).mean().item())
    fan_in, fan_out = m * d_in, m * d_out
    gain = kappa ** 2 * fan_in * (fan_in / fan_out) * np.mean(built)
    # y has m dI iid N(0, dO / dI) entries per trial and mean(z) = (dI / dO) ms(y) exactly: one relative band for all three
    band = bands.second_moment_rel(trials * m * d_in, 3, tests=3)
    assert np.mean(built) == pytest.approx(d_out / d_in, rel=band)            # ms of the transposed input
    assert gain == pytest.approx(1.0, rel=band)                               # the bound's constant, exact
    assert np.mean(means) == pytest.approx(1.0, rel=band)                     # the executed Ż term is 1 (independence: 0)


@pytest.mark.parametrize("d_out, d_in", [(3, 2), (1, 4), (5, 5)])
def test_rect_transposed_use_attains_the_coherent_gain(d_out, d_in):
    """`propagation_zdot` for a TRANSPOSED use (`rect_zdot_witness_tr`): W forward on 1, then W^T on its output, both with the
    matrix's factor kappa = 1/sqrt(m dI). The transposed use has n_in = m dO, n_out = m dI and Ż term dO / dI, so its mean
    square equals kappa^2 n_in (n_in / n_out) ms(built part); dropping either factor (kappa^2 n_in = dO / dI, or
    n_in / n_out = dO / dI) changes the constant for dO != dI."""
    m, trials = 150, 120
    g = gen(23 * d_out + d_in)                                       # fixed seed
    n_in, n_out = m * d_out, m * d_in                                # of the transposed use
    kappa = 1 / math.sqrt(n_out)
    means, built = [], []
    for _ in range(trials):
        w = torch.randn(n_in, n_out, generator=g, dtype=D)
        y = kappa * (w @ torch.ones(n_out, dtype=D))                  # forward use: the input of the transposed use
        z = kappa * (w.T @ y)
        means.append(z.mean().item())
        built.append((y ** 2).mean().item())
    gain = kappa ** 2 * n_in * (n_in / n_out) * np.mean(built)
    # y has n_in iid N(0, 1) entries per trial and mean(z) = (dO / dI) ms(y) exactly: both claims reduce to ms(y) = 1
    band = bands.second_moment_rel(trials * n_in, 3, tests=2)
    assert np.mean(means) ** 2 == pytest.approx(gain, rel=band)
    assert gain == pytest.approx((d_out / d_in) ** 2, rel=band)
    if d_out != d_in:
        for dropped in (kappa ** 2 * n_in * np.mean(built), (n_in / n_out) * np.mean(built)):
            assert np.mean(means) ** 2 != pytest.approx(dropped, rel=band)          # the same band is shown to detect


@pytest.mark.parametrize("d_out, d_in", [(3, 2), (1, 4), (5, 5)])
def test_rect_mixed_input_stays_under_the_coherent_gain(d_out, d_in):
    """`propagation_zdot`'s inequality side: the input is a built part s * kappa W^T v (v = 1 on the first half of the
    output coordinates, 0 on the rest; s = 1, 3 on alternate input coordinates) plus independent noise. The Ż term
    (the coordinate means of kappa W x over the two halves, the noise contributing none) is mean(s) v, mean square
    mean(s)^2 ms(v) = 4 ms(v), strictly below the bound kappa^2 n_in (n_in / n_out) ms(built part) = mean(s^2) ms(v)
    = 5 ms(v) (Cauchy-Schwarz over the input coordinates is strict for a non-constant s)."""
    m, trials = 150, 160
    g = gen(17 * d_out + d_in)
    n_in, n_out = m * d_in, m * d_out
    kappa = 1 / math.sqrt(n_in)
    half = n_out // 2
    v = torch.zeros(n_out, dtype=D)
    v[:half] = 1
    scale = 1 + 2 * (torch.arange(n_in) % 2).to(D)
    zdot, built = [], []
    for _ in range(trials):
        w = torch.randn(n_out, n_in, generator=g, dtype=D)
        y = scale * kappa * (w.T @ v)
        x = y + torch.randn(n_in, generator=g, dtype=D)              # independent noise of mean square 1
        z = kappa * (w @ x)
        zdot.append((half * z[:half].mean().item() ** 2 + (n_out - half) * z[half:].mean().item() ** 2) / n_out)
        built.append((y ** 2).mean().item())
    ms_v = half / n_out
    bound = kappa ** 2 * n_in * (n_in / n_out) * np.mean(built)
    # y_j = s_j kappa u_j, u_j ~ N(0, half) independent: the relative variance of mean(y^2) is 2 mean(s^4) / mean(s^2)^2 / n
    kurtosis = 1 + 2 * (scale ** 4).mean().item() / (scale ** 2).mean().item() ** 2
    # its third cumulant 8 mean(s^6) / mean(s^2)^3 (chi^2_1's, per entry), as a sixth moment ratio
    sixth = 8 * (scale ** 6).mean().item() / (scale ** 2).mean().item() ** 3 + 3 * kurtosis - 2
    assert bound == pytest.approx(5 * ms_v, rel=bands.second_moment_rel(trials * n_in, kurtosis, tests=2, sixth=sixth))
    assert np.mean(zdot) == pytest.approx(4 * ms_v, rel=bands.mean_rel(np.array(zdot), 4 * ms_v, tests=2))
    assert np.mean(zdot) < 0.9 * bound


@pytest.mark.parametrize("ratio", [math.sqrt(2), 1 / math.pi])
def test_rect_ray_witness_on_inexact_sizes(ratio):
    """`block_ray_witness`: n_O = round(ratio n_I) with an irrational ratio; the mean of the transposed output over its n_I
    coordinates is EXACTLY (n_O / n_I) times the mean of act(g1) g1 over g1's n_O coordinates and tends to rho E[xi act(xi)]."""
    n_in = 1500
    n_out = round(ratio * n_in)
    g = gen(3)
    exact_gap, means = [], []
    for _ in range(30):
        u = torch.randn(n_out, n_in, generator=g, dtype=D)
        g1 = u @ torch.ones(n_in, dtype=D) / math.sqrt(n_in)
        g2 = u.T @ torch.tanh(g1) / math.sqrt(n_in)
        lhs = g2.mean().item()
        exact_gap.append(abs(lhs - n_out / n_in * (torch.tanh(g1) * g1).mean().item()))
        means.append(lhs)
    assert max(exact_gap) < 1e-10
    # the trials are iid; n_out / n_in differs from the irrational ratio by the rounding of n_out
    expected = ratio * _gauss_expect(lambda x: x * np.tanh(x))
    rel = bands.mean_rel(np.array(means), expected) + abs(n_out / n_in / ratio - 1)
    assert np.mean(means) == pytest.approx(expected, rel=rel)


# ---------------------------------------------------------------------------------------------------------------------
# per-head attention at fixed head_dim


def _one_head_samples(dh: int, tau: float, count: int, g: torch.Generator, groups: int = 1):
    """Gaussian one-group rows: S = 2 positions, `groups` query heads per key head, all vectors iid N(0, I_dh)."""
    q = torch.randn(count, groups, 2, dh, generator=g, dtype=D)
    k = torch.randn(count, 2, dh, generator=g, dtype=D)
    v = torch.randn(count, 2, dh, generator=g, dtype=D)
    scores = torch.einsum("bhpc,bkc->bhpk", q, k) * tau
    w = torch.softmax(scores[:, :, 1, :], dim=-1)[:, :, 0]            # position 1 attends to keys 0, 1 (causal: both)
    return w, v


def _difference_band(a, b, tests):
    """Half-width of mean(a) - mean(b), a and b independent samples of independent replicates (SE from the draws)."""
    diff = Mean.of(np.asarray(a)) - Mean.of(np.asarray(b))
    return bands.t(diff.df, tests) * diff.se


def _variance_ratio_reach(pool, groups: int, n: int, m: int, tests: int, replicates: int = 100000) -> tuple:
    """Two-sided null quantiles (``tests`` bands at LEVEL) of log(groups var(a) / var(b)): a holds n means of ``groups``
    iid draws, b m iid draws, all from ``pool`` (independent draws of their common law), simulated at the test's own n,
    m and law; the pool's own finite size (its tail and kurtosis error) is not carried."""
    rng = np.random.default_rng([20261125, groups, n, m])
    draws = np.concatenate([np.log(groups * rng.choice(pool, (chunk, n, groups)).mean(2).var(1, ddof=1)
                                    / rng.choice(pool, (chunk, m)).var(1, ddof=1))
                             for chunk in [replicates // 10] * 10])
    tail = (1 - LEVEL) / (2 * tests)
    return tuple(np.quantile(draws, [tail, 1 - tail]))


def _head_weights(q, k, tau):
    """Executed per-head attention weights: q, k (1, S, H, dh): causal softmax of the fixed-scale scores."""
    return causal_softmax(torch_ops.contract(q, k, 1, factor=tau))


@pytest.mark.parametrize("dh,tau", [(3, 1.5), (4, 0.7)])
def test_attention_witness_matches_limit(dh, tau):
    m = 4000
    g = gen(11)
    # deterministic orthogonal inputs x_p = sqrt(dh) e_p repeated in every block, linear factor 1/sqrt(m dh)
    x = torch.zeros(2, m, dh, dtype=D)
    for p in range(2):
        x[p, :, p] = math.sqrt(dh)
    x = x.reshape(2, m * dh)
    q, k = (torch.cat([x @ w.T for w in randn_blocks(m * dh, (m * dh,), 1024, g, D)], 1) / math.sqrt(m * dh)
            for _ in range(2))
    # per-head rows are iid N(0, 1)
    rows = torch.cat([q.reshape(2, m, dh), k.reshape(2, m, dh)], 0).reshape(-1)
    lo, hi = bands.variance_ratio(rows.numel(), tests=3)
    assert abs(rows.mean().item()) < bands.gaussian_mean(rows.numel(), 1.0, tests=3)
    assert lo < rows.var().item() < hi
    pw = _head_weights(q.reshape(1, 2, m, dh), k.reshape(1, 2, m, dh), tau)   # (1, S, S, m)
    stat = (pw[0, 1, 0, :] - 0.5) ** 2
    # the limit: one-head Gaussian expectation (Monte Carlo)
    w_mc, _ = _one_head_samples(dh, tau, 400000, gen(12))
    mc = (w_mc[:, 0] - 0.5) ** 2
    limit = mc.mean().item()
    assert limit > 1e-3                                             # positive limit (attnWit_limit_pos)
    assert abs(stat.mean().item() - limit) < _difference_band(stat, mc, tests=3)
    # tau = 0: all weights are exactly uniform, the statistic and its limit vanish (so tau != 0 is needed)
    pw0 = _head_weights(q.reshape(1, 2, m, dh), k.reshape(1, 2, m, dh), 0.0)
    assert float(((pw0[0, 1, 0, :] - 0.5) ** 2).max()) < 1e-30


def _random_stream_run(dh, m, tau, rho, g):
    """Executed random-stream attention layer at init: x_0 = E_0 1/sqrt(m), x_1 = rho x_0 + sqrt(1 - rho^2) E_1 1/sqrt(m)
    (embedding matrices on the constant 1: iid N(0, 1) coordinates), q_p = Q x_p / sqrt(m dh), k_p = K x_p / sqrt(m dh);
    returns the head average of (w - 1/2)^2 (w: softmax weight of position 1 on key 0) and the empirical stream Gram."""
    n = m * dh
    ones = torch.ones(m, dtype=D)
    x0 = torch.randn(n, m, generator=g, dtype=D) @ ones / math.sqrt(m)
    x1 = rho * x0 + math.sqrt(1 - rho ** 2) * (torch.randn(n, m, generator=g, dtype=D) @ ones / math.sqrt(m))
    x = torch.stack([x0, x1])                                             # (2, n)
    wq = torch.randn(n, n, generator=g, dtype=D)
    wk = torch.randn(n, n, generator=g, dtype=D)
    q = (x @ wq.T / math.sqrt(n)).reshape(2, m, dh)
    k = (x @ wk.T / math.sqrt(n)).reshape(2, m, dh)
    s = torch.einsum("mc,kmc->mk", q[1], k) * tau
    w = torch.softmax(s, dim=-1)[:, 0]
    return ((w - 0.5) ** 2), (x @ x.T / n)


def _random_stream_limit(dh, tau, rho, count, g):
    """The Gaussian limit: rows (q_0, q_1) and (k_0, k_1) are L zeta with the Cholesky factor of the kernel."""
    c10, c11 = rho, math.sqrt(1 - rho ** 2)
    zq = torch.randn(count, 2, dh, generator=g, dtype=D)
    zk = torch.randn(count, 2, dh, generator=g, dtype=D)
    q1 = c10 * zq[:, 0] + c11 * zq[:, 1]
    k0, k1 = zk[:, 0], c10 * zk[:, 0] + c11 * zk[:, 1]
    s = torch.stack([(q1 * k0).sum(-1), (q1 * k1).sum(-1)], dim=-1) * tau
    w = torch.softmax(s, dim=-1)[:, 0]
    return ((w - 0.5) ** 2)


@pytest.mark.parametrize("rho", [0.0, 0.8])
def test_random_stream_matches_limit(rho):
    dh, m, tau = 3, 400, 1.5
    g = gen(70 + int(10 * rho))
    runs = [_random_stream_run(dh, m, tau, rho, g) for _ in range(12)]
    gram = torch.stack([r[1] for r in runs]).mean(0)
    # the Gram averages n iid products per run: Var(x0 x1) = 1 + rho^2 and Var(x0^2) = 2 (x0, x1 jointly N, corr rho)
    entries = len(runs) * m * dh
    tests = 4 if rho == 0.0 else 3
    assert gram[0, 1].item() == pytest.approx(rho, abs=bands.gaussian_mean(entries, math.sqrt(1 + rho ** 2), tests))
    assert gram[0, 0].item() == pytest.approx(1.0, abs=bands.gaussian_mean(entries, math.sqrt(2), tests))
    lim = _random_stream_limit(dh, tau, rho, 600000, gen(71))
    # one run has m heads, but the runs share nothing: the 12 averages are independent
    avgs = torch.stack([r[0].mean() for r in runs])
    assert abs(avgs.mean().item() - lim.mean().item()) < _difference_band(avgs, lim, tests)
    if rho == 0.0:
        # the deterministic orthogonal stream (attnWit) has the same limit
        w_mc, _ = _one_head_samples(dh, tau, 600000, gen(72))
        det = ((w_mc[:, 0] - 0.5) ** 2)
        assert abs(det.mean().item() - lim.mean().item()) < _difference_band(det, lim, tests)
    else:
        lim0 = _random_stream_limit(dh, tau, 0.0, 600000, gen(73))
        assert lim.mean().item() < 0.7 * lim0.mean().item()              # the limit depends on the kernel


def _causal_heads(q, k, v, tau):
    """Executed per-head causal attention on (S, H, dh) rows: o_p = sum_(j <= p) softmax_j(tau <q_p, k_j>) v_j."""
    S = q.shape[0]
    s = torch.einsum("phc,jhc->hpj", q, k) * tau
    mask = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)
    w = torch.softmax(s.masked_fill(mask, float("-inf")), dim=-1)
    return torch.einsum("hpj,jhc->phc", w, v)


def _rg_run(xh, dh, m, tau, g, out=False):
    """The random-stream layer of `Blocks.rgSpec`: e_c = E_c 1 / sqrt(n) (iid N(0, 1)), x_p = sum_c xh_pc e_c, fresh
    W_Q, W_K, W_V (and W_O) with the fused factor 1/sqrt(n). Returns the per-head statistic cos(o_(S-1), 0) (values
    included) or, with out=True, the per-head statistic cos(y_0,0 + y_(S-1),0) of the output rows and the output Gram."""
    S, d = xh.shape
    n = m * dh
    ones = torch.ones(n, dtype=D)
    e = torch.stack([torch.randn(n, n, generator=g, dtype=D) @ ones / math.sqrt(n) for _ in range(d)])   # (d, n)
    x = xh @ e                                                                                              # (S, n)
    q, k, v = ((x @ torch.randn(n, n, generator=g, dtype=D).T / math.sqrt(n)).reshape(S, m, dh) for _ in range(3))
    o = _causal_heads(q, k, v, tau)                                                                         # (S, m, dh)
    if not out:
        return torch.cos(o[S - 1, :, 0])
    of = o.reshape(S, n)
    y = (of @ torch.randn(n, n, generator=g, dtype=D).T / math.sqrt(n)).reshape(S, m, dh)
    return torch.cos(y[0, :, 0] + y[S - 1, :, 0]), of @ of.T / n


def _rg_limit_rows(xh, dh, count, g):
    """The limit rows: per (query / key / value, channel) the rows over the positions are xh zeta, zeta iid N(0, 1)."""
    S, d = xh.shape
    z = torch.randn(3, count, dh, d, generator=g, dtype=D)
    rows = torch.einsum("pc,ahbc->ahpb", xh, z)                         # (3, count, S, dh)
    return rows[0].permute(1, 0, 2), rows[1].permute(1, 0, 2), rows[2].permute(1, 0, 2)   # (S, count, dh)


@pytest.mark.parametrize("kernel", ["singular", "general"])
def test_random_stream_general_kernel(kernel):
    """`block_random_stream_general` / `block_random_kernel`: S = 3 positions, a non-identity stream kernel (rank 2,
    singular, or full rank), a statistic of the queries, keys AND values (cos of the attention output): the head average
    of the real network matches E H(xh zeta), and differs from the identity-kernel value."""
    dh, m, tau = 3, 300, 1.2
    xh = torch.tensor([[1.0, 0.0], [0.6, 0.8], [-0.5, 0.9]], dtype=D) if kernel == "singular" else \
        torch.tensor([[1.0, 0.0, 0.0], [0.7, 0.5, 0.0], [0.2, -0.6, 0.9]], dtype=D)
    g = gen(81 if kernel == "singular" else 82)
    runs = [_rg_run(xh, dh, m, tau, g) for _ in range(10)]
    avgs = torch.stack([r.mean() for r in runs])
    count = 400000
    q, k, v = _rg_limit_rows(xh, dh, count, gen(83))
    lim = torch.cos(_causal_heads(q, k, v, tau)[2, :, 0])
    assert abs(avgs.mean().item() - lim.mean().item()) < _difference_band(avgs, lim, tests=1)
    # the limit depends on the kernel: the identity kernel gives a different value
    q0, k0, v0 = _rg_limit_rows(torch.eye(3, dtype=D), dh, count, gen(84))
    lim0 = torch.cos(_causal_heads(q0, k0, v0, tau)[2, :, 0])
    assert abs(lim.mean().item() - lim0.mean().item()) > 10 * math.sqrt((lim.var().item() + lim0.var().item()) / count)


def test_random_out_matches_limit():
    """`block_random_out`: the output rows y_p = W_O o_p of the random-stream layer (S = 3, singular kernel) are Gaussian
    with the limit output kernel K_o: E cos(y_0 + y_2) = exp(-(K_00 + K_22 + 2 K_02) / 2), K_o the limit of the empirical
    output Gram (estimated by the Gaussian limit rows)."""
    dh, m, tau = 3, 300, 1.2
    xh = torch.tensor([[1.0, 0.0], [0.6, 0.8], [-0.5, 0.9]], dtype=D)
    g = gen(85)
    runs = [_rg_run(xh, dh, m, tau, g, out=True) for _ in range(16)]
    avgs = torch.stack([r[0].mean() for r in runs])
    grams = torch.stack([r[1] for r in runs])
    gram = grams.mean(0)
    count = 400000
    q, k, v = _rg_limit_rows(xh, dh, count, gen(86))
    o = _causal_heads(q, k, v, tau)                                     # (S, count, dh)
    products = torch.einsum("pnc,qnc->npq", o, o).div(dh)               # one limit draw's K_o entries, (count, S, S)
    ko = products.mean(0)
    tests = grams[0].numel() + 1
    for p in range(len(ko)):
        for q in range(len(ko)):
            assert abs((gram - ko)[p, q]) < _difference_band(grams[:, p, q], products[:, p, q], tests)   # G_o -> K_o
    var = (ko[0, 0] + ko[2, 2] + 2 * ko[0, 2]).item()
    assert abs(avgs.mean().item() - math.exp(-var / 2)) < bands.mean(avgs.numpy(), tests)


@pytest.mark.parametrize("gsz", [2, 3, 4])
def test_gqa_shared_keys(gsz):
    dh, m, tau = 4, 250, 1.5
    n = m * gsz * dh
    g = gen(21)
    x = torch.randn(2, n, generator=g, dtype=D)                       # iid N(0, 1) stream vector of each position
    wq = torch.randn(n, n, generator=g, dtype=D)
    wk = torch.randn(n // gsz, n, generator=g, dtype=D)               # rectangular: one key head per group
    q = (x @ wq.T / math.sqrt(n)).reshape(1, 2, m * gsz, dh)
    k = (x @ wk.T / math.sqrt(n)).reshape(1, 2, m, dh)
    k = k.repeat_interleave(gsz, dim=2)                               # head j g + h reads key head j
    pw = _head_weights(q, k, tau)[0, 1, 0, :].reshape(m, gsz)         # position 1, key 0, head h of group j
    stat = ((pw[:, 0] - 0.5) ** 2) * ((pw[:, 1] - 0.5) ** 2)
    w_mc, _ = _one_head_samples(dh, tau, 600000, gen(22), groups=gsz)
    pair = ((w_mc[:, 0] - 0.5) ** 2) * ((w_mc[:, 1] - 0.5) ** 2)
    single = ((w_mc[:, 0] - 0.5) ** 2).mean().item()
    assert abs(stat.mean().item() - pair.mean().item()) < _difference_band(stat, pair, tests=1)
    # heads sharing a key head are correlated: the pair expectation differs from the independent-heads value
    sq = (w_mc[:, 0] - 0.5) ** 2
    se_diff = math.sqrt(pair.var().item() / 600000 + (2 * single) ** 2 * sq.var().item() / 600000)
    assert pair.mean().item() - single ** 2 > 10 * se_diff


# ---------------------------------------------------------------------------------------------------------------------
# MoE experts


def test_moe_expert_average():
    ds, df, m = 3, 5, 600
    n, h = m * ds, m * df
    g = gen(31)
    x = torch.randn(n, generator=g, dtype=D)                               # the token's stream vector
    router = torch.randn(m, n, generator=g, dtype=D) / math.sqrt(n)
    up = torch.randn(h, n, generator=g, dtype=D) / math.sqrt(n)
    down = torch.randn(n, h, generator=g, dtype=D) / math.sqrt(h)
    r = router @ x                                                          # one scalar logit per expert
    u = (up @ x).reshape(m, df)
    hat = torch.sigmoid(r)[:, None] * torch.tanh(u)                         # gated expert hidden (smooth gate)
    y = down @ hat.reshape(-1)                                              # dense down projection: sum over ALL experts
    stat = (hat ** 2).sum(1)                                                # per-expert statistic, pseudo-Lipschitz
    # one-expert Gaussian limit: r ~ N(0, 1), u ~ N(0, I_df) (the stream vector has ms 1)
    rr = torch.randn(500000, generator=gen(32), dtype=D)
    uu = torch.randn(500000, df, generator=gen(33), dtype=D)
    lim = ((torch.sigmoid(rr)[:, None] * torch.tanh(uu)) ** 2).sum(1)
    assert abs(stat.mean().item() - lim.mean().item()) < _difference_band(stat, lim, tests=2)
    # the down projection reads every expert: ms(y) = ms(hidden) (down iid N(0, 1/h), ms of hat = mean over experts)
    # given hat the n entries of y are iid N(0, ms(hat))
    assert (y ** 2).mean().item() == pytest.approx((hat ** 2).mean().item() * 1.0,
                                                   rel=bands.second_moment_rel(n, 3, tests=2))


# ---------------------------------------------------------------------------------------------------------------------
# the TP calculator with two dimension classes (MLP expansion 4, backprop transposes the rectangular matrices)


def _expansion_mlp():
    from tensor_engine import Graph
    g = Graph()
    d_in, d_model, d_ff, d_out = g.dim("in"), g.dim("d_model", width=1), g.dim("d_ff", width=1), g.dim("out")
    h = g.input("x", d_in)
    h = g.act(g.linear(h, d_model, "W_emb"), "relu", name="h0")
    h = g.act(g.linear(h, d_ff, "W_up"), "relu", name="h1")           # d_ff = 4 d_model: a 4n x n matrix
    h = g.act(g.linear(h, d_model, "W_down"), "relu", name="h2")      # n x 4n
    g.loss(g.linear(h, d_out, "W_out"), CROSS_ENTROPY)
    return g


@pytest.mark.parametrize("opt, lr", [("sgd", 0.5), ("adam", 0.02)])
def test_tp_limit_with_expansion_matches_finite_width(opt, lr):
    """Two growing dimensions with a fixed ratio 4: the TP limit (`GaussianMatrix(rho)` for every use of every
    rectangular matrix, forward and transposed) against finite-width training at width ratio 64."""
    from tensor_engine import ADAM, SGD, derive_for, parameterize
    from tensor_engine.tp.finite import finite_trace, rms
    from tensor_engine.tp.program import LimitModel
    optimizer = {"sgd": SGD, "adam": ADAM}[opt]
    base = {"in": 8, "d_model": 8, "d_ff": 32, "out": 8}
    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    g = _expansion_mlp()
    d = derive_for(g, optimizer)
    rules = parameterize(d, optimizer)
    eps = 1e-12
    seeds = 8
    traces = [LimitModel(g, d, rules, optimizer, base, base_lr=lr, base_eps=eps, virtual=256, sample=1024, seed=s)
              .train(tokens, targets, 2) for s in range(seeds)]
    fins = [finite_trace(g, d, rules, optimizer, base, {"width": 64.0}, tokens, targets, 2, base_lr=lr,
                         base_eps=eps, seed=s)
            for s in range(seeds)]
    keys = [("h0", 0), ("h1", 0), ("h2", 0), ("W_out", 0)]
    for key in keys:
        lim = np.array([(t.values[2][key] - t.values[0][key]).value_rms(64) ** 2 for t in traces])
        fin = np.array([rms(f["values"][2][key] - f["values"][0][key]) ** 2 for f in fins])
        # the mean squares of the independent seeds (two independent samples): their ratio is 1 when the finite model
        # follows the limit
        assert abs(fin.mean() / lim.mean() - 1) < bands.ratio(fin, lim, 1.0, tests=len(keys)), (key, fin.mean(), lim.mean())


def _mqa_run(dh, m, tau, g):
    """Executed multi-query layer (the Lean witness): dense query matrix, ONE shared key readout (dh x m dh), two positions
    with the orthogonal inputs sqrt(dh) e_p per block; returns the head average of (w - 1/2)^2 and the keys."""
    n = m * dh
    x = torch.zeros(2, m, dh, dtype=D)
    for p in range(2):
        x[p, :, p] = math.sqrt(dh)
    x = x.reshape(2, n)
    wq = torch.randn(n, n, generator=g, dtype=D)
    wk = torch.randn(dh, n, generator=g, dtype=D)
    q = (x @ wq.T / math.sqrt(n)).reshape(1, 2, m, dh)
    k = (x @ wk.T / math.sqrt(n)).reshape(1, 2, 1, dh).expand(1, 2, m, dh)       # the same keys for every head
    w = _head_weights(q, k.contiguous(), tau)[0, 1, 0, :]
    return ((w - 0.5) ** 2).mean().item(), k[0, :, 0, :]


def _mqa_conditional_limit(keys, tau, count, g):
    """E over one head's query row at fixed keys (Monte Carlo): the proved conditional limit."""
    q = torch.randn(count, 2, keys.shape[1], generator=g, dtype=D)
    s = torch.einsum("bc,kc->bk", q[:, 1], keys) * tau
    w = torch.softmax(s, dim=-1)[:, 0]
    return ((w - 0.5) ** 2).mean().item()


def test_mqa_random_limit():
    dh, m, tau = 3, 400, 1.5
    g = gen(41)
    avgs, limits = [], []
    for _ in range(40):
        avg, keys = _mqa_run(dh, m, tau, g)
        avgs.append(avg)
        limits.append(_mqa_conditional_limit(keys, tau, 200000, g))
    avgs, limits = np.array(avgs), np.array(limits)
    # (1) the executed average is the conditional limit at its own keys, at the Chebyshev scale 1/sqrt(m)
    assert np.abs(avgs - limits).max() < 0.02
    assert np.abs(avgs - limits).mean() < 0.01
    # (2) the conditional limit varies with the keys by a Theta(1) amount: there is no deterministic limit
    assert limits.std() > 0.02
    assert avgs.std() > 0.02
    # avgs = limits + a finite-width error independent of the keys: Var avgs = Var limits + Var error (no covariance;
    # the paired ratio against 1, whose contrast is the rows' 2 (limit - mean)(error - mean))
    error = avgs - limits
    spread = (limits - limits.mean()) ** 2 + (error - error.mean()) ** 2
    ratio = np.var(avgs) / spread.mean()
    assert abs(ratio - 1) < bands.ratio((avgs - avgs.mean()) ** 2, spread, 1.0), ratio
    # tau = 0: all weights exactly 1/2 whatever the keys
    avg0, _ = _mqa_run(dh, m, 0.0, g)
    assert avg0 < 1e-30


@pytest.mark.parametrize("groups", [2, 4])
def test_mqa_key_groups_random_limit(groups):
    dh, per, tau = 3, 150, 1.5
    m = groups * per
    n = m * dh
    g = gen(60 + groups)
    x = torch.zeros(2, m, dh, dtype=D)
    for p in range(2):
        x[p, :, p] = math.sqrt(dh)
    x = x.reshape(2, n)
    avgs, limits = [], []
    for _ in range(40):
        wq = torch.randn(n, n, generator=g, dtype=D)
        q = (x @ wq.T / math.sqrt(n)).reshape(1, 2, m, dh)
        keys = []
        for _grp in range(groups):
            wk = torch.randn(dh, n, generator=g, dtype=D)
            keys.append((x @ wk.T / math.sqrt(n)).reshape(2, dh))            # the key array of this group
        kfull = torch.stack([kk for kk in keys for _ in range(per)], dim=1).reshape(1, 2, m, dh)   # head (grp, i)
        w = _head_weights(q, kfull.contiguous(), tau)[0, 1, 0, :]
        avgs.append(((w - 0.5) ** 2).mean().item())
        limits.append(np.mean([_mqa_conditional_limit(kk, tau, 100000, g) for kk in keys]))
    avgs, limits = np.array(avgs), np.array(limits)
    assert np.abs(avgs - limits).max() < 0.025                               # the average of the conditional limits
    assert limits.std() > 0.01 and avgs.std() > 0.01                         # still random for a fixed number of key heads
    # avgs = limits + a finite-width error independent of the keys: Var avgs = Var limits + Var error (no covariance;
    # the paired ratio against 1, whose contrast is the rows' 2 (limit - mean)(error - mean))
    error = avgs - limits
    spread = (limits - limits.mean()) ** 2 + (error - error.mean()) ** 2
    ratio = np.var(avgs) / spread.mean()
    assert abs(ratio - 1) < bands.ratio((avgs - avgs.mean()) ** 2, spread, 1.0, tests=2), ratio
    single = np.array([_mqa_conditional_limit(torch.randn(2, dh, generator=g, dtype=D), tau, 20000, g) for _ in range(120)])
    # Var(h) / G: two independent samples' variances, their log ratio within its null quantiles drawn from 2000 further
    # independent draws of h
    pool = np.array([_mqa_conditional_limit(torch.randn(2, dh, generator=g, dtype=D), tau, 20000, g) for _ in range(2000)])
    low, high = _variance_ratio_reach(pool, groups, len(limits), len(single), tests=2)
    measured = math.log(groups * np.var(limits, ddof=1) / np.var(single, ddof=1))
    assert low < measured < high, (measured, low, high)


@pytest.mark.parametrize("opt_name, lr", [("sgd", 0.5), ("adam", 0.02)])
def test_engine_agrees_with_tp_when_heads_grow_at_fixed_head_dim(opt_name, lr):
    """The engine's exponents for a transformer layer whose head COUNT grows (head_dim fixed: the regime of
    `block_attention_heads`) against the TP limit's orders: every compared quantity agrees (no engine/limit
    disagreement; a graph input's gradient is a convention row), including the softmax weights (spread over the keys,
    O(1) score range: SPREAD_ATTENTION)."""
    from tensor_engine import ADAM, SGD, derive_for, parameterize
    from tensor_engine.tp.compare import compare
    from tests.tp_models import attention_graph
    opt = {"sgd": SGD, "adam": ADAM}[opt_name]
    base = {"vocab": 16, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 4}
    g = torch.Generator().manual_seed(5)
    tokens, targets = torch.randint(0, 16, (2, 4), generator=g), torch.randint(0, 16, (2, 4), generator=g)
    graph = attention_graph(scale_heads=True)
    d = derive_for(graph, opt)
    rows = compare(graph, d, parameterize(d, opt), opt, base, tokens, targets, 1, base_depth=None, base_lr=lr,
                   virtual=64, sample=256)
    assert len(rows) >= 60
    assert {r.kind for r in rows} <= {"agree", "convention"}
    assert all(graph.tensors[r.name].producer is None for r in rows if r.kind == "convention")   # graph inputs only
    assert all(r.verdict == "agree" for r in rows if r.kind == "agree")
    assert any(r.name == "probs" for r in rows)


def _heads_forward(x, wq, wk, wv, wo, g, dh, tau):
    """Executed forward of the Lean program `headsSpec`: x (S, n), n = m g dh; Q (n x n), K, V (n/g x n), O (n x n),
    all with the fused factor 1/sqrt(n). Returns y (S, n)."""
    n = x.shape[1]
    m = n // (g * dh)
    S = x.shape[0]
    q = (x @ wq.T / math.sqrt(n)).reshape(1, S, m * g, dh)
    k = (x @ wk.T / math.sqrt(n)).reshape(1, S, m, dh).repeat_interleave(g, dim=2)
    v = (x @ wv.T / math.sqrt(n)).reshape(1, S, m, dh).repeat_interleave(g, dim=2)
    p = causal_softmax(torch_ops.contract(q, k, 1, factor=tau))
    o = attend(p, v)                                             # (1, S, m g, dh)
    return o.reshape(S, n) @ wo.T / math.sqrt(n), (q, k, v)


@pytest.mark.parametrize("g", [1, 2])
def test_backward_program_is_the_gradient(g):
    S, dh, m, tau = 3, 3, 4, 1.3
    n = m * g * dh
    gg = gen(60 + g)
    x = torch.randn(S, n, generator=gg, dtype=D, requires_grad=True)
    wq, wo = (torch.randn(n, n, generator=gg, dtype=D) for _ in range(2))
    wk, wv = (torch.randn(n // g, n, generator=gg, dtype=D) for _ in range(2))
    y, _ = _heads_forward(x, wq, wk, wv, wo, g, dh, tau)
    (0.5 * (y ** 2).sum()).backward()                                      # autograd: the true gradient at the stream
    # the program: dy = y; do = W_O^T y / sqrt(n) (instructions 5S + p); per-head backward ops (autograd of the head
    # on its block, the executed ops of Ops/Attention.lean); W_Q^T dQ, W_K^T dK, W_V^T dV (instructions 6S.. 8S)
    xd = x.detach()
    qh = (xd @ wq.T / math.sqrt(n)).reshape(1, S, m * g, dh).requires_grad_(True)
    kh = (xd @ wk.T / math.sqrt(n)).reshape(1, S, m, dh).repeat_interleave(g, dim=2).detach().requires_grad_(True)
    vh = (xd @ wv.T / math.sqrt(n)).reshape(1, S, m, dh).repeat_interleave(g, dim=2).detach().requires_grad_(True)
    o = attend(causal_softmax(torch_ops.contract(qh, kh, 1, factor=tau)), vh)
    yd = o.reshape(S, n) @ wo.T / math.sqrt(n)
    do = yd.detach() @ wo / math.sqrt(n)                                   # W_O transposed on its own output
    dq, dk, dv = torch.autograd.grad(o, (qh, kh, vh), grad_outputs=do.reshape(1, S, m * g, dh))
    dk = dk.reshape(1, S, m, g, dh).sum(3)                                 # the g heads sharing a key head
    dv = dv.reshape(1, S, m, g, dh).sum(3)
    dx = (dq.reshape(S, n) @ wq + dk.reshape(S, n // g) @ wk + dv.reshape(S, n // g) @ wv) / math.sqrt(n)
    assert torch.allclose(dx, x.grad, rtol=1e-9, atol=1e-10)


def _backward_stat(g, dh, m, tau, gg):
    S = 2
    n = m * g * dh
    x = torch.randn(S, n, generator=gg, dtype=D)
    wq, wo = (torch.randn(n, n, generator=gg, dtype=D) for _ in range(2))
    wk, wv = (torch.randn(n // g, n, generator=gg, dtype=D) for _ in range(2))
    xr = x.clone().requires_grad_(True)
    y, _ = _heads_forward(xr, wq, wk, wv, wo, g, dh, tau)
    (0.5 * (y ** 2).sum()).backward()
    return (xr.grad ** 2).mean().item(), (y ** 2).mean().item()


def test_backward_head_average_converges():
    """Mean square of the gradient at the stream (a head average of a quadratic backward statistic) over m heads:
    its spread across draws shrinks like 1/sqrt(m) (a deterministic limit), consistent with `block_attention_backward`."""
    dh, tau = 3, 1.0
    spreads, draws = [], []
    for m in (8, 128, 512):
        vals = np.array([_backward_stat(1, dh, m, tau, gen(100 * m + i))[0] for i in range(24)])
        spreads.append(vals.std() / vals.mean())
        draws.append(vals)
    assert spreads[2] < 0.3 * spreads[0]
    assert spreads[2] < 0.15
    # two independent means of 24 draws; their O(1/m) bias difference is far below their spread
    assert draws[2].mean() == pytest.approx(draws[1].mean(), abs=math.hypot(bands.mean(draws[2]), bands.mean(draws[1])))


# ---------------------------------------------------------------------------------------------------------------------
# training at fixed head_dim: T SGD steps of one attention layer as a block program (block_train_limit)


def _executed_training(S, dh, m, tau, eta, ys, T, gen_, stream=None):
    """Dense executed network (float64, torch autograd): stream x_p (frozen, iid N(0, 1) via E_p applied to the constant 1
    unless `stream` is given), q = Q x / sqrt(n) etc. with iid N(0, 1) W_Q, W_K, W_V, W_O, per-head causal softmax of the
    scores tau q.k, y_p = W_O o_p / sqrt(n), readout f_p = <1, y_p> / n, loss sum_p (f_p - ys_p)^2 / 2, SGD with learning
    rate eta n on the parameters. Returns the stream, the initial weights and, per step t = 0..T, f_t, the effective
    q, k, v at the stream and the readout-adjoint vector u_t = W_O,t^T 1 / sqrt(n) (via autograd-free linear algebra)."""
    n = m * dh
    if stream is None:
        e = torch.randn(S, n, m, generator=gen_, dtype=D)
        x = e.sum(-1) / math.sqrt(m)
    else:
        x = stream
    w = [torch.randn(n, n, generator=gen_, dtype=D).requires_grad_(True) for _ in range(4)]   # Q, K, V, O
    w0 = [t.detach().clone() for t in w]
    r = torch.ones(n, dtype=D)
    out = []
    for t in range(T + 1):
        q = (x @ w[0].T / math.sqrt(n)).reshape(1, S, m, dh)
        k = (x @ w[1].T / math.sqrt(n)).reshape(1, S, m, dh)
        v = (x @ w[2].T / math.sqrt(n)).reshape(1, S, m, dh)
        p = causal_softmax(torch_ops.contract(q, k, 1, factor=tau))
        o = attend(p, v).reshape(S, n)
        y = o @ w[3].T / math.sqrt(n)
        f = y @ r / n
        loss = 0.5 * ((f - ys) ** 2).sum()
        u = (w[3].T @ r / math.sqrt(n)).detach()
        out.append(dict(f=f.detach().clone(), q=q.detach().clone(), k=k.detach().clone(), v=v.detach().clone(),
                        u=u, o=o.detach().clone().reshape(S, m, dh)))
        grads = torch.autograd.grad(loss, w)
        with torch.no_grad():
            for wi, gi in zip(w, grads):
                wi -= eta * n * gi
    return x, w0, out


def _program_training(x, w0, S, dh, m, tau, eta, ys, T):
    """The block program of `Blocks.trainSpec` / `Blocks.stateAt`: the initial vectors are the base rows (stream x, Q x, K x,
    V x, W_O^T r), the moments are block averages (stream Gram G, outputs f_t = <u_t, o_t,p>_n), and every step is the
    recursion of `stateAt` (the per-head backward is autograd of the head ops on the block, cotangent l_p u)."""
    n = m * dh
    q = (x @ w0[0].T / math.sqrt(n)).reshape(S, m, dh)
    k = (x @ w0[1].T / math.sqrt(n)).reshape(S, m, dh)
    v = (x @ w0[2].T / math.sqrt(n)).reshape(S, m, dh)
    u = (w0[3].T @ torch.ones(n, dtype=D) / math.sqrt(n)).reshape(m, dh)
    xb = x.reshape(S, m, dh)
    G = torch.einsum("pjc,qjc->pq", xb, xb) / n                                  # block moment: avg_j (1/dh) sum_c x_p x_q
    res = []
    for t in range(T + 1):
        qq, kk, vv = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
        pr = causal_softmax(torch_ops.contract(qq[None].transpose(1, 1), kk[None], 1, factor=tau))
        o = attend(pr, vv[None])[0]                                      # (S, m, dh)
        f = torch.einsum("jc,pjc->p", u, o) / n                                    # <u, o_p>_n
        res.append(dict(f=f.detach().clone(), q=q.clone(), k=k.clone(), v=v.clone(), u=u.clone().reshape(-1)))
        lam = f - ys
        go = lam[:, None, None] * u[None]
        gq, gk, gv = torch.autograd.grad(o, (qq, kk, vv), grad_outputs=go)
        q = q - eta * torch.einsum("pjc,pq->qjc", gq, G)
        k = k - eta * torch.einsum("pjc,pq->qjc", gk, G)
        v = v - eta * torch.einsum("pjc,pq->qjc", gv, G)
        u = u - eta * torch.einsum("p,pjc->jc", lam, o.detach())
    return res


@pytest.mark.parametrize("S,dh,m,T", [(3, 2, 5, 3), (2, 3, 4, 2)])
def test_training_program_is_executed_sgd(S, dh, m, T):
    """The block program (moment-free base rows + moment recursion) reproduces the executed dense SGD run EXACTLY at finite
    width: outputs f_t, effective q, k, v at the stream and u_t = W_O,t^T r, for every step (torch autograd SGD, learning
    rate eta n; the adjoint identity f = <u, o> and the outer-product updates are exact)."""
    g = gen(70 + S)
    tau, eta = 1.3, 0.6
    ys = torch.tensor([0.7, -0.4, 1.1][:S], dtype=D)
    x, w0, ex = _executed_training(S, dh, m, tau, eta, ys, T, g)
    pr = _program_training(x, w0, S, dh, m, tau, eta, ys, T)
    for t in range(T + 1):
        assert torch.allclose(pr[t]["f"], ex[t]["f"], rtol=1e-9, atol=1e-11), (t, pr[t]["f"], ex[t]["f"])
        assert torch.allclose(pr[t]["q"].reshape(1, S, m, dh), ex[t]["q"], rtol=1e-9, atol=1e-11)
        assert torch.allclose(pr[t]["k"].reshape(1, S, m, dh), ex[t]["k"], rtol=1e-9, atol=1e-11)
        assert torch.allclose(pr[t]["v"].reshape(1, S, m, dh), ex[t]["v"], rtol=1e-9, atol=1e-11)
        assert torch.allclose(pr[t]["u"], ex[t]["u"], rtol=1e-9, atol=1e-10)
    # training changes the attention at Theta(1): after one step the scores differ from the initial ones
    assert (pr[1]["q"] - pr[0]["q"]).abs().max() > 1e-3


def test_training_limit_numeric_and_nondegenerate():
    """The witness (deterministic orthogonal stream, G = I): the head average of the squared one-step change of the last
    position's value channel 0 equals its Gaussian-expectation limit (`Blocks.twit_step_positive`, positive for eta != 0
    and a nonzero loss gradient): finite-width average vs Monte Carlo of the limit with iid N(0, 1) rows."""
    S, dh, tau, eta = 2, 3, 1.0, 0.8
    ys = torch.tensor([0.9, -0.6], dtype=D)
    g = gen(81)
    sq = []
    for _ in range(6):
        m = 600
        n = m * dh
        x = torch.zeros(S, m, dh, dtype=D)
        for p in range(S):
            x[p, :, p] = math.sqrt(dh)
        x = x.reshape(S, n)
        xs, w0, ex = _executed_training(S, dh, m, tau, eta, ys, 1, g, stream=x)
        sq.append((ex[1]["v"][0, S - 1, :, 0] - ex[0]["v"][0, S - 1, :, 0]) ** 2)       # one value per head
    # Monte Carlo of the limit: rows iid N(0, 1); f*_p = E <u, o_p>_n = 0 for independent u
    N = 200000
    rq, rk, rv_ = (torch.randn(N, S, dh, generator=gen(5 + i), dtype=D) for i in range(3))
    ru = torch.randn(N, dh, generator=gen(9), dtype=D)
    s = torch.einsum("npc,nqc->npq", rq, rk) * tau
    mask = torch.ones(S, S, dtype=torch.bool).tril()
    pm = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1)
    ell = 0.0 - ys                                                              # f* = 0
    go = ell[None, :, None] * ru[:, None, :]
    gv = torch.einsum("npc,npq->nqc", go, pm)                                   # headDV
    lim_draws = (eta * gv[:, S - 1, 0]) ** 2
    lim = lim_draws.mean().item()
    assert lim > 1e-3
    # the heads are asymptotically independent draws of one law, the limit is a Monte Carlo of the same law
    heads = torch.cat(sq).detach().numpy()
    band = math.hypot(bands.mean(heads), bands.mean(lim_draws.detach().numpy()))
    assert heads.mean() == pytest.approx(lim, abs=band)


def test_training_witness_attention_moves():
    """`Blocks.twit_attn_positive`: on the witness (deterministic orthogonal stream), one SGD step moves the attention weight
    of the last query on key 0 by Theta(1): the finite-width head average of (w1 - w0)^2 matches the Monte Carlo of its
    limit (rows iid N(0, 1), f* = 0 so lambda = -y*), which is clearly positive; and the probe formula of
    `Blocks.twAttnStat_at` (queries 0, k_0 = v_0 = u = e_0: delta = eta tau^2 y* (S-1)/S^2) is checked on the executed ops."""
    S, dh, tau, eta = 3, 3, 1.2, 0.9
    ys = torch.tensor([0.4, -0.7, 1.1], dtype=D)
    g = gen(83)
    heads = []
    for _ in range(5):
        m = 500
        n = m * dh
        x = torch.zeros(S, m, dh, dtype=D)
        for p in range(S):
            x[p, :, p] = math.sqrt(dh)
        x = x.reshape(S, n)
        _, _, ex = _executed_training(S, dh, m, tau, eta, ys, 1, g, stream=x)

        def last_w(st):
            sc = torch.einsum("jc,kjc->jk", st["q"][0, S - 1], st["k"][0]) * tau
            return torch.softmax(sc, dim=-1)[:, 0]
        heads.append((last_w(ex[1]) - last_w(ex[0])) ** 2)                       # one value per head
    N = 100000
    rows = {nm: torch.randn(N, S, dh, generator=gen(20 + i), dtype=D) for i, nm in enumerate("qkv")}
    ru = torch.randn(N, dh, generator=gen(24), dtype=D)
    mask = torch.ones(S, S, dtype=torch.bool).tril()

    def head(q, k, v):
        sc = torch.einsum("npc,nqc->npq", q, k) * tau
        pm = torch.softmax(sc.masked_fill(~mask, float("-inf")), dim=-1)
        return torch.einsum("npq,nqc->npc", pm, v), pm
    q0, k0, v0 = (rows[c].clone().requires_grad_(True) for c in "qkv")
    o, pm0 = head(q0, k0, v0)
    go = (0.0 - ys)[None, :, None] * ru[:, None, :]
    gq, gk, gv = torch.autograd.grad(o, (q0, k0, v0), grad_outputs=go)
    q1, k1 = rows["q"] - eta * gq, rows["k"] - eta * gk                       # identity stream Gram
    w1 = torch.softmax(torch.einsum("nc,nqc->nq", q1[:, S - 1], k1) * tau, dim=-1)[:, 0]
    lim_draws = (w1 - pm0[:, S - 1, 0].detach()) ** 2
    lim = lim_draws.mean().item()
    assert lim > 1e-3
    # the heads are asymptotically independent draws of one law, the limit is a Monte Carlo of the same law
    head_values = torch.cat(heads).detach().numpy()
    band = math.hypot(bands.mean(head_values), bands.mean(lim_draws.detach().numpy()))
    assert head_values.mean() == pytest.approx(lim, abs=band)
    # the probe point of `twAttnStat_at`
    q = torch.zeros(1, S, dh, dtype=D, requires_grad=True)
    k = torch.zeros(1, S, dh, dtype=D)
    k[0, 0, 0] = 1.0
    k.requires_grad_(True)
    v = torch.zeros(1, S, dh, dtype=D)
    v[0, 0, 0] = 1.0
    v.requires_grad_(True)
    u = torch.zeros(dh, dtype=D)
    u[0] = 1.0
    o, _ = head(q, k, v)
    gq, gk, _ = torch.autograd.grad(o, (q, k, v), grad_outputs=(0.0 - ys)[None, :, None] * u[None, None, :])
    q1, k1 = q - eta * gq, k - eta * gk
    w1 = torch.softmax(torch.einsum("c,qc->q", q1[0, S - 1], k1[0]) * tau, dim=-1)[0].item()
    delta = eta * tau ** 2 * ys[S - 1].item() * (S - 1) / S ** 2
    assert w1 == pytest.approx(math.exp(delta) / (math.exp(delta) + S - 1), rel=1e-12)
    assert torch.allclose(k1, k)                                               # zero queries: the keys do not move


def _head_np(q, k, v, tau, S):
    """One head per block: q, k, v of shape (S, m, dh) -> output (S, m, dh) (executed causal softmax attention)."""
    sc = torch.einsum("pjc,qjc->jpq", q, k) * tau
    mask = torch.ones(S, S, dtype=torch.bool).tril()
    pm = torch.softmax(sc.masked_fill(~mask, float("-inf")), dim=-1)
    return torch.einsum("jpq,qjc->pjc", pm, v)


@pytest.mark.parametrize("S,dh,m", [(2, 2, 5), (3, 2, 4)])
def test_train_all_one_program_is_executed_step(S, dh, m):
    """`block_train_all_one`: one SGD step with EVERY parameter trained (embeddings E_p and readout R on the basis input,
    W_Q, W_K, W_V, W_O; learning rate eta n, torch autograd) equals the program's state formulas (`Blocks.aSt1`): the
    stream step as lambda_p A_p + sum_p'' lambda_p'' (B + C) of transposed uses on moment-free per-head vectors, the
    projections of those sources, the cross Gram G01 and u1 = u - eta sum lambda W_O^T y / sqrt(n) - eta <r, r1>_n sum
    lambda o, to 1e-9 at finite width."""
    g = gen(90 + S)
    tau, eta = 1.1, 0.7
    ys = torch.tensor([0.5, -0.8, 0.3][:S], dtype=D)
    n = m * dh
    b = torch.zeros(m, dh, dtype=D)
    b[:, 0] = math.sqrt(dh)
    b = b.reshape(n)
    E = [torch.randn(n, n, generator=g, dtype=D).requires_grad_(True) for _ in range(S)]
    R, Q, K, V, O = (torch.randn(n, n, generator=g, dtype=D).requires_grad_(True) for _ in range(5))
    params = E + [R, Q, K, V, O]
    init = [t.detach().clone() for t in params]

    def forward(E, R, Q, K, V, O):
        x = torch.stack([e @ b for e in E]) / math.sqrt(n)
        r = R @ b / math.sqrt(n)
        q, k, v = (x @ W.T / math.sqrt(n) for W in (Q, K, V))
        o = _head_np(q.reshape(S, m, dh), k.reshape(S, m, dh), v.reshape(S, m, dh), tau, S).reshape(S, n)
        y = o @ O.T / math.sqrt(n)
        f = y @ r / n
        return x, r, q, k, v, o, y, f
    x, r, q, k, v, o, y, f = forward(E, R, Q, K, V, O)
    loss = 0.5 * ((f - ys) ** 2).sum()
    grads = torch.autograd.grad(loss, params)
    with torch.no_grad():
        new = [t - eta * n * gr for t, gr in zip(params, grads)]
        E1, (R1, Q1, K1, V1, O1) = new[:S], new[S:]
        x1, r1, q1, k1, v1, _, _, _ = forward(E1, R1, Q1, K1, V1, O1)
        u1 = O1.T @ r1 / math.sqrt(n)
    # the program
    with torch.no_grad():
        Q0, K0, V0, O0 = init[S + 1:]
        lam = (f - ys).detach()
        u = (O0.T @ r.detach() / math.sqrt(n)).reshape(m, dh)
    qb, kb, vb = (t.detach().reshape(S, m, dh).clone().requires_grad_(True) for t in (q, k, v))
    ob = _head_np(qb, kb, vb, tau, S)
    hq = torch.autograd.grad(ob, qb, grad_outputs=u[None].expand(S, m, dh), retain_graph=True)[0]
    hk, hv = [], []
    for pp in range(S):
        go = torch.zeros(S, m, dh, dtype=D)
        go[pp] = u
        dk, dv = torch.autograd.grad(ob, (kb, vb), grad_outputs=go, retain_graph=True)
        hk.append(dk)
        hv.append(dv)
    with torch.no_grad():
        A = hq.reshape(S, n) @ Q0 / math.sqrt(n)                                  # W_Q^T hq_p / sqrt(n)
        B = [hk[pp].reshape(S, n) @ K0 / math.sqrt(n) for pp in range(S)]
        C = [hv[pp].reshape(S, n) @ V0 / math.sqrt(n) for pp in range(S)]

        def comb(Ap, Bp, Cp):
            return lam[:, None] * Ap + sum(lam[pp] * (Bp[pp] + Cp[pp]) for pp in range(S))
        x0 = x.detach()
        x1f = x0 - eta * comb(A, B, C)
        G01 = x0 @ x1f.T / n                                                         # G01[p', p] = <x_p', x1_p>_n
        gq = lam[:, None] * hq.reshape(S, n)
        gk = sum(lam[pp] * hk[pp].reshape(S, n) for pp in range(S))
        gv = sum(lam[pp] * hv[pp].reshape(S, n) for pp in range(S))
        outs = []
        for W, gz, z0 in ((Q0, gq, q), (K0, gk, k), (V0, gv, v)):
            proj = comb(A @ W.T / math.sqrt(n), [Bp @ W.T / math.sqrt(n) for Bp in B],
                        [Cp @ W.T / math.sqrt(n) for Cp in C])
            outs.append(z0.detach() - eta * proj - eta * G01.T @ gz)
        rr1 = (r.detach() @ r.detach()) / n - eta * (lam * f.detach()).sum()
        oty = y.detach() @ O0 / math.sqrt(n)                                       # W_O^T y_p / sqrt(n)
        u1f = u.reshape(n) - eta * (lam[:, None] * oty).sum(0) - eta * rr1 * (lam[:, None] * o.detach()).sum(0)
    assert torch.allclose(x1f, x1, rtol=1e-9, atol=1e-10)
    for out, ex in zip(outs, (q1, k1, v1)):
        assert torch.allclose(out, ex, rtol=1e-9, atol=1e-10)
    assert torch.allclose(u1f, u1, rtol=1e-9, atol=1e-10)
    assert (x1 - x0).abs().max() > 1e-3 and (u1 - u.reshape(n)).abs().max() > 1e-3   # the step moves stream and readout


# ---------------------------------------------------------------------------------------------------------------------
# audit: the engine's unit-scaling attention constants at fixed head_dim


@pytest.mark.parametrize("dh, tol", [(2, 0.07), (8, 0.03), (64, 0.01)])
def test_unit_scaling_attention_constant_at_fixed_head_dim(dh, tol):
    """`attend_moments` models the scores of a unit-scaled head as iid N(0, score_rms^2) over the keys (it does NOT
    assume uniform attention: the weights are the softmax of O(1) scores). At fixed head_dim the true scores are
    s_k = q.k_k / sqrt(dh), iid over keys only given q (a scale mixture, excess kurtosis 6/dh): the constants E sum_k p_k^2
    differ from the engine's by a relative error that is O(1/dh) (here <= 5% at dh = 2, < 1% at dh = 64), so they are
    consistent with the block limit's Gaussian-bilinear weights up to that approximation, and exact as dh -> infinity."""
    rng = np.random.default_rng(1)
    for keys in (2, 4):
        N = 150000
        q = rng.standard_normal((N, dh))
        energy = np.empty(N)
        for start in range(0, N, 8192):
            stop = min(start + 8192, N)
            k = rng.standard_normal((stop - start, keys, dh))
            s = np.einsum("nd,nkd->nk", q[start:stop], k) / math.sqrt(dh)
            del k
            p = np.exp(s - s.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            energy[start:stop] = (p ** 2).sum(1)
        true = energy.mean()
        eng = mean_sum_p2(keys, 1.0, samples=150000)
        assert abs(true / eng - 1) < tol, (dh, keys, true, eng)


# ---------------------------------------------------------------------------------------------------------------------
# MoE: gate normalised by a moment (growing number of experts) and softmax gates over a fixed group of N experts per block


def _moe_executed(ds, df, m, gen_, gate, act):
    """Executed MoE layer of `Blocks.moeSpec`: stream x (iid N(0, 1)), router logit r_j (one per expert block), hidden
    u_(j, c), y = W_down (gate(r) act(u)) with the fused factors 1/sqrt(fan-in); returns r (m,), u (m, df), y (m, ds)."""
    n = m * ds
    x = torch.randn(n, m, generator=gen_, dtype=D).sum(-1) / math.sqrt(m)
    router = torch.randn(m, n, generator=gen_, dtype=D)
    up = torch.randn(m * df, n, generator=gen_, dtype=D)
    down = torch.randn(n, m * df, generator=gen_, dtype=D)
    r = router @ x / math.sqrt(n)
    u = (up @ x / math.sqrt(n)).reshape(m, df)
    h = gate(r)[:, None] * act(u)
    y = (down @ h.reshape(-1) / math.sqrt(m * df)).reshape(m, ds)
    return r, u, y


def test_moe_normalised_gate_energy():
    """Gates normalised by their mean (sigmoid gates divided by their sum, a moment): the head average of the normalised output
    energy (y_c / M)^2 tends to A* / M*^2 (`Blocks.moe_norm_energy`), with A* = E[gate(r)^2] E[act(u)^2] and M* = E gate(r)
    for iid N(0, 1) r, u (the limit row of the unit-variance stream)."""
    ds, df = 2, 3
    gate, act = torch.sigmoid, torch.tanh
    vals = []
    for s in range(12):
        r, u, y = _moe_executed(ds, df, 1500, gen(90 + s), gate, act)
        vals.append(((y[:, 0] ** 2).mean() / gate(r).mean() ** 2).item())
    # the limit by quadrature: exact, so the band is the seeds' spread alone
    lim = (_torch_gauss_expect(lambda x: gate(x) ** 2) * _torch_gauss_expect(lambda x: act(x) ** 2)
           / _torch_gauss_expect(gate) ** 2)
    assert np.mean(vals) == pytest.approx(lim, abs=bands.mean(np.array(vals)))
    assert np.std(vals) / np.mean(vals) < 0.2


def test_moe_group_softmax_gate_average():
    """Softmax gates over a fixed number N of experts per block (`Blocks.moeGroupSpec`): the executed average over m groups of
    a per-group statistic equals the one-group Gaussian expectation (here E sum_e softmax_e(r)^2 over iid N(0, 1) logits)."""
    N, ds, m = 3, 2, 4000
    n = m * ds
    g = gen(95)
    x = torch.randn(n, m, generator=g, dtype=D).sum(-1) / math.sqrt(m)
    r = (torch.cat([w @ x for w in randn_blocks(m * N, (n,), 1024, g, D)]) / math.sqrt(n)).reshape(m, N)
    stat = (torch.softmax(r, dim=-1) ** 2).sum(-1)
    z = torch.randn(300000, N, generator=gen(96), dtype=D)
    lim = (torch.softmax(z, dim=-1) ** 2).sum(-1)
    assert abs(stat.mean().item() - lim.mean().item()) < _difference_band(stat, lim, tests=1)


# ---------------------------------------------------------------------------------------------------------------------
# Round 4: top-k routing (piecewise block nonlinearities), a router shared over a fixed number of experts, and the
# growing-expert witness


def _topk_groups(ds, df, N, k, m, gen_, *, project_down=True):
    """Executed `Blocks.moeTopSpec` groups: stream x (iid N(0, 1)), router logits r (m, N), hidden u (m, N, df); the gated
    hidden of the selected experts through the shipped `torch_ops.route` (softmax scores normalised over the selected
    set = softmax over the selected logits) and, when requested, the output y = W_down ĝ (m, ds)."""
    n = m * ds
    x = torch.randn(n, m, generator=gen_, dtype=D).sum(-1) / math.sqrt(m)
    r = (torch.cat([w @ x for w in randn_blocks(m * N, (n,), 1024, gen_, D)]) / math.sqrt(n)).reshape(m, N)
    u = (torch.cat([w @ x for w in randn_blocks(m * N * df, (n,), 1024, gen_, D)]) / math.sqrt(n)).reshape(m, N, df)
    sel = torch.zeros(m, N, dtype=D).scatter(1, r.topk(k, dim=-1).indices, 1.0)
    gate = sel * torch.softmax(r, -1) / (sel * torch.softmax(r, -1)).sum(-1, keepdim=True)
    ghat = gate[:, :, None] * torch.tanh(u)
    routed = torch_ops.route(torch.softmax(r, -1), torch.tanh(u), k)       # sum over the selected experts, (m, df)
    assert torch.allclose(routed, ghat.sum(1), atol=1e-12)
    if not project_down:
        return sel, ghat, None
    h = ghat.reshape(-1)
    y = torch.cat([w @ h for w in randn_blocks(n, (m * N * df,), 1024, gen_, D)]) / math.sqrt(m * N * df)
    y = y.reshape(m, ds)
    return sel, ghat, y


def test_moe_topk_selection_frequency():
    """`block_moe_topk`, `block_moe_topk_witness`: the executed fraction of groups selecting expert 0 tends to the limit
    probability (k/N by exchangeability; Lean proves only that it is strictly between 0 and 1), the dense mixture (k = N)
    gives 1, and per-group statistics of the routed layer (the routed output energy, the output energy y_0²) match the
    one-group Gaussian expectation with iid N(0, 1) logits and pre-activations (the limit row of `bell_router`)."""
    ds, df, N, k, m = 2, 2, 4, 2, 3000
    sel, ghat, _ = _topk_groups(ds, df, N, k, m, gen(201))
    freq = sel[:, 0].mean().item()
    assert abs(freq - k / N) < bands.proportion(m, k / N, tests=3)
    assert 0 < freq < 1
    sel_dense, _, _ = _topk_groups(ds, df, N, N, 200, gen(202), project_down=False)
    assert sel_dense[:, 0].mean().item() == 1.0
    # Gaussian one-group limit
    z = torch.randn(400000, N, generator=gen(203), dtype=D)
    w = torch.randn(400000, N, df, generator=gen(204), dtype=D)
    zsel = torch.zeros_like(z).scatter(1, z.topk(k, dim=-1).indices, 1.0)
    zgate = zsel * torch.softmax(z, -1) / (zsel * torch.softmax(z, -1)).sum(-1, keepdim=True)
    lim_routed = ((zgate[:, :, None] * torch.tanh(w)).sum(1)[:, 0] ** 2)
    stat = ghat.sum(1)[:, 0] ** 2
    assert abs(stat.mean().item() - lim_routed.mean().item()) < _difference_band(stat, lim_routed, tests=3)
    # output energy: E y_0^2 -> E[sum_e gate_e^2] E[tanh(u)^2] / N
    lim_y = (zgate ** 2).sum(-1).mean().item() * (torch.tanh(w) ** 2).mean().item() / N
    ys = [(_topk_groups(ds, df, N, k, 1500, gen(210 + s))[2][:, 0] ** 2).mean().item() for s in range(10)]
    # the seeds' spread (the groups of one run share ms of the hidden vector), and the limit's two independent means
    gate, hidden = (zgate ** 2).sum(-1).numpy(), (torch.tanh(w) ** 2).reshape(-1).numpy()
    lim_rel = math.hypot(bands.mean_rel(gate, gate.mean(), tests=3), bands.mean_rel(hidden, hidden.mean(), tests=3))
    assert np.mean(ys) == pytest.approx(lim_y, abs=math.hypot(bands.mean(np.array(ys), tests=3), lim_y * lim_rel))


def _sr_stat(R, x, k, e0=0):
    """`Blocks.srStat`: expert e0 among the top k of the logits R x / sqrt(d), with a positive logit."""
    r = x @ R.T / math.sqrt(R.shape[1])
    sel = torch.zeros_like(r).scatter(1, r.topk(k, dim=-1).indices, 1.0)
    return sel[:, e0] * (r[:, e0] > 0).to(r.dtype)


def test_moe_shared_router_random_limit():
    """`block_moe_shared_router`: one router R (N x d) shared by m tokens with iid N(0, I_d) features. The token average of
    the routing statistic equals the conditional mean at the REALISED router (within the Chebyshev rate), and varies
    across router draws by a Theta(1) amount that does not shrink with m (no deterministic limit); at the routers R*, R**
    of the proof the conditional means are 1/2 and 0."""
    N, d, k, m = 3, 4, 1, 20000
    avgs, conds = [], []
    for s in range(12):
        R = torch.randn(N, d, generator=gen(300 + s), dtype=D)
        x = torch.randn(m, d, generator=gen(400 + s), dtype=D)
        xs = torch.randn(200000, d, generator=gen(500 + s), dtype=D)
        avgs.append(_sr_stat(R, x, k).mean().item())
        conds.append(_sr_stat(R, xs, k).mean().item())
    assert max(abs(a - c) for a, c in zip(avgs, conds)) < 5 / math.sqrt(m)
    assert np.std(conds) > 0.03
    xs = torch.randn(200000, d, generator=gen(600), dtype=D)
    e0 = torch.zeros(d, dtype=D)
    e0[0] = 1.0
    r_star = torch.stack([e0, -e0, -e0])
    r_star2 = torch.stack([e0, 2 * e0, 2 * e0])
    assert _sr_stat(r_star, xs, k).mean().item() == pytest.approx(0.5, abs=bands.proportion(len(xs), 0.5))
    assert _sr_stat(r_star2, xs, k).mean().item() == 0.0


def test_moe_expert_energy_positive():
    """`block_moe_expert_witness`: m experts of fixed size (`Blocks.moeSpec`), smooth gate and activation not identically
    zero: the executed output energy y_0^2 tends to E[gate(z)^2] E[act(w)^2] > 0 (iid N(0, 1) z, w)."""
    ds, df = 2, 3
    gate, act = torch.sigmoid, torch.tanh
    vals = [(_moe_executed(ds, df, 2000, gen(700 + s), gate, act)[2][:, 0] ** 2).mean().item() for s in range(10)]
    # the limit by quadrature: exact, so the band is the seeds' spread alone
    lim = _torch_gauss_expect(lambda x: gate(x) ** 2) * _torch_gauss_expect(lambda x: act(x) ** 2)
    assert lim > 0.05
    assert np.mean(vals) == pytest.approx(lim, abs=bands.mean(np.array(vals)))


# ---------------------------------------------------------------------------------------------------------------------
# Round 4: one SGD step of the top-k MoE layer


def _topk_gate(r, k):
    """Softmax over the top-k logits (0 elsewhere), the selection held fixed (torch's autograd through topk)."""
    sel = torch.zeros_like(r).scatter(-1, r.detach().topk(k, dim=-1).indices, 1.0)
    w = sel * torch.exp(r - r.detach().max(-1, keepdim=True).values)
    return w / w.sum(-1, keepdim=True)


def _moe_train_run(ds, df, N, k, m, eta, ystar, g):
    """`Blocks.mtSpec` executed with torch autograd: frozen stream x = W_0 1/sqrt(m), router R, W_up, W_down, readout
    f = mean(y), loss (f - y*)^2/2, one SGD step with lr eta n on R, W_up, W_down. Returns step-0 and step-1 quantities."""
    n, nh = m * ds, m * N * df
    x = torch.randn(n, m, generator=g, dtype=D).sum(-1) / math.sqrt(m)
    R = torch.randn(m * N, n, generator=g, dtype=D).requires_grad_()
    U = torch.randn(nh, n, generator=g, dtype=D).requires_grad_()
    W = torch.randn(n, nh, generator=g, dtype=D).requires_grad_()

    def forward(R, U, W):
        r = (R @ x / math.sqrt(n)).reshape(m, N)
        u = (U @ x / math.sqrt(n)).reshape(m, N, df)
        gate = _topk_gate(r, k)
        ghat = gate[:, :, None] * torch.tanh(u)
        y = W @ ghat.reshape(-1) / math.sqrt(nh)
        return r, u, gate, y.mean()

    r0, u0, g0, f0 = forward(R, U, W)
    ((f0 - ystar) ** 2 / 2).backward()
    with torch.no_grad():
        a0 = (W.sum(0) / math.sqrt(nh)).reshape(m, N, df)
        R1, U1, W1 = (P - eta * n * P.grad for P in (R, U, W))
        r1, u1, _, f1 = forward(R1, U1, W1)
        a1 = (W1.sum(0) / math.sqrt(nh)).reshape(m, N, df)
    return x.reshape(m, ds), r0.detach(), u0.detach(), g0.detach(), a0, f0.item(), r1, u1, a1, f1.item()


def _step_maps(cx, f0, r0, u0, a0, k, ds, df, N, eta, ystar):
    """The block-local step maps of `MoeTrain.lean`: r1v, u1v, a1v and the block contribution to f1 (f1v)."""
    g0 = _topk_gate(r0, k)
    sel = (g0 > 0).to(D)
    w = (a0 * torch.tanh(u0)).sum(-1)                                          # w_e = sum_c a act(u0)
    jac = sel[:, :, None] * sel[:, None, :] * g0[:, :, None] * (torch.eye(N, dtype=D) - g0[:, None, :])   # [e', e]
    dF = eta * (f0 - ystar) * cx
    r1 = r0 - dF * torch.einsum("jpe,jp->je", jac, w)
    u1 = u0 - dF * a0 * g0[:, :, None] * (1 - torch.tanh(u0) ** 2)
    a1 = a0 - eta * (f0 - ystar) * (ds / (N * df)) * g0[:, :, None] * torch.tanh(u0)
    g1 = _topk_gate(r1, k)
    f1v = (a1 * g1[:, :, None] * torch.tanh(u1)).sum((1, 2)) / ds
    return r1, u1, a1, f1v


def test_moe_train_exec_matches_torch():
    """`block_moe_train_exec` (`Blocks.mt_exec_r1`, `mt_exec_u1`, `mt_exec_a1`, `mt_exec_f1`) and `block_moe_train_grad`:
    one torch-autograd SGD step of the top-k MoE layer (selection held fixed by topk, as `Blocks.mxGrad`) gives step-1
    logits, pre-activations, readout adjoint and output EQUAL to the block-local maps at (c_x, f0) and the step-0 rows,
    at every width."""
    ds, df, N, k, eta, ystar = 2, 3, 4, 2, 0.7, 1.3
    for m in (1, 5, 40):
        x, r0, u0, g0, a0, f0, r1, u1, a1, f1 = _moe_train_run(ds, df, N, k, m, eta, ystar, gen(800 + m))
        cx = (x ** 2).mean().item()
        assert f0 == pytest.approx(((a0 * g0[:, :, None] * torch.tanh(u0)).sum((1, 2)) / ds).mean().item(), abs=1e-12)
        r1m, u1m, a1m, f1v = _step_maps(cx, f0, r0, u0, a0, k, ds, df, N, eta, ystar)
        assert torch.allclose(r1, r1m, atol=1e-10)
        assert torch.allclose(u1, u1m, atol=1e-10)
        assert torch.allclose(a1, a1m, atol=1e-10)
        assert f1 == pytest.approx(f1v.mean().item(), abs=1e-10)
        assert (r1 - r0).abs().max().item() > 1e-3                           # the router moved


def test_moe_train_step_limit():
    """`block_moe_train_step` / `block_moe_train_exec`: the executed step-1 output converges to E f1v(mu*, blockZ) with the
    limit moments mu* = (c_x, f0) = (1, 0) and one group's limit row: x, r0, u0 iid N(0, 1), a iid N(0, ds/(N df)), all
    independent; the trained router's selection frequency of expert 0 converges to its limit (k/N by exchangeability)."""
    ds, df, N, k, eta, ystar, m = 1, 2, 4, 2, 0.8, 1.5, 700
    f1s, freqs = [], []
    for s in range(48):
        _, r0, _, _, _, _, r1, _, _, f1 = _moe_train_run(ds, df, N, k, m, eta, ystar, gen(900 + s))
        f1s.append(f1)
        sel1 = torch.zeros_like(r1).scatter(-1, r1.topk(k, dim=-1).indices, 1.0)
        freqs.append(sel1[:, 0].mean().item())
    S = 400000
    r0 = torch.randn(S, N, generator=gen(950), dtype=D)
    u0 = torch.randn(S, N, df, generator=gen(951), dtype=D)
    a0 = torch.randn(S, N, df, generator=gen(952), dtype=D) * math.sqrt(ds / (N * df))
    r1, _, _, f1v = _step_maps(1.0, 0.0, r0, u0, a0, k, ds, df, N, eta, ystar)
    lim = f1v.mean().item()
    assert abs(lim) > 0.05                                                     # the step moved the output
    # the runs' spread carries the O(1/sqrt(m)) fluctuation of their moments, which the limit rows' spread alone lacks
    assert abs(np.mean(f1s) - lim) < math.hypot(bands.mean(np.array(f1s), tests=2), bands.mean(f1v.numpy(), tests=2))
    assert abs(np.mean(freqs) - k / N) < bands.mean(np.array(freqs), tests=2)
