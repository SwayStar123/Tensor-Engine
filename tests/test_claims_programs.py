"""Area Programs: the Tensor Programs master theorem for NETSOR programs with matrix REUSE (no transposes),
tensor_engine/claims/programs.py.

No engine rule computes from these claims (no exponent reading), so there is no rule-routing test. The tests check
the proved statements numerically, float64 on CPU, with the executed op (`torch_ops.linear`, factor sigma/sqrt(n)),
on a program that reuses matrices in both ways the theorem allows:
    g0 = W0 1, g1 = W1 1                              (initial Gaussian vectors, phi = constant)
    g2 = W2 tanh(g0), g3 = W2 tanh(rho g0 + s g1)     (one matrix on two correlated inputs: the cross-input kernel)
    g4 = W3 relu(g2), g5 = W3 relu(g3)               (the next layer on both inputs)
    g6 = W2 tanh(g2 + g0)                             (W2 again, on an input that depends on W2's own output)
  * `netsor_resample_law` (exact at every width): at width n = 6 the executed program and the resampled program
    (iid N(0, 1) array e, g^t = sum_s L_ts e^s + L_tt e^t with L = `cholRec` of the inputs' empirical Gram
    matrix, a Python transcription of the Lean definitions) have the same law: Monte Carlo means of several
    statistics agree within sampling error;
  * `netsor_reuse_master_theorem`: (1/n) sum_i psi(g_i) approaches its limit, with the error shrinking like
    n^-1/2 over widths 256..4096; the limit is E psi(L* xi) with L* the Cholesky factor (`cholRec`) of the limit
    Gram matrix;
  * `netsor_reuse_limit_kernel`: L* L*^T is Yang's kernel Sigma_ab = [mat a = mat b] E x_a x_b (computed by
    Gauss-Hermite quadrature), and for an MLP at init on two inputs the empirical cross-input Gram matrix of every
    layer approaches the 2 x 2 kernel recursion (arc-cosine kernel for relu);
  * transposes (class FwdThenBwd: backprop through a 2-layer MLP at init, `torch_ops.linear(..., transpose=True)`):
    `netsor_transpose_resample_law` (exact finite-n resampling with the Ż term; the gradient-independence
    resampling is rejected) and `netsor_transpose_master_theorem` (convergence to the nonlinear limit; GIA holds
    with a fresh readout, fails with loss ½‖h‖², where the Ż coefficient equals sigma of the backward use);
  * general NETSOR⊤ (a training-step program: W1 forward, transposed, forward again; W0 forward, transposed,
    forward on its own transposed output): `netsor_general_resample_law` (exact finite-n resampling; dropping the
    finite-n Ż term is rejected) and `netsor_general_master_theorem` (convergence to the limit row map; agreement
    with the stage-3 limit on the FwdThenBwd prefix, `netsor_general_special_cases`); the limit pivots are positive
    in these programs, also for a matrix used forward twice, then transposed, then forward again (a later-use pivot);
  * degenerate programs (round 3: no nondegeneracy hypothesis; `netsor_general_master_theorem`,
    `netsor_rank_stability`): an input repeated, x and -x, and a zero input through a matrix used again (forward and
    transposed): averages approach the limit row map read with zero pivots (0⁻¹ = 0), and the zero-pivot inputs are
    exact linear combinations at finite width (empirical pivot 0); a moment that vanishes in the limit (outside
    `RankStableG`): with mean-square stable inputs (`netsor_moment_master_stable`) the limit holds (checked), and
    the limit formula still holds numerically for a program outside both proved classes;
  * NETSOR⊤+ (scalar moments as coefficients; `netsor_moment_master_theorem`, `netsor_mlp_sgd_step_limit`): the
    program of one μP SGD step of an MLP with an n x n hidden matrix equals torch autograd's step at finite width,
    and its moments (output before and after the step, ⟨x, x̄'⟩_n) and G-var averages (feature changes) approach the
    Monte Carlo limit row map with moments, errors shrinking like n^-1/2; the Ż coefficients equal
    E[∂res_k/∂ξ_t] (Stein form, `netsor_moment_zdot_stein`), also after two correlated uses, and match Yang's form.
"""
import math

import numpy as np
import torch

from tensor_engine import torch_ops
from tensor_engine.claims import (NETSOR_FIRST_USE_PIVOT, NETSOR_GENERAL_MASTER_THEOREM, NETSOR_GENERAL_RESAMPLE_LAW,
                                  NETSOR_MLP_SGD_STEP_EXECUTED, NETSOR_MLP_SGD_STEP_LIMIT, NETSOR_MLP_TANH_LOGISTIC,
                                  NETSOR_MOMENT_MASTER_THEOREM, NETSOR_MOMENT_ZDOT_STEIN, NETSOR_LATER_USE_PIVOT,
                                  NETSOR_MLP_T_STEPS, NETSOR_MLP_T_STEPS_EXECUTED, NETSOR_YANG_ZDOT,
                                  NETSOR_ZDOT_IDENTIFICATION,
                                  NETSOR_GENERAL_SPECIAL_CASES, NETSOR_HYPOTHESES_SATISFIABLE, NETSOR_RESAMPLE_LAW, NETSOR_REUSE_LIMIT_KERNEL,
                                  NETSOR_REUSE_MASTER_THEOREM, NETSOR_TRANSPOSE_MASTER_THEOREM, NETSOR_RANK_STABILITY,
                                  NETSOR_MOMENT_MASTER_STABLE, NETSOR_MLP_SGD_STEP_LIMIT_FREE, NETSOR_MLP_T_STEPS_FREE,
                                  NETSOR_MLP_T_STEPS_EXECUTED_FREE,
                                  NETSOR_TRANSPOSE_RESAMPLE_LAW)

from . import bands
from .cached import cache
from .quadrature import normal_nodes
from .tp_helpers import _chol_rec_c, _cls_g, _limit_m, _limit_m_xi, _moment, _opp_g, _tsteps_layout

D = torch.float64
RHO = 0.6
S = math.sqrt(1 - RHO ** 2)
SIG = (1.0, 1.0, 1.3, 1.3, 1.2, 1.2, 1.3)
MAT = (0, 1, 2, 2, 3, 3, 2)


def _inputs(g, k, n):
    """x^k = phi_k(g^0, ..., g^(k-1)) (unscaled), for the program above."""
    tanh = lambda v: torch_ops.act(v, "tanh")
    relu = lambda v: torch_ops.act(v, "relu")
    return [lambda: torch.ones(n, dtype=D),
            lambda: torch.ones(n, dtype=D),
            lambda: tanh(g[0]),
            lambda: tanh(RHO * g[0] + S * g[1]),
            lambda: relu(g[2]),
            lambda: relu(g[3]),
            lambda: tanh(g[2] + g[0])][k]()


def _run_with_reuse(n, gen, mat, sig, inputs, tr=None):
    """Execute a program whose matrix indices are in first-use order, keeping each matrix through its last use."""
    last_use = {m: k for k, m in enumerate(mat)}
    w = {}
    g = []
    for k, m in enumerate(mat):
        if m not in w:
            w[m] = torch.randn(n, n, generator=gen, dtype=D)
        g.append(torch_ops.linear(inputs(g, k, n), w[m], 1, 1, factor=sig[k] / math.sqrt(n),
                                  transpose=tr[k] if tr is not None else False))
        if last_use[m] == k:
            del w[m]
    return g


def _run(n, gen):
    """The executed program (`Programs.gvarsR`): g^k = linear(x^k, W_(mat k), factor sigma_k / sqrt n)."""
    return _run_with_reuse(n, gen, MAT, SIG, _inputs)


def _chol_rec(gram, k, s, memo):
    """`Programs.cholRec` (division by 0 read as 0), transcribed."""
    key = (k, s)
    if key in memo:
        return memo[key]
    if s < k:
        if MAT[s] == MAT[k]:
            acc = sum(_chol_rec(gram, s, t, memo) * _chol_rec(gram, k, t, memo) for t in range(s) if MAT[t] == MAT[k])
            piv = _chol_rec(gram, s, s, memo)
            val = (gram[k][s] - acc) / piv if piv != 0 else 0.0
        else:
            val = 0.0
    elif s == k:
        acc = sum(_chol_rec(gram, k, t, memo) ** 2 for t in range(k) if MAT[t] == MAT[k])
        val = math.sqrt(max(gram[k][k] - acc, 0.0))
    else:
        val = 0.0
    memo[key] = val
    return val


def _run_resampled(n, gen):
    """The resampled program (`Programs.resG`): g^k = sum_(t<=k) L_kt e^t, L = cholRec of the empirical Gram matrix
    (1/n) <x~^a, x~^b> of the sigma-scaled inputs, recomputed at each stage from the G-vars so far."""
    e = torch.randn(len(MAT), n, generator=gen, dtype=D)
    g = []
    for k in range(len(MAT)):
        xs = [SIG[a] * _inputs(g, a, n) for a in range(k + 1)]
        gram = [[float(xs[a] @ xs[b]) / n for b in range(k + 1)] for a in range(k + 1)]
        memo = {}
        g.append(sum(_chol_rec(gram, k, t, memo) * e[t] for t in range(k + 1)))
    return g


def _stats(g):
    relu = lambda v: torch_ops.act(v, "relu")
    return [float((g[2] * g[3]).mean()), float((g[3] * g[6]).mean()), float((g[6] ** 2).mean()),
            float((relu(g[5]) * g[4]).mean()), float(g[6][0] * g[2][1]), float(g[3][0] ** 2 * g[6][0]),
            float((relu(g[2]) * relu(g[6])).mean())]


def test_claims_have_no_exponent_reading():
    for claim in (NETSOR_RESAMPLE_LAW, NETSOR_REUSE_MASTER_THEOREM, NETSOR_REUSE_LIMIT_KERNEL,
                  NETSOR_TRANSPOSE_RESAMPLE_LAW, NETSOR_TRANSPOSE_MASTER_THEOREM):
        assert claim.terms == () and claim.lean_scaling is None and claim.constants == ()
    assert "NonDegenerate" not in NETSOR_REUSE_MASTER_THEOREM.lean_identity          # round 3: no hypothesis
    assert "NonDegenerate" not in NETSOR_REUSE_LIMIT_KERNEL.lean_identity
    assert "NonDegenerate" not in NETSOR_TRANSPOSE_MASTER_THEOREM.lean_identity
    assert "Measurable (φ k)" in NETSOR_RESAMPLE_LAW.lean_identity


def test_resample_law_finite_width():
    """netsor_resample_law at n = 6 and at n = 2 (W2 is used three times, more than n: the third input lies in
    the span of the first two, its Gram-Schmidt residual is 0 and the 0/0 := 0 convention is exercised): the
    executed and the resampled program have the same law (two-sample Monte Carlo comparison of the means of
    several statistics, mixing coordinates and instructions)."""
    for n in (6, 2):
        _compare_resampling(n)


def _compare_resampling(n):
    reps = 4000
    gen = torch.Generator().manual_seed(n)
    real = np.array([_stats(_run(n, gen)) for _ in range(reps)])
    res = np.array([_stats(_run_resampled(n, gen)) for _ in range(reps)])
    diff = real.mean(0) - res.mean(0)
    se = np.sqrt(real.var(0) / reps + res.var(0) / reps)
    assert np.all(np.abs(diff) < 4.5 * se), (n, diff, se)
    if n < 6:
        return
    # a wrong resampling (fresh Gaussian for every instruction, i.e. ignoring the reuse) is detected
    def naive(n, gen):
        g = []
        for k in range(len(MAT)):
            x = SIG[k] * _inputs(g, k, n)
            g.append(math.sqrt(float(x @ x) / n) * torch.randn(n, generator=gen, dtype=D))
        return g
    bad = np.array([_stats(naive(n, gen)) for _ in range(reps)])
    diff_bad = real.mean(0) - bad.mean(0)
    se_bad = np.sqrt(real.var(0) / reps + bad.var(0) / reps)
    assert np.any(np.abs(diff_bad) > 8 * se_bad), (diff_bad, se_bad)


def _relu_cov(c11, c22, c12):
    """E relu(X) relu(Y), (X, Y) centred Gaussian (the arc-cosine kernel)."""
    s1, s2 = math.sqrt(c11), math.sqrt(c22)
    cos = max(-1.0, min(1.0, c12 / (s1 * s2)))
    th = math.acos(cos)
    return s1 * s2 / (2 * math.pi) * (math.sin(th) + (math.pi - th) * cos)


def _kernel():
    """Yang's kernel Sigma_ab = [mat a = mat b] E x~_a x~_b of the program's limit, by quadrature."""
    z, w = normal_nodes(40)
    z0, z1 = np.meshgrid(z, z, indexing="ij")
    w2 = np.outer(w, w)
    u2 = RHO * z0 + S * z1
    s2 = SIG[2] ** 2
    K = np.zeros((7, 7))
    K[0, 0] = K[1, 1] = 1.0
    K[2, 2] = K[3, 3] = s2 * float(np.sum(w * np.tanh(z) ** 2))
    K[2, 3] = K[3, 2] = s2 * float(np.sum(w2 * np.tanh(z0) * np.tanh(u2)))
    c22, c23 = K[2, 2], K[2, 3]
    # Z2 ~ N(0, c22) independent of (Z0, Z1): write Z2 = sqrt(c22) z2
    a, b, c = np.meshgrid(z, z, z, indexing="ij")              # (z0, z1, z2)
    w3 = w[:, None, None] * w[None, :, None] * w[None, None, :]
    t6 = np.tanh(math.sqrt(c22) * c + a)
    K[6, 6] = s2 * float(np.sum(w3 * t6 ** 2))
    K[2, 6] = K[6, 2] = s2 * float(np.sum(w3 * np.tanh(a) * t6))
    K[3, 6] = K[6, 3] = s2 * float(np.sum(w3 * np.tanh(RHO * a + S * b) * t6))
    s3 = SIG[4] ** 2
    K[4, 4] = K[5, 5] = s3 * c22 / 2
    K[4, 5] = K[5, 4] = s3 * _relu_cov(c22, c22, c23)
    return K


def test_cholesky_limit_is_yang_kernel():
    """The limit of the theorem is L* xi with L* = cholRec of the limit Gram matrix (Lean: `limStage`); its
    covariance L* L*^T is Yang's kernel (zero across different matrices). Also: cholRec is the Cholesky
    factorisation within each matrix's instructions."""
    K = _kernel()
    gram = [[K[a, b] if MAT[a] == MAT[b] else 0.0 for b in range(7)] for a in range(7)]
    memo = {}
    L = np.array([[_chol_rec(gram, a, t, memo) for t in range(7)] for a in range(7)])
    assert np.allclose(np.triu(L, 1), 0.0)
    assert np.allclose(L @ L.T, K, atol=1e-12)
    idx = [2, 3, 6]
    chol = np.linalg.cholesky(K[np.ix_(idx, idx)])
    assert np.allclose(L[np.ix_(idx, idx)], chol, atol=1e-12)


def test_master_theorem_reuse_numeric():
    """netsor_reuse_master_theorem: averages of pseudo-Lipschitz test functions approach their limits under
    N(0, Yang's kernel); the error shrinks like n^-1/2. Includes the cross-input covariance (g2, g3), the reuse of
    W2 on an input depending on W2's own output (g6), the next layer (g4, g5) and independence across matrices."""
    K = _kernel()
    relu = lambda v: torch_ops.act(v, "relu")
    tests = [
        (lambda g: (g[2] * g[3]).mean(), K[2, 3]),
        (lambda g: (g[2] * g[6]).mean(), K[2, 6]),
        (lambda g: (g[3] * g[6]).mean(), K[3, 6]),
        (lambda g: (g[6] ** 2).mean(), K[6, 6]),
        (lambda g: (g[4] * g[5]).mean(), K[4, 5]),
        (lambda g: (relu(g[2]) * relu(g[6])).mean(), _relu_cov(K[2, 2], K[6, 6], K[2, 6])),
        (lambda g: (g[2] * g[4] + g[0] * g[6]).mean(), 0.0),
    ]
    widths, seeds = (256, 1024, 4096), 8
    errors = []
    for width in widths:
        gen = torch.Generator().manual_seed(20 + width)
        sims = np.array([[float(f(g)) for f, _ in tests] for g in (_run(width, gen) for _ in range(seeds))])
        targets = np.array([t for _, t in tests])
        errors.append(np.sqrt(np.mean((sims - targets) ** 2, axis=0)) / np.maximum(np.abs(targets), 1.0))
    errors = np.array(errors)                     # (widths, tests), RMS error relative to max(|limit|, 1)
    assert np.all(errors[-1] < 0.08), errors
    assert np.all(errors[-1] < errors[0] / 2), errors
    slope = np.polyfit(np.log(widths), np.log(errors.mean(axis=1)), 1)[0]
    assert -0.8 < slope < -0.3, (slope, errors)


def test_two_input_mlp_kernel_numeric():
    """netsor_reuse_limit_kernel on the MVP case: an MLP at init (relu, sigma = sqrt 2) applied to two inputs with
    first-layer covariance [[1, c], [c, 1]] (written as initial Gaussian vectors: h1 = W0 1, h1' = c W0 1 +
    sqrt(1 - c^2) W1 1). Each later layer applies ONE matrix to both inputs. The empirical Gram matrix
    (1/n) <h_l(x), h_l(x')> approaches the 2 x 2 recursion Sigma_(l+1) = 2 E relu(Z) relu(Z'), (Z, Z') ~ N(0,
    Sigma_l) (arc-cosine kernel), with error shrinking like n^-1/2."""
    c, depth = 0.3, 3
    sig = [[1.0, c], [c, 1.0]]
    kernels = [sig]
    for _ in range(depth):
        k11, k22, k12 = kernels[-1][0][0], kernels[-1][1][1], kernels[-1][0][1]
        kernels.append([[2 * k11 / 2, 2 * _relu_cov(k11, k22, k12)], [2 * _relu_cov(k11, k22, k12), 2 * k22 / 2]])
    targets = np.array([[k[0][0], k[0][1], k[1][1]] for k in kernels[1:]])

    def run(n, gen):
        one = torch.ones(n, dtype=D)
        lin = lambda x, w, s: torch_ops.linear(x, w, 1, 1, factor=s / math.sqrt(n))
        g0 = lin(one, torch.randn(n, n, generator=gen, dtype=D), 1.0)
        g1 = lin(one, torch.randn(n, n, generator=gen, dtype=D), 1.0)
        h, hp = g0, c * g0 + math.sqrt(1 - c * c) * g1
        out = []
        for _ in range(depth):
            w = torch.randn(n, n, generator=gen, dtype=D)          # one matrix, used on both inputs
            h, hp = (lin(torch_ops.act(h, "relu"), w, math.sqrt(2.0)), lin(torch_ops.act(hp, "relu"), w, math.sqrt(2.0)))
            out.append([float((h * h).mean()), float((h * hp).mean()), float((hp * hp).mean())])
        return np.array(out)

    widths, seeds = (256, 1024, 4096), 8
    errors = []
    for width in widths:
        gen = torch.Generator().manual_seed(40 + width)
        sims = np.array([run(width, gen) for _ in range(seeds)])            # (seeds, depth, 3)
        errors.append(np.sqrt(np.mean((sims - targets) ** 2, axis=0)).mean(axis=1))
    errors = np.array(errors)                                                # (widths, depth)
    assert np.all(errors[-1] < 0.06), errors
    assert np.all(errors[-1] < errors[0] / 2), errors
    slope = np.polyfit(np.log(widths), np.log(errors.mean(axis=1)), 1)[0]
    assert -0.8 < slope < -0.3, (slope, errors)


def test_degenerate_program_limit_numeric():
    """A program VIOLATING NonDegenerate where the stated limit still holds: W1 is applied to tanh(g0), then to
    -tanh(g0) (so the limit pivot of the second use is 0), then to relu(g0) (this third use divides by that
    pivot). With the convention 0/0 = 0, L* = cholRec of the limit Gram matrix is still the right limit:
    averages of (1/n) sum psi(g) approach E psi(L* xi) (errors shrink like n^-1/2). Only the proof needs
    NonDegenerate (continuity of the Cholesky coefficients at the limit Gram matrix)."""
    mat = (0, 1, 1, 1)
    z, w = normal_nodes(40)
    q = float(np.sum(w * np.tanh(z) ** 2))
    tr_ = float(np.sum(w * np.tanh(z) * np.maximum(z, 0.0)))
    rr = 0.5
    gram = [[1.0, 0, 0, 0], [0, q, -q, tr_], [0, -q, q, -tr_], [0, tr_, -tr_, rr]]
    memo = {}

    def chol(k, s):           # cholRec with exact zero pivots (q - q computed symbolically as 0)
        if (k, s) in memo:
            return memo[(k, s)]
        if s < k:
            if mat[s] == mat[k]:
                acc = sum(chol(s, t) * chol(k, t) for t in range(s) if mat[t] == mat[k])
                piv = chol(s, s)
                val = (gram[k][s] - acc) / piv if abs(piv) > 1e-9 else 0.0
            else:
                val = 0.0
        elif s == k:
            acc = sum(chol(k, t) ** 2 for t in range(k) if mat[t] == mat[k])
            rad = gram[k][k] - acc
            val = math.sqrt(rad) if rad > 1e-12 else 0.0
        else:
            val = 0.0
        memo[(k, s)] = val
        return val
    L = np.array([[chol(a, t) for t in range(4)] for a in range(4)])
    assert abs(L[2, 2]) < 1e-9                    # the zero pivot that the third use of W1 divides by
    K = L @ L.T                                   # covariance of the stated limit L* xi
    assert np.allclose(K, np.array(gram), atol=1e-9)
    relu = lambda v: torch_ops.act(v, "relu")
    tests = [
        (lambda g: (g[1] * g[3]).mean(), K[1, 3]),
        (lambda g: (g[2] * g[3]).mean(), K[2, 3]),
        (lambda g: (g[3] ** 2).mean(), K[3, 3]),
        (lambda g: (relu(g[1]) * relu(g[3])).mean(), _relu_cov(K[1, 1], K[3, 3], K[1, 3])),
    ]

    def run(n, gen):
        lin = lambda x, wm: torch_ops.linear(x, wm, 1, 1, factor=1.0 / math.sqrt(n))
        w0, w1 = (torch.randn(n, n, generator=gen, dtype=D) for _ in range(2))
        g0 = lin(torch.ones(n, dtype=D), w0)
        t = torch_ops.act(g0, "tanh")
        return [g0, lin(t, w1), lin(-t, w1), lin(relu(g0), w1)]

    widths, seeds = (256, 1024, 4096), 8
    errors = []
    for width in widths:
        gen = torch.Generator().manual_seed(60 + width)
        sims = np.array([[float(f(g)) for f, _ in tests] for g in (run(width, gen) for _ in range(seeds))])
        targets = np.array([t for _, t in tests])
        errors.append(np.sqrt(np.mean((sims - targets) ** 2, axis=0)) / np.maximum(np.abs(targets), 1.0))
    errors = np.array(errors)
    assert np.all(errors[-1] < 0.08), errors
    assert np.all(errors[-1] < errors[0] / 2), errors


# ----- transposes (class FwdThenBwd): one forward pass, then one backward pass --------------------------------

def _prog_t(kind):
    """Backprop through a 2-layer tanh MLP at init, as a NETSOR⊤ program of class FwdThenBwd:
        g0 = W0 1, g1 = W1 tanh(g0)                         (forward pass)
      "reuse" (loss ½‖g1‖²: the backward signal is the forward output):
        g2 = W1ᵀ g1, g3 = W0ᵀ (tanh'(g0) g2)              (backward pass)
      "fresh" (linear readout with a fresh vector v = W2 1):
        g2 = W2 1, g3 = W1ᵀ g2, g4 = W0ᵀ (tanh'(g0) g3)
    Returns (mat, tr, sigma, inputs) with inputs(g, k, lib) = x^k (unscaled)."""
    th = lambda lib, v: lib.tanh(v)
    if kind == "reuse":
        mat, tr, sig = (0, 1, 1, 0), (False, False, True, True), (1.0, 1.2, 0.9, 1.1)

        def inputs(g, k, n, lib):
            return [lambda: lib.ones(n) if lib is np else torch.ones(n, dtype=D), lambda: th(lib, g[0]),
                    lambda: g[1], lambda: (1 - th(lib, g[0]) ** 2) * g[2]][k]()
    else:
        mat, tr, sig = (0, 1, 2, 1, 0), (False, False, False, True, True), (1.0, 1.2, 1.0, 0.9, 1.1)

        def inputs(g, k, n, lib):
            one = (lambda: np.ones(n)) if lib is np else (lambda: torch.ones(n, dtype=D))
            return [one, lambda: th(lib, g[0]), one, lambda: g[2], lambda: (1 - th(lib, g[0]) ** 2) * g[3]][k]()
    return mat, tr, sig, inputs


def _run_t(kind, n, gen):
    """The executed program (`Programs.gvarsT`): torch_ops.linear, with transpose=True for a transposed use."""
    mat, tr, sig, inputs = _prog_t(kind)
    return _run_with_reuse(n, gen, mat, sig, lambda g, k, n: inputs(g, k, n, torch), tr)


def _run_t_resampled(kind, n, gen, gia=False):
    """The resampled program (`Programs.resT`): g^k = b_k x~^s + a_k e^k, a_k = ‖x~^k‖_n,
    b_k = (<g^s, x~^k>_n - a_k <x~^s, e^k>_n) / ‖x~^s‖_n^2 for a transposed use of the matrix used forward at s
    (gia=True: b_k = 0, the gradient-independence resampling)."""
    mat, tr, sig, inputs = _prog_t(kind)
    e = torch.randn(len(mat), n, generator=gen, dtype=D)
    g = []
    for k in range(len(mat)):
        x = sig[k] * inputs(g, k, n, torch)
        a = math.sqrt(float(x @ x) / n)
        new = a * e[k]
        part = [s for s in range(k) if mat[s] == mat[k]]
        if tr[k] and part and not gia:
            s = part[0]
            xs = sig[s] * inputs(g, s, n, torch)
            den = float(xs @ xs) / n
            b = (float(g[s] @ x) / n - a * float(xs @ e[k]) / n) / den if den > 0 else 0.0
            new = new + b * xs
        g.append(new)
    return g


def _limit_t(kind, samples=2_000_000, seed=0):
    """The limit Z = phiT θ* ξ (`Programs.thetaStar`) by Monte Carlo over ξ."""
    mat, tr, sig, inputs = _prog_t(kind)
    xi = np.random.default_rng(seed).standard_normal((len(mat), samples))
    z, theta = [], []
    for k in range(len(mat)):
        x = sig[k] * inputs(z, k, samples, np)
        a = math.sqrt(np.mean(x ** 2))
        b, part = 0.0, [s for s in range(k) if mat[s] == mat[k]]
        if tr[k] and part:
            s = part[0]
            xs = sig[s] * inputs(z, s, samples, np)
            b = float(np.mean(z[s] * x) / np.mean(xs ** 2))
            z.append(b * xs + a * xi[k])
        else:
            z.append(a * xi[k])
        theta.append((a, b))
    return theta, z


def _stats_t(kind, g, lib):
    tanh = (lambda v: torch.tanh(v)) if lib is torch else np.tanh
    if kind == "reuse":
        return [float((g[2] * tanh(g[0])).mean()), float(g[3].mean()), float((g[2] ** 2).mean()),
                float((g[3] ** 2).mean())]
    return [float((g[3] * tanh(g[0])).mean()), float(g[4].mean()), float((g[3] ** 2).mean()),
            float((g[4] ** 2).mean())]


def test_transpose_resample_law_finite_width():
    """netsor_transpose_resample_law at n = 5: the executed backward pass and the resampled one (with the
    finite-n Ż term b_k x~^s) have the same law; the gradient-independence resampling (b_k = 0) does not."""
    n, reps = 5, 4000
    gen = torch.Generator().manual_seed(7)
    real = np.array([_stats_t("reuse", _run_t("reuse", n, gen), torch) for _ in range(reps)])
    res = np.array([_stats_t("reuse", _run_t_resampled("reuse", n, gen), torch) for _ in range(reps)])
    gia = np.array([_stats_t("reuse", _run_t_resampled("reuse", n, gen, gia=True), torch) for _ in range(reps)])
    se = np.sqrt(real.var(0) / reps + res.var(0) / reps)
    assert np.all(np.abs(real.mean(0) - res.mean(0)) < 4.5 * se), (real.mean(0), res.mean(0), se)
    se_gia = np.sqrt(real.var(0) / reps + gia.var(0) / reps)
    assert np.any(np.abs(real.mean(0) - gia.mean(0)) > 8 * se_gia), (real.mean(0), gia.mean(0), se_gia)


def test_transpose_master_theorem_and_gia_numeric():
    """netsor_transpose_master_theorem: averages approach E psi(Z) for the nonlinear limit Z_t = b*_t x~^s(Z) +
    a*_t xi_t (errors shrink like n^-1/2). "reuse" (loss ½‖h‖²): the Ż coefficient of W1ᵀ is b* = 0.9 = sigma of
    that use, and GIA (Z_t = a*_t xi_t) is visibly wrong (E[g2 tanh(g0)] and E[g3] are nonzero). "fresh"
    (linear readout with a fresh vector): every b* is 0 and the limit is the GIA prediction."""
    for kind in ("reuse", "fresh"):
        theta, z = _limit_t(kind)
        targets = np.array(_stats_t(kind, z, np))
        if kind == "reuse":
            # b* = sigma of the backward use of W1: exactly 0.9 mean(ξ²), ξ iid N(0, 1)
            sigma = 0.9
            assert abs(theta[2][1] - sigma) < sigma * bands.second_moment_rel(len(z[0]), 3, tests=3)
            assert abs(theta[3][1]) > 0.05                           # and a nonzero Ż for W0ᵀ
            assert abs(targets[0]) > 0.3 and abs(targets[1]) > 0.1   # GIA predicts 0 for both
        else:
            assert all(abs(b) < 5e-3 for _, b in theta)            # every Ż coefficient vanishes: GIA
            for target, draws in zip(targets[:2], (z[3] * np.tanh(z[0]), z[4])):   # iid over ξ, mean 0 under GIA
                assert abs(target) < bands.mean(draws, tests=3)
        widths, seeds = (256, 1024, 4096), 8
        errors = []
        for width in widths:
            gen = torch.Generator().manual_seed(80 + width)
            sims = np.array([_stats_t(kind, _run_t(kind, width, gen), torch) for _ in range(seeds)])
            errors.append(np.sqrt(np.mean((sims - targets) ** 2, axis=0)) / np.maximum(np.abs(targets), 1.0))
        errors = np.array(errors)
        assert np.all(errors[-1] < 0.08), (kind, errors)
        assert np.all(errors[-1] < errors[0] / 2), (kind, errors)
        slope = np.polyfit(np.log(widths), np.log(errors.mean(axis=1)), 1)[0]
        assert -0.8 < slope < -0.3, (kind, slope, errors)


# ----- general NETSOR⊤: any number of forward and transposed uses per matrix, in any order -------------------------

def _prog_g():
    """A training-step-like general NETSOR⊤ program (not in class FwdThenBwd): the backprop program "reuse" above
    (g0 = W0 1, g1 = W1 tanh(g0), g2 = W1ᵀ g1, g3 = W0ᵀ (tanh'(g0) g2)), then
        g4 = W1 tanh(g0 + 0.5 g3)   (W1 forward again, on an input that depends on the backward pass)
        g5 = W0 g3                  (W0 forward again, on its own transposed output)."""
    mat, tr, sig = (0, 1, 1, 0, 1, 0), (False, False, True, True, False, False), (1.0, 1.2, 0.9, 1.1, 1.0, 0.8)

    def inputs(g, k, n, lib):
        tanh = (lambda v: torch.tanh(v)) if lib is torch else np.tanh
        one = (lambda: np.ones(n)) if lib is np else (lambda: torch.ones(n, dtype=D))
        return [one, lambda: tanh(g[0]), lambda: g[1], lambda: (1 - tanh(g[0]) ** 2) * g[2],
                lambda: tanh(g[0] + 0.5 * g[3]), lambda: g[3]][k]()
    return mat, tr, sig, inputs


def _run_g(n, gen):
    mat, tr, sig, inputs = _prog_g()
    w = [torch.randn(n, n, generator=gen, dtype=D) for _ in range(max(mat) + 1)]
    g = []
    for k in range(len(mat)):
        g.append(torch_ops.linear(inputs(g, k, n, torch), w[mat[k]], 1, 1, factor=sig[k] / math.sqrt(n),
                                  transpose=tr[k]))
    return g


def _run_g_resampled(n, gen, zdot=True):
    """The resampled program (`Programs.resGen`): within each class (forward / transposed uses of one matrix) the
    inputs are Gram-Schmidt orthonormalised (q_s); answers a_s = Π_opp e^s (0 if the residual is 0); revealed
    columns γ_s = a_s + Σ_(t<s, opposite class) <a_t, q_s> q_t (zdot=False drops this finite-n Ż term); and
    g^k = Σ_(s<=k, same class) L_ks γ_s with L_ks = <x~^k, q_s>/√n, L_kk = ‖residual‖/√n."""
    mat, tr, sig, inputs = _prog_g()
    cl = [_cls_g(mat, tr, s) for s in range(len(mat))]
    e = torch.randn(len(mat), n, generator=gen, dtype=D)
    g, q, a = [], [], []
    zero = torch.zeros(n, dtype=D)

    def gam(s):
        out = a[s]
        if zdot:
            for t in range(s):
                if cl[t] == _opp_g(mat, tr, s):
                    out = out + float(a[t] @ q[s]) * q[t]
        return out
    for k in range(len(mat)):
        x = sig[k] * inputs(g, k, n, torch)
        same = [s for s in range(k) if cl[s] == cl[k]]
        opp = [t for t in range(k) if cl[t] == _opp_g(mat, tr, k)]
        res = x - sum((float(x @ q[s]) * q[s] for s in same), zero)
        nrm = float(res.norm())
        q.append(res / nrm if nrm > 0 else zero)
        a.append(e[k] - sum((float(q[t] @ e[k]) * q[t] for t in opp), zero) if nrm > 0 else zero)
        new = (nrm / math.sqrt(n)) * gam(k)
        for s in same:
            new = new + (float(x @ q[s]) / math.sqrt(n)) * gam(s)
        g.append(new)
    return g


def _limit_g(samples=1_000_000, seed=0):
    """The limit Z = `Programs.zG K θ* ξ` (row map with the limit parameters `Programs.thetaStarG`), by Monte Carlo
    over ξ: Z_k = Σ_(s<k, same) L_ks γ_s + L_kk ξ_k + Σ_(t<k, opposite) c_tk dir_t, γ_s = λ_s (L_ss ξ_s +
    Σ_(t<s, opposite) c_ts dir_t), dir_k = λ_k (x~^k − Σ_(u<k, same) L_ku dir_u), c_tk = E[ξ_t x~^k] −
    Σ_u L_ku E[ξ_t dir_u] (= E[ξ_t res_k]), λ_k = 1/L_kk for a use whose matrix is used again."""
    mat, tr, sig, inputs = _prog_g()
    K = len(mat)
    cl = [_cls_g(mat, tr, s) for s in range(K)]
    xi = np.random.default_rng(seed).standard_normal((K, samples))
    z, dirs, L, lam, c = [], [], {}, {}, {}
    for k in range(K):
        xs = [sig[b] * inputs(z, b, samples, np) for b in range(k + 1)]
        gram = [[float(np.mean(xs[a_] * xs[b])) for b in range(k + 1)] for a_ in range(k + 1)]
        memo = {}
        for t in range(k + 1):
            L[k, t] = _chol_rec_c(gram, cl, k, t, memo)
        same = [s for s in range(k) if cl[s] == cl[k]]
        opp = [t for t in range(k) if cl[t] == _opp_g(mat, tr, k)]
        for t in opp:
            c[k, t] = float(np.mean(xi[t] * xs[k])) - sum(L[k, u] * float(np.mean(xi[t] * dirs[u])) for u in same)
        used_later = any(mat[j] == mat[k] for j in range(k + 1, K))
        lam[k] = 1.0 / L[k, k] if used_later and L[k, k] != 0 else 0.0

        def gam(s):
            return lam[s] * (L[s, s] * xi[s] + sum(c[s, t] * dirs[t] for t in range(s)
                                                  if cl[t] == _opp_g(mat, tr, s)))
        z.append(L[k, k] * xi[k] + sum(L[k, s] * gam(s) for s in same) + sum(c[k, t] * dirs[t] for t in opp))
        dirs.append(lam[k] * (xs[k] - sum(L[k, u] * dirs[u] for u in same)))
    return c, L, z


def _stats_g(g, lib):
    tanh = (lambda v: torch.tanh(v)) if lib is torch else np.tanh
    return [float((g[2] * tanh(g[0])).mean()), float(g[3].mean()), float((g[4] * g[1]).mean()),
            float((g[4] ** 2).mean()), float((g[5] * g[0]).mean()), float((g[5] * g[3]).mean()),
            float((g[5] ** 2).mean())]


def test_general_claims_statements():
    for claim in (NETSOR_GENERAL_RESAMPLE_LAW, NETSOR_GENERAL_MASTER_THEOREM, NETSOR_GENERAL_SPECIAL_CASES,
                  NETSOR_HYPOTHESES_SATISFIABLE):
        assert claim.terms == () and claim.lean_scaling is None and claim.constants == ()
    # the witnesses: NonDegenerateG outside FwdThenBwd, and GIA failing (b* = σ_2) under NonDegenerateT
    assert "¬ Programs.FwdThenBwd" in NETSOR_HYPOTHESES_SATISFIABLE.lean_identity
    assert "= σ 2" in NETSOR_HYPOTHESES_SATISFIABLE.lean_identity
    assert "Measurable (φ k)" in NETSOR_GENERAL_RESAMPLE_LAW.lean_identity
    assert "NonDegenerate" not in NETSOR_GENERAL_MASTER_THEOREM.lean_identity        # round 3: no hypothesis
    assert "FwdThenBwd" not in NETSOR_GENERAL_MASTER_THEOREM.lean_identity
    special = NETSOR_GENERAL_SPECIAL_CASES.lean_identity
    assert "NonDegenerate" not in special and "Programs.phiT" in special and "∀ ξ, Programs.zG" in special


def test_general_resample_law_finite_width():
    """netsor_general_resample_law at n = 5 on the training-step program (W1 forward, transposed, forward again;
    W0 forward, transposed, forward on its own transposed output): the executed and the resampled program have the
    same law; dropping the finite-n Ż term of the revealed columns is detected."""
    n, reps = 5, 4000
    gen = torch.Generator().manual_seed(11)
    real = np.array([_stats_g(_run_g(n, gen), torch) for _ in range(reps)])
    res = np.array([_stats_g(_run_g_resampled(n, gen), torch) for _ in range(reps)])
    bad = np.array([_stats_g(_run_g_resampled(n, gen, zdot=False), torch) for _ in range(reps)])
    se = np.sqrt(real.var(0) / reps + res.var(0) / reps)
    assert np.all(np.abs(real.mean(0) - res.mean(0)) < 4.5 * se), (real.mean(0), res.mean(0), se)
    se_bad = np.sqrt(real.var(0) / reps + bad.var(0) / reps)
    assert np.any(np.abs(real.mean(0) - bad.mean(0)) > 8 * se_bad), (real.mean(0), bad.mean(0), se_bad)


def test_general_master_theorem_numeric():
    """netsor_general_master_theorem: averages approach E psi(Z) for the general limit row map (errors shrink like
    n^-1/2). The Ż coefficients are nonzero (the limit is not the GIA one); on the first four instructions (class
    FwdThenBwd) the general limit agrees with the stage-3 limit (netsor_general_special_cases (2)), and the Ż
    coefficient of W1ᵀ is c = sigma_2 L_11 (b* = sigma of the backward use)."""
    c, L, z = _limit_g()
    targets = np.array(_stats_g(z, np))
    _, z3 = _limit_t("reuse", samples=1_000_000, seed=0)
    # one Gaussian draw feeds both limits: they agree to the rounding of a pairwise-summed mean of n terms
    rounding = np.finfo(float).eps * math.ceil(math.log2(len(z3[0])))
    assert np.allclose(_stats_t("reuse", z[:4], np), _stats_t("reuse", z3, np), rtol=rounding, atol=0)
    # c_21 = 0.9 L_11 mean(ξ_1²) exactly: W1ᵀ reads Z_1 = L_11 ξ_1 alone
    want = 0.9 * L[1, 1]
    assert abs(c[2, 1] - want) < want * bands.second_moment_rel(len(z[0]), 3)
    mat_g = _prog_g()[0]
    for k in range(len(mat_g)):                                          # the pivots NonDegenerateG requires
        if any(mat_g[j] == mat_g[k] for j in range(k + 1, len(mat_g))):
            assert L[k, k] > 0.1, (k, L[k, k])
    assert abs(c[3, 0]) > 0.05 and abs(c[5, 3]) > 0.05                  # Ż terms of W0ᵀ and of W0 again
    assert abs(targets[0]) > 0.3 and abs(targets[1]) > 0.1
    widths, seeds = (256, 1024, 4096), 8
    errors = []
    for width in widths:
        gen = torch.Generator().manual_seed(90 + width)
        sims = np.array([_stats_g(_run_g(width, gen), torch) for _ in range(seeds)])
        errors.append(np.sqrt(np.mean((sims - targets) ** 2, axis=0)) / np.maximum(np.abs(targets), 1.0))
    errors = np.array(errors)
    assert np.all(errors[-1] < 0.08), errors
    assert np.all(errors[-1] < errors[0] / 2), errors
    slope = np.polyfit(np.log(widths), np.log(errors.mean(axis=1)), 1)[0]
    assert -0.8 < slope < -0.3, (slope, errors)


# ----- NETSOR⊤+ (scalar moments as coefficients): one μP SGD step of an MLP with an n x n hidden matrix -------------
#
# A program spec is (mat, tr, sig, inputs, moments): inputs(g, m, k, n, lib) is x^k (unscaled) from the G-vars
# g[0..k-1] and the moments m[0..k-1]; moments(g, m, b, lib) is the row function psi_b of the moment m_b (None: no
# moment, read as 0). `_run_m` executes the program (`Programs.GenX.gvarsT` with the input map `xM`:
# g^k = linear(sig_k x^k, W_(mat k), factor 1/sqrt n, transposed when tr k)); `_limit_m` evaluates the limit row map
# `Programs.GenX.zG K θ*` (limit parameters `thetaStarG`, whose fifth slot holds the limit moments
# m*_b = E psi_b(m*_<b; Z)) by Monte Carlo over ξ.

ETA, RHO_M, S_M = 0.5, 0.6, 0.8


def _lib_fns(lib):
    """act = tanh, act' = 1 - tanh², and the logistic loss derivative ℓ'(f) = -1/(1 + e^f) (label +1)."""
    tanh = torch.tanh if lib is torch else np.tanh
    return tanh, (lambda v: 1 - tanh(v) ** 2), (lambda f: -1.0 / (1.0 + math.exp(f)))


def _hbar(g, lib):
    """h̄1' = ρ g0 + s g1 - η ρ g5 act'(g0): the first-layer pre-activation on ξ̄ after the step."""
    _, dact, _ = _lib_fns(lib)
    return RHO_M * g[0] + S_M * g[1] - ETA * RHO_M * g[5] * dact(g[0])


def _ones(n, lib):
    return torch.ones(n, dtype=D) if lib is torch else np.ones(n)


def _prog_mlp(dl_override=None):
    """`Programs.GenX.mlpMat`, `mlpTr`, σ ≡ 1, `mlpPhi`, `mlpPsi` with act = tanh: g0 = h1, g1 (h̄1 = ρ g0 + s g1),
    g2 = v, g3 = h2 = W tanh(g0)/√n, g4 a placeholder, g5 = Wᵀ δh2/√n (δh2 = ℓ'(m4) v act'(h2)),
    g6 = W tanh(h̄1')/√n; m4 = f, m5 = ms(δh2), m6 = ⟨tanh(h1), tanh(h̄1')⟩_n, m7 = f'. The loss derivative is the
    logistic one unless `dl_override` is given."""
    mat, tr, sig = (0, 1, 2, 3, 4, 3, 3), (False,) * 5 + (True, False), (1.0,) * 7

    def inputs(g, m, k, n, lib):
        act, dact, dl = _lib_fns(lib)
        dl = dl_override or dl
        if k == 3:
            return act(g[0])
        if k == 5:
            return dl(m[4]) * g[2] * dact(g[3])
        if k == 6:
            return act(_hbar(g, lib))
        return _ones(n, lib)

    def moments(g, m, b, lib):
        act, dact, dl = _lib_fns(lib)
        dl = dl_override or dl
        if b == 4:
            return g[2] * act(g[3])
        if b == 5:
            return (dl(m[4]) * g[2] * dact(g[3])) ** 2
        if b == 6:
            return act(g[0]) * act(_hbar(g, lib))
        if b == 7:
            return (g[2] - ETA * dl(m[4]) * act(g[3])) * act(g[6] - ETA * m[6] * dl(m[4]) * g[2] * dact(g[3]))
        return None
    return mat, tr, sig, inputs, moments


def _prog_w3():
    """General NETSOR⊤ (no moments) with one matrix W used forward TWICE, then transposed, then forward again:
    g0 = A 1, g1 = B 1, g2 = W tanh(g0), g3 = W tanh(0.6 g0 + 0.8 g1), g4 = Wᵀ (tanh(g2) + g2 g3),
    g5 = W tanh(g2 + g3 + g4). NonDegenerateG needs the pivot of the SECOND forward use (the residual of tanh(h̄)
    against tanh(h): a later-use pivot, not covered by `netsor_first_use_pivot`)."""
    mat, tr, sig = (0, 1, 2, 2, 2, 2), (False, False, False, False, True, False), (1.0, 1.0, 1.1, 1.1, 0.9, 1.0)

    def inputs(g, m, k, n, lib):
        tanh = torch.tanh if lib is torch else np.tanh
        if k == 2:
            return tanh(g[0])
        if k == 3:
            return tanh(0.6 * g[0] + 0.8 * g[1])
        if k == 4:
            return tanh(g[2]) + g[2] * g[3]
        if k == 5:
            return tanh(g[2] + g[3] + g[4])
        return _ones(n, lib)
    return mat, tr, sig, inputs, (lambda g, m, b, lib: None)


def _run_m(prog, n, gen, keep=False, w=None):
    """The executed NETSOR⊤+ program; returns (G-vars, moments m_0..m_K[, matrices]). ``w``: matrices drawn so far,
    shared with the other programs run on the same draws (`_deg_runs`) and so kept."""
    mat, tr, sig, inputs, _ = prog
    K = len(mat)
    shared = w is not None
    w = {} if w is None else w
    g, m = [], []
    for k in range(K):
        m.append(_moment(prog, g, m, k, torch))
        if mat[k] not in w:
            w[mat[k]] = torch.randn(n, n, generator=gen, dtype=D)
        x = sig[k] * inputs(g, m, k, n, torch)
        g.append(torch_ops.linear(x, w[mat[k]], 1, 1, factor=1 / math.sqrt(n), transpose=tr[k]))
        if not (keep or shared) and not any(mat[j] == mat[k] for j in range(k + 1, K)):
            del w[mat[k]]
    m.append(_moment(prog, g, m, K, torch))
    return (g, m, w) if keep else (g, m)


@cache
def _limit_of(builder, samples=1_000_000, seed=0):
    """`_limit_m_xi` of the program ``builder()``, once per equal arguments (the limit is a function of them alone)."""
    return _limit_m_xi(builder(), samples=samples, seed=seed)


def _c_terms(prog, limit, k, t):
    """The per-sample terms ξ_t res_k whose mean is the limit's c*_kt (the same draws as ``limit``)."""
    c, L, _, m, xi = limit
    return xi[t] * _rowmap_m(prog, L, c, m, xi)[1][k]


def _gap(a, b, tests):
    """Half-width for mean(a) - mean(b) of independent draws."""
    return math.hypot(bands.mean(a, tests), bands.mean(b, tests))


def _rowmap_m(prog, L, c, m, xi):
    """The limit row map with FIXED limit parameters (L*, c*, moments m*) on given Gaussian rows xi (K x samples):
    returns the G-var coordinates Z and the Gram-Schmidt residuals res_k = x~^k(Z) - Σ_(u<k, same) L*_ku dir_u
    (`Programs.GenX.resStar`)."""
    mat, tr, sig, inputs, _ = prog
    K, samples = len(mat), xi.shape[1]
    cl = [_cls_g(mat, tr, s) for s in range(K)]
    lam = {k: (1.0 / L[k, k] if any(mat[j] == mat[k] for j in range(k + 1, K)) and L[k, k] != 0 else 0.0)
           for k in range(K)}
    z, dirs, res = [], [], []
    for k in range(K):
        same = [s for s in range(k) if cl[s] == cl[k]]
        opp = [t for t in range(k) if cl[t] == _opp_g(mat, tr, k)]

        def gam(s):
            return lam[s] * (L[s, s] * xi[s] + sum(c[s, t] * dirs[t] for t in range(s)
                                                  if cl[t] == _opp_g(mat, tr, s)))
        r = sig[k] * inputs(z, m, k, samples, np) - sum(L[k, u] * dirs[u] for u in same)
        z.append(L[k, k] * xi[k] + sum(L[k, s] * gam(s) for s in same) + sum(c[k, t] * dirs[t] for t in opp))
        res.append(r)
        dirs.append(lam[k] * r)
    return z, res


def _stats_mlp(g, m, lib):
    _, dact, _ = _lib_fns(lib)
    dh1 = ETA * RHO_M * g[5] * dact(g[0])                       # first-layer feature change on ξ̄ (up to sign)
    return [m[4], m[5], m[6], m[7], float((dh1 ** 2).mean()), float((g[5] ** 2).mean()),
            float((g[6] * g[3]).mean()), float((g[6] ** 2).mean()), float((g[5] * g[0]).mean())]


def _stats_w3(g, lib):
    tanh = torch.tanh if lib is torch else np.tanh
    return [float((g[2] * g[3]).mean()), float((g[3] ** 2).mean()), float((g[4] * tanh(g[0])).mean()),
            float((g[4] ** 2).mean()), float((g[5] * g[2] * tanh(g[3])).mean()),
            float((g[5] ** 2).mean())]


def test_moment_claims_statements():
    for claim in (NETSOR_MOMENT_MASTER_THEOREM, NETSOR_FIRST_USE_PIVOT, NETSOR_MLP_SGD_STEP_LIMIT,
                  NETSOR_MOMENT_ZDOT_STEIN, NETSOR_MLP_SGD_STEP_EXECUTED, NETSOR_MLP_TANH_LOGISTIC,
                  NETSOR_LATER_USE_PIVOT, NETSOR_MLP_T_STEPS, NETSOR_MLP_T_STEPS_EXECUTED, NETSOR_YANG_ZDOT,
                  NETSOR_ZDOT_IDENTIFICATION):
        assert claim.terms == () and claim.lean_scaling is None and claim.constants == ()
    ident = NETSOR_MOMENT_MASTER_THEOREM.lean_identity
    assert "Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ" in ident and "∀ b ≤ K" in ident
    # round 3: rank stability replaces NonDegenerateG; it is implied by NonDegenerateG and holds for moment-free inputs
    assert "Programs.GenX.RankStableG" in ident and "NonDegenerateG" not in ident
    rs = NETSOR_RANK_STABILITY.lean_identity
    assert NETSOR_RANK_STABILITY.terms == () and NETSOR_RANK_STABILITY.lean_scaling is None
    assert "Programs.GenX.NonDegenerateG mat tr σ φ ψ K → Programs.GenX.RankStableG" in rs
    assert "Programs.GenX.MomentFree φ → Programs.GenX.RankStableG" in rs and "Programs.GenX.DegMomentFree" in rs
    # round 3: mean-square stable nonlinearities need no rank hypothesis (degree-1 test functions)
    st = NETSOR_MOMENT_MASTER_STABLE.lean_identity
    assert "Programs.GenX.MsStab" in st and "Programs.GenX.AvgStab" in st and "PseudoLipschitz f L 1" in st
    assert "RankStableG" not in st and "NonDegenerateG" not in st
    for claim in (NETSOR_MOMENT_MASTER_STABLE, NETSOR_MLP_SGD_STEP_LIMIT_FREE, NETSOR_MLP_T_STEPS_FREE):
        assert claim.terms == () and claim.lean_scaling is None and claim.constants == ()
    for claim in (NETSOR_MLP_SGD_STEP_LIMIT_FREE, NETSOR_MLP_T_STEPS_FREE):
        ident_f = claim.lean_identity
        assert "NonDegenerateG" not in ident_f and "(∃ B, ∀ x, |dact x| ≤ B)" in ident_f
        assert "dl 0 ≠ 0" not in ident_f and "Function.Injective" not in ident_f
    assert "|1 - Real.tanh x ^ 2| ≤ 1" in NETSOR_MLP_SGD_STEP_LIMIT_FREE.lean_identity          # tanh discharges act' bounded
    ex_f = NETSOR_MLP_T_STEPS_EXECUTED_FREE.lean_identity
    assert "Programs.GenX.tState" in ex_f and "Function.Injective" not in ex_f and "(∃ B, ∀ x, |dact x| ≤ B)" in ex_f
    assert "↔ 0 < Programs.stdPi u (Function.support" in NETSOR_FIRST_USE_PIVOT.lean_identity
    assert "fderiv ℝ (Programs.GenX.resStar" in NETSOR_MOMENT_ZDOT_STEIN.lean_identity
    # the instance's nondegeneracy is a conclusion, not a hypothesis
    hyps, concl = NETSOR_MLP_SGD_STEP_LIMIT.lean_identity.split("dl 0 ≠ 0 →")
    assert "NonDegenerateG" not in hyps and "NonDegenerateG" in concl
    assert "(∃ y, dact y ≠ 0)" in hyps                                   # the weakened hypotheses
    # the program is the executed SGD step: gradients of ℓ ∘ netOut, and the stepped network's output is m7
    ex = NETSOR_MLP_SGD_STEP_EXECUTED.lean_identity
    assert "HasDerivAt act (dact x) x" in ex and "netGradU" in ex and "Programs.GenX.netStepV" in ex
    assert "Programs.GenX.mlpG act dact dl ρ s η Ws) 7)" in ex
    # the concrete network discharges every hypothesis; the executed output converges
    assert "Real.tanh" in NETSOR_MLP_TANH_LOGISTIC.lean_identity
    assert "Programs.GenX.netOut Real.tanh" in NETSOR_MLP_TANH_LOGISTIC.lean_identity
    # later-use pivots: L²-Gram-Schmidt identity and the dependence criterion; T steps: nondegeneracy is a conclusion
    assert "Programs.GenX.resStar" in NETSOR_LATER_USE_PIVOT.lean_identity
    assert "Function.update ξ ⟨j, hju⟩ x" in NETSOR_LATER_USE_PIVOT.lean_identity
    hyps_t, concl_t = NETSOR_MLP_T_STEPS.lean_identity.split("(∀ f, dl f ≠ 0) →")
    assert "NonDegenerateG" not in hyps_t and "NonDegenerateG" in concl_t
    assert "(∃ B, ∀ x, |act x| ≤ B)" in NETSOR_MLP_T_STEPS.lean_identity           # v trained: act bounded
    # Yang form: dual directions, back substitution, the pointwise identity, covariance and derivative forms
    ident_y = NETSOR_YANG_ZDOT.lean_identity
    assert "Programs.GenX.yangW" in ident_y and "fderiv ℝ (Programs.GenX.resStar" in ident_y
    # identification with Yang's Z: no pivot hypothesis; Ẑ covariance, span, adjunction, normal equations, unwinding
    ident_z = NETSOR_ZDOT_IDENTIFICATION.lean_identity
    assert "cholK" not in ident_z and "≠ 0" not in ident_z and "Programs.GenX.zHat" in ident_z
    assert "fderiv ℝ Φ" in ident_z and "Programs.GenX.gramG" in ident_z
    # the T-step program is T executed steps; the executed outputs converge
    ex_t = NETSOR_MLP_T_STEPS_EXECUTED.lean_identity
    assert "Programs.GenX.tState act dact dl η T Ws t" in ex_t and "Filter.Tendsto" in ex_t


XI, XBAR = torch.tensor([1.0, 0.0], dtype=D), torch.tensor([RHO_M, S_M], dtype=D)


def _mlp_forward(U, W, v, x):
    """(h1, h2, f) of f(x) = <v, tanh(W tanh(U x)/√n)>_n, by the executed op `torch_ops.linear`."""
    h1 = U @ x
    h2 = torch_ops.linear(torch.tanh(h1), W, 1, 1, factor=1 / math.sqrt(len(v)))
    return h1, h2, (v * torch.tanh(h2)).sum() / len(v)


def _mlp_sgd_step(U, W, v):
    """f(ξ) and the weights after one μP SGD step (lr η n on U, W, v; loss log(1 + e^-f) at ξ = (1, 0)), by torch
    autograd on the executed op."""
    U, W, v = (a.clone().requires_grad_(True) for a in (U, W, v))
    f = _mlp_forward(U, W, v, XI)[2]
    gU, gW, gv = torch.autograd.grad(torch.nn.functional.softplus(-f), (U, W, v))
    with torch.no_grad():
        n = len(v)
        return float(f), (U - ETA * n * gU, W - ETA * n * gW, v - ETA * n * gv)


def test_mlp_program_is_the_sgd_step():
    """The NETSOR⊤+ program of `netsor_mlp_sgd_step_limit` IS one μP SGD step (lr η n on U, W, v; loss
    log(1 + e^-f), f = ⟨v, tanh(W tanh(U ξ)/√n)⟩_n): with the same weights, torch autograd's step gives the
    program's output after the step (m7), first-layer change on ξ̄ (−η ρ g5 act'(g0)) and second-layer
    pre-activation on ξ̄ (g6 − η m6 δh2), up to rounding."""
    prog = _prog_mlp()
    g, m, w = _run_m(prog, 300, torch.Generator().manual_seed(5), keep=True)
    W = w[3]
    U = torch.stack([g[0], g[1]], dim=1)                                    # h1 = U ξ, h̄1 = U ξ̄
    v = g[2]
    f, new = _mlp_sgd_step(U, W, v)
    with torch.no_grad():
        hb1, _, _ = _mlp_forward(U, W, v, XBAR)
        hb1_new, hb2_new, f_new = _mlp_forward(*new, XBAR)
    _, dact, dl = _lib_fns(torch)
    assert abs(f - m[4]) < 1e-12
    assert abs(float(f_new) - m[7]) < 1e-10, (float(f_new), m[7])
    assert torch.allclose(hb1_new - hb1, -ETA * RHO_M * g[5] * dact(g[0]), atol=1e-10)
    assert torch.allclose(hb2_new, g[6] - ETA * m[6] * dl(m[4]) * g[2] * dact(g[3]), atol=1e-10)
    assert float((hb1_new - hb1).abs().mean()) > 0.01                       # the step moves the features


def test_mlp_sgd_step_limit_numeric():
    """netsor_moment_master_theorem / netsor_mlp_sgd_step_limit: the moments (f, ms(δh2), ⟨x1, x̄1'⟩_n, the output
    after the step f') and averages of the G-vars (first-layer feature change, W's outputs) approach the limit row
    map with moments, errors shrinking like n^-1/2. The pivots the theorem needs (first forward and first transposed
    use of W) are positive; the Ż term of Wᵀ vanishes (v is independent of h2 with mean 0: GIA) while the second
    forward use of W has a nonzero Ż term (its input depends on Wᵀ's output)."""
    prog = _prog_mlp()
    limit = _limit_of(_prog_mlp)
    c, L, z, m, _ = limit
    targets = np.array(_stats_mlp(z, m, np))
    assert L[3, 3] > 0.3 and L[5, 5] > 0.1                                # the needed (first-of-class) pivots
    assert abs(c[5, 3]) < bands.mean(_c_terms(prog, limit, 5, 3))         # GIA at Wᵀ
    assert abs(c[6, 5]) > 0.02                                            # Ż term at the second forward use of W
    assert targets[2] > 0.1 and targets[4] > 1e-3                         # feature learning: ⟨x1, x̄1'⟩, Δh̄1
    widths, seeds = (256, 1024, 4096), 6
    errors = []
    for width in widths:
        gen = torch.Generator().manual_seed(300 + width)
        sims = np.array([_stats_mlp(*_run_m(prog, width, gen), torch) for _ in range(seeds)])
        errors.append(np.sqrt(np.mean((sims - targets) ** 2, axis=0)) / np.maximum(np.abs(targets), 0.1))
    errors = np.array(errors)
    assert np.all(errors[-1] < 0.12), errors
    assert np.all(errors[-1] < errors[0] / 2), errors
    slope = np.polyfit(np.log(widths), np.log(errors.mean(axis=1)), 1)[0]
    assert -0.8 < slope < -0.3, (slope, errors)


def test_matrix_used_forward_twice_then_again_numeric():
    """netsor_general_master_theorem on a program whose matrix W is used forward twice, then transposed, then forward
    again: the pivots NonDegenerateG requires (uses 2, 3, 4 of W, incl. the second forward use, a residual pivot)
    are positive, and the averages approach the limit row map (errors shrinking like n^-1/2)."""
    prog = _prog_w3()
    c, L, z, *_ = _limit_of(_prog_w3)
    assert L[2, 2] > 0.3 and L[3, 3] > 0.3 and L[4, 4] > 0.1              # needed pivots (3: a later-use pivot)
    assert abs(c[5, 4]) > 0.02                                            # Ż term of W's last forward use
    targets = np.array(_stats_w3(z, np))
    widths, seeds = (256, 1024, 4096), 6
    errors = []
    for width in widths:
        gen = torch.Generator().manual_seed(500 + width)
        sims = np.array([_stats_w3(_run_m(prog, width, gen)[0], torch) for _ in range(seeds)])
        errors.append(np.sqrt(np.mean((sims - targets) ** 2, axis=0)) / np.maximum(np.abs(targets), 0.1))
    errors = np.array(errors)
    assert np.all(errors[-1] < 0.12), errors
    assert np.all(errors[-1] < errors[0] / 2), errors


def test_zdot_stein_numeric():
    """netsor_moment_zdot_stein: the limit Ż coefficient c*_tk = E[ξ_t res_k(ξ)] equals E[∂res_k/∂ξ_t] (total
    derivative of the row map with fixed limit parameters, by central differences on fresh Gaussian rows), for the
    transposed use of W after TWO correlated forward uses (program `_prog_w3`: c*_42, c*_43), for W's last forward use
    (c*_54) and for the SGD-step program (c*_65). Yang's form (not formalized): Σ_t c*_4t dir_t = Σ_j x~^j
    E[∂x~^4/∂Ẑ_j], with x~^4 = 0.9 (tanh(g2) + g2 g3): c*_42 = 0.9 E[sech²(Z_2)] L*_22, c*_43 = 0."""
    h = 1e-4
    tests = 6       # the four derivatives, c*_42 against Yang's form and c*_43 against 0
    for builder, pairs in ((_prog_w3, ((4, 2), (4, 3), (5, 4))), (_prog_mlp, ((6, 5),))):
        prog = builder()
        limit = _limit_of(builder)
        c, L, z, m, _ = limit
        xi = np.random.default_rng(1).standard_normal((len(prog[0]), 400_000))
        for k, t in pairs:
            xp, xm = xi.copy(), xi.copy()
            xp[t] += h
            xm[t] -= h
            slopes = (_rowmap_m(prog, L, c, m, xp)[1][k] - _rowmap_m(prog, L, c, m, xm)[1][k]) / (2 * h)
            deriv = float(np.mean(slopes))
            assert abs(deriv - c[k, t]) < _gap(slopes, _c_terms(prog, limit, k, t), tests), (k, t, deriv, c[k, t])
    prog = _prog_w3()
    limit = _limit_of(_prog_w3)
    c, L, z, m, _ = limit
    yang = 0.9 * L[2, 2] * (1 - np.tanh(z[2]) ** 2)
    assert abs(c[4, 2] - yang.mean()) < bands.mean(_c_terms(prog, limit, 4, 2) - yang, tests) and abs(c[4, 2]) > 0.2
    assert abs(c[4, 3]) < bands.mean(_c_terms(prog, limit, 4, 3), tests)


def _back_substituted(coef, S, L):
    """Yang's a_j = (coef_j - Σ_(i>j) a_i L_ij) / L_jj, for scalar or per-sample coefficients."""
    a = {}
    for j in reversed(S):
        a[j] = (coef[j] - sum(a[i] * L[i, j] for i in S if i > j)) / L[j, j]
    return a


def test_yang_form_numeric():
    """netsor_yang_zdot on the transposed use g4 = Wᵀ(tanh(g2) + g2 g3) after TWO correlated forward uses of W
    (`_prog_w3`): Yang's coefficients a (back substitution in the class Cholesky factor, c*_t = Σ_j a_j L_jt) equal
    the expected derivatives of the residual along the dual directions w_j (Σ_s L_is w_j(s) = δ_ij, forward
    substitution), by central differences on fresh rows, and match Yang's E[∂x~^4/∂Ẑ_j]: 0.9 E[sech²(Z_2) + Z_3]
    for j = 2 and 0.9 E[Z_2] = 0 for j = 3."""
    prog = _prog_w3()
    limit = _limit_of(_prog_w3)
    c, L, z, m, _ = limit
    S, k = (2, 3), 4
    a = _back_substituted({j: c[k, j] for j in S}, S, L)
    a_terms = _back_substituted({j: _c_terms(prog, limit, k, j) for j in S}, S, L)     # the draws whose mean is a_j
    tests = 4       # the two derivatives, a_2 against Yang's form and a_3 against 0
    for t in S:                                                    # c*_t = Σ_j a_j L_jt
        assert abs(c[k, t] - sum(a[j] * L[j, t] for j in S if j >= t)) < 1e-12
    xi = np.random.default_rng(3).standard_normal((len(prog[0]), 400_000))
    h = 1e-4
    for j in S:
        w = {}
        for t in S:
            w[t] = ((1.0 if t == j else 0.0) - sum(L[t, s] * w[s] for s in S if s < t)) / L[t, t]
        for i in S:                                                # dual: Σ_s L_is w_j(s) = δ_ij
            assert abs(sum(L[i, s] * w[s] for s in S if s <= i) - (1.0 if i == j else 0.0)) < 1e-12
        xp, xm = xi.copy(), xi.copy()
        for t in S:
            xp[t] += h * w[t]
            xm[t] -= h * w[t]
        slopes = (_rowmap_m(prog, L, c, m, xp)[1][k] - _rowmap_m(prog, L, c, m, xm)[1][k]) / (2 * h)
        deriv = float(np.mean(slopes))
        assert abs(deriv - a[j]) < _gap(slopes, a_terms[j], tests), (j, deriv, a[j])
    yang = 0.9 * (1 - np.tanh(z[2]) ** 2 + z[3])
    assert abs(a[2] - yang.mean()) < bands.mean(a_terms[2] - yang, tests)
    assert abs(a[3]) < bands.mean(a_terms[3], tests)


def _zdot_identification_check(prog, k, opp, unwinding, samples=400_000):
    """netsor_zdot_identification on the Lean limit row (`_limit_m_xi`): (1) E Ẑ_i Ẑ_j = [same class] E x~^i x~^j;
    (3) E[x~^t Ż_k] = E[Ẑ_t x~^k] for the opposite-class uses t in ``opp``; (4) Rem F.2's a = C⁺b and the
    unwinding's a = E[∂Φ] (``unwinding(m)``) both solve C a = b and give Ż_k = Σ_t a_t x~^t at every sampled row.
    Returns the two coefficient vectors."""
    mat, tr, sig, inputs, _ = prog
    K = len(mat)
    c, L, z, m, xi = _limit_m_xi(prog, samples=samples, seed=0)
    cl = [_cls_g(mat, tr, s) for s in range(K)]
    zhat = [sum(L[j, s] * xi[s] for s in range(j + 1) if cl[s] == cl[j]) for j in range(K)]
    x = {t: sig[t] * inputs(z, m, t, samples, np) for t in range(K)}
    for i in range(K):
        for j in range(K):
            want = float(np.mean(x[i] * x[j])) if cl[i] == cl[j] else 0.0
            tol = 6 * math.sqrt(float(np.mean(zhat[i] ** 2) * np.mean(zhat[j] ** 2)) / samples)   # 6 MC std
            assert abs(float(np.mean(zhat[i] * zhat[j])) - want) < tol + 1e-9, (i, j)
    zdot = z[k] - zhat[k]
    gram = np.array([[np.mean(x[a] * x[b]) for b in opp] for a in opp])
    b = np.array([np.mean(zhat[t] * x[k]) for t in opp])
    tests = 2 * len(opp)        # (4) per t in opp, for each of the two solutions
    for t, bt in zip(opp, b):
        assert abs(np.mean(x[t] * zdot) - bt) < 5e-3, (t, np.mean(x[t] * zdot), bt)
    pinv, unw = np.linalg.pinv(gram, rcond=1e-10) @ b, np.asarray(unwinding(m), dtype=float)
    for a in (pinv, unw):
        fit = sum(at * x[t] for at, t in zip(a, opp))
        band = np.array([bands.mean(x[t] * fit - zhat[t] * x[k], tests) for t in opp])
        assert np.all(np.abs(gram @ a - b) < band), (gram @ a - b, band)
        err = np.max(np.abs(zdot - fit))
        assert err < 1e-2 * (1 + np.max(np.abs(zdot))), err                 # MC error of the coefficients
    assert np.mean(zdot ** 2) > 0.3                                          # Ż is not trivially 0
    return pinv, unw


def test_zdot_identification_numeric():
    """netsor_zdot_identification at zero pivots, two programs. (a) W forward twice on the SAME input
    (g1 = g2 = W tanh(g0): L*_22 = 0 exactly), then transposed on x~^3 = m_2 (g1 + 2 g2), m_2 = E g1² a moment; the
    unwinding x~^3 = m_2 (Ẑ_1 + 2 Ẑ_2) gives a = (m_2, 2 m_2). (b) W forward on tanh(g0), tanh(g1) and their SUM
    (distinct, linearly dependent inputs: x~^4 = x~^2 + x~^3), then transposed on g2 + 2 g3 + 5 g4; the unwinding
    gives a = (1, 2, 5), the minimum-norm C⁺b gives (5/3, 8/3, 13/3), and both give Ż_5 = 6 x~^2 + 7 x~^3."""
    def inputs_a(g, m, k, n, lib):
        if k in (1, 2):
            return np.tanh(g[0])
        if k == 3:
            return m[2] * (g[1] + 2 * g[2])
        return np.ones(n)
    prog_a = ((0, 1, 1, 1), (False, False, False, True), (1.0,) * 4, inputs_a,
              lambda g, m, b, lib: g[1] ** 2 if b == 2 else None)
    _zdot_identification_check(prog_a, 3, (1, 2), lambda m: (m[2], 2 * m[2]))
    assert _limit_m_xi(prog_a, samples=1000, seed=0)[1][2, 2] == 0.0     # the zero pivot of the repeated use

    def inputs_b(g, m, k, n, lib):
        if k == 2:
            return np.tanh(g[0])
        if k == 3:
            return np.tanh(g[1])
        if k == 4:
            return np.tanh(g[0]) + np.tanh(g[1])
        if k == 5:
            return g[2] + 2 * g[3] + 5 * g[4]
        return np.ones(n)
    prog_b = ((0, 1, 2, 2, 2, 2), (False,) * 5 + (True,), (1.0,) * 6, inputs_b, lambda g, m, b, lib: None)
    pinv, unw = _zdot_identification_check(prog_b, 5, (2, 3, 4), lambda m: (1.0, 2.0, 5.0))
    assert np.max(np.abs(pinv - unw)) > 0.5                                  # different weights, same Ż
    assert _limit_m_xi(prog_b, samples=1000, seed=0)[1][4, 4] < 1e-6       # numerically zero pivot


# ----- T SGD steps of the MLP (`netsor_mlp_t_steps`): U, W and v trained, one training input -------------------

T_STEPS, ETA_T = 2, 0.5


def _prog_tsteps(T=T_STEPS):
    """The T-step program: x1_t = act(h1_t) through W (forward, t <= T), δh2_t through Wᵀ (t < T); h1, h2, δh2 as in
    `Programs.GenX.h1F`, `h2F`, `d2F`; moments ⟨x1_r, x1_t⟩, f_t, ⟨δh2_r, δh2_t⟩ on placeholder instructions."""
    lay = _tsteps_layout(T)
    K, pos, step = lay["K"], lay["pos"], lay["step"]
    is_w = [k >= 2 and (pos(k) == T or (pos(k) == 2 * T + 2 and step(k) < T)) for k in range(K)]
    mat = tuple(0 if is_w[k] else k + 1 for k in range(K))
    tr = tuple(k >= 2 and pos(k) == 2 * T + 2 and step(k) < T for k in range(K))

    def fns(lib):
        return _lib_fns(lib)

    def h1(g, m, t, lib):
        act, dact, _ = fns(lib)
        if t == 0:
            return g[0]
        s = t - 1
        prev = h1(g, m, s, lib)
        dx1 = g[lay["b"](s)] - ETA_T * sum((m[lay["q"](r, s)] * act(h1(g, m, r, lib)) for r in range(s)),
                                          0 * g[0])
        return prev - ETA_T * dx1 * dact(prev)

    def h2(g, m, t, lib):
        return g[lay["f"](t)] - ETA_T * sum((m[lay["p"](r, t)] * d2(g, m, r, lib) for r in range(t)), 0 * g[0])

    def vt(g, m, t, lib):
        act, _, dl = fns(lib)
        return g[1] - ETA_T * sum((dl(m[lay["out"](s)]) * act(h2(g, m, s, lib)) for s in range(t)), 0 * g[0])

    def d2(g, m, t, lib):
        _, dact, dl = fns(lib)
        return dl(m[lay["out"](t)]) * vt(g, m, t, lib) * dact(h2(g, m, t, lib))

    def inputs(g, m, k, n, lib):
        act, _, _ = fns(lib)
        if k >= 2 and pos(k) == T:
            return act(h1(g, m, step(k), lib))
        if k >= 2 and pos(k) == 2 * T + 2 and step(k) < T:
            return d2(g, m, step(k), lib)
        return _ones(n, lib)

    def moments(g, m, b, lib):
        act, _, _ = fns(lib)
        if b < 2:
            return None
        p, t = pos(b), step(b)
        if p < T and p < t:
            return act(h1(g, m, p, lib)) * act(h1(g, m, t, lib))
        if p == T + 1:
            return vt(g, m, t, lib) * act(h2(g, m, t, lib))
        if T + 2 <= p < 2 * T + 2 and p - (T + 2) < t:
            return d2(g, m, p - (T + 2), lib) * d2(g, m, t, lib)
        return None
    return mat, tr, (1.0,) * K, inputs, moments


def _run_tsteps(T, n, gen, keep=False):
    """The executed T-step program at width n: W (one n x n matrix) and the initial vectors g0 = A1/√n, g1 = C1/√n by
    the executed op; the placeholder G-vars (fresh matrices, constant input) are never read by an input or a moment,
    so they are left at 0 (their law does not enter any statistic)."""
    mat, tr, sig, inputs, _ = prog = _prog_tsteps(T)
    K = len(mat)
    w = torch.randn(n, n, generator=gen, dtype=D)
    g, m = [], []
    for k in range(K):
        m.append(_moment(prog, g, m, k, torch))
        if k < 2:
            a = torch.randn(n, n, generator=gen, dtype=D)
            g.append(torch_ops.linear(_ones(n, torch), a, 1, 1, factor=1 / math.sqrt(n)))
        elif mat[k] == 0:
            g.append(torch_ops.linear(sig[k] * inputs(g, m, k, n, torch), w, 1, 1, factor=1 / math.sqrt(n),
                                      transpose=tr[k]))
        else:
            g.append(torch.zeros(n, dtype=D))
    m.append(_moment(prog, g, m, K, torch))
    return (g, m, w) if keep else (g, m)


def _stats_tsteps(T, g, m):
    lay = _tsteps_layout(T)
    return [m[lay["out"](t)] for t in range(T + 1)] + [m[lay["p"](0, 1)], m[lay["q"](0, 1)],
                                                       float((g[lay["f"](1)] ** 2).mean()),
                                                       float((g[lay["b"](1)] ** 2).mean()),
                                                       float((g[lay["f"](T)] * g[lay["f"](0)]).mean())]


def test_tsteps_program_is_sgd():
    """The program of `netsor_mlp_t_steps` IS T μP SGD steps (lr η n on U, W and v, logistic loss; proved in Lean, `netsor_mlp_t_steps_executed`): with the
    program's arrays as weights (U = g0, v = g1, W), torch autograd's training gives the outputs f_t = m[out(t)] at
    every step t <= T, up to rounding (W_t is never formed in the program: W_t = W_0 − η Σ δh2_s x1_sᵀ/√n)."""
    T, n = 3, 200
    lay = _tsteps_layout(T)
    g, m, w = _run_tsteps(T, n, torch.Generator().manual_seed(9), keep=True)
    U, W, v = g[0].clone().requires_grad_(True), w.clone().requires_grad_(True), g[1].clone().requires_grad_(True)
    for t in range(T + 1):
        h2 = torch_ops.linear(torch.tanh(U), W, 1, 1, factor=1 / math.sqrt(n))
        f = (v * torch.tanh(h2)).sum() / n
        assert abs(float(f.detach()) - m[lay["out"](t)]) < 1e-9, (t, float(f.detach()), m[lay["out"](t)])
        if t < T:
            gU, gW, gv = torch.autograd.grad(torch.nn.functional.softplus(-f), (U, W, v))
            with torch.no_grad():
                U = (U - ETA_T * n * gU).requires_grad_(True)
                W = (W - ETA_T * n * gW).requires_grad_(True)
                v = (v - ETA_T * n * gv).requires_grad_(True)
    assert abs(m[lay["out"](T)] - m[lay["out"](0)]) > 1e-3                 # training moved the output


def test_tsteps_limit_numeric():
    """netsor_mlp_t_steps (T = 2): the outputs f_0, f_1, f_2, the update inner products ⟨x1_0, x1_1⟩, ⟨δh2_0, δh2_1⟩
    and averages of W's outputs approach the limit row map (errors shrinking like n^-1/2); every pivot NonDegenerateG
    needs (the forward and transposed uses of W at steps 0 and 1: later-use pivots from step 1 on) is positive."""
    T = T_STEPS
    lay = _tsteps_layout(T)
    prog = _prog_tsteps(T)
    c, L, z, m = _limit_m(prog, samples=400_000)
    for k in (lay["f"](0), lay["b"](0), lay["f"](1), lay["b"](1)):
        assert L[k, k] > 0.05, (k, L[k, k])
    targets = np.array(_stats_tsteps(T, z, m))
    assert abs(targets[2] - targets[0]) > 0.02                              # the output moves along training
    widths, seeds = (256, 1024, 4096), 6
    errors = []
    for width in widths:
        gen = torch.Generator().manual_seed(700 + width)
        sims = np.array([_stats_tsteps(T, *_run_tsteps(T, width, gen)) for _ in range(seeds)])
        errors.append(np.sqrt(np.mean((sims - targets) ** 2, axis=0)) / np.maximum(np.abs(targets), 0.1))
    errors = np.array(errors)
    assert np.all(errors[-1] < 0.12), errors
    assert np.all(errors[-1] < errors[0] / 2), errors


# ----- degenerate programs: no nondegeneracy hypothesis (round 3) ---------------------------------------------------
#
# Programs (spec format of `_run_m`) where a matrix used again has a use whose limit input is in the L² span of the
# earlier ones (zero limit pivot). The limit is `Programs.GenX.zG K θ*` read with 0⁻¹ = 0; in floating point a pivot
# that is zero mathematically comes out as a tiny number, so the transcription reads pivots below a relative
# tolerance as 0 (exact arithmetic gives 0 exactly) and uses antithetic samples.

_PIV_TOL = 1e-7


def _chol_rec_tol(gram, cl, k, s, memo):
    """`Programs.cholRec` with a class map (division by 0 read as 0), zero pivots detected up to _PIV_TOL."""
    key = (k, s)
    if key in memo:
        return memo[key]
    if s < k:
        if cl[s] == cl[k]:
            acc = sum(_chol_rec_tol(gram, cl, s, t, memo) * _chol_rec_tol(gram, cl, k, t, memo)
                      for t in range(s) if cl[t] == cl[k])
            piv = _chol_rec_tol(gram, cl, s, s, memo)
            val = (gram[k][s] - acc) / piv if piv != 0 else 0.0
        else:
            val = 0.0
    elif s == k:
        acc = sum(_chol_rec_tol(gram, cl, k, t, memo) ** 2 for t in range(k) if cl[t] == cl[k])
        rad = gram[k][k] - acc
        val = math.sqrt(rad) if rad > _PIV_TOL * max(1.0, gram[k][k]) else 0.0
    else:
        val = 0.0
    memo[key] = val
    return val


def _limit_deg(prog, exact_m=None, samples=1_000_000, seed=0, with_m=False):
    """As `_limit_m`, with zero pivots read as 0 (`_chol_rec_tol`), antithetic ξ, and limit moments overridden by their
    exact values where given (a moment that is 0 in the limit must be 0 exactly for its pivot to be 0)."""
    exact_m = exact_m or {}
    mat, tr, sig, inputs, _ = prog
    K = len(mat)
    cl = [_cls_g(mat, tr, s) for s in range(K)]
    half = np.random.default_rng(seed).standard_normal((K, samples // 2))
    xi = np.concatenate([half, -half], axis=1)
    z, dirs, L, lam, c, m = [], [], {}, {}, {}, []
    for k in range(K):
        m.append(exact_m.get(k, _moment(prog, z, m, k, np)))
        xs = {b: sig[b] * inputs(z, m, b, xi.shape[1], np) for b in range(k + 1) if cl[b] == cl[k]}
        gram = [[float(np.mean(xs[a_] * xs[b])) if (a_ in xs and b in xs) else 0.0 for b in range(k + 1)]
                for a_ in range(k + 1)]
        memo = {}
        for t in range(k + 1):
            L[k, t] = _chol_rec_tol(gram, cl, k, t, memo)
        same = [s for s in range(k) if cl[s] == cl[k]]
        opp = [t for t in range(k) if cl[t] == _opp_g(mat, tr, k)]
        for t in opp:
            c[k, t] = float(np.mean(xi[t] * xs[k])) - sum(L[k, u] * float(np.mean(xi[t] * dirs[u])) for u in same)
        used_later = any(mat[j] == mat[k] for j in range(k + 1, K))
        lam[k] = 1.0 / L[k, k] if used_later and L[k, k] != 0 else 0.0

        def gam(s):
            return lam[s] * (L[s, s] * xi[s] + sum(c[s, t] * dirs[t] for t in range(s)
                                                  if cl[t] == _opp_g(mat, tr, s)))
        z.append(L[k, k] * xi[k] + sum(L[k, s] * gam(s) for s in same) + sum(c[k, t] * dirs[t] for t in opp))
        dirs.append(lam[k] * (xs[k] - sum(L[k, u] * dirs[u] for u in same)))
    if with_m:
        m.append(exact_m.get(K, _moment(prog, z, m, K, np)))
        return L, z, m
    return L, z


def _prog_repeat(sign):
    """g0 = A 1, g1 = W tanh g0, g2 = W (sign tanh g0) (zero limit pivot; W used again), g3 = Wᵀ (tanh g1 + g2 g0)
    (Ż on the directions of uses 1, 2), g4 = W (g3 + sin g0) (a forward use dividing by the zero pivot of 2),
    g5 = Wᵀ (g4 g1) (Ż after the degenerate use). No moments: `netsor_general_master_theorem`."""
    mat, tr, sig = (0, 1, 1, 1, 1, 1), (False, False, False, True, False, True), (1.0,) * 6

    def inputs(g, m, k, n, lib):
        tanh, sin = (torch.tanh, torch.sin) if lib is torch else (np.tanh, np.sin)
        return [lambda: _ones(n, lib), lambda: tanh(g[0]), lambda: sign * tanh(g[0]),
                lambda: tanh(g[1]) + g[2] * g[0], lambda: g[3] + sin(g[0]), lambda: g[4] * g[1]][k]()
    return mat, tr, sig, inputs, (lambda g, m, b, lib: None)


def _prog_zero_input():
    """g0 = A 1, g1 = W 0 (zero input: zero limit pivot, W used again), g2 = Wᵀ tanh g0 (Ż on the zero direction),
    g3 = W tanh(g0 + g2) (divides by the zero pivot of 1), g4 = Wᵀ (g3 g0)."""
    mat, tr, sig = (0, 1, 1, 1, 1), (False, False, True, False, True), (1.0,) * 5

    def inputs(g, m, k, n, lib):
        tanh = torch.tanh if lib is torch else np.tanh
        return [lambda: _ones(n, lib), lambda: 0.0 * g[0], lambda: tanh(g[0]), lambda: tanh(g[0] + g[2]),
                lambda: g[3] * g[0]][k]()
    return mat, tr, sig, inputs, (lambda g, m, b, lib: None)


def _prog_vanishing_moment():
    """NOT rank stable: g0 = A 1, g1 = B 1, m2 = mean(g0) (-> 0 like n^-1/2), g2 = W tanh g0,
    g3 = W (tanh g0 + 3 m2 g0²) (limit pivot 0, empirical pivot ~ |m2| ≠ 0; W used again), g4 = Wᵀ (tanh g2 + g3 g1),
    g5 = W (g0² + g4) (its coefficient on the direction of 3 is O(1) and does not converge), g6 = Wᵀ (g5 g1)."""
    mat, tr, sig = (0, 2, 1, 1, 1, 1, 1), (False, False, False, False, True, False, True), (1.0,) * 7

    def inputs(g, m, k, n, lib):
        tanh = torch.tanh if lib is torch else np.tanh
        return [lambda: _ones(n, lib), lambda: _ones(n, lib), lambda: tanh(g[0]),
                lambda: tanh(g[0]) + m[2] * 3.0 * g[0] ** 2, lambda: tanh(g[2]) + g[3] * g[1],
                lambda: g[0] ** 2 + g[4], lambda: g[5] * g[1]][k]()

    def moments(g, m, b, lib):
        return g[0] if b == 2 else None
    return mat, tr, sig, inputs, moments


def _stats_deg(g, lib):
    tanh = torch.tanh if lib is torch else np.tanh
    out = []
    for a_ in range(1, len(g)):
        out.append(float((g[a_] ** 2).mean()))
        out.append(float((g[a_] * g[a_ - 1]).mean()))
    out.append(float((tanh(g[-1]) * g[-2]).mean()))
    out.append(float((tanh(g[-1]) * tanh(g[-2]) * tanh(g[0])).mean()))
    return out


def _draw_order(mat):
    return tuple(dict.fromkeys(mat))


@cache
def _deg_runs(group, width, seeds, seed0):
    """Per program of ``group``, ``seeds`` executed runs at ``width``: the programs of a group draw the same matrices in
    the same order, so one draw serves them all (each program's runs are those of its own generator seeded
    ``seed0 + width``)."""
    progs = {name: _DEG_PROGS[name]() for name in group}
    assert len({_draw_order(prog[0]) for prog in progs.values()}) == 1
    gen = torch.Generator().manual_seed(seed0 + width)
    runs = {name: [] for name in group}
    for _ in range(seeds):
        w = {}
        for name, prog in progs.items():
            runs[name].append(_run_m(prog, width, gen, w=w))
    return runs


def _deg_errors(name, exact_m=None, widths=(256, 1024, 4096), seeds=6, seed0=1300, moms=()):
    group = next(g for g in _DEG_GROUPS if name in g)
    _, z, mlim = _limit_deg(_DEG_PROGS[name](), exact_m, with_m=True)
    targets = np.array(_stats_deg(z, np) + [mlim[b] for b in moms])
    errors = []
    for width in widths:
        sims = np.array([_stats_deg(g, torch) + [m[b] for b in moms]
                         for g, m in _deg_runs(group, width, seeds, seed0)[name]])
        errors.append(np.sqrt(np.mean((sims - targets) ** 2, axis=0)) / np.maximum(np.abs(targets), 1.0))
    return np.array(errors)


def _same(a, b):
    return all(torch.equal(torch.as_tensor(x), torch.as_tensor(y)) for x, y in zip(a, b))


def _same_runs(a, b):
    return len(a) == len(b) and all(_same(ga + ma, gb + mb) for (ga, ma), (gb, mb) in zip(a, b))


def test_shared_draws_are_each_programs_own_and_the_caches_are_keyed():
    """The programs of a group on one draw equal each run alone on its own generator; a cached result equals a fresh one
    and each keyed argument changes it."""
    n, seeds, seed0 = 48, 2, 7
    for group in _DEG_GROUPS:
        runs = _deg_runs(group, n, seeds, seed0)
        for name in group:
            gen = torch.Generator().manual_seed(seed0 + n)
            assert _same_runs(runs[name], [_run_m(_DEG_PROGS[name](), n, gen) for _ in range(seeds)]), name
        assert _deg_runs(group, n, seeds, seed0) is runs
        fresh = _deg_runs.__wrapped__(group, n, seeds, seed0)
        assert all(_same_runs(runs[name], fresh[name]) for name in group)
        assert not _same_runs(runs[group[0]], _deg_runs(group, n, seeds, seed0 + 1)[group[0]])
        assert not _same_runs(runs[group[0]], _deg_runs(group, n + 16, seeds, seed0)[group[0]])
        assert not _same_runs(runs[group[0]], _deg_runs(group, n, seeds + 1, seed0)[group[0]])
    limit = _limit_of(_prog_w3, 4000, 1)
    assert _limit_of(_prog_w3, 4000, 1) is limit
    fresh = _limit_m(_prog_w3(), samples=4000, seed=1)
    assert _same(limit[2] + limit[3], fresh[2] + fresh[3]) and limit[:2] == fresh[:2]
    assert limit[1] != _limit_of(_prog_w3, 4000, 2)[1]
    assert limit[1] != _limit_of(_prog_w3, 6000, 1)[1]
    assert limit[1] != _limit_of(_prog_mlp, 4000, 1)[1]


def test_degenerate_general_programs_numeric():
    """netsor_general_master_theorem without nondegeneracy: x then x, x then -x, and a zero input through a matrix
    used again forward and transposed. The limit pivot of the degenerate use is 0, later uses divide by it (read as
    0⁻¹ = 0), and averages still approach the limit row map (errors shrinking like n^-1/2)."""
    for name in _DEG_GROUPS[0]:
        prog = _DEG_PROGS[name]()
        L, _ = _limit_deg(prog, samples=200_000)
        degenerate = 2 if len(prog[0]) == 6 else 1
        assert L[degenerate, degenerate] == 0.0                              # the zero limit pivot
        assert any(L[k, k] > 0.1 for k in range(degenerate + 1, len(prog[0])))
        errors = _deg_errors(name)
        assert np.all(errors[-1] < 0.1), errors
        assert errors[-1].mean() < errors[0].mean() / 2, errors


def test_rank_stability_exact_at_finite_width():
    """netsor_rank_stability (2): in a moment-free program the zero-pivot input is EXACTLY a combination of the earlier
    inputs of its class at finite width (the empirical pivot vanishes up to rounding); with a moment that vanishes in
    the limit it is not (empirical pivot ~ |m| ~ n^-1/2): such programs are outside RankStableG."""
    gen = torch.Generator().manual_seed(5)
    n = 512
    for sign in (1.0, -1.0):
        prog = _prog_repeat(sign)
        g, m = _run_m(prog, n, gen)
        x1, x2 = prog[3](g, m, 1, n, torch), prog[3](g, m, 2, n, torch)
        res = x2 - (x2 @ x1) / (x1 @ x1) * x1
        assert float(res.norm()) / math.sqrt(n) < 1e-12
    prog = _prog_vanishing_moment()
    g, m = _run_m(prog, n, gen)
    x2, x3 = prog[3](g, m, 2, n, torch), prog[3](g, m, 3, n, torch)
    res = x3 - (x3 @ x2) / (x2 @ x2) * x2
    piv = float(res.norm()) / math.sqrt(n)
    assert 1e-4 < piv < 1.0 and abs(m[2]) > 1e-4                           # nonzero empirical pivot, -> 0 with n


def test_vanishing_moment_limit_numeric():
    """A program outside RankStableG (a moment that vanishes in the limit puts an input asymptotically, not exactly,
    in the span of an earlier one) and outside the mean-square stable class of `netsor_moment_master_stable` (the
    inputs 3 m g0² and g3 g1 are products of unbounded factors): neither theorem covers it, but the stated limit (the
    row map with the exact limit moment 0 and the zero pivot read as 0⁻¹ = 0) still holds numerically. Recorded as a
    check of the formula beyond the proved hypotheses."""
    prog = _prog_vanishing_moment()
    L, _ = _limit_deg(prog, exact_m={2: 0.0}, samples=200_000)
    assert L[3, 3] == 0.0 and L[5, 5] > 0.1
    errors = _deg_errors("vanishing", exact_m={2: 0.0})
    assert np.all(errors[-1] < 0.1), errors
    assert errors[-1].mean() < errors[0].mean() / 2, errors


def _prog_vanishing_moment_stable():
    """Outside RankStableG but mean-square stable (`netsor_moment_master_stable`): g0 = A 1, g1 = B 1, m2 = mean(g0),
    g2 = W tanh g0, g3 = W (tanh g0 + m2 g0) (zero limit pivot, empirical pivot ~ |m2|), g4 = Wᵀ (tanh g2 + g1 tanh g3)
    (a bounded factor times a coordinate), g5 = W (g0 + g4), g6 = Wᵀ (g1 tanh g5)."""
    mat, tr, sig = (0, 2, 1, 1, 1, 1, 1), (False, False, False, False, True, False, True), (1.0,) * 7

    def inputs(g, m, k, n, lib):
        tanh = torch.tanh if lib is torch else np.tanh
        return [lambda: _ones(n, lib), lambda: _ones(n, lib), lambda: tanh(g[0]), lambda: tanh(g[0]) + m[2] * g[0],
                lambda: tanh(g[2]) + g[1] * tanh(g[3]), lambda: g[0] + g[4], lambda: g[1] * tanh(g[5])][k]()

    def moments(g, m, b, lib):
        return g[0] if b == 2 else None
    return mat, tr, sig, inputs, moments


_DEG_PROGS = {"repeat+": lambda: _prog_repeat(1.0), "repeat-": lambda: _prog_repeat(-1.0), "zero": _prog_zero_input,
              "vanishing": _prog_vanishing_moment, "stable": _prog_vanishing_moment_stable}
_DEG_GROUPS = (("repeat+", "repeat-", "zero"), ("vanishing", "stable"))       # each group draws its matrices alike


def test_vanishing_moment_stable_numeric():
    """netsor_moment_master_stable on a program outside RankStableG: the zero-pivot use reads a moment that vanishes in
    the limit (its empirical pivot is nonzero), every input is mean-square stable, and degree-1 averages approach the
    limit row map (errors shrinking like n^-1/2)."""
    prog = _prog_vanishing_moment_stable()
    L, _ = _limit_deg(prog, exact_m={2: 0.0}, samples=200_000)
    assert L[3, 3] == 0.0 and L[5, 5] > 0.1
    gen = torch.Generator().manual_seed(9)
    g, m = _run_m(prog, 512, gen)
    x2, x3 = prog[3](g, m, 2, 512, torch), prog[3](g, m, 3, 512, torch)
    assert float((x3 - (x3 @ x2) / (x2 @ x2) * x2).norm()) / math.sqrt(512) > 1e-4   # not rank stable
    errors = _deg_errors("stable", exact_m={2: 0.0}, moms=(2,))                      # the moment m2 is a statistic too
    assert np.all(errors[-1] < 0.1), errors
    assert errors[-1].mean() < errors[0].mean() / 2, errors


def test_mlp_sgd_step_zero_loss_derivative_numeric():
    """netsor_mlp_sgd_step_limit_free in the regime round 2 excluded: the squared loss with target 0, ℓ'(f) = f, so the
    limit loss derivative ℓ'(m*_4) = 0 (the output m4 = ⟨v, tanh(h2)⟩_n -> 0 like n^-1/2) and the input of the first
    transposed use of W, δh2 = ℓ'(m4) v act'(h2), has limit pivot 0 while its empirical pivot |m4| ‖v act'(h2)‖_n is
    nonzero (not rank stable). The moments m5 = ms(δh2), m7 = f' and the degree-1 averages still approach the limit
    row map (the zero pivot read as 0⁻¹ = 0), errors shrinking like n^-1/2."""
    prog = _prog_mlp(dl_override=lambda f: f)
    L, z, m = _limit_deg(prog, exact_m={4: 0.0}, samples=400_000, with_m=True)
    assert L[3, 3] > 0.3 and L[5, 5] == 0.0                               # the zero limit pivot of Wᵀ
    targets = np.array(_stats_mlp(z, m, np))
    gen = torch.Generator().manual_seed(21)
    g, mm = _run_m(prog, 1024, gen)
    piv = float(torch.sqrt(((mm[4] * g[2] * (1 - torch.tanh(g[3]) ** 2)) ** 2).mean()))
    assert 1e-4 < piv < 0.5                                               # nonzero empirical pivot
    widths, seeds = (256, 1024, 4096), 6
    errors = []
    for width in widths:
        gen = torch.Generator().manual_seed(500 + width)
        sims = np.array([_stats_mlp(*_run_m(prog, width, gen), torch) for _ in range(seeds)])
        errors.append(np.sqrt(np.mean((sims - targets) ** 2, axis=0)) / np.maximum(np.abs(targets), 0.1))
    errors = np.array(errors)
    assert np.all(errors[-1] < 0.12), errors
    assert errors[-1].mean() < errors[0].mean() / 2, errors
