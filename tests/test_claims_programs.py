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
    with the stage-3 limit on the FwdThenBwd prefix, `netsor_general_special_cases`).
"""
import math

import numpy as np
import torch

from tensor_engine import torch_ops
from tensor_engine.claims import (NETSOR_GENERAL_MASTER_THEOREM, NETSOR_GENERAL_RESAMPLE_LAW,
                                  NETSOR_GENERAL_SPECIAL_CASES, NETSOR_HYPOTHESES_SATISFIABLE, NETSOR_RESAMPLE_LAW, NETSOR_REUSE_LIMIT_KERNEL,
                                  NETSOR_REUSE_MASTER_THEOREM, NETSOR_TRANSPOSE_MASTER_THEOREM,
                                  NETSOR_TRANSPOSE_RESAMPLE_LAW)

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


def _run(n, gen):
    """The executed program (`Programs.gvarsR`): g^k = linear(x^k, W_(mat k), factor sigma_k / sqrt n)."""
    w = [torch.randn(n, n, generator=gen, dtype=D) for _ in range(4)]
    g = []
    for k in range(len(MAT)):
        g.append(torch_ops.linear(_inputs(g, k, n), w[MAT[k]], 1, 1, factor=SIG[k] / math.sqrt(n)))
    return g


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
    assert "NonDegenerate" in NETSOR_REUSE_MASTER_THEOREM.lean_identity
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


def _gh(deg=40):
    z, w = np.polynomial.hermite_e.hermegauss(deg)
    return z, w / math.sqrt(2 * math.pi)


def _relu_cov(c11, c22, c12):
    """E relu(X) relu(Y), (X, Y) centred Gaussian (the arc-cosine kernel)."""
    s1, s2 = math.sqrt(c11), math.sqrt(c22)
    cos = max(-1.0, min(1.0, c12 / (s1 * s2)))
    th = math.acos(cos)
    return s1 * s2 / (2 * math.pi) * (math.sin(th) + (math.pi - th) * cos)


def _kernel():
    """Yang's kernel Sigma_ab = [mat a = mat b] E x~_a x~_b of the program's limit, by quadrature."""
    z, w = _gh()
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
    z, w = _gh()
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
    w = [torch.randn(n, n, generator=gen, dtype=D) for _ in range(max(mat) + 1)]
    g = []
    for k in range(len(mat)):
        g.append(torch_ops.linear(inputs(g, k, n, torch), w[mat[k]], 1, 1, factor=sig[k] / math.sqrt(n),
                                  transpose=tr[k]))
    return g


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
            assert abs(theta[2][1] - 0.9) < 5e-3                   # b* = sigma of the backward use of W1
            assert abs(theta[3][1]) > 0.05                           # and a nonzero Ż for W0ᵀ
            assert abs(targets[0]) > 0.3 and abs(targets[1]) > 0.1   # GIA predicts 0 for both
        else:
            assert all(abs(b) < 5e-3 for _, b in theta)            # every Ż coefficient vanishes: GIA
            assert abs(targets[0]) < 5e-3 and abs(targets[1]) < 5e-3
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


def _cls_g(mat, tr, s):
    return 2 * mat[s] + int(tr[s])


def _opp_g(mat, tr, s):
    return 2 * mat[s] + 1 - int(tr[s])


def _chol_rec_c(gram, cl, k, s, memo):
    """`Programs.cholRec` with a class map cl (division by 0 read as 0)."""
    key = (k, s)
    if key in memo:
        return memo[key]
    if s < k:
        if cl[s] == cl[k]:
            acc = sum(_chol_rec_c(gram, cl, s, t, memo) * _chol_rec_c(gram, cl, k, t, memo)
                      for t in range(s) if cl[t] == cl[k])
            piv = _chol_rec_c(gram, cl, s, s, memo)
            val = (gram[k][s] - acc) / piv if piv != 0 else 0.0
        else:
            val = 0.0
    elif s == k:
        acc = sum(_chol_rec_c(gram, cl, k, t, memo) ** 2 for t in range(k) if cl[t] == cl[k])
        val = math.sqrt(max(gram[k][k] - acc, 0.0))
    else:
        val = 0.0
    memo[key] = val
    return val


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
    assert "NonDegenerateG" in NETSOR_GENERAL_MASTER_THEOREM.lean_identity
    assert "FwdThenBwd" not in NETSOR_GENERAL_MASTER_THEOREM.lean_identity
    assert "NonDegenerate mat σ φ K →" in NETSOR_GENERAL_SPECIAL_CASES.lean_identity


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
    assert np.allclose(_stats_t("reuse", z[:4], np), _stats_t("reuse", z3, np), atol=5e-3)
    assert abs(c[2, 1] - 0.9 * L[1, 1]) < 5e-3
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
