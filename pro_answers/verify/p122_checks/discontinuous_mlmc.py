"""Referee refinement of P122 §3-§4: plain antithetic MLMC (split samples at every stage) with sample maps that are
(a) smooth, (b) Lipschitz with a kink (the forward clamp q/max(|q|, c)), (c) discontinuous (a clamp Jacobian, as in
backward/curvature integrands). Population maps are smooth in every case (Gaussian smoothing). Prediction: (a), (b)
E Delta^2 ~ N^-2 ((3.4) needs only population H and the sample map's L^2 Lipschitz constant v); (c) ~ N^-3/2 (the
noise term is L^2-Holder-1/2: ||G_A(X_F) - G_A(X_A)||_2 ~ N^-1/2 (N^-1/2)^1/2). beta = 3/2 > 1 still gives a
finite-variance, finite-expected-cost unbiased estimator (3.13), with no likelihood ratio and no score tree.
Part 1: scalar chain with exact reference; part 2: a 2x2 covariance chain through the clamp and its Jacobian."""
import math
import numpy as np
from scipy import special, stats
from common import check, summary, A_of

rng = np.random.default_rng(4122)
J, A_, B_ = 3, 0.8, 0.5
MAPS = {
    "smooth  f = a tanh(x+Z) + b x": (lambda x, z: A_ * np.tanh(x + z) + B_ * x, None),
    "kink    f = a (x+Z)_+ + b x": (lambda x, z: A_ * np.maximum(x + z, 0) + B_ * x,
                                    lambda x: A_ * (x * stats.norm.cdf(x) + stats.norm.pdf(x)) + B_ * x),
    "jump    f = a 1{x+Z>0} + b x": (lambda x, z: A_ * (x + z > 0) + B_ * x, lambda x: A_ * stats.norm.cdf(x) + B_ * x),
}
G = lambda x: np.sin(2 * x)
X0 = 0.3


def run_level(f, N, R, split=True):
    xF = xA = xB = np.full(R, X0)
    for _ in range(J):
        Z = rng.standard_normal((R, 2 * N))
        nF = f(xF[:, None], Z).mean(1)
        if split:
            xA, xB = f(xA[:, None], Z[:, :N]).mean(1), f(xB[:, None], Z[:, N:]).mean(1)
        else:
            xA, xB = (f(x[:, None], rng.standard_normal((R, N))).mean(1) for x in (xA, xB))
        xF = nF
    return G(xF) - (G(xA) + G(xB)) / 2


def plug(f, N, R):
    x = np.full(R, X0)
    for _ in range(J):
        x = f(x[:, None], rng.standard_normal((R, N))).mean(1)
    return G(x)


slopes = {}
for lab, (f, mu) in MAPS.items():
    Ns = [4, 16, 64, 256, 1024]
    V = [np.mean(run_level(f, N, 400_000 // max(1, N // 16)) ** 2) for N in Ns]
    sl = np.polyfit(np.log(Ns[2:]), np.log(V[2:]), 1)[0]      # asymptotic range N = 64..1024
    slopes[lab] = sl
    print(f"   {lab}: N^2 E Delta^2 = {[f'{N * N * v:.3e}' for N, v in zip(Ns, V)]}, slope {sl:.3f}", flush=True)
check("(a) smooth sample map: E Delta^2 ~ N^-2", abs(slopes[list(MAPS)[0]] + 2) < 0.1, f"{slopes[list(MAPS)[0]]:.3f}")
check("(b) Lipschitz kink (forward clamp type): still N^-2, as (3.4) predicts", abs(slopes[list(MAPS)[1]] + 2) < 0.1,
      f"{slopes[list(MAPS)[1]]:.3f}")
check("(c) jump (clamp-Jacobian type): N^-3/2, not the per-sample h^1 of the answer's §4.2", abs(slopes[list(MAPS)[2]] + 1.5) < 0.1,
      f"{slopes[list(MAPS)[2]]:.3f}")

# unbiased single-term estimator for the jump map, p_k ~ 2^-1.25 k (V_k/p_k ~ 2^-k/4, p_k c_k ~ 2^-k/4: both summable)
f, mu = MAPS[list(MAPS)[2]]
x = X0
for _ in range(J):
    x = mu(x)
REF = G(x)
N0, r = 4, 1.25
q = 2 ** -r
NR = 3_000_000
K = rng.geometric(1 - q, NR) - 1
Zs, cost = np.empty(NR), 0
for k in np.unique(K):
    idx = np.where(K == k)[0]
    pk = (1 - q) * q ** k
    if k == 0:
        val = plug(f, N0, len(idx))
        cost += N0 * len(idx)
    else:
        Nc = N0 * 2 ** (k - 1)
        val = np.concatenate([run_level(f, Nc, min(len(idx) - i, max(1, 4_000_000 // Nc)))
                              for i in range(0, len(idx), max(1, 4_000_000 // Nc))])
        cost += 2 * N0 * 2 ** k * len(idx)
    Zs[idx] = val / pk
zz = (Zs.mean() - REF) / (Zs.std() / math.sqrt(NR))
pl = plug(f, N0, 1_000_000)
zp = (pl.mean() - REF) / (pl.std() / 1000)
check("(c) jump map: randomised antithetic MLMC is unbiased (exact reference)", abs(zz) < 4,
      f"E Z {Zs.mean():.5f} ± {Zs.std() / math.sqrt(NR):.5f} vs {REF:.5f}, z {zz:.2f}; Var Z {Zs.var():.3f}; "
      f"E work/N0 {cost / NR / N0:.2f} (theory {(1 - q) * (1 + 2 * (2 * q) / (1 - 2 * q)):.2f})")
check("control: the N0 = 4 plug-in is biased", abs(zp) > 10, f"z {zp:.1f}")

# part 2: 2x2 covariance chain through the clamp. q = A(C) Z in R^2 (positions), psi(q) = q / max(|q|, c).
EPS, AL2, CC = 0.1, 0.5, 1.0
C0 = np.array([[1.0, 0.4], [0.4, 0.8]])


def clamp_maps(C, Z, kind):
    q = np.einsum("rab,rnb->rna", A_of(C, EPS), Z)
    nq = np.linalg.norm(q, axis=-1, keepdims=True)
    if kind == "forward":
        y = q / np.maximum(nq, CC)
        h = y[..., :, None] * y[..., None, :]
    elif kind == "jacobian":                                   # J = (I - 1{|q|>c} qq^T/|q|^2) / max(|q|, c)
        u = q / nq
        Jm = (np.eye(2) - (nq > CC)[..., None] * u[..., :, None] * u[..., None, :]) / np.maximum(nq, CC)[..., None]
        h = Jm @ np.swapaxes(Jm, -1, -2)
    else:                                                      # smooth control: q / sqrt(|q|^2 + c^2)
        y = q / np.sqrt(nq ** 2 + CC ** 2)
        h = y[..., :, None] * y[..., None, :]
    return C + AL2 * h.mean(1)


def level2(N, R, kind):
    XF = XA = XB = np.broadcast_to(C0, (R, 2, 2)).copy()
    for _ in range(J):
        Z = rng.standard_normal((R, 2 * N, 2))
        XF, XA, XB = clamp_maps(XF, Z, kind), clamp_maps(XA, Z[:, :N], kind), clamp_maps(XB, Z[:, N:], kind)
    g = lambda X: X[:, 0, 1] / np.sqrt(X[:, 0, 0] * X[:, 1, 1])
    return g(XF) - (g(XA) + g(XB)) / 2


for kind, target in (("smooth", -2), ("forward", -2), ("jacobian", -1.5)):
    Ns = [4, 16, 64, 256, 1024]
    V = [np.mean(level2(N, 200_000 // max(1, N // 8), kind) ** 2) for N in Ns]
    sl = np.polyfit(np.log(Ns[2:]), np.log(V[2:]), 1)[0]
    print(f"   clamp chain, {kind}: N^2 E Delta^2 = {[f'{N * N * v:.3e}' for N, v in zip(Ns, V)]}, slope {sl:.3f}", flush=True)
    check(f"clamp chain ({kind} sample map): E Delta^2 ~ N^{target}", abs(sl - target) < 0.12, f"slope {sl:.3f}")
summary()
