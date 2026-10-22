"""Deterministic numerical checks for cross_arch_constants.md and cross_arch_conversion.md."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

LAM = np.exp(np.linspace(np.log(1e-7), 0.0, 3000))            # curvature grid, seven decades
DLOG = np.log(LAM[1]) - np.log(LAM[0])
CS = np.exp(np.linspace(np.log(1e-6), 0.0, 3000))             # rate grid up to the stability edge 1 / max(LAM)
T_QUAD, B_QUAD = 20000, 1.0
SEEDS = (0, 1, 2)


def _measures(alpha):
    return alpha * LAM ** alpha * DLOG, LAM * DLOG               # mu weights, nu weights (per-mode noise times lambda)


def risk(cs, alpha, T=T_QUAD, B=B_QUAD):
    mu_w, nu_w = _measures(alpha)
    r = 1 - cs[:, None] * LAM[None, :]
    decay = r ** (2 * T)
    return decay @ mu_w + (cs / B) * (((1 - decay) / (2 - cs[:, None] * LAM[None, :])) @ nu_w)


def best(alpha, B=B_QUAD):
    rs = risk(CS, alpha, B=B)
    i = rs.argmin()
    return CS[i], rs[i]


def exposure_law(alpha, frac):
    return frac ** (1 / (alpha + 1) - 0.5)


def exposure_ratio(alpha, frac):
    """Optimal base constant at exposure ``frac`` over the dense one (the sqrt(B_g) of the effective rate divided out)."""
    return best(alpha, B=B_QUAD * frac)[0] / best(alpha)[0] / np.sqrt(frac)


def phi(alpha, delta):
    return (np.exp(-alpha * delta) + alpha * np.exp(delta)) / (1 + alpha)


def regret_ratio(alpha, delta):
    c_star, r_star = best(alpha)
    return risk(np.array([c_star * np.exp(delta)]), alpha)[0] / r_star


def _adam(p, grad, state, lr, t, b1=0.9, b2=0.99, eps=1e-8):
    state[0] = b1 * state[0] + (1 - b1) * grad
    state[1] = b2 * state[1] + (1 - b2) * grad ** 2
    p -= lr * (state[0] / (1 - b1 ** t)) / (np.sqrt(state[1] / (1 - b2 ** t)) + eps)


def gate_runs(c1, c2, c_g, gated, seeds=SEEDS, d=32, T=400, B=16, noise=0.5, f2=1.0):
    """Terminal test losses of the two-group bilinear model y1 = diag(g) W1 x, y2 = W2 x, shape (grid, seeds): ``c1``,
    ``c2``, ``c_g`` broadcast to one leading grid axis (a seed's data stream does not depend on the constants, so the
    grid shares it exactly). Matrix lr c / d (fan-in rule), gate lr c_g; group 2 sees the first ``f2 * B`` samples."""
    c1, c2, c_g = np.broadcast_arrays(np.atleast_1d(np.asarray(c1, float)), np.asarray(c2, float),
                                      np.asarray(c_g, float))
    G, S = c1.shape[0], len(seeds)
    n2 = int(round(f2 * B))
    if not 1 <= n2 <= B:
        raise ValueError(f"exposure {f2} gives {n2} of {B} samples")
    rngs = [np.random.default_rng(seed) for seed in seeds]
    W1s = np.stack([rng.standard_normal((d, d)) / np.sqrt(d) for rng in rngs])
    W2s = np.stack([rng.standard_normal((d, d)) / np.sqrt(d) for rng in rngs])
    W1, W2, g = np.zeros((G, S, d, d)), np.zeros((G, S, d, d)), np.ones((G, S, d))
    s1, s2, sg = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
    lr1, lr2, lrg = (c1 / d)[:, None, None, None], (c2 / d)[:, None, None, None], c_g[:, None, None]
    for t in range(1, T + 1):
        x = np.stack([rng.standard_normal((B, d)) for rng in rngs])                      # (S, B, d)
        y1 = x @ W1s.transpose(0, 2, 1) + noise * np.stack([rng.standard_normal((B, d)) for rng in rngs])
        y2 = x @ W2s.transpose(0, 2, 1) + noise * np.stack([rng.standard_normal((B, d)) for rng in rngs])
        xT, x2 = x.transpose(0, 2, 1)[None], x[:, :n2]                                 # (1, S, d, B), (S, n2, d)
        h1 = (W1 @ xT).transpose(0, 1, 3, 2)                                          # (G, S, B, d)
        e1 = h1 * g[:, :, None, :] - y1
        e2 = (W2 @ x2.transpose(0, 2, 1)[None]).transpose(0, 1, 3, 2) - y2[:, :n2]
        _adam(W1, (e1 * g[:, :, None, :]).transpose(0, 1, 3, 2) @ x[None] / B, s1, lr1, t)
        _adam(W2, e2.transpose(0, 1, 3, 2) @ x2[None] / n2, s2, lr2, t)
        if gated:
            _adam(g, (e1 * h1).mean(2), sg, lrg, t)
    xt = np.stack([rng.standard_normal((4096, d)) for rng in rngs])
    xtT = xt.transpose(0, 2, 1)[None]
    r1 = (W1 @ xtT).transpose(0, 1, 3, 2) * g[:, :, None, :] - xt @ W1s.transpose(0, 2, 1)
    r2 = (W2 @ xtT).transpose(0, 1, 3, 2) - xt @ W2s.transpose(0, 2, 1)
    return (r1 ** 2).mean((2, 3)) + (r2 ** 2).mean((2, 3))


def gate_losses(c1, c2, c_g, gated, f2=1.0, T=400):
    """Seed-averaged `gate_runs`."""
    return gate_runs(c1, c2, c_g, gated, f2=f2, T=T).mean(1)


def gate_loss(c1, c2, c_g, gated, f2=1.0, T=400):
    return float(gate_losses(c1, c2, c_g, gated, f2=f2, T=T)[0])


def log_search(f, lo, hi, per_decade=12, refine=9):
    """Two-stage logarithmic search of a grid-vectorised ``f``; the flag reports whether both argmins are interior."""
    coarse = np.exp(np.linspace(np.log(lo), np.log(hi), int(round(per_decade * np.log10(hi / lo))) + 1))
    fc = np.asarray(f(coarse))
    i = int(fc.argmin())
    step = np.log(coarse[1] / coarse[0])
    fine = np.exp(np.linspace(np.log(coarse[i]) - step, np.log(coarse[i]) + step, refine))
    ff = np.asarray(f(fine))
    j = int(ff.argmin())
    bracketed = 0 < i < len(coarse) - 1 and 0 < j < refine - 1
    return float(fine[j]), float(ff[j]), bracketed


@lru_cache(maxsize=None)
def a_optimum(per_decade=12):
    """A's shared optimum (both groups at one constant, no gate)."""
    return log_search(lambda c: gate_losses(c, c, 0.0, False), 0.005, 1.0, per_decade)


@lru_cache(maxsize=None)
def gated_optimum(c_g, per_decade=12):
    """The gated group's own optimum (c1, loss, bracketed) at c2 = cA."""
    return log_search(lambda c: gate_losses(c, a_optimum(per_decade)[0], c_g, True), 1e-4, 0.1, per_decade)


@lru_cache(maxsize=None)
def gate_toy(c_g, per_decade=12):
    """A's shared optimum, then B with the gate at ``c_g``: zero-shot loss, the best global scalar (on both matched
    groups and the gate) and the per-group optimum. The two groups are independent (disjoint parameters, additive
    loss), so B's per-group optimum is the gated group's own search at c2 = cA."""
    cA, lossA, a_bracketed = a_optimum(per_decade)
    zero = gate_loss(cA, cA, c_g, True)
    scalar, scalar_loss, s_bracketed = log_search(lambda s: gate_losses(s * cA, s * cA, s * c_g, True), 0.05, 2.0,
                                                  per_decade)
    c1, pergroup_loss, c1_bracketed = gated_optimum(c_g, per_decade)
    return dict(cA=cA, lossA=lossA, zero_shot=zero, scalar=scalar, scalar_loss=scalar_loss, pergroup=(c1, cA),
                pergroup_loss=pergroup_loss, bracketed=(a_bracketed, s_bracketed, c1_bracketed))


def duration_alpha(alpha):
    """alpha estimated from the dense group's optimum at T and 2T: c*_T ~ T^(-alpha/(alpha+1)) (an A-side sweep)."""
    c1, c2 = best(alpha)[0], CS[risk(CS, alpha, T=2 * T_QUAD).argmin()]
    p = np.log(c1 / c2) / np.log(2)
    return p / (1 - p)


def exposure_conversion(alpha, frac):
    """Regrets (exact risk) of the exposed group's zero-shot and converted base constants, the conversion using the
    A-estimated alpha; the risk's argument is the effective rate c sqrt(B_g), so a base constant c maps to c sqrt(frac)."""
    c_dense = best(alpha)[0]
    rs = risk(CS, alpha, B=B_QUAD * frac)
    opt = rs.min()
    at = lambda rho: risk(np.array([rho]), alpha, B=B_QUAD * frac)[0]
    converted = c_dense * np.sqrt(frac) * exposure_law(duration_alpha(alpha), frac)
    return dict(zero_shot=at(c_dense * np.sqrt(frac)) - opt, converted=at(converted) - opt, optimum=opt)


def gate_conversion(c_g):
    """Gate toy: the additive sum rule c1 = cA - c_g (both groups move an output coordinate by E|.| = 0.8 per unit
    constant: the matrix by E|x| through its aligned sign step, the gate by E|y1| at the fit) against the gated group's
    own optimum at c2 = cA."""
    cA = a_optimum()[0]
    converted = max(cA - c_g, 1e-4)
    c1, opt, bracketed = gated_optimum(c_g)
    converted_loss = gate_loss(converted, cA, c_g, True)
    return dict(cA=cA, converted=converted, c1=c1, bracketed=bracketed, optimum=opt, converted_loss=converted_loss,
                zero_shot=gate_loss(cA, cA, c_g, True) - opt, converted_regret=converted_loss - opt)


@lru_cache(maxsize=None)
def adam_alpha():
    """The Adam toy's alpha from the dense group's optimum at T = 400 and 800 (the A-side two-horizon sweep)."""
    cA = a_optimum()[0]
    c_long = log_search(lambda c: gate_losses(c, c, 0.0, False, T=800), cA / 8, cA, per_decade=8)[0]
    p = np.log(cA / c_long) / np.log(2)
    return float(p / (1 - p))


def exposure_adam(f2, B=16):
    """Adam toy with group 2 at exposure f2 (realised as round(f2 B) / B samples): zero-shot (cA), the conversion
    cA f^(1/(alpha+1) - 1/2) with alpha from `adam_alpha`, and group 2's own optimum."""
    cA = a_optimum()[0]
    realised = round(f2 * B) / B
    converted = cA * exposure_law(adam_alpha(), realised)
    c2, opt, bracketed = log_search(lambda c: gate_losses(cA, c, 0.0, False, f2=realised), 0.005, 1.0, per_decade=8)
    return dict(cA=cA, exposure=realised, converted=converted, c2=c2, bracketed=bracketed,
                zero_shot=gate_loss(cA, cA, 0.0, False, f2=realised) - opt,
                converted_regret=gate_loss(cA, converted, 0.0, False, f2=realised) - opt)


def lanczos_quadrature(matvec, v, k):
    """k-node Gauss quadrature (nodes, weights) of the spectral measure of ``v`` under the symmetric operator
    ``matvec`` (Lanczos with full reorthogonalisation; weights sum to |v|^2)."""
    q = [v / np.linalg.norm(v)]
    a, b = [], []
    for j in range(k):
        w = matvec(q[j])
        a.append(q[j] @ w)
        w = w - a[j] * q[j] - (b[j - 1] * q[j - 1] if j else 0)
        w = w - np.stack(q).T @ (np.stack(q) @ w)
        if j == k - 1:
            break
        b.append(np.linalg.norm(w))
        q.append(w / b[j])
    theta, y = np.linalg.eigh(np.diag(a) + np.diag(b, 1) + np.diag(b, -1))
    return theta, (v @ v) * y[0] ** 2


def spectral_probe(alpha=0.5, d=300, k=40, T=2000, noise_share=0.5, draws=64, seed=0):
    """Lanczos estimate of the risk's noiseless term F(c) = int (1 - c lambda)^(2T) d mu from the initial gradient
    g0 = H e (whose spectral measure is 2 lambda mu), exact and with minibatch noise xi ~ N(0, s^2 I) whose spectral
    mass is ``noise_share`` of g0's; the noisy estimator subtracts the quadrature of (g1 - g2)/sqrt(2). Relative errors."""
    rng = np.random.default_rng(seed)
    lam = np.exp(np.linspace(np.log(1e-4), 0.0, d))
    w = alpha * lam ** alpha * (np.log(lam[1]) - np.log(lam[0]))                      # mu weights
    Q = np.linalg.qr(rng.standard_normal((d, d)))[0]
    H = Q @ np.diag(lam) @ Q.T
    g0 = Q @ (lam * np.sqrt(2 * w / lam))                                              # (v_i . g0)^2 = 2 lam_i w_i
    c = best(alpha)[0] * T_QUAD / T                                                    # the same c T as the exact risk
    f = lambda t: (1 - c * t) ** (2 * T) / (2 * t)
    exact = w @ (1 - c * lam) ** (2 * T)
    est = lambda v: (lambda th, wt: wt @ f(np.maximum(th, lam[0])))(*lanczos_quadrature(lambda x: H @ x, v, k))
    s = np.sqrt(noise_share * (g0 @ g0) / d)
    single, corrected = [], []
    for _ in range(draws):
        g1, g2 = g0 + s * rng.standard_normal(d), g0 + s * rng.standard_normal(d)
        single.append(est(g1))
        corrected.append(est(g1) - est((g1 - g2) / np.sqrt(2)))
    return dict(noiseless=est(g0) / exact - 1, single=np.mean(single) / exact - 1, corrected=np.mean(corrected) / exact - 1,
                corrected_sd=np.std(corrected) / exact)


if __name__ == "__main__":
    for alpha in (0.5, 9 / 16, 1.0, 2.0):
        print(f"alpha={alpha:.4f}: " + "  ".join(
            f"k/N={f:.4f}: {exposure_ratio(alpha, f):.4f} (law {exposure_law(alpha, f):.4f})" for f in (0.5, 1 / 8, 1 / 32)))
    for alpha in (0.5, 1.0, 2.0):
        print(f"alpha={alpha}: " + "  ".join(
            f"d={d:+.1f}: {regret_ratio(alpha, d):.4f} (phi {phi(alpha, d):.4f})" for d in (-1.0, -0.5, 0.5, 1.0)))
    for c_g in (0.1, 0.3):
        r = gate_toy(c_g)
        print(f"gate c_g={c_g}: A c*={r['cA']:.3f} loss {r['lossA']:.4f}; zero-shot {r['zero_shot']:.4f} "
              f"(regret {r['zero_shot'] - r['pergroup_loss']:+.4f}); scalar s={r['scalar']:.2f} loss {r['scalar_loss']:.4f} "
              f"(regret {r['scalar_loss'] - r['pergroup_loss']:+.4f}); per-group ({r['pergroup'][0]:.4f}, {r['pergroup'][1]:.4f}) "
              f"loss {r['pergroup_loss']:.4f}; bracketed {r['bracketed']}")
    print("alpha-hat from the dense two-horizon sweep:", {a: round(duration_alpha(a), 3) for a in (0.5, 1.0, 2.0)})
    for alpha in (0.5, 2.0):
        print(f"exposure conversion alpha={alpha}: " + "  ".join(
            f"k/N={f:.4f}: converted/zero-shot regret {r['converted'] / r['zero_shot']:.5f}"
            for f in (1 / 8, 1 / 32) for r in [exposure_conversion(alpha, f)]))
    for c_g in (0.03, 0.1, 0.3):
        r = gate_conversion(c_g)
        print(f"gate conversion c_g={c_g}: converted c1 {r['converted']:.4f} loss {r['converted_loss']:.4f} vs optimum "
              f"{r['c1']:.4f} loss {r['optimum']:.4f}; regret zero-shot {r['zero_shot']:.5f} converted {r['converted_regret']:.5f}")
    for f2 in (0.25, 0.125):
        r = exposure_adam(f2)
        print(f"Adam toy alpha-hat {adam_alpha():.2f}; exposure {r['exposure']}: converted c2 {r['converted']:.4f} vs optimum "
              f"{r['c2']:.4f} (bracketed {r['bracketed']}); regret zero-shot {r['zero_shot']:.5f} converted {r['converted_regret']:.5f}")
    print("spectral probe:", {k: round(float(v), 4) for k, v in spectral_probe().items()})
