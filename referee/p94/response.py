"""P94 referee: Monte Carlo of F(h) = E Phi(h + G), G ~ N(0, I), against the answer's linear + cubic theory.

Phi is the executed damped quintic (5 steps, eps = delta). Antithetic pairs (Phi odd) and common random numbers across
amplitudes. Reports per law: j (Stein), the directional cubic coefficient (Hermite), the measured relative error
against the bound M kappa_3 r^3 / (r j) of (3.1), and the 10% window in effective SNR rho*s = |h| / sqrt(tr Sigma).
"""
import math
import sys

import numpy as np

COEF = (3.4445, -4.7750, 2.0315)
K3 = (1 + 4 * math.exp(-1.5)) / (3 * math.sqrt(2 * math.pi))


def phi(x, delta=0.0):
    """Batched Phi_delta on (..., m, n) via the SVD (same map as `newton_schulz.orthogonalise` in exact arithmetic)."""
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    t = s / (np.linalg.norm(x, axis=(-2, -1))[..., None] + delta)
    for _ in range(5):
        t = COEF[0] * t + COEF[1] * t ** 3 + COEF[2] * t ** 5
    return (u * t[..., None, :]) @ vt


def response(u, amps, n, delta, rng, chunk=100_000):
    """Mean of Phi(a u + G) per amplitude a, Stein j = E<Phi(G), G>/d, Hermite cubic C(u) = E[Phi(G)(l^3 - 3l)]/6."""
    d = u.size
    sums = np.zeros((len(amps),) + u.shape)
    sq = np.zeros(len(amps))
    jsum = csum = 0.0
    cvec = np.zeros(u.shape)
    done = 0
    while done < n:
        g = rng.standard_normal((chunk,) + u.shape)
        f0 = phi(g, delta)
        ell = np.einsum("bij,ij->b", g, u)
        jsum += np.einsum("bij,bij->", f0, g)
        cvec += np.einsum("bij,b->ij", f0, ell ** 3 - 3 * ell)
        for i, a in enumerate(amps):
            pair = (phi(a * u + g, delta) - phi(-a * u + g, delta)) / 2      # antithetic, odd Phi
            sums[i] += pair.sum(0)
            sq[i] += np.einsum("bij,ij->b", pair, u).__pow__(2).sum()
        done += chunk
    mean = sums / done
    gain = np.einsum("aij,ij->a", mean, u)
    gain_se = np.sqrt(sq / done - gain ** 2) / math.sqrt(done)
    return mean, gain, gain_se, jsum / (done * d), cvec / (6 * done)


def report(name, u, delta, n, amps, k):
    rng = np.random.default_rng(1)
    u = u / np.linalg.norm(u)
    d = u.size
    mean, gain, se, j, cub = response(u, amps, n, delta, rng)
    kc = float(np.einsum("ij,ij->", cub, u))            # directional cubic coefficient <C(u), u>
    print(f"\n== {name}: d = {d}, delta = {delta}, n = {n}")
    print(f"j (Stein) = {j:.5f}   <C(u),u> = {kc:+.5f} (Hermite)   ||C(u)|| = {np.linalg.norm(cub):.5f}"
          f"   cubic ratio <C,u>/j = {kc / j:+.5f}")
    M = 1.25 * math.sqrt(k)
    rows = []
    for a, m, g, s in zip(amps, mean, gain, se):
        rel = np.linalg.norm(m - a * j * u) / (a * j)
        eff = g / (a * j)
        pred3 = 1 + kc / j * a * a                          # linear + cubic prediction of the efficiency
        bound = M * K3 * a ** 2 / j                         # (3.1) relative-error bound, isotropic, r = a
        rows.append((a, rel, eff))
        print(f"a={a:6.3f} rho*s={a / math.sqrt(d):.4f}  eff={eff:.4f}+-{s / (a * j):.4f}  1+Ca^2/j={pred3:.4f}"
              f"  rel.err={rel:.4f}  bound(3.1)={bound:.3g}  bound/actual={bound / max(rel, 1e-9):.3g}")
    a10 = np.interp(0.1, [1 - e for _, _, e in rows], [a for a, _, _ in rows])
    print(f"10% efficiency loss at a = {a10:.3f}: rho*s = {a10 / math.sqrt(d):.4f}; raw s at beta 0.5: "
          f"{a10 / math.sqrt(d) / 1.309307:.4f}, at 0.95: {a10 / math.sqrt(d) / 5.736240:.4f}")
    return j, kc, a10


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400_000
    offset = np.random.default_rng(0).standard_normal((8, 8))
    amps = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    out = {}
    out["8x8 gaussian u"] = report("8x8, generic direction (the run's offset law)", offset, 0.0, n, amps, 8)
    out["8x8 eps"] = report("8x8, generic direction, delta = 0.3", offset, 0.3, n, amps, 8)
    out["8x8 rank1"] = report("8x8, rank-one direction", np.outer(np.ones(8), np.ones(8)), 0.0, n, amps, 8)
    vec = report("1x8 vector (Theorem 7 closed form)", np.ones((1, 8)), 0.0, n, [0.25, 0.5, 1.0, 2.0, 3.0], 1)
    # Theorem 7: L_d(t) = E exp(-t^2 U / 2), U ~ Beta(1/2, (d+1)/2); j_d = B(1/2, (d+1)/2)/sqrt(2 pi) * q(1)
    from scipy import special, stats
    q1 = 1.0
    for _ in range(5):
        q1 = COEF[0] * q1 + COEF[1] * q1 ** 3 + COEF[2] * q1 ** 5
    jd = q1 * special.beta(0.5, 4.5) / math.sqrt(2 * math.pi)
    print(f"\nTheorem 7, d = 8: j = {jd:.5f} (MC {vec[0]:.5f}); cubic ratio -1/(2(d+2)) = {-1 / 20:.5f} (MC {vec[1] / vec[0]:+.5f})")
    L = lambda t: stats.beta(0.5, 4.5).expect(lambda x: math.exp(-t * t * x / 2))
    from scipy.optimize import brentq
    print(f"Theorem 7 10% point t = {brentq(lambda t: L(t) - 0.9, 0.1, 10):.3f} (MC {vec[2]:.3f})")
