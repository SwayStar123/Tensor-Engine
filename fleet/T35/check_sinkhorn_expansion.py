"""F200-T35: numpy check of the Sinkhorn perturbation expansion around the uniform matrix (REPORT.md), any n.

Run: python fleet/T35/check_sinkhorn_expansion.py   (exit 0 = every claim held and the negative control failed).
`executed` mirrors `tensor_engine.torch_ops.sinkhorn` line for line (complex-safe, for complex-step Jacobians).
"""
from __future__ import annotations

import sys

import numpy as np

H0 = 0.2                    # the expansion's premise: h = max |P Z P| <= H0
C1, C2, CJ0, CJ1 = 2.5, 16.0, 3.2, 7.0      # REPORT.md's remainder constants
SIZES = (2, 3, 4, 8, 16, 32)


def executed(z, iters=20, eps=0.0):
    e = np.exp(z - z.real.max(axis=-1, keepdims=True))
    x = e / e.sum(axis=-1, keepdims=True) + eps
    x = x / (x.sum(axis=-2, keepdims=True) + eps)
    for _ in range(iters - 1):
        x = x / (x.sum(axis=-1, keepdims=True) + eps)
        x = x / (x.sum(axis=-2, keepdims=True) + eps)
    return x


def centre(m):
    """P m P: the doubly centred part."""
    return m - m.mean(-1, keepdims=True) - m.mean(-2, keepdims=True) + m.mean((-2, -1), keepdims=True)


def jacobian(z, iters=20, eps=0.0):
    """d vec(B) / d vec(Z) by complex step (exact to rounding)."""
    n = z.shape[0]
    cols = []
    for k in range(n * n):
        d = np.zeros(n * n, dtype=complex)
        d[k] = 1e-30j
        cols.append(executed(z + d.reshape(n, n), iters, eps).imag.ravel() / 1e-30)
    return np.stack(cols, axis=1)


def logits(n, h, kind, rng):
    """A doubly centred matrix with max |entry| = h."""
    if kind == "gauss":
        m = rng.standard_normal((n, n))
    elif kind == "sign":
        m = rng.choice([-1.0, 1.0], size=(n, n))
    elif kind == "diag":
        m = np.eye(n)
    elif kind == "rank1":
        m = np.outer(rng.standard_normal(n), rng.standard_normal(n))
    else:   # one hot entry
        m = np.zeros((n, n))
        m[0, 0] = 1.0
    m = centre(m)
    if np.abs(m).max() < 1e-9:      # a sign draw that centres to zero
        return logits(n, h, "gauss", rng)
    return m * (h / np.abs(m).max())


def phi(x):
    return np.expm1(x) - x


def readings(n, zh, iters):
    """Every claimed inequality at one doubly centred zh: name -> (observed, bound)."""
    h = np.abs(zh).max()
    b_lim = executed(zh, 4000)
    nb = n * b_lim
    w = np.log(nb)
    out = {}
    out["W <= 1.5 h"] = (np.abs(w).max(), 1.5 * h)
    out["R1 <= 2.5 h^2"] = (np.abs(nb - 1 - zh).max(), C1 * h ** 2)
    r2 = np.abs(nb - 1 - zh - centre(zh ** 2 / 2)).max()
    out["R2 <= 16 h^3"] = (r2, C2 * h ** 3)
    out["useful: R2 <= |nB - 1| / 4"] = (r2, np.abs(nb - 1).max() / 4)
    # finite iterations, eps = 0: |log(B_T / B_inf)| <= tanh(h)^(2T-1) osc(column potential), any h
    v = (w - zh).mean(axis=0)
    for t in sorted({1, 2, 3, iters}):
        gap = np.abs(np.log(executed(zh, t) / b_lim)).max()
        out[f"T={t} <= tanh(h)^(2T-1) osc v"] = (gap, np.tanh(h) ** (2 * t - 1) * (v.max() - v.min()) + 1e-12)
    out[f"T={iters} iteration gap <= 1e-9 (negligible)"] = (np.abs(np.log(executed(zh, iters) / b_lim)).max(), 1e-9)
    if n <= 16:
        pp = np.kron(np.eye(n) - 1 / n, np.eye(n) - 1 / n)
        nj = n * jacobian(zh, iters)
        out["J0: ||nJ - PxP||_2 <= 3.2 h"] = (np.linalg.norm(nj - pp, 2), CJ0 * h)
        first = pp @ (np.eye(n * n) + np.diag(zh.ravel())) @ pp
        j1 = np.linalg.norm(nj - first, 2)
        out["J1: ||nJ - PxP(I + diag Zh)PxP||_2 <= 7 h^2"] = (j1, CJ1 * h ** 2)
        out["useful: J1 remainder <= ||nJ(0)||_2 / 4"] = (j1, 0.25)     # at n = 2 the first-order term is zero
        out["|J|_F: | ||nJ||_F - (n-1) | <= 3.2 h (n-1)"] = (abs(np.linalg.norm(nj) - (n - 1)), CJ0 * h * (n - 1))
    return out


def sweep(hs, iters=20, seed=0):
    """Worst observed / bound per claim over sizes, shapes and spreads; returns (worst ratios, violated names)."""
    rng = np.random.default_rng(seed)
    worst = {}
    for n in SIZES:
        for h in hs:
            for kind in ("gauss", "sign", "diag", "rank1", "hot"):
                for name, (seen, bound) in readings(n, logits(n, h, kind, rng), iters).items():
                    ratio = seen / bound
                    if ratio > worst.get(name, (0.0,))[0]:
                        worst[name] = (ratio, n, h, kind)
    return worst, sorted(k for k, v in worst.items() if not v[0] <= 1.0)


def orders(seed=1):
    """Log-log slopes of the remainders in h: 2 (R1), 3 (R2), 1 (J0), 2 (J1)."""
    rng = np.random.default_rng(seed)
    n = 8
    base = logits(n, 1.0, "gauss", rng)
    rows = []
    for h in (0.02, 0.04):
        r = readings(n, base * h, 20)
        rows.append([r[k][0] for k in ("R1 <= 2.5 h^2", "R2 <= 16 h^3", "J0: ||nJ - PxP||_2 <= 3.2 h",
                                       "J1: ||nJ - PxP(I + diag Zh)PxP||_2 <= 7 h^2")])
    return np.log2(np.array(rows[1]) / np.array(rows[0]))


def moments(n, sigma, draws, seed=2):
    """Monte Carlo of v = nB - 1 over i.i.d. N(0, sigma^2) logits: (E v, the four pair kinds' E[v_a v_b], E|JtJ|_aa)."""
    rng = np.random.default_rng(seed)
    v = n * executed(rng.standard_normal((draws, n, n)) * sigma) - 1
    pairs = {"same": (v[:, 0, 0] ** 2).mean(), "row": (v[:, 0, 0] * v[:, 0, 1]).mean(),
             "col": (v[:, 0, 0] * v[:, 1, 0]).mean(), "other": (v[:, 0, 0] * v[:, 1, 1]).mean()}
    return v.mean(), pairs


def predicted_pairs(n, sigma):
    p, q = 1 - 1 / n, -1 / n
    return {"same": sigma ** 2 * p * p, "row": sigma ** 2 * p * q, "col": sigma ** 2 * q * p, "other": sigma ** 2 * q * q}


def main():
    ok = True
    print("== 1. remainder bounds, h <= 0.2, n in", SIZES, "(worst observed / bound; must be <= 1)")
    worst, bad = sweep((0.01, 0.05, 0.1, 0.2))
    for name, (ratio, n, h, kind) in worst.items():
        print(f"  {name:55s} {ratio:9.3e}  at n={n} h={h} {kind}")
    print("  violated:", bad or "none")
    ok &= not bad

    print("== 2. orders in h (expect 2, 3, 1, 2)")
    slopes = orders()
    print("  slopes:", np.round(slopes, 3))
    ok &= bool(np.all(np.abs(slopes - np.array([2, 3, 1, 2])) < 0.1))

    print("== 3. eps > 0 (measured, not proved): n |B_eps - (1 - eps) B_0| / eps, expected O(n h)")
    rng = np.random.default_rng(3)
    for n in (4, 16, 32):
        zh = logits(n, 0.1, "gauss", rng)
        gap = n * np.abs(executed(zh, 20, 1e-6) - (1 - 1e-6) * executed(zh, 20)).max() / 1e-6
        print(f"  n={n:2d} h=0.1: {gap:.3f}  (n h = {n * 0.1:.1f})")
        ok &= gap <= 2 * n * 0.1

    print("== 4. Gaussian moments (leading order): E v = 0, E[v_a v_b] = sigma^2 P_ik P_jl")
    for n, sigma, draws in ((4, 0.03, 400000), (16, 0.03, 100000), (32, 0.03, 40000)):
        mean, pairs = moments(n, sigma, draws)
        want = predicted_pairs(n, sigma)
        noise = 6 * sigma ** 2 * (2 / draws) ** 0.5 + 3 * sigma ** 4      # 6 sd of a product moment + the O(sigma^4) term
        err = max(abs(pairs[k] - want[k]) for k in want)
        print(f"  n={n:2d} sigma={sigma}: |E v|={abs(mean):.2e}  max pair error {err:.2e} (allowed {noise:.2e}); "
              f"same {pairs['same']:.4e} vs {want['same']:.4e}")
        ok &= err <= noise and abs(mean) <= 1e-9

    print("== 5. negative control: large spread (h in 2, 4, 8), the same claims must fail")
    worst, bad = sweep((2.0, 4.0, 8.0))
    for name in bad:
        ratio, n, h, kind = worst[name]
        print(f"  FAILS {name:49s} {ratio:9.3e}  at n={n} h={h} {kind}")
    # the absolute bounds cannot fail there (B is bounded, C h^k is not): the failures are the proof's premise, the
    # truncation beating the uniform matrix, and the iteration count being enough
    needed = {"W <= 1.5 h", "useful: R2 <= |nB - 1| / 4", "useful: J1 remainder <= ||nJ(0)||_2 / 4",
              "T=20 iteration gap <= 1e-9 (negligible)"}
    print("  required failures missing:", sorted(needed - set(bad)) or "none")
    ok &= needed <= set(bad)
    held = [k for k in worst if k.startswith("T=") and "osc" in k and k not in bad]
    print("  the any-h contraction bound still holds at large spread:", len(held) == 4)
    ok &= len(held) == 4

    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
