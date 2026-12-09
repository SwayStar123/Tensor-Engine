"""Onset check for Thm 2.2 (F_rates.md): GD on one datum, MSE target 0, EoS multiplier -r.
(a) deep linear muP net f = (1/n) v^T W_L..W_1 h0, all layers trained;
(b) two-layer mean-field net f = (1/n) sum v_i tanh(a_i), a and v trained.
Reports tau - ln(eps/|f0|)/ln r and tau - (1/2) ln n / ln r (both should stay O(1), n-stable)."""
import sys
import numpy as np
from scipy.integrate import quad


def deep_linear(n, L, eta, eps, rng, tmax=200):
    h0 = rng.standard_normal(n)              # h0 = U xi, |xi| = 1
    v = rng.standard_normal(n)
    Ws = [rng.standard_normal((n, n)) / np.sqrt(n) for _ in range(L)]
    f0 = None
    for t in range(tmax):
        hs = [h0]
        for W in Ws:
            hs.append(W @ hs[-1])
        f = v @ hs[-1] / n
        if f0 is None:
            f0 = f
        if abs(f) >= eps:
            return t, f0
        gs = [None] * (L + 1)
        gs[L] = v
        for l in range(L, 0, -1):
            gs[l - 1] = Ws[l - 1].T @ gs[l]
        chi = f
        for l in range(1, L + 1):             # W_l <- W_l - eta chi g_l h_{l-1}^T / n
            Ws[l - 1] -= (eta * chi / n) * np.outer(gs[l], hs[l - 1])
        v = v - eta * chi * hs[L]
        h0 = h0 - eta * chi * gs[0]
    return None, f0


def two_layer(n, cu, cv, eps, rng, tmax=400):
    a = rng.standard_normal(n)
    v = rng.standard_normal(n)
    f0 = None
    for t in range(tmax):
        f = np.mean(v * np.tanh(a))
        if f0 is None:
            f0 = f
        if abs(f) >= eps:
            return t, f0
        a, v = a - cu * f * v / np.cosh(a) ** 2, v - cv * f * np.tanh(a)
    return None, f0


def report(tag, rows, r):
    for n, taus, f0s in rows:
        taus, f0s = np.array(taus, float), np.array(f0s)
        pred = np.log(EPS / np.abs(f0s)) / np.log(r)
        base = 0.5 * np.log(n) / np.log(r)
        print(f"{tag} n={n:7d} reps={len(taus)} mean tau={taus.mean():6.2f} "
              f"tau-pred: mean {np.mean(taus - pred):+.3f} sd {np.std(taus - pred):.3f} | "
              f"tau-0.5lnn/lnr: mean {np.mean(taus - base):+.3f} sd {np.std(taus - base):.3f}")


EPS = 0.05
if __name__ == "__main__":
    rng = np.random.default_rng(1)
    L, r = 2, 1.5
    eta = (r + 1) / (L + 2)                  # kappa* = |xi|^2 (eta_U + L eta_W + eta_v) = r + 1
    rows = []
    for n, reps in [(256, 200), (1024, 80), (4096, 20)]:
        out = [deep_linear(n, L, eta, EPS, rng) for _ in range(reps)]
        ok = [(t, f) for t, f in out if t is not None]
        print(f"  n={n}: {len(out) - len(ok)} of {len(out)} runs never reached eps")
        rows.append((n, [t for t, _ in ok], [f for _, f in ok]))
    report("deep-linear L=2 r=1.5", rows, r)

    e_sech4 = quad(lambda z: np.exp(-z * z / 2) / np.sqrt(2 * np.pi) / np.cosh(z) ** 4, -np.inf, np.inf)[0]
    e_tanh2 = quad(lambda z: np.exp(-z * z / 2) / np.sqrt(2 * np.pi) * np.tanh(z) ** 2, -np.inf, np.inf)[0]
    r2 = 1.6
    c = (r2 + 1) / (e_sech4 + e_tanh2)       # kappa* = c E[phi'^2] + c E[phi^2] (E v^2 = 1)
    print(f"E sech^4 = {e_sech4:.6f}, E tanh^2 = {e_tanh2:.6f}, c = {c:.6f}")
    rows = []
    for n, reps in [(10 ** 4, 2000), (10 ** 5, 1000), (10 ** 6, 300)]:
        out = [two_layer(n, c, c, EPS, rng) for _ in range(reps)]
        ok = [(t, f) for t, f in out if t is not None]
        print(f"  n={n}: {len(out) - len(ok)} of {len(out)} runs never reached eps")
        rows.append((n, [t for t, _ in ok], [f for _, f in ok]))
    report("two-layer tanh r=1.6", rows, r2)
