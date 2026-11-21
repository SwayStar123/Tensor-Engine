"""Mixed stacks at T=1 (one sign step, one sequence of S positions, scalar readout shared by positions, Q,K frozen =
uniform attention): units are 'a' (attention), 'm' (ReLU MLP) or 'am' (attention then MLP, writes summed per unit).
Finite-n simulation and the alpha=1 limit (1-D ODE in depth + S-dim Monte Carlo quadrature for the MLP amplitudes)."""
import sys
import numpy as np
from math import sqrt, pi

def Phi(x):                                    # Abramowitz-Stegun 7.1.26, |error| < 1.5e-7 (fast; no scipy here)
    z = np.abs(x) / sqrt(2)
    t = 1 / (1 + 0.3275911 * z)
    e = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-z * z)
    return 0.5 * (1 + np.sign(x) * e)
phi = lambda x: np.exp(-0.5 * x * x) / sqrt(2 * pi)
G1 = lambda u: phi(u) + u * Phi(u)
G2 = lambda u: (1 + u * u) * Phi(u) + u * phi(u)

relu = lambda x: np.maximum(x, 0)

def sim(n, kinds, c, S, rho_c, chi, par, q0, seed, causal=False, f32=np.float32):
    sV, sO, eV, eO, s1, s2, e1, e2 = par
    g = np.random.default_rng(seed)
    rms = lambda x: np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True))
    mean = lambda x, y: np.mean(x.astype(np.float64) * y, axis=-1)
    h1 = (sqrt(q0) * (sqrt(rho_c) * g.standard_normal(n) + sqrt(1 - rho_c) * g.standard_normal((S, n)))).astype(f32)
    r = g.standard_normal(n).astype(f32)
    P = (np.tril(np.ones((S, S))) / np.arange(1, S + 1)[:, None] if causal else np.full((S, S), 1.0 / S)).astype(f32)
    chi = np.asarray(chi, f32)[:, None]
    W = lambda s: (s / sqrt(n) * g.standard_normal((n, n), dtype=f32))
    subs = []                                   # (unit index, kind, dict)
    h = h1.copy()
    for l, kind in enumerate(kinds):
        for k in kind:
            b = dict(s=rms(h))
            b["v"] = h / b["s"]
            if k == "a":
                b["A"], b["B"] = W(sV), W(sO)
                b["x"] = P @ b["v"]             # input of the first matrix
                b["f"] = b["x"] @ b["A"].T      # feature read by the last matrix
            else:
                b["A"], b["B"] = W(s1), W(s2)
                b["x"] = b["v"]
                b["z"] = b["x"] @ b["A"].T
                b["f"] = relu(b["z"])
            h = h + c * (b["f"] @ b["B"].T)
            subs.append((l, k, b))
    sT = rms(h)
    vT = h / sT
    D = chi * (r[None, :] - vT * mean(vT, r[None, :])[:, None]) / sT
    for l, k, b in reversed(subs):
        b["d"] = D.astype(f32)
        u = b["d"] @ b["B"]
        b["u"] = u if k == "a" else (b["z"] > 0) * u
        back = (P.T @ b["u"]) @ b["A"] if k == "a" else b["u"] @ b["A"]
        D = D + c * (back - b["v"] * mean(b["v"], back)[:, None]) / b["s"]
    H = h1.copy()
    U = np.zeros((len(kinds), S, n))
    for l, k, b in subs:
        v1 = H / rms(H)
        A1 = b["A"] - ((eV if k == "a" else e1) / n) * np.sign(b["u"].T @ b["x"])
        B1 = b["B"] - ((eO if k == "a" else e2) / n) * np.sign(b["d"].T @ b["f"])
        f1 = (P @ v1) @ A1.T if k == "a" else relu(v1 @ A1.T)
        w = f1 @ B1.T
        U[l] += w
        H = H + c * w
    G = np.einsum("lsn,msn->lm", U, U) / (n * S)
    L = len(kinds)
    return (G.sum() - np.trace(G)) / ((L - 1) * np.trace(G))

def limit(kind_at, c0, S, rho_c, chi, par, q0, causal=False, m=100, M=100_000, seed=0):
    """alpha=1 limit. kind_at(tau) -> 'a' | 'm' | 'am'. c = c0/L per branch, L = number of units."""
    sV, sO, eV, eO, s1, s2, e1, e2 = par
    chi = np.asarray(chi, float)
    P = np.tril(np.ones((S, S))) / np.arange(1, S + 1)[:, None] if causal else np.full((S, S), 1.0 / S)
    rho0 = rho_c + (1 - rho_c) * np.eye(S)
    gA2 = sV * sV * sO * sO
    aV, aO = eV * sO * 2 / pi, eO * sV * sqrt(2 / pi)
    k2 = sqrt(2 / pi)
    Lam = P @ rho0 @ P.T
    rng = np.random.default_rng(seed)
    zeta = s1 * rng.standard_normal((M, S)) @ np.linalg.cholesky(rho0).T        # time-0 preactivations, fixed samples
    on = zeta > 0
    wpat = on * chi[None, :]
    wnorm = np.sqrt(np.einsum("ms,st,mt->m", wpat, rho0, wpat))
    sgn = np.sign(relu(zeta) @ chi)
    rinv = np.linalg.inv(rho0)
    A = np.zeros(S)
    B = np.zeros(S)
    den = 0.0
    def rates(A, B, kind):
        dr = np.outer(A, A) + k2 * (np.outer(A, B) + np.outer(B, A)) + np.outer(B, B)
        S1 = np.sqrt(q0 + c0 * c0 * np.diag(dr))
        C1 = rho0 * sqrt(q0) / S1[None, :]                      # C1[i',i] = <v0_i', v1_i>
        r1 = (q0 * rho0 + c0 * c0 * dr) / np.outer(S1, S1)
        al, be, diag = np.zeros(S), np.zeros(S), np.zeros(S)
        if "a" in kind:
            w = (P @ C1.T @ P.T) @ chi / sqrt(chi @ Lam @ chi)
            al, be = al + aV * w, be + aO * w
            diag = diag + gA2 * np.diag(P @ r1 @ P.T) + sO * sO * eV * eV * (2 / pi) * w * w
        if "m" in kind:
            proj = rinv @ C1                                     # (S,S): mean_i = zeta @ proj[:, i]
            mu = zeta @ proj
            sd = s1 * np.sqrt(np.maximum(1 - np.einsum("si,si->i", C1, proj), 1e-12))
            Th = k2 * np.where(wnorm[:, None] > 0, (wpat @ C1) / np.maximum(wnorm, 1e-300)[:, None], 0.0)
            lo, hi = (mu - e1 * Th) / sd, (mu + e1 * Th) / sd
            glo, ghi = sd * G1(lo), sd * G1(hi)
            kap = (sgn[:, None] * (glo + ghi)).mean(0) / 2
            nb = s2 * k2 * (ghi - glo).mean(0) / 2
            al, be = al + nb, be + e2 * kap
            diag = diag + s2 * s2 * (sd * sd * (G2(lo) + G2(hi))).mean(0) / 2
        diag = diag + al * al + 2 * k2 * al * be + be * be
        return al, be, diag.sum()
    h = 1.0 / m
    for i in range(m):
        kind = kind_at((i + 0.5) * h)
        al, be, _ = rates(A, B, kind)
        al, be, d = rates(A + 0.5 * h * al, B + 0.5 * h * be, kind)
        A, B, den = A + h * al, B + h * be, den + h * d
    return (A * A + 2 * k2 * A * B + B * B).sum() / den

if __name__ == "__main__":
    n = int(sys.argv[1])
    S, rho_c, chi, q0 = 4, 0.3, (1.0, -0.5, 2.0, 1.0), 1.0
    par = (1.1, 0.9, 0.4, 0.5, 1.2, 1.3, 0.5, 0.7)
    L, c0 = 16, 1.5
    cases = {"attention only": (["a"] * L, lambda t: "a"), "MLP only (S=4)": (["m"] * L, lambda t: "m"),
             "interleaved (unit = attn+MLP)": (["am"] * L, lambda t: "am"),
             "MLP blocks then attention blocks": (["m"] * (L // 2) + ["a"] * (L // 2), lambda t: "m" if t < 0.5 else "a")}
    for name, (kinds, ka) in cases.items():
        lim = limit(ka, c0, S, rho_c, chi, par, q0)
        fin = [sim(n, kinds, c0 / L, S, rho_c, chi, par, q0, sd) for sd in (1, 2, 3)]
        print(f"{name}: limit {lim:.4f}  finite n={n}, L={L}: {[round(float(x), 4) for x in fin]} mean {np.mean(fin):.4f}", flush=True)
    chi1 = (1.0, 1.0, 1.0, 1.0)
    for name in ("MLP only (S=4)", "interleaved (unit = attn+MLP)"):
        kinds, ka = cases[name]
        lim = limit(ka, c0, S, rho_c, chi1, par, q0)
        fin = [sim(n, kinds, c0 / L, S, rho_c, chi1, par, q0, sd) for sd in (1, 2, 3)]
        print(f"chi=1: {name}: limit {lim:.4f}  finite {[round(float(x), 4) for x in fin]} mean {np.mean(fin):.4f}", flush=True)
