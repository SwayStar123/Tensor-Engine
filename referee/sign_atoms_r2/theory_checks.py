"""Referee checks for P95 / P96 / P113 (sign-descent first-step atoms, round 2): detection, counting, boundary terms,
small-ball and particle claims. Each check states its prediction before computing it; exit code 1 on any failure.

Cases:
  replication  value numbering vs numerical equality on a depth-2 causal transformer (no positions, residual,
               RMSNorm eps > 0, tanh MLP), all prefixes of length <= 4 over {A,B,C}: key multisets miss the softmax
               replication identity Att(q; A,B) = Att(q; A,A,B,B) (P95 (2.5), P113 (52)); normalised key histograms
               (counts / gcd) give exactly the numerical classes.
  kernels      P95 Thm 4/5: functional ranks of tanh / SiLU / GELU ridge features with signed duplicates, scaled
               copies and a sum direction; P95 (2.8) tanh addition identity (a polynomial, not linear, relation).
  counting     P113 (56) generating function vs brute force; the SUBSET-SUM reduction on a small instance.
  scores       P113 (34) score covariance; P113 (31) kurtosis 9 of the coordinate-level first correction.
  boundary     P113 (59) atom-stratum term evaluated on the P90 partial tie: conditional-density value
               -(K-2)/(2 sqrt(2 pi K (K-1))) and the given a1 = 0.3308 = alpha 0.2757 + alpha_bd 0.0551.
  smallball    P113 (65) oscillating density, (66) coupling counterexample, (71) product small ball.
  particle     P113 (79) V^-1 gain term for smooth h, (81) V^-1/2 curvature term, (82) fractional exponent,
               Rademacher lattice obstruction, (85)-(86) Richardson weights.
Usage: python referee/sign_atoms_r2/theory_checks.py [--only=<case>]
"""
from __future__ import annotations

import itertools
import math
import sys
from collections import Counter
from functools import reduce

import numpy as np
from scipy import integrate, special, stats

ONLY = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")), None)
FAILS: list[str] = []


def flag(name, ok, msg):
    print(f"  {name}: {msg}  " + ("PASS" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)


# ---------------------------------------------------------------- replication identity and value numbering
def rms(x, eps):
    return x / np.sqrt(eps + (x * x).mean(-1, keepdims=True))


def replication(seed, m=96, eps=1e-2, depth=2, L=4):
    print("\n== value numbering vs numerical equality (causal, no positions, residual, RMSNorm, tanh MLP)")
    rng = np.random.default_rng(seed)
    emb = rng.standard_normal((3, m))
    W = [{k: rng.standard_normal((m, m)) / math.sqrt(m) for k in ("Q", "K", "V", "O", "1", "2")} for _ in range(depth)]
    prefixes = [p for n in range(1, L + 1) for p in itertools.product(range(3), repeat=n)]

    def states(seq):
        h = emb[list(seq)]
        out = []
        for w in W:
            n = rms(h, eps)
            q, k, v = n @ w["Q"].T, n @ w["K"].T, n @ w["V"].T
            s = q @ k.T / m + np.triu(np.full((len(seq), len(seq)), -np.inf), 1)
            a = np.exp(s - s.max(-1, keepdims=True))
            h = h + (a / a.sum(-1, keepdims=True)) @ v @ w["O"].T
            h = h + np.tanh(rms(h, eps) @ w["1"].T) @ w["2"].T
            out.append(h[-1])
        return out

    num = {p: states(p) for p in prefixes}

    def canon(normalise):
        vn = {p: p[-1] for p in prefixes}
        table, per_layer = {}, []
        for _ in range(depth):
            new = {}
            for p in prefixes:
                cnt = Counter(vn[p[:j]] for j in range(1, len(p) + 1))
                g = reduce(math.gcd, cnt.values()) if normalise else 1
                key = (vn[p], tuple(sorted((k, c // g) for k, c in cnt.items())))
                new[p] = table.setdefault(key, len(table))
            vn = new
            per_layer.append(dict(vn))
        return per_layer

    for layer in range(depth):
        eq = {(a, b) for a, b in itertools.combinations(prefixes, 2)
              if np.abs(num[a][layer] - num[b][layer]).max() <= 1e-9 * np.abs(num[a][layer]).max()}
        for normalise in (False, True):
            vn = canon(normalise)[layer]
            same = {(a, b) for a, b in itertools.combinations(prefixes, 2) if vn[a] == vn[b]}
            miss, false = eq - same, same - eq
            ex = next(iter(sorted(miss)), None)
            label = "normalised histogram" if normalise else "key multiset"
            ok = (not false) and ((not miss) if normalise else bool(miss))
            flag(f"layer {layer + 1} {label}", ok,
                 f"{len(eq)} equal pairs, missed {len(miss)}, false merges {len(false)}"
                 + (f", e.g. {''.join('ABC'[i] for i in ex[0])} ~ {''.join('ABC'[i] for i in ex[1])}" if ex else ""))


# ---------------------------------------------------------------- ridge-feature ranks (P95 Theorem 4/5)
def num_rank(F):
    s = np.linalg.svd(F / np.linalg.norm(F, axis=0), compute_uv=False)
    gap = s[1:] / s[:-1]
    r = int(np.argmin(gap)) + 1 if gap.min() < 1e-8 else len(s)
    return r, s[-1] / s[0]


def kernels(seed):
    print("\n== P95 Thm 4/5: functional ranks of ridge features (v1, -v1, v2, -v2, v1+v2, -(v1+v2), 2 v1)")
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((4000, 3))
    v1, v2 = rng.standard_normal(3), rng.standard_normal(3)
    dirs = [v1, -v1, v2, -v2, v1 + v2, -(v1 + v2), 2 * v1]
    Zs = X @ np.stack(dirs, 1)
    acts = {"tanh": (np.tanh, 4), "silu": (lambda t: t / (1 + np.exp(-t)), 6),
            "gelu": (lambda t: t * special.ndtr(t), 6)}
    for name, (phi, pred) in acts.items():
        r, ratio = num_rank(phi(Zs))
        flag(f"{name} rank", r == pred, f"numerical rank {r} (predicted {pred}; sigma_min/sigma_max {ratio:.1e})")
    u, v = X[:, 0], X[:, 1]
    res = np.abs(np.tanh(u + v) * (1 + np.tanh(u) * np.tanh(v)) - np.tanh(u) - np.tanh(v)).max()
    flag("tanh addition identity (2.8)", res < 1e-14, f"max residual {res:.1e}")
    r, _ = num_rank(np.tanh(X @ np.stack([v1, v2, v1 + v2], 1)))
    flag("tanh(u), tanh(v), tanh(u+v) linearly independent", r == 3, f"rank {r}")


# ---------------------------------------------------------------- counting and the SUBSET-SUM reduction
def counting(seed):
    print("\n== P113 (56): balanced-batch probability vs brute force; (Sec. 9) SUBSET-SUM reduction")
    rng = np.random.default_rng(seed)
    for S, K, B in ((2, 2, 4), (3, 2, 6), (2, 3, 6)):
        p = rng.dirichlet(np.ones(S * K)).reshape(S, K)
        brute = 0.0
        for cells in itertools.product(range(S * K), repeat=B):
            cnt = np.bincount(cells, minlength=S * K).reshape(S, K)
            if (cnt == cnt[:, :1]).all():
                brute += np.prod([p.flat[c] for c in cells])
        poly = np.zeros(B + 1)
        poly[0] = 1.0
        for s in range(S):
            fac = np.zeros(B + 1)
            for n in range(B // K + 1):
                fac[K * n] = np.prod(p[s]) ** n / math.factorial(n) ** K
            poly = np.convolve(poly, fac)[: B + 1]
        gf = math.factorial(B) * poly[B]
        flag(f"S={S} K={K} B={B}", abs(gf - brute) < 1e-14, f"(56) {gf:.12f} brute {brute:.12f}")
    a, T = (1, 2, 3, 4), 5
    n = len(a)
    cells = [(0, np.r_[np.eye(n)[i], a[i]]) for i in range(n)] + [(0, np.r_[np.eye(n)[i], 0]) for i in range(n)]
    cells.append((1, np.r_[np.ones(n), T]))
    hits = 0
    for combo in itertools.combinations_with_replacement(range(len(cells)), n + 1):
        tot = sum((1 if cells[c][0] == 0 else -1) * cells[c][1] for c in combo)
        hits += bool(np.allclose(tot, 0))
    sols = sum(sum(c) == T for k in range(n + 1) for c in itertools.combinations(a, k))
    flag("SUBSET-SUM: cancelling count vectors = subset-sum solutions", hits == sols, f"{hits} vs {sols}")
    # referee strengthening: 0/1 signatures (exact cover by 3-sets), so hardness is strong (no large numbers)
    sets = [(0, 1, 2), (3, 4, 5), (0, 3, 4), (1, 2, 5), (0, 1, 3), (2, 4, 5), (1, 4, 5)]
    q3 = 2
    cells = [(0, np.isin(np.arange(3 * q3), s_).astype(float)) for s_ in sets] + [(1, np.ones(3 * q3))]
    hits = sum(bool(np.allclose(sum((1 if cells[c][0] == 0 else -1) * cells[c][1] for c in combo), 0))
               for combo in itertools.combinations_with_replacement(range(len(cells)), q3 + 1))
    covers = sum(sorted(sum((sets[i] for i in c), ())) == list(range(3 * q3)) for c in itertools.combinations(range(len(sets)), q3))
    flag("X3C (0/1 signatures): cancelling count vectors = exact covers", hits == covers, f"{hits} vs {covers}")


# ---------------------------------------------------------------- score covariance and kurtosis
def scores(seed, m=64, n=20000):
    print("\n== P113 (34): m Cov(l_ps, l_p's' | X) = sq^2 sk^2 C(p,p') C(s,s'); (31) kurtosis of Y_j")
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((3, m))
    C = X @ X.T / m
    sq, sk = 1.3, 0.7
    ls = []
    for _ in range(n // 500):
        WQ = sq * rng.standard_normal((500, m, m)) / math.sqrt(m)
        WK = sk * rng.standard_normal((500, m, m)) / math.sqrt(m)
        q, k = np.einsum("nij,pj->npi", WQ, X), np.einsum("nij,pj->npi", WK, X)
        ls.append(np.einsum("npi,nsi->nps", q, k).reshape(500, -1) / m)
    ls = np.concatenate(ls)
    emp = m * np.cov(ls.T)
    pred = sq ** 2 * sk ** 2 * np.kron(C, C)
    err = np.abs(emp - pred).max()
    flag("score covariance", err < 6 * pred.max() * math.sqrt(2 / n), f"max |emp - pred| {err:.3f} (scale {pred.max():.2f})")
    D = rng.standard_normal(10 ** 6) * 2
    dv = rng.standard_normal(10 ** 6) * math.sqrt(2)
    Y = D * dv / 4
    kurt = (Y ** 4).mean() / (Y ** 2).mean() ** 2
    flag("(31) E Y^4 / (E Y^2)^2 = 9", abs(kurt - 9) < 0.3, f"{kurt:.3f}")


# ---------------------------------------------------------------- boundary term (59) on the P90 partial tie
def boundary(seed, K=4, q=(0.1, 0.4, 0.4, 0.1), tied=(1, 2), n=4 * 10 ** 6):
    print("\n== P113 (59): atom-stratum boundary term, one token, H ~ N(0,1), K=4, labels (1,1,2,3)")
    rng = np.random.default_rng(seed)
    s = math.sqrt(2 / math.pi)
    P = np.eye(K) - 1 / K
    F = rng.standard_normal((n, K)) @ P
    k = tied[0]
    cov = P - np.outer(P[:, k], P[k]) / P[k, k]  # law of F given F_k = 0
    Fc = rng.standard_normal((n, K)) @ np.linalg.cholesky(cov + 1e-12 * np.eye(K)).T
    G2 = (Fc[:, k] ** 2 - (Fc ** 2).sum(1) / K) / (2 * K)  # (1/2) D^2 p_k(0)[F, F]
    dens = K * stats.norm.pdf(0, scale=math.sqrt(P[k, k]))  # density of G1 = F_k / K at 0
    val = G2.mean() * dens
    pred = -(K - 2) / (2 * math.sqrt(2 * math.pi * K * (K - 1)))
    flag("E[G2 delta(G1)]", abs(val - pred) < 4 * G2.std() * dens / math.sqrt(n), f"{val:.5f} vs {pred:.5f}")
    a_bd = 2 * s * sum((1 / K - q[j]) * pred for j in tied)
    alpha = s * len(tied) * (1 / K) * math.sqrt((K - 1) / K) * s
    flag("alpha_bd = 0.0551, a1 = 0.3308", abs(a_bd - 0.0551) < 5e-5 and abs(alpha + a_bd - 0.3308) < 5e-5,
         f"alpha {alpha:.4f} + alpha_bd {a_bd:.4f} = {alpha + a_bd:.4f}")
    del F


# ---------------------------------------------------------------- small-ball claims
def smallball(seed):
    print("\n== P113 (65), (66), (71)")
    f = lambda x: 4 / 3 * (1 + 0.5 * np.sin(np.log(x)))  # noqa: E731
    tot = integrate.quad(f, 0, 1, limit=400)[0]
    flag("(65) density integrates to 1, bounded by 2", abs(tot - 1) < 1e-8 and f(np.exp(np.pi / 2)) <= 2, f"{tot:.10f}")
    worst = 0.0
    for t in (1e-2, 1e-3, 1e-4, 1e-5):
        lhs = 2 * integrate.quad(lambda u: f(np.exp(-u)) * np.exp(-u), -math.log(t), np.inf, limit=400)[0]
        rhs = 8 / 3 * t * (1 + 0.25 * (math.sin(math.log(t)) - math.cos(math.log(t))))
        worst = max(worst, abs(lhs - rhs) / rhs)
    flag("(65) closed form", worst < 1e-8, f"max rel err {worst:.1e}")
    rng = np.random.default_rng(seed)
    G = rng.random(4 * 10 ** 6)
    t = 0.01
    D = -2 * G * (G <= math.sqrt(t))
    dis = np.abs(np.sign(G + D) - np.sign(G)).mean()
    flag("(66) E|Delta| = t, disagreement 2 sqrt(t)", abs(np.abs(D).mean() - t) < 2e-4 and abs(dis - 2 * math.sqrt(t)) < 3e-3,
         f"{np.abs(D).mean():.5f}, {dis:.4f}")
    ok = True
    for s in (1e-1, 1e-2, 1e-4, 1e-6):
        pr = 2 * integrate.quad(lambda x: 2 * stats.norm.pdf(x) * (2 * stats.norm.cdf(s / x) - 1), 0, 40,
                                points=[s, 1], limit=400)[0] / 2
        lo, hi = 2 / (math.pi * math.e) * s * math.log(1 / s), 2 / math.pi * s * math.log(1 / s) + 2 * math.sqrt(2 / math.pi) * s
        ok &= lo <= pr <= hi
        print(f"    s={s:.0e}: P(|XY|<=s) = {pr:.3e} in [{lo:.3e}, {hi:.3e}]")
    flag("(71) product small-ball bounds", ok, "")


# ---------------------------------------------------------------- particle estimator
def phi2_diag(c, rho, nr=64):
    """Phi_2(c, c; rho) by Plackett's identity."""
    r, w = np.polynomial.legendre.leggauss(nr)
    r, w = rho * (r + 1) / 2, w * rho / 2
    dens = np.exp(-c[:, None] ** 2 / (1 + r)) / (2 * np.pi * np.sqrt(1 - r ** 2))
    return stats.norm.cdf(c) ** 2 + (dens * w).sum(1)


def particle(seed):
    print("\n== P113 Sec. 12: particle estimator near zero margin")
    xs, ws = np.polynomial.legendre.leggauss(4000)
    for V in (100, 1000, 10000):
        t = 1 / math.sqrt(V)
        g = 12 * t * xs  # integrand nonzero only within a few t of 0
        h = lambda x: (1 + x) * stats.norm.pdf(x, 0.3)  # noqa: E731
        diff = 12 * t * (ws * h(g) * (2 * stats.norm.cdf(g / t) - 1 - np.sign(g))).sum()
        hp = stats.norm.pdf(0, 0.3) * (1 + 0.3)  # h'(0) for (1+x) N(0.3,1): f(0) + f'(0)
        flag(f"(79) V={V}: V (a_V - a_inf) -> -h'(0)", abs(V * diff + hp) < 2e-3 * max(1, 1e4 / V),
             f"{V * diff:.5f} vs {-hp:.5f}")
    rho = 0.3
    for V in (100, 1000, 10000):
        t = 1 / math.sqrt(V)
        g = 12 * t * xs
        c = -g / t
        pdiff = 2 * stats.norm.cdf(c) - 2 * phi2_diag(c, rho)  # P(signs differ | g)
        val = 12 * t * (ws * stats.norm.pdf(g) * (1 - 2 * pdiff)).sum() + (1 - 12 * t * (ws * stats.norm.pdf(g)).sum())
        coef = 4 * stats.norm.pdf(0) * math.sqrt((1 - rho) / math.pi)
        flag(f"(81) V={V}: sqrt(V)(1 - E u1 u2) -> {coef:.5f}", abs(math.sqrt(V) * (1 - val) - coef) < 2 / math.sqrt(V),
             f"{math.sqrt(V) * (1 - val):.5f}")
    al, cc = 0.5, 0.5
    for V in (1e2, 1e4, 1e6):
        t = 1 / math.sqrt(V)
        val = 2 * t * integrate.quad(lambda u: stats.norm.sf(u) * (-cc * (t * u) ** al), 0, min(1 / t, 40), limit=400)[0]
        lead = -2 * cc / (al + 1) * 2 ** ((al + 1) / 2) * special.gamma((al + 2) / 2) / (2 * math.sqrt(math.pi)) \
            * V ** (-(al + 1) / 2)
        flag(f"(82) V={V:.0e}: exact = leading V^-3/4 term (remainder (83) below 1e-20)", abs(val - lead) <= 1e-9 * abs(lead),
             f"{val:.6e} vs lead {lead:.6e}")
    def central(V):
        return math.exp(special.gammaln(V + 1) - 2 * special.gammaln(V / 2 + 1) - V * math.log(2)) if V % 2 == 0 else 0.0

    for V in (1000, 1001, 10000, 10001):
        print(f"    Rademacher V={V}: sqrt(V)(b_V - 1) = {-math.sqrt(V) * central(V):+.4f}")
    flag("lattice: even V -> -sqrt(2/pi), odd V = 0", abs(math.sqrt(10 ** 6) * central(10 ** 6) - math.sqrt(2 / math.pi)) < 1e-6
         and central(10 ** 6 + 1) == 0, "")
    rng = np.random.default_rng(seed)
    for V in (16, 64):
        sgn = np.concatenate([np.sign(rng.gamma(V, 1.0, 10 ** 6) - V) for _ in range(4)])  # mean of V Exp(1), skew 2
        pred = -2 * stats.norm.pdf(0) / 3
        flag(f"(84) Edgeworth V={V}: sqrt(V) E sign(mean) at z=0", abs(math.sqrt(V) * sgn.mean() - pred) < 4 * math.sqrt(V / sgn.size) + 1 / math.sqrt(V),
             f"{math.sqrt(V) * sgn.mean():.4f} vs -gamma phi(0)/3 = {pred:.4f}")
    w = np.array([1 / 3, -2, 8 / 3])
    Vs = np.array([1.0, 4.0, 16.0])
    flag("(85)-(86) Richardson weights", np.allclose([w.sum(), w @ Vs ** -0.5, w @ Vs ** -1], [1, 0, 0])
         and math.isclose(np.abs(w) @ Vs ** -1.5, 5 / 8), f"remainder weight {np.abs(w) @ Vs ** -1.5:.4f}")


CASES = {"replication": replication, "kernels": kernels, "counting": counting, "scores": scores,
         "boundary": boundary, "smallball": smallball, "particle": particle}

if __name__ == "__main__":
    for i, (name, fn) in enumerate(CASES.items()):
        if ONLY is None or ONLY == name:
            fn(2000 + i)
    print("\nFAILED: " + ", ".join(FAILS) if FAILS else "\nALL CHECKS PASSED")
    sys.exit(1 if FAILS else 0)
