"""Referee checks for P88 (decidable sign-atom condition).

Every check can fail: predicted singular / positive-definite Gram matrices, exact probabilities, closed forms and a
small exact-vs-limit tie classifier are compared against finite-width simulation.
Usage: python referee/p87_p88/p88_checks.py [--quick] [--only=<case>]
"""
from __future__ import annotations

import itertools
import math
import os
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "p80"))
from atoms_mc import FAILS, MU, ONLY, QUICK, check, mean_se, relu, sim_readout  # noqa: E402

M_BIG = 2048 if QUICK else 8192


def flag(name, ok, msg):
    print(f"  {name}: {msg}  " + ("PASS" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)


def min_eig_ratio(feats):
    """lambda_min / lambda_max of the uncentered empirical Gram (1/m) F F^T of row features."""
    F = np.asarray(feats)
    w = np.linalg.eigvalsh(F @ F.T / F.shape[1])
    return w[0] / w[-1]


SING, PD = 1e-12, 1e-5  # singular: round-off level; positive definite: a fixed margin, stable in m


def gram_check(name, feats_at, expect_pd):
    """feats_at(m, rng) -> row features at width m. PD must hold with margin at two widths; singular at both."""
    r = [min_eig_ratio(feats_at(m, np.random.default_rng(m))) for m in (M_BIG // 4, M_BIG)]
    ok = (all(x > PD for x in r) and r[1] > r[0] / 2) if expect_pd else all(x < SING for x in r)
    flag(name, ok, f"lambda_min/lambda_max at m={M_BIG // 4},{M_BIG}: {r[0]:.2e}, {r[1]:.2e} "
                   f"(expect {'PD' if expect_pd else 'singular'})")


# ---------------------------------------------------------------- A1 through depth, residual, norm, uniform attention
def rms(x, eps):
    return x / np.sqrt(eps + (x ** 2).mean(-1, keepdims=True))


def ln(x, eps):
    return rms(x - x.mean(-1, keepdims=True), eps)


def net_atoms(m, rng, eps=1e-5, seqs=("A", "B", "C", "AB", "AC", "BC"), act=np.tanh):
    """Embeddings e_s; x1 = e + act(W1 e); n1 = RMS_eps(x1); y_seq = uniform mean of n1 over the sequence (attention
    in its limit form); x2 = y + act(W2 y). Atoms: e_s, act(W1 e_s), act(W2 y_seq)."""
    E = {s: rng.standard_normal(m) for s in "ABC"}
    W1, W2 = (rng.standard_normal((m, m)) / math.sqrt(m) for _ in range(2))
    a1 = {s: act(W1 @ E[s]) for s in "ABC"}
    n1 = {s: rms(E[s] + a1[s], eps) for s in "ABC"}
    a2 = [act(W2 @ np.mean([n1[c] for c in q], 0)) for q in seqs]
    return [E[s] for s in "ABC"] + [a1[s] for s in "ABC"] + a2


def a1_checks():
    print("\n== P88 A1: kernel positive-definiteness of atomic features (empirical Gram at finite width)")
    gram_check("depth-2 residual + RMSNorm + uniform attention, distinct multisets", lambda m, g: net_atoms(m, g), True)
    gram_check("same, GELU-like SiLU activation", lambda m, g: net_atoms(m, g, act=lambda z: z / (1 + np.exp(-z))),
               True)
    gram_check("uniform attention AB and BA (same multiset): rank drop",
               lambda m, g: net_atoms(m, g, seqs=("A", "B", "AB", "BA")), False)
    gram_check("uniform attention: averages are not new atoms (A, B, AB pre-activation means)",
               lambda m, g: (lambda E: [E[0], E[1], (E[0] + E[1]) / 2])(g.standard_normal((2, m))), False)
    # norms: scale-only differences
    def norm_pair(eps, f):
        def at(m, g):
            e, W = g.standard_normal(m), g.standard_normal((m, m)) / math.sqrt(m)
            return [np.tanh(W @ f(e, eps)), np.tanh(W @ f(2 * e, eps))]
        return at
    gram_check("RMS_0(e) vs RMS_0(2e): identical", norm_pair(0.0, rms), False)
    gram_check("RMS_eps(e) vs RMS_eps(2e), eps = 1 (distinct, Thm 6)", norm_pair(1.0, rms), True)
    r = min_eig_ratio(norm_pair(1e-3, rms)(M_BIG, np.random.default_rng(0)))
    flag("RMS_eps, eps = 1e-3: PD but no margin (no uniform eigenvalue bound)", 1e-11 < r < 1e-6, f"ratio {r:.2e}")
    gram_check("LN_eps(e) vs LN_eps(e + 3*1): shift removed (Counterexample 2)",
               lambda m, g: (lambda e, W: [np.tanh(W @ ln(e, 1e-5)), np.tanh(W @ ln(e + 3, 1e-5))])(
                   g.standard_normal(m), g.standard_normal((m, m)) / math.sqrt(m)), False)


def ridge_checks():
    """Theorem 6 relations on Gaussian ridge features in low dimension (n = 400k samples): Gram singular exactly when
    the theorem says a relation exists."""
    print("\n== P88 Theorem 5/6: ridge-feature relations")
    rng = np.random.default_rng(1)
    X, Y = rng.standard_normal((2, 400000))
    silu = lambda z: z / (1 + np.exp(-z))  # noqa: E731
    gelu = lambda z: z * 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))  # noqa: E731
    gelu_xy = {k: gelu(v) for k, v in (("X", X), ("-X", -X), ("Y", Y), ("-Y", -Y), ("X+Y", X + Y), ("-X-Y", -X - Y))}
    cases = [
        ("tanh: X, 2X (parallel, different magnitude)", [np.tanh(X), np.tanh(2 * X)], True),
        ("tanh: X, 2X, -X (antipodal: d_alpha relation)", [np.tanh(X), np.tanh(2 * X), np.tanh(-X)], False),
        ("tanh': X, -X (even: s_alpha relation)", [1 - np.tanh(X) ** 2, 1 - np.tanh(-X) ** 2], False),
        ("tanh': X, 2X, constant 1", [1 - np.tanh(X) ** 2, 1 - np.tanh(2 * X) ** 2, np.ones_like(X)], True),
        ("SiLU: X, -X, Y, -Y, X+Y (5 features)", [silu(v) for v in (X, -X, Y, -Y, X + Y)], True),
        ("SiLU: + (-X-Y): identity (4.9)", [silu(v) for v in (X, -X, Y, -Y, X + Y, -X - Y)], False),
        ("GELU: X, -X, Y, -Y, X+Y", [gelu_xy[k] for k in ("X", "-X", "Y", "-Y", "X+Y")], True),
        ("GELU: + (-X-Y): identity (4.9)", [gelu_xy[k] for k in ("X", "-X", "Y", "-Y", "X+Y", "-X-Y")], False),
        ("SiLU': X, -X, constant 1 (phi'(t) + phi'(-t) = 1)",
         [(1 / (1 + np.exp(-X))) * (1 + X * (1 - 1 / (1 + np.exp(-X)))),
          (1 / (1 + np.exp(X))) * (1 - X * (1 - 1 / (1 + np.exp(X)))), np.ones_like(X)], False),
    ]
    for name, feats, pd in cases:
        r = min_eig_ratio(feats)
        flag(name, r > PD if pd else r < SING, f"lambda ratio {r:.2e} (expect {'PD' if pd else 'singular'})")
    for dl in (0.3, 0.1, 0.03):
        F = [np.tanh(X), np.tanh(X + dl * Y)]
        lam = np.linalg.eigvalsh(np.asarray(F) @ np.asarray(F).T / len(X))[0]
        flag(f"Thm 5 no uniform bound, delta={dl}", lam <= dl ** 2 / 2, f"lambda_min {lam:.2e} <= delta^2/2 = {dl ** 2 / 2:.2e}")
    # softmax shift (Counterexample 1): softmax((X+Y, Y)) == softmax((X, 0))
    s1 = 1 / (1 + np.exp(-X))
    s2 = np.exp(X + Y) / (np.exp(X + Y) + np.exp(Y))
    flag("softmax shift identity", np.abs(s1 - s2).max() < 1e-12, f"max diff {np.abs(s1 - s2).max():.1e}")


# ---------------------------------------------------------------- ReLU strata: the K=2, B=3 readout fact
def relu_strata(seed):
    """Closed form by stratum enumeration (Theorem 9 applied per readout column): with N = 3 only one token t can be
    balanced (2 rows, labels 1 and 2) and its active stratum {t} (prob 1/4) is the only atom; there W_1 = -lam/4 mu
    sign(Delta_t), held token = t. dB = lam^2 mu^2 / 16 sum_t tok_t Pr(t balanced pair). Then finite-width MC of
    E[b_gauss - b_lead] (referee/p80 sim_readout)."""
    print("\n== P88 ReLU strata: K=2, B=3, two tokens, readout per-column atoms")
    tok, lab = np.array([0.5, 0.5]), np.array([[0.6, 0.4], [0.3, 0.7]])
    pr_pair = [3 * tok[1 - t] * 2 * tok[t] ** 2 * lab[t, 0] * lab[t, 1] for t in range(2)]
    dB = MU ** 2 / 16 * sum(tok[t] * pr_pair[t] for t in range(2))
    # exact enumeration of strata over all 64 batches (independent of the closed form)
    dB_enum = 0.0
    for cells in itertools.product(range(4), repeat=3):
        toks, labs = [c // 2 for c in cells], [c % 2 for c in cells]
        pr = math.prod(tok[t] * lab[t, y] for t, y in zip(toks, labs))
        gam = [sum((y == 0) - (y == 1) for tt, y in zip(toks, labs) if tt == s) / 2 for s in range(2)]
        for S in ((0,), (1,), (0, 1)):  # nonempty active strata, prob 1/4 each
            if all(gam[s] == 0 and toks.count(s) > 0 for s in S):
                assert len(S) == 1, "two balanced tokens impossible at N = 3"
                dB_enum += pr * tok[S[0]] * (0.25 * MU) ** 2
    flag("closed form = stratum enumeration", abs(dB - dB_enum) < 1e-15, f"{dB:.6f} vs {dB_enum:.6f}")
    flag("dB = 0.0067 (P80 fact)", round(dB, 4) == 0.0067, f"dB = {dB:.6f}")
    rng = np.random.default_rng(seed)
    for m in ((256, 1024) if QUICK else (1024, 4096)):
        res = sim_readout(m, 8000 if QUICK else 40000, tok, lab, 3, relu, rng=rng)
        print(f" m={m}")
        check("E[b gauss - b lead]", *mean_se(res["gauss"][1] - res["lead"][1]), dB, m, alt=0.0)


# ---------------------------------------------------------------- Theorem 10 (13/32) and Theorem 14
def thm10(seed):
    print("\n== P88 Theorem 10: hidden ReLU coordinate atom probability 13/32 (finite width)")
    rng = np.random.default_rng(seed)
    for m in (8, 64):
        n = 20000 if QUICK else 100000
        zero = inactive = cancel = actual_zero_on_lead_zero = 0
        for _ in range(n // 1000):
            E = rng.standard_normal((1000, m, 2))
            Wa = rng.standard_normal((1000, m)) / math.sqrt(m)  # row a of W
            b = rng.integers(0, m, 1000)
            Rk = rng.standard_normal((1000, 2)) / m
            cells = rng.integers(0, 4, (1000, 3))
            toks, labs = cells // 2, cells % 2
            z = np.einsum("nm,nmt->nt", Wa, E)
            act = z > 0
            ar = np.arange(1000)
            J = np.zeros((1000, 3))
            for i in range(3):
                J[:, i] = act[ar, toks[:, i]] * E[ar, b, toks[:, i]]  # d x_a / d W_ab for row i
            c1 = 0.5 - (labs == 0)
            G = Rk[:, 0] * (c1 * J).sum(1) - Rk[:, 1] * (c1 * J).sum(1)
            zg = G == 0
            zero += zg.sum()
            allin = (J == 0).all(1)
            inactive += (zg & allin).sum()
            cancel += (zg & ~allin).sum()
            # actual gradient (Theorem 14): logits from the full readout on the feature x_a only matter through row a;
            # its residual uses p(f) with f = R x; take f ~ the a-column contribution plus an independent N(0, 1/m) rest
            f = rng.standard_normal((1000, 2, 2)) / math.sqrt(m)  # (n, token, class), nonzero a.s.
            p = 1 / (1 + np.exp(-(f[..., 0] - f[..., 1])))  # p(class 0) per token
            pr = np.stack([p, 1 - p], -1)[ar[:, None], toks]  # (n, 3, 2)
            res = pr - np.eye(2)[labs]
            g = (res[..., 0] * J).sum(1) * Rk[:, 0] + (res[..., 1] * J).sum(1) * Rk[:, 1]
            actual_zero_on_lead_zero += (zg & ~allin & (g == 0)).sum()
        for name, cnt, pred, alt in (("Pr(G_ab = 0)", zero, 13 / 32, 5 / 16), ("Pr(all inactive)", inactive, 5 / 16, None),
                                     ("Pr(active cancellation)", cancel, 3 / 32, None)):
            pm = cnt / n
            se = math.sqrt(pm * (1 - pm) / n)
            flag(f"m={m} {name}", abs(pm - pred) <= 4 * se and (alt is None or abs(pm - alt) > 4 * se),
                 f"{pm:.4f} ± {se:.4f} vs {pred:.4f}" + ("" if alt is None else f" (alt {alt:.4f})"))
        flag("Thm 14: actual gradient nonzero on active-cancellation atoms", actual_zero_on_lead_zero == 0,
             f"{actual_zero_on_lead_zero} exact zeros")


# ---------------------------------------------------------------- Theorem 11 and (7.4): limit-only ties
def thm11(seed):
    print("\n== P88 Theorem 11: value-projection limit tie (bidirectional attention, (A,B) vs (B,A))")
    rng = np.random.default_rng(seed)
    for m in (64, 256, 512):
        n = 2000 if QUICK else 10000
        vals, zeros = [], 0
        for _ in range(n // 100):
            EA, EB = rng.standard_normal((2, 100, m))
            Wq, Wk = rng.standard_normal((2, 100, m, m)) / math.sqrt(m)
            qA, qB = np.einsum("nij,nj->ni", Wq, EA), np.einsum("nij,nj->ni", Wq, EB)
            dk = np.einsum("nij,nj->ni", Wk, EA - EB)
            sA, sB = (1 / (1 + np.exp(-(q * dk).sum(1) / m)) for q in (qA, qB))  # weight on key A
            dR = (rng.standard_normal(100) - rng.standard_normal(100)) / m
            G = dR / 2 * (sA - sB) * (EA - EB)[:, 0]  # (7.1), hidden coordinate (W_v)_{a,0}
            zeros += (G == 0).sum()
            vals.append((m * G) ** 2)
        mc, se = mean_se(np.concatenate(vals))
        bound = (m + 2) * (m + 4) / (4 * m ** 3)
        flag(f"m={m}: Pr(G = 0) = 0", zeros == 0, f"{zeros} zeros")
        flag(f"m={m}: E(mG)^2 <= (7.3) and >= 0.5 bound (tight, decays 1/m)", 0.5 * bound - 4 * se <= mc <= bound + 4 * se,
             f"{mc:.2e} ± {se:.1e} vs bound {bound:.2e}")
    print("\n== P88 (7.4): RMSNorm vs LayerNorm, limit-only identity")
    for m in (64, 1024):
        X = rng.standard_normal((20000, m))
        for eps in (0.1, 1.0):
            A = X[:, 0] / np.sqrt(eps + (X ** 2).mean(1))
            mu_ = X.mean(1)
            B = (X[:, 0] - mu_) / np.sqrt(eps + (X ** 2).mean(1) - mu_ ** 2)
            mc, se = mean_se((A - B) ** 2)
            bound = 2 / (eps * m) + (3 / m ** 2 + 12 / m ** 3) / (2 * eps ** 3)
            flag(f"m={m} eps={eps}", mc <= bound + 4 * se and (A != B).all(), f"E(A-B)^2 {mc:.2e} <= {bound:.2e}")


# ---------------------------------------------------------------- exact vs limit tie classifier on worked examples
def canon(expr, level):
    """Value-number an expression tree. Nodes: ('emb', s), ('lin', W, x), ('act', x), ('sum', [x...]),
    ('mean', [x...]) (exact uniform average), ('attn', q, [k...]) (softmax attention, 1/m logits, value = key input).
    Finite level: sums/means are canonicalised as multisets (commutative, exact at every width); attention keeps its
    query and key order-insensitive multiset (softmax is permutation-equivariant over keys). Limit level additionally
    rewrites attention to the uniform mean of its values (mu-P 1/m logits -> 0)."""
    op = expr[0]
    if op == "emb":
        return expr
    if op in ("lin", "act"):
        return (op, expr[1], canon(expr[2], level)) if op == "lin" else (op, canon(expr[1], level))
    if op in ("sum", "mean"):
        return (op, tuple(sorted(canon(x, level) for x in expr[1])))
    if op == "attn":
        keys = tuple(sorted(canon(x, level) for x in expr[2]))
        return ("mean", keys) if level == "limit" else ("attn", canon(expr[1], level), keys)
    raise ValueError(op)


def linear_sig(expr, level):
    """Rational signature: linear combination of value-numbered nonlinear atoms (sum/mean are linear)."""
    c = canon(expr, level)
    out: dict = {}

    def add(e, w):
        if e[0] == "sum":
            for x in e[1]:
                add(x, w)
        elif e[0] == "mean":
            for x in e[1]:
                add(x, w / len(e[1]))
        else:
            out[e] = out.get(e, 0) + w
    add(c, Fraction(1))
    return {k: v for k, v in out.items() if v != 0}


def classify(rows, K):
    """rows: [(expr, label)]. Hidden-coordinate tie (every class). 'exact' if the finite-level relation vanishes,
    'limit' if only the limit-level one does, else 'none'."""
    for level in ("finite", "limit"):
        ok = True
        for k in range(K):
            tot: dict = {}
            for e, y in rows:
                for a, w in linear_sig(e, level).items():
                    tot[a] = tot.get(a, 0) + (Fraction(1, K) - (y == k)) * w
            ok &= all(v == 0 for v in tot.values())
        if ok:
            return "exact" if level == "finite" else "limit"
    return "none"


def realise(expr, m, P):
    """Evaluate at width m with parameters P (shared across rows)."""
    op = expr[0]
    if op == "emb":
        return P["E"][expr[1]]
    if op == "lin":
        return P[expr[1]] @ realise(expr[2], m, P)
    if op == "act":
        return np.tanh(realise(expr[1], m, P))
    if op in ("sum", "mean"):
        v = sum(realise(x, m, P) for x in expr[1])
        return v / len(expr[1]) if op == "mean" else v
    if op == "attn":
        q = P["Wq"] @ realise(expr[1], m, P)
        ks = [realise(x, m, P) for x in expr[2]]
        lg = np.array([q @ (P["Wk"] @ k) / m for k in ks])
        w = np.exp(lg - lg.max())
        return sum(wi * k for wi, k in zip(w / w.sum(), ks))
    raise ValueError(op)


def tie_ratio(rows, K, m, seed):
    """max_k |sum_i c_ik F_i| / sum_i |c_ik| |F_i| over the row features F_i: exact ties -> round-off,
    limit ties -> O(m^-1/2)."""
    g = np.random.default_rng(seed)
    P = {"E": {s: g.standard_normal(m) for s in "ABC"}, "W1": g.standard_normal((m, m)) / math.sqrt(m),
         "Wq": g.standard_normal((m, m)) / math.sqrt(m), "Wk": g.standard_normal((m, m)) / math.sqrt(m)}
    F = [realise(e, m, P) for e, _ in rows]
    worst = 0.0
    for k in range(K):
        c = [1 / K - (y == k) for _, y in rows]
        num = np.linalg.norm(sum(ci * f for ci, f in zip(c, F)))
        den = sum(abs(ci) * np.linalg.norm(f) for ci, f in zip(c, F))
        worst = max(worst, num / den)
    return worst


def tie_examples():
    print("\n== exact vs limit ties: symbolic classifier vs finite-width simulation")
    e = lambda s: ("emb", s)  # noqa: E731
    h = lambda x: ("act", ("lin", "W1", x))  # noqa: E731
    attn = lambda q, *ks: ("attn", q, list(ks))  # noqa: E731
    ex = {
        "identical rows, balanced (K=2)": ([(h(e("A")), 0), (h(e("A")), 1)], 2, "exact"),
        "sum pooling A, B, A+B labels 1,1,2 (unbalanced)": (
            [(h(e("A")), 0), (h(e("B")), 0), (("sum", [h(e("A")), h(e("B"))]), 1)], 2, "exact"),
        "mean pooling AB vs BA (commutative)": (
            [(("mean", [h(e("A")), h(e("B"))]), 0), (("mean", [h(e("B")), h(e("A"))]), 1)], 2, "exact"),
        "bidirectional attention AB vs BA at pos 1": (
            [(attn(h(e("A")), h(e("A")), h(e("B"))), 0), (attn(h(e("B")), h(e("A")), h(e("B"))), 1)], 2, "limit"),
        "causal attention AB vs BA at pos 2": (
            [(attn(h(e("B")), h(e("A")), h(e("B"))), 0), (attn(h(e("A")), h(e("B")), h(e("A"))), 1)], 2, "limit"),
        "attention, same query, keys permuted (equivariance)": (
            [(attn(h(e("A")), h(e("A")), h(e("B"))), 0), (attn(h(e("A")), h(e("B")), h(e("A"))), 1)], 2, "exact"),
        "attention average vs A+B mean (limit tie with exact mean)": (
            [(attn(h(e("C")), h(e("A")), h(e("B"))), 0), (("mean", [h(e("A")), h(e("B"))]), 1)], 2, "limit"),
        "distinct tokens A vs B (no tie)": ([(h(e("A")), 0), (h(e("B")), 1)], 2, "none"),
    }
    for name, (rows, K, want) in ex.items():
        got = classify(rows, K)
        r = [tie_ratio(rows, K, m, 7) for m in (256, 4096)]
        sim = "exact" if max(r) < 1e-12 else ("limit" if r[1] < r[0] / 2.5 and r[1] < 0.1 else "none")
        flag(name, got == want == sim, f"classifier {got}, simulation {sim} (ratios {r[0]:.1e}, {r[1]:.1e}), want {want}")


# ---------------------------------------------------------------- complexity (8.1)-(8.2) on the K=2, B=3 example
def complexity():
    print("\n== P88 Theorem 13 complexity bound on the K=2, B=3, V=2, T=1 example")
    V, T, B, K = 2, 1, 3, 2
    batches = list(itertools.product(range(V * K), repeat=B))
    P = len(batches)
    flag("(8.2) P <= V^{BT} K^N", P <= V ** (B * T) * K ** B, f"P = {P}, bound {V ** (B * T) * K ** B}")
    multisets = {tuple(sorted(b)) for b in batches}
    flag("count-vector enumeration (iid rows): C(VK + B - 1, B) batches suffice", len(multisets) == math.comb(V * K + B - 1, B),
         f"{len(multisets)} multisets vs {P} ordered batches")


CASES = {"a1": a1_checks, "ridge": ridge_checks, "relu": lambda: relu_strata(21), "thm10": lambda: thm10(22),
         "thm11": lambda: thm11(23), "ties": tie_examples, "complexity": complexity}

if __name__ == "__main__":
    for name, case in CASES.items():
        if ONLY is None or ONLY == name:
            case()
    print("\nFAILED: " + ", ".join(FAILS) if FAILS else "\nALL CHECKS PASSED")
    sys.exit(1 if FAILS else 0)
