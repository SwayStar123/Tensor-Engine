"""Referee checks for P95 / P96 / P113 (sign-descent first-step atoms, round 2): hidden-group Monte Carlo.

Every case is an exact finite-width simulation at growing m against an independently computed limit, a competing
prediction that must be excluded at the largest m, and (where meaningful) a calibrated null that must not fire.
Tolerance, fixed a priori: 4 SE + |pred| / sqrt(m) (as in referee/p80/atoms_mc.py). Exit code 1 on any failure.

Cases:
  pooled     P96 Thm 5: pooled partial atom; E[b_true - b_lead] -> 2/sqrt(pi) (mixed acceleration), not E[W^T H0 W].
             Null: additive held feature (affine group, no mixed term) -> 0. Torch autograd, no hand gradient.
  tanh2      P96 Thm 9: K = 3, rows (+/-e) x labels {1,2,3}; first correction vanishes identically; E b -> 2 k^2/(3 pi).
             Control: independent token embeddings, first correction resolves, E b -> w(F) local-averaging value.
             Also P96 Cor 8: E CE_1(f_H(c)) >= log 3 on the whole tie (null: label-imbalanced batch must go below).
  deep       target 1 at depth: exact whole tie (one token, labels {1,2}) on the first matrix W0 of
             x = tanh(W1 W0 e + 1/2): E b -> eta^2 lam^2 mu^4 E[sech^4] / K (backward-field Gaussian), excluding the
             one-layer transfer eta^2 lam^2 mu^4 (E sech^2)^2 / K and the leading model 0.
  attn       P113 Thm 7.1: one causal attention layer, rows AB (label 1), BA (label 2), Gaussian embeddings, sign step
             on W_V (no W_O) with and without residual, and on W_O with residual; E b -> eta^2 lam^2 sv^2 v/(pi^2 (v+q)),
             v = lam sqrt(so^2 sv^2 + res), q = sq sk. E a -> 0.
  embed      natural partial atom with Q != 0: embedding table (e_A, e_B) trained, x = tanh(W mean(emb)), rows
             A(1), A(2), B(1) (e_A atom, e_B not), held AB: mixed term 2E[r0^T Q(L, A)] -> 0 (local-readout atoms are
             F-odd given the local tape) and E[b_true - b_lead] -> E[W_A^T H0 W_A] (closed form below).
  attn_deep  limit-only tie at depth (attention then tanh(W1 .), sign step on W_V): the symmetry conjecture's
             Delta E a = 0 (sqrt(m) E a bounded); E b reported (no closed form yet: open gap).
Usage: python referee/sign_atoms_r2/hidden_mc.py [--quick] [--only=<case>]
"""
from __future__ import annotations

import math
import sys

import numpy as np

QUICK = "--quick" in sys.argv
ONLY = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--only=")), None)
MU = math.sqrt(2 / math.pi)
FAILS: list[str] = []
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(120)
GH_W = GH_W / math.sqrt(2 * math.pi)


def gauss_mean(fn):
    """E fn(Z), Z ~ N(0, 1), by Gauss-Hermite."""
    return float((GH_W * fn(GH_X)).sum())


def flag(name, ok, msg):
    print(f"  {name}: {msg}  " + ("PASS" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)


def ms(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), x.std(ddof=1) / math.sqrt(len(x))


def check(name, x, pred, m, alt=None, last=False, slack=None):
    mc, se = ms(x)
    tol = 4 * se + (abs(pred) / math.sqrt(m) if slack is None else slack)
    ok = abs(mc - pred) <= tol
    line = f"MC {mc:.5f} ± {se:.5f}  pred {pred:.5f}  tol {tol:.5f}"
    if alt is not None and last:
        sep = abs(mc - alt) > tol
        line += f"  alt {alt:.5f} excluded={sep}"
        ok = ok and sep
    flag(name, ok, line)
    return mc, se


def extrapolate(name, pts, pred, alt=None):
    """Weighted LS fit of (m, estimate, se) to c0 + c1 / sqrt(m); intercept within 4 SE of pred, alt excluded."""
    m, y, se = (np.array(v, dtype=float) for v in zip(*pts))
    X = np.stack([np.ones_like(m), m ** -0.5], 1) / se[:, None]
    cov = np.linalg.inv(X.T @ X)
    c0, c1 = cov @ X.T @ (y / se)
    s0 = math.sqrt(cov[0, 0])
    ok = abs(c0 - pred) <= 4 * s0 and (alt is None or abs(c0 - alt) > 4 * s0)
    flag(name, ok, f"intercept {c0:.5f} ± {s0:.5f} (slope {c1:.3f}) vs pred {pred:.5f}"
         + ("" if alt is None else f", alt {alt:.5f}"))


def softmax(f):
    e = np.exp(f - f.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def curv(p, v):
    return (p * v * v).sum(-1) - (p * v).sum(-1) ** 2


def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


# ---------------------------------------------------------------- P96 Theorem 5: pooled partial atom
def pooled(seed):
    import torch

    torch.set_default_dtype(torch.float64)
    print("\n== P96 Thm 5: pooled partial atom (K=2, rows s +/- 2b, held s*b; null: held s + b)")
    gen = torch.Generator().manual_seed(seed)
    widths = [64, 256, 1024] if QUICK else [64, 256, 1024, 4096]
    trials = 4000 if QUICK else 20000
    for m in widths:
        out = {"ctrl": [], "null": [], "da": [], "W2": []}
        signs_ok = True
        for start in range(0, trials, 2000):
            n = min(2000, trials - start)
            a = torch.randn(n, m, generator=gen).requires_grad_()
            b = torch.randn(n, m, generator=gen).requires_grad_()
            Z = torch.randn(n, 2, m, generator=gen)

            def logits(x):
                return torch.einsum("nkm,nm->nk", Z, x) / m

            def feats(a_, b_):
                s = 1 + a_.mean(-1, keepdim=True)
                return s + 2 * b_, s - 2 * b_, s

            xp, xm, s = feats(a, b)
            fp, fm = logits(xp), logits(xm)
            ce = torch.nn.functional.cross_entropy
            loss = 0.5 * (ce(fp, torch.zeros(n, dtype=torch.long), reduction="sum")
                          + ce(fm, torch.ones(n, dtype=torch.long), reduction="sum"))
            ga, gb = torch.autograd.grad(loss, (a, b), retain_graph=True)
            r0p, r0m = torch.tensor([-0.5, 0.5]), torch.tensor([0.5, -0.5])
            lead = 0.5 * ((fp * r0p).sum() + (fm * r0m).sum())
            Ga, Gb = torch.autograd.grad(lead, (a, b))
            scale = Gb.abs().max()
            Ga = torch.where(Ga.abs() < 1e-12 * scale, torch.zeros_like(Ga), Ga)
            Da, Db = -torch.sign(ga), -torch.sign(gb)
            La, Lb = -torch.sign(Ga), -torch.sign(Gb)
            xi = Z[:, 0] - Z[:, 1]
            signs_ok &= bool((Da == -torch.sign(s)).all() and (Db == torch.sign(xi)).all() and (La == 0).all())
            a0, b0 = a.detach(), b.detach()
            res = {}
            for held in ("ctrl", "null"):
                for tag, (da_, db_) in (("true", (Da, Db)), ("lead", (La, Lb))):
                    c = torch.zeros(n, 1).requires_grad_()
                    s_c = 1 + (a0 + c * da_).mean(-1, keepdim=True)
                    bc = b0 + c * db_
                    xh = s_c * bc if held == "ctrl" else s_c + bc
                    lh = ce(logits(xh), torch.zeros(n, dtype=torch.long), reduction="none")
                    (d1,) = torch.autograd.grad(lh.sum(), c, create_graph=True)
                    (d2,) = torch.autograd.grad(d1.sum(), c)
                    res[held, tag] = (-d1.detach().squeeze(1), d2.squeeze(1))
            out["ctrl"].append((res["ctrl", "true"][1] - res["ctrl", "lead"][1]).numpy())
            out["null"].append((res["null", "true"][1] - res["null", "lead"][1]).numpy())
            out["da"].append((res["ctrl", "true"][0] - res["ctrl", "lead"][0]).numpy())
            e = (xi * b0).mean(-1)
            out["W2"].append((e ** 2 / 4).numpy())
        last = m == widths[-1]
        print(f" m={m}  exact signs (16) and leading atom mask: {signs_ok}")
        if not signs_ok:
            FAILS.append(f"pooled signs m={m}")
        pred = 2 / math.sqrt(math.pi) * (1 - 2 * Phi(-math.sqrt(m))) + 1 / (2 * m)
        check(f"m={m} E[b_true - b_lead] (23)", np.concatenate(out["ctrl"]), pred, m,
              alt=1 / (2 * m), last=last, slack=0.0)
        check(f"m={m} null (affine held) E[b_true - b_lead] -> 0", np.concatenate(out["null"]), 0.0, m,
              slack=2 / m)
        da = np.concatenate(out["da"])
        flag(f"m={m} (28) |E a_true - E a_lead| <= sqrt2/(2m)", abs(da.mean()) <= math.sqrt(2) / (2 * m) + 4 * ms(da)[1],
             f"{da.mean():.2e} ± {ms(da)[1]:.1e} vs {math.sqrt(2) / (2 * m):.2e}")
        check(f"m={m} E[W^T H0 W] = 1/(2m) (21)", np.concatenate(out["W2"]), 1 / (2 * m), m, slack=0.0)


# ---------------------------------------------------------------- P96 Theorem 9 and its control
def tanh2_limit_ctrl(nF=20000, nq=40, seed=0):
    """w(F) local-averaging prediction (P96 (80)) for independent token embeddings, whole tie A,B x {1,2,3}."""
    rng = np.random.default_rng(seed)
    x, w = np.polynomial.hermite_e.hermegauss(nq)
    w = w / w.sum()
    dA = (1 / np.cosh(x) ** 2)[:, None] * np.ones(nq)[None, :]
    dB = dA.T
    wt = w[:, None] * w[None, :]
    nu = gauss_mean(lambda t: np.tanh(t) ** 2)
    P = np.eye(3) - 1 / 3
    vals = []
    for start in range(0, nF, 2000):
        k = min(2000, nF - start)
        FA = rng.standard_normal((k, 3)) @ P * math.sqrt(nu)
        FB = rng.standard_normal((k, 3)) @ P * math.sqrt(nu)
        D = dA[None, :, :, None] * FA[:, None, None, :] + dB[None, :, :, None] * FB[:, None, None, :]
        D = D / np.linalg.norm(D, axis=-1, keepdims=True)
        W = -MU * (wt[None, :, :, None] * dA[None, :, :, None] * D).sum((1, 2))
        vals.append((W ** 2).sum(-1) / 3)
    return float(np.concatenate(vals).mean())


def tanh2(seed):
    print("\n== P96 Thm 9: K=3, rows (+e, -e) x labels {1,2,3}, bias b; control: independent embeddings")
    rng = np.random.default_rng(seed)
    kap = gauss_mean(lambda t: 1 / np.cosh(t) ** 2)
    pred = 2 * kap ** 2 / (3 * math.pi)
    pred_ctrl = tanh2_limit_ctrl()
    print(f"  limits: antisymmetric 2 kappa^2/(3 pi) = {pred:.5f} (leading model 0, first-correction rule 0);"
          f" control w(F) rule = {pred_ctrl:.5f}")
    widths = [64, 256, 1024] if QUICK else [64, 256, 1024, 4096]
    trials = 4000 if QUICK else 20000
    for m in widths:
        acc = {k: [] for k in ("b", "a", "bc", "ac", "l1", "l1n", "fc")}
        for start in range(0, trials, 1000):
            n = min(1000, trials - start)
            e = rng.standard_normal((n, m))
            Z = rng.standard_normal((n, 3, m))
            for anti in (True, False):
                eB = -e if anti else rng.standard_normal((n, m))
                xA, xB = np.tanh(e), np.tanh(eB)
                dA, dB = 1 / np.cosh(e) ** 2, 1 / np.cosh(eB) ** 2
                fA, fB = np.einsum("nkm,nm->nk", Z, xA) / m, np.einsum("nkm,nm->nk", Z, xB) / m
                pA, pB = softmax(fA), softmax(fB)
                c = 3 * pA - 1, 3 * pB - 1  # sum over the three labels of r_i, per token
                g = np.einsum("nkm,nk->nm", Z, c[0]) * dA + np.einsum("nkm,nk->nm", Z, c[1]) * dB
                db = -np.sign(g)
                T = np.einsum("nkm,nm->nk", Z, dA * db) / m
                Q = np.einsum("nkm,nm->nk", Z, -2 * xA * dA * db ** 2) / m
                r = pA - 1 / 3  # held input A, label uniform (expectation over the held label)
                b = curv(pA, T) + (r * Q).sum(-1)
                a = -(r * T).sum(-1)
                acc["b" if anti else "bc"].append(b)
                acc["a" if anti else "ac"].append(a)
                if anti:
                    FA, FB = (np.sqrt(m) * (f - f.mean(-1, keepdims=True)) for f in (fA, fB))
                    fc = np.einsum("nkm,nk->nm", Z, FA) * dA + np.einsum("nkm,nk->nm", Z, FB) * dB
                    acc["fc"].append(np.abs(fc).max(-1))
                    fH = np.einsum("nkm,nm->nk", Z, np.tanh(e + db)) / m
                    acc["l1"].append(np.log(np.exp(fH).sum(-1)) - fH[:, 0])
                    # null for Cor 8: all six rows labelled 1 (no tie); the step lowers CE_1 below log 3
                    gN = np.einsum("nkm,nk->nm", Z, 3 * (pA - np.eye(3)[0])) * dA \
                        + np.einsum("nkm,nk->nm", Z, 3 * (pB - np.eye(3)[0])) * dB
                    fH = np.einsum("nkm,nm->nk", Z, np.tanh(e - np.sign(gN))) / m
                    acc["l1n"].append(np.log(np.exp(fH).sum(-1)) - fH[:, 0])
        last = m == widths[-1]
        cat = {k: np.concatenate(v) for k, v in acc.items()}
        print(f" m={m}  max |first-correction score| on the antisymmetric tie: {cat['fc'].max():.1e}")
        check(f"m={m} antisym E b_true", cat["b"], pred, m, alt=0.0, last=last)
        check(f"m={m} antisym E a_true -> 0", cat["a"], 0.0, m, slack=0.5 / math.sqrt(m))
        check(f"m={m} control E b_true vs w(F)", cat["bc"], pred_ctrl, m, alt=0.0, last=last)
        check(f"m={m} control E a_true -> 0", cat["ac"], 0.0, m, slack=0.5 / math.sqrt(m))
        mc, se = ms(cat["l1"])
        flag(f"m={m} Cor 8: E CE_1(f_H(1)) >= log 3", mc >= math.log(3) - 4 * se,
             f"{mc - math.log(3):+.2e} ± {se:.1e}")
        mc, se = ms(cat["l1n"])
        flag(f"m={m} Cor 8 null (no tie) fires: E CE_1 < log 3", mc < math.log(3) - 4 * se,
             f"{mc - math.log(3):+.2e} ± {se:.1e}")


# ---------------------------------------------------------------- target 1 at depth: exact whole tie on W0
def deep(seed):
    print("\n== depth 2 exact tie: one token, labels {1,2}, x = tanh(W1 W0 e + 1/2), sign step (eta/m) on W0")
    rng = np.random.default_rng(seed)
    K = 2
    e2 = gauss_mean(lambda t: 1 / np.cosh(t + 0.5) ** 4)
    e1 = gauss_mean(lambda t: 1 / np.cosh(t + 0.5) ** 2)
    pred, alt = MU ** 4 * e2 / K, MU ** 4 * e1 ** 2 / K
    print(f"  limit: mu^4 E sech^4 / K = {pred:.5f}; one-layer transfer mu^4 (E sech^2)^2 / K = {alt:.5f}; lead 0")
    widths = [128, 512, 2048] if QUICK else [128, 512, 1024, 2048]
    trials = 800 if QUICK else 3000
    for m in widths:
        bs, as_ = [], []
        for _ in range(trials):
            e = rng.standard_normal(m)
            h = rng.standard_normal(m) * math.sqrt(e @ e / m)  # W0 e given e (W0 enters only through it)
            W1 = rng.standard_normal((m, m)) / math.sqrt(m)
            Z = rng.standard_normal((K, m))
            pre = W1 @ h + 0.5
            x, dphi = np.tanh(pre), 1 / np.cosh(pre) ** 2
            f = Z @ x / m
            p = softmax(f)
            r = p - 0.5  # mean residual of rows labelled 1 and 2 (= held residual with uniform held label)
            u = W1.T @ (dphi * (Z.T @ r))
            dh = -(np.sign(u) * np.abs(e).sum()) / m
            v = W1 @ dh
            T = Z @ (dphi * v) / m
            Q = Z @ (-2 * x * dphi * v ** 2) / m
            bs.append(curv(p, T) + r @ Q)
            as_.append(-(r @ T))
        check(f"m={m} E b_true", bs, pred, m, alt=alt, last=m == widths[-1])
        check(f"m={m} E a_true -> 0", as_, 0.0, m, slack=0.5 / math.sqrt(m))


# ---------------------------------------------------------------- natural partial atom: embedding table
def embed(seed, q=(0.7, 0.3)):
    print("\n== partial atom, embedding group (e_A atom, e_B not), x = tanh(W mean(emb)), held AB, label law q")
    rng = np.random.default_rng(seed)
    K = 2
    xg, wg = GH_X[:, None], GH_W[:, None] * GH_W[None, :]
    yg = GH_X[None, :]
    c = (wg / np.cosh(xg) ** 2 / np.cosh((xg + yg) / 2) ** 2).sum() / math.sqrt(gauss_mean(lambda t: np.cosh(t) ** -4))
    pred = MU ** 2 * c ** 2 / 8  # W_A = -(eta/2) mu lam c e_hat, W_A^T H0 W_A = |W_A|^2 / K
    print(f"  limit: E[W_A^T H0 W_A] = mu^2 c^2 / 8 = {pred:.5f}, c = E[sech^2 X sech^2((X+Y)/2)] / sqrt(E sech^4 X)")
    widths = [128, 512, 2048] if QUICK else [128, 512, 1024, 2048]
    trials = 1000 if QUICK else 4000
    r0 = np.array([-0.5, 0.5])
    pts = []
    for m in widths:
        d, mix = [], []
        for _ in range(trials):
            eA, eB = rng.standard_normal(m), rng.standard_normal(m)
            W = rng.standard_normal((m, m)) / math.sqrt(m)
            hA, hB = W @ eA, W @ eB
            xA, xB = np.tanh(hA), np.tanh(hB)
            hH = (hA + hB) / 2
            xH = np.tanh(hH)
            dp, ddp = 1 - xH ** 2, -2 * xH * (1 - xH ** 2)
            Z0 = rng.standard_normal((K, m))
            dd, mm = 0.0, 0.0
            for Z in (Z0, -Z0):  # antithetic: cancels the readout-odd cross term 2 T_L^T H W_A
                pA, pB = softmax(Z @ xA / m), softmax(Z @ xB / m)
                gA = W.T @ ((1 - xA ** 2) * (Z.T @ (2 * pA - 1)))
                gB = W.T @ ((1 - xB ** 2) * (Z.T @ (pB - np.array([1.0, 0.0]))))
                GB = W.T @ ((1 - xB ** 2) * (Z.T @ r0))
                pH = softmax(Z @ xH / m)
                rH = pH - np.array(q)
                uA, uB, uL = W @ -np.sign(gA) / 2, W @ -np.sign(gB) / 2, W @ -np.sign(GB) / 2
                b = {}
                for tag, v in (("true", uA + uB), ("lead", uL)):
                    T, Q = Z @ (dp * v) / m, Z @ (ddp * v ** 2) / m
                    b[tag] = curv(pH, T) + rH @ Q
                dd += (b["true"] - b["lead"]) / 2
                mm += rH @ (Z @ (ddp * uA * uB) / m)
            d.append(dd)
            mix.append(mm)
        check(f"m={m} mixed term 2E[r^T Q(L, A)] -> 0", mix, 0.0, m, slack=0.5 / math.sqrt(m))
        mc, se = ms(d)
        print(f"    m={m} E[b_true - b_lead] = {mc:.5f} ± {se:.5f}")
        pts.append((m, mc, se))
    extrapolate("E[b_true - b_lead] -> E[W_A^T H0 W_A] (extrapolated)", pts, pred, alt=0.0)


# ---------------------------------------------------------------- attention: sign field via angular sweep
def sign_sweep(C, Wv, h):
    """y_a = sum_b sign(C_a . Wv_b) h_b for C (n, m, 2), Wv (n, m, 2), h (n, m): O(m log m) per trial."""
    n, m, _ = Wv.shape
    phi = np.arctan2(Wv[..., 1], Wv[..., 0])
    order = np.argsort(phi, -1)
    ph = np.take_along_axis(phi, order, -1)
    hs = np.take_along_axis(h, order, -1)
    ext = np.concatenate([ph, ph + 2 * np.pi], -1)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(np.concatenate([hs, hs], -1), -1)], -1)
    lo = np.arctan2(C[..., 1], C[..., 0]) - np.pi / 2
    lo = np.where(lo < -np.pi, lo + 2 * np.pi, lo)
    out = np.empty((n, m))
    for i in range(n):
        i0 = np.searchsorted(ext[i], lo[i])
        i1 = np.searchsorted(ext[i], lo[i] + np.pi)
        out[i] = 2 * (cs[i, i1] - cs[i, i0]) - cs[i, m]
    return out


def gauss_pair(G, s, n, m, rng):
    """m iid coordinates of a pair with covariance s^2 G (G 2x2 per trial)."""
    L = np.linalg.cholesky(G + 1e-15 * np.eye(2))
    return s * np.einsum("nij,nmj->nmi", L, rng.standard_normal((n, m, 2)))


def attn_forward(m, n, rng, sq, sk, sv):
    eA, eB = rng.standard_normal((n, m)), rng.standard_normal((n, m))
    E = np.stack([eA, eB], -1)
    G = np.einsum("nmi,nmj->nij", E, E) / m
    q, k, v = gauss_pair(G, sq, n, m, rng), gauss_pair(G, sk, n, m, rng), gauss_pair(G, sv, n, m, rng)
    L = np.einsum("nmp,nms->nps", q, k) / m  # L[p, s] = q_p . k_s / m, tokens 0 = A, 1 = B
    aAB = softmax(L[:, 1, :])  # row AB: query B, keys (A, B)
    aBA = softmax(L[:, 0, :])  # row BA: query A
    return E, v, aAB, aBA


def attn(seed):
    print("\n== P113 Thm 7.1: causal attention, rows AB (1), BA (2), Gaussian embeddings, K=2, sq=sk=sv=so=1")
    rng = np.random.default_rng(seed)
    widths = [256, 1024, 4096] if QUICK else [256, 1024, 4096, 16384]
    trials = 4000 if QUICK else 20000
    cases = [("W_V, no residual", "V", 0), ("W_V, residual", "V", 1), ("W_O, residual", "O", 1)]
    for title, grp, res in cases:
        v_ = math.sqrt(1 + res)
        pred = v_ / (math.pi ** 2 * (v_ + 1))
        alt = 1 / (2 * math.pi ** 2) if res else math.atan(1.0) / math.pi ** 2
        print(f" {title}: pred eta^2 lam^2/pi^2 * v/(v+q) = {pred:.5f}, v = {v_:.4f}, q = 1; alt {alt:.5f}")
        for m in widths:
            bs, as_ = [], []
            per = max(1, int(2e6 // m))
            for start in range(0, trials, per):
                n = min(per, trials - start)
                E, v, aAB, aBA = attn_forward(m, n, rng, 1.0, 1.0, 1.0)
                hAB = np.einsum("nmi,ni->nm", v, aAB)  # attention outputs in value space
                hBA = np.einsum("nmi,ni->nm", v, aBA)
                if grp == "O":
                    Wo = gauss_pair(np.einsum("nmi,nmj->nij", np.stack([hAB, hBA], -1),
                                              np.stack([hAB, hBA], -1)) / m, 1.0, n, m, rng)
                    oAB, oBA = Wo[..., 0], Wo[..., 1]
                    inAB, inBA = hAB, hBA
                else:
                    oAB, oBA = hAB, hBA
                    inAB = np.einsum("nmi,ni->nm", E, aAB)
                    inBA = np.einsum("nmi,ni->nm", E, aBA)
                xAB = res * E[..., 1] + oAB
                xBA = res * E[..., 0] + oBA
                Z = rng.standard_normal((n, 2, m))
                fAB, fBA = np.einsum("nkm,nm->nk", Z, xAB) / m, np.einsum("nkm,nm->nk", Z, xBA) / m
                pAB, pBA = softmax(fAB), softmax(fBA)
                rAB, rBA = pAB - np.array([1, 0]), pBA - np.array([0, 1])
                C = np.stack([np.einsum("nkm,nk->nm", Z, rAB), np.einsum("nkm,nk->nm", Z, rBA)], -1)
                Wv = np.stack([inAB, inBA], -1)
                for hin, p, r in ((inAB, pAB, rAB), (inBA, pBA, rBA)):
                    y = sign_sweep(C, Wv, hin)
                    T = -np.einsum("nkm,nm->nk", Z, y) / m ** 2
                    bs.append(curv(p, T))
                    as_.append(-(r * T).sum(-1))
            bs, as_ = np.concatenate(bs), np.concatenate(as_)
            check(f"m={m} E b", bs, pred, m, alt=alt, last=m == widths[-1])
            mc, se = ms(as_)
            print(f"    m={m} E a = {mc:+.5f} ± {se:.5f}; sqrt(m) E a = {math.sqrt(m) * mc:+.4f}")
            flag(f"m={m} E a -> 0", abs(mc) <= 4 * se + 0.5 / math.sqrt(m), f"{mc:+.5f}")


def attn_deep_limit(n_glob=3000, n_loc=400000, seed=0):
    """Referee-derived limit of E b for attn_deep (sv = sq = sk = lam = eta = 1, K = 2, no residual).
    Per W_V entry (a, b) the first-order score is B_a (G1 s_- + G2 s_+) + C_a s_+ G1 / 2 with locals
    B ~ N(0, E sech^4 g), C ~ N(0, 2 E[(tanh'' g)^2]) (backward-field fluctuation), s_+-, independent; globals
    G1 = Dsc / 4 ~ N(0, 1/4) (score contrast), G2 = phi / sqrt 2 with phi ~ N(0, E tanh^2 g); g ~ N(0, 1/2).
    T_e = -E_loc[B s_+ sign(score)] / sqrt 2 and E b = E_glob[T_e^2] / 2. Returns (with C, without C)."""
    rng = np.random.default_rng(seed)
    sg = math.sqrt(0.5)
    vt = gauss_mean(lambda t: np.tanh(sg * t) ** 2)
    vb = gauss_mean(lambda t: np.cosh(sg * t) ** -4)
    vc = 2 * gauss_mean(lambda t: (2 * np.tanh(sg * t) / np.cosh(sg * t) ** 2) ** 2)
    B, C = rng.standard_normal(n_loc) * math.sqrt(vb), rng.standard_normal(n_loc) * math.sqrt(vc)
    sp, sm = rng.standard_normal(n_loc), rng.standard_normal(n_loc)
    out = []
    for use_c in (1.0, 0.0):
        t2 = []
        for _ in range(n_glob):
            G1, G2 = 0.5 * rng.standard_normal(), math.sqrt(vt / 2) * rng.standard_normal()
            t2.append(np.mean(B * sp * np.sign(B * (G1 * sm + G2 * sp) + use_c * C * sp * G1 / 2)) ** 2 / 2)
        out.append(float(np.mean(t2)) / 2)
    return out


def attn_deep(seed):
    print("\n== limit-only tie at depth: rows AB (1), BA (2), x = tanh(W1 h), h = attention output, step on W_V")
    pred, alt = attn_deep_limit()
    print(f"  limit (referee): E b = {pred:.5f} with the backward-field fluctuation, {alt:.5f} without; E a -> 0")
    rng = np.random.default_rng(seed)
    widths = [128, 512, 2048] if QUICK else [128, 512, 1024, 2048]
    trials = 1000 if QUICK else 3000
    for m in widths:
        bs, as_ = [], []
        for _ in range(trials):
            E, v, aAB0, aBA0 = attn_forward(m, 1, rng, 1.0, 1.0, 1.0)
            W1 = rng.standard_normal((m, m)) / math.sqrt(m)
            Z0 = rng.standard_normal((2, m))
            ab, aa = 0.0, 0.0
            for sq in (1, -1):  # W_Q -> -W_Q flips every score (Y -> -Y); Z -> -Z flips the readout
                aAB, aBA = (softmax(np.log(x) * sq) for x in (aAB0, aBA0))
                hAB, hBA = v[0] @ aAB[0], v[0] @ aBA[0]
                pre = np.stack([W1 @ hAB, W1 @ hBA])
                x, dphi = np.tanh(pre), 1 / np.cosh(pre) ** 2
                ins = np.stack([E[0] @ aAB[0], E[0] @ aBA[0]], -1)
                for Z in (Z0, -Z0):
                    p = softmax(x @ Z.T / m)
                    r = p - np.eye(2)
                    U = np.stack([W1.T @ (dphi[i] * (Z.T @ r[i])) for i in range(2)], -1)
                    for i in range(2):
                        y = sign_sweep(U[None], ins[None], ins[None, :, i])[0]
                        vv = -(W1 @ y) / m
                        T = Z @ (dphi[i] * vv) / m
                        Q = Z @ (-2 * x[i] * dphi[i] * vv ** 2) / m
                        ab += (curv(p[i], T) + r[i] @ Q) / 8
                        aa += -(r[i] @ T) / 8
            bs.append(ab)
            as_.append(aa)
        check(f"m={m} E b", bs, pred, m, alt=alt, last=m == widths[-1])
        ma, sa = ms(as_)
        print(f"    m={m} E a = {ma:+.5f} ± {sa:.5f}; sqrt(m) E a = {math.sqrt(m) * ma:+.4f} ± {math.sqrt(m) * sa:.4f}")
        flag(f"m={m} conjecture Delta E a = 0: E a -> 0", abs(ma) <= 4 * sa + 0.5 / math.sqrt(m), f"{ma:+.5f}")

CASES = {"pooled": pooled, "tanh2": tanh2, "deep": deep, "attn": attn, "embed": embed, "attn_deep": attn_deep}

if __name__ == "__main__":
    for i, (name, fn) in enumerate(CASES.items()):
        if ONLY is None or ONLY == name:
            fn(1000 + i)
    print("\nFAILED: " + ", ".join(FAILS) if FAILS else "\nALL CHECKS PASSED")
    sys.exit(1 if FAILS else 0)
