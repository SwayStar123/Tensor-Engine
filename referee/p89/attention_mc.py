"""Referee checks for P89 (sign atoms from limit-only ties): the answer's worked causal-attention example (§7-8).

Model (answer §7.1): two tokens A, B; one causal attention layer at the second position, scores (W_Q u)^T (W_K v)/m,
no residual, value W_V, readout R = (lam/m) Z, K = 2, training batch {(AB, 1), (BA, 2)}, sign step -(eta/m) sign(g)
on W_V only; held-out row uniform on the same two examples. Embeddings: 'block' (the answer's orthogonal blocks,
|e|^2 = m) or 'gauss' (i.i.d. N(0, 1) entries, the engine's default embedding law).

1. `full`: brute-force torch autograd on the m x m matrices; checks the answer's exact finite-width reduction
   ((7.3)-(7.6), (8.16), (8.20)) pathwise to 1e-9.
2. `reduced`: exact low-dimensional sampler (same law), m up to 16384; compares E a_m, E b_m, the sign mismatch and
   the coupling error against (7.23), (8.3), (8.4), (8.13)-(8.15), (8.19), the exact-tie variant (7.24), and the
   pathwise W of (7.17). Gauss embeddings are compared against the referee's replacement formulas.
Exit code 1 if any check fails. Usage: python referee/p89/attention_mc.py [--quick]
"""
from __future__ import annotations

import math
import sys

import numpy as np

QUICK = "--quick" in sys.argv
FAILS: list[str] = []
ETA = LAM = 1.0


def check(name, ok, line):
    print(f"  {name}: {line}  {'PASS' if ok else 'FAIL'}")
    if not ok:
        FAILS.append(name)


def sig(x):
    return 0.5 * (1 + np.tanh(x / 2))


# ---------------------------------------------------------------- 1. brute force vs exact reduction
def full_check(m, trials, emb, sq, sk, sv, seed):
    import torch

    torch.set_default_dtype(torch.float64)
    g = torch.Generator().manual_seed(seed)
    worst = 0.0
    for _ in range(trials):
        if emb == "block":
            eA = torch.cat([torch.full((m // 2,), 2**0.5), torch.zeros(m // 2)])
            eB = eA.flip(0)
        else:
            eA, eB = torch.randn(m, generator=g), torch.randn(m, generator=g)
        WQ = sq * torch.randn(m, m, generator=g) / m**0.5
        WK = sk * torch.randn(m, m, generator=g) / m**0.5
        WV = (sv * torch.randn(m, m, generator=g) / m**0.5).requires_grad_()
        Z = torch.randn(2, m, generator=g)
        R = LAM * Z / m

        def value_in(x0, x1):
            q = WQ @ x1
            w = torch.softmax(torch.stack([q @ (WK @ x0), q @ (WK @ x1)]) / m, 0)
            return w[0] * x0 + w[1] * x1

        uAB, uBA = value_in(eA, eB), value_in(eB, eA)
        fAB, fBA = R @ (WV @ uAB), R @ (WV @ uBA)
        loss = -torch.log_softmax(fAB, 0)[0] - torch.log_softmax(fBA, 0)[1]
        (gr,) = torch.autograd.grad(loss, WV)
        dW = -(ETA / m) * torch.sign(gr)
        a = b = 0.0
        for u, f, y in ((uAB, fAB, 0), (uBA, fBA, 1)):
            fd = R @ (dW @ u)
            p = torch.softmax(f.detach(), 0)
            r = p - torch.nn.functional.one_hot(torch.tensor(y), 2)
            a += -(r @ fd).item() / 2
            b += ((p * fd * fd).sum() - (p @ fd) ** 2).item() / 2
        # the answer's exact reduction from the same matrices
        with torch.no_grad():
            s, d = (eA + eB) / 2, (eA - eB) / 2
            lA = (WQ @ eA) @ (WK @ eA - WK @ eB) / m
            lB = (WQ @ eB) @ (WK @ eA - WK @ eB) / m
            al, be = math.tanh(lB.item() / 2), math.tanh(lA.item() / 2)
            D = Z[0] - Z[1]
            ts = (LAM / m * D @ (WV @ s)).item()
            td = (LAM / m * D @ (WV @ d)).item()
            t1, t2 = ts + al * td, ts + be * td
            Cs = sig(t1) + sig(t2) - 1
            Cd = al * (sig(t1) - 1) + be * sig(t2)
            sgn = torch.sign(D)[:, None] * torch.sign(Cs * s + Cd * d)[None, :]
            assert torch.equal(sgn, torch.sign(gr)), "gradient sign field differs from (7.5)"
            Tm = D.abs().mean().item()
            ra, rb = 0.0, 0.0
            for gam, t, y in ((al, t1, 0), (be, t2, 1)):
                Mb = (torch.sign(Cs * s + Cd * d) * (s + gam * d)).mean().item()
                tdot = -ETA * LAM * Tm * Mb
                ra += -((sig(t) - 1) if y == 0 else sig(t)) * tdot / 2
                rb += tdot**2 * sig(t) * (1 - sig(t)) / 2
            if emb == "block":
                Xp, Xm = 2 * m**0.5 * (Cs + Cd), 2 * m**0.5 * (Cs - Cd)
                a816 = ETA * LAM / (8 * (2 * m) ** 0.5) * Tm * (abs(Xp) + abs(Xm))
                worst = max(worst, abs(a816 - a))
        worst = max(worst, abs(ra - a), abs(rb - b))
    check(f"full m={m} {emb}", worst < 1e-9, f"max |autograd - reduction| over {trials} inits = {worst:.2e}")


# ---------------------------------------------------------------- 2. exact low-dimensional sampler
def reduced(m, n, emb, sq, sk, sv, rng, tie="limit"):
    """Per-trial arrays. Exact law of the finite model (conditional Gaussian representations, answer (7.9))."""
    v, q = LAM * sv, sq * sk
    D = math.sqrt(2) * rng.standard_normal((n, m))
    Tm = np.abs(D).mean(1)
    SD = (D**2).sum(1) / (2 * m)
    U, V, N1, N2, Ud = rng.standard_normal((5, n))
    if emb == "block":
        # |s|^2 = |d|^2 = m/2, s.d = 0: W_V s, W_V d independent N(0, sv^2/2) coordinates
        ts = v * np.sqrt(SD / m) * U
        td = v * np.sqrt(SD / m) * Ud
        SK = rng.chisquare(m, n) / m
        # given dk = W_K(eA - eB) (|dk|^2 = 2 sk^2 m SK), q_A.dk and q_B.dk are independent N(0, sq^2 |dk|^2)
        lA = sq * np.sqrt(2 * sk**2 * m * SK) * N1 / m
        lB = sq * np.sqrt(2 * sk**2 * m * SK) * N2 / m
        F, Y = v * U, q * (N1 - N2) / math.sqrt(2)  # the answer's coupling (7.9)
        Fm, Ym = math.sqrt(m) * ts, math.sqrt(m) / 2 * (lA - lB)
    else:
        eA = rng.standard_normal((n, m))
        eB = rng.standard_normal((n, m))
        s, d = (eA + eB) / 2, (eA - eB) / 2
        G = np.stack([np.stack([(s * s).sum(1), (s * d).sum(1)], 1), np.stack([(s * d).sum(1), (d * d).sum(1)], 1)], 1)
        L = np.linalg.cholesky(sv**2 / m * G * (LAM**2 * 2 * SD / m)[:, None, None])
        ts, td = np.einsum("nij,nj->ni", L, np.stack([U, Ud], 1)).T
        Ge = np.stack([np.stack([(eA * eA).sum(1), (eA * eB).sum(1)], 1), np.stack([(eA * eB).sum(1), (eB * eB).sum(1)], 1)], 1)
        dk2 = sk**2 * ((eA - eB) ** 2).sum(1) / m * rng.chisquare(m, n)
        Lq = np.linalg.cholesky(sq**2 / m * Ge * dk2[:, None, None])
        lA, lB = (np.einsum("nij,nj->ni", Lq, np.stack([N1, N2], 1)) / m).T
        Fm, Ym = math.sqrt(m) * ts, math.sqrt(m) / 2 * (lA - lB)
        F = Y = None
    if tie == "exact":
        lA = lB = np.zeros(n)
    al, be = np.tanh(lB / 2), np.tanh(lA / 2)
    t1, t2 = ts + al * td, ts + be * td
    Cs = sig(t1) + sig(t2) - 1
    Cd = al * (sig(t1) - 1) + be * sig(t2)
    a = np.zeros(n)
    b = np.zeros(n)
    tdots = []
    for gam, t, y in ((al, t1, 0), (be, t2, 1)):
        if emb == "block":
            Mb = (np.sign(Cs + Cd) * (1 + gam) + np.sign(Cs - Cd) * (1 - gam)) / (2 * math.sqrt(2))
        else:
            Mb = (np.sign(Cs[:, None] * s + Cd[:, None] * d) * (s + gam[:, None] * d)).mean(1)
        tdot = -ETA * LAM * Tm * Mb
        tdots.append(tdot)
        a += -((sig(t) - 1) if y == 0 else sig(t)) * tdot / 2
        b += tdot**2 * sig(t) * (1 - sig(t)) / 2
    Xp, Xm = 2 * math.sqrt(m) * (Cs + Cd), 2 * math.sqrt(m) * (Cs - Cd)
    a_first = None
    if emb == "block":  # held row: first position of AB (value input e_A = s + d, gamma = 1), label 1
        tdot = -ETA * LAM * Tm * np.sign(Cs + Cd) / math.sqrt(2)
        a_first = -(sig(ts + td) - 1) * tdot
    return dict(a=a, b=b, a_first=a_first, Xp=Xp, Xm=Xm, F=F, Y=Y, Fm=Fm, Ym=Ym, tdotAB=tdots[0])


def run_reduced(m, N, emb, sq, sk, sv, rng, tie="limit", chunk=None):
    chunk = chunk or max(1, min(N, int(4e7 // (m * (3 if emb == "gauss" else 1)))))
    parts = [reduced(m, min(chunk, N - i), emb, sq, sk, sv, rng, tie) for i in range(0, N, chunk)]
    return {k: (None if parts[0][k] is None else np.concatenate([p[k] for p in parts])) for k in parts[0]}


def ms(x):
    return x.mean(), x.std(ddof=1) / math.sqrt(len(x))


def block_case(sq, sk, sv, widths, N, rng):
    v, q = LAM * sv, sq * sk
    s0 = math.hypot(v, q)
    PF = 2 / math.pi * math.atan(v / q)
    C0 = v * v + q * q + (1 + 1 / math.sqrt(2)) * q * v + math.sqrt(2) * (v + q)
    D0 = 2 * math.sqrt(math.sqrt(2 / math.pi) / s0 * C0)
    T0, u0 = 2 / math.sqrt(math.pi), math.sqrt(2 - 4 / math.pi)
    binf = ETA**2 * LAM**2 / (2 * math.pi) * PF
    print(f"block v={v} q={q}: limit E b (7.23) = {binf:.5f}, exact-tie b = {ETA**2 * LAM**2 / (2 * math.pi):.5f}, "
          f"sqrt(m) E a -> {ETA * LAM * s0 / (2 * math.pi):.5f}")
    for m in widths:
        r = run_reduced(m, N, "block", sq, sk, sv, rng)
        ea, sea = ms(r["a"])
        eb, seb = ms(r["b"])
        a1 = ETA * LAM * s0 / (2 * math.pi * math.sqrt(m))
        Ra = ETA * LAM / (4 * math.sqrt(2) * m) * (math.sqrt(2) * u0 * (v + 2 * q) + T0 * C0)
        check(f"(8.13)-(8.14) m={m}", abs(ea - a1) <= Ra + 4 * sea,
              f"E a {ea:.6f}±{sea:.6f}  lead {a1:.6f}  |diff| {abs(ea - a1):.2e}  bound {Ra:.2e}  "
              f"sqrt(m)(E a - lead) {math.sqrt(m) * (ea - a1):+.4f}")
        check(f"(8.15) m={m}", 0 <= r["a"].min() and ea <= ETA * LAM * (v + 2 * q) / (2 * math.sqrt(2 * m)),
              f"min a {r['a'].min():.2e} >= 0, E a <= {ETA * LAM * (v + 2 * q) / (2 * math.sqrt(2 * m)):.5f}")
        Rb = ETA**2 * LAM**2 / 8 * (2 * T0 * u0 / math.sqrt(m) + (u0**2 + q * q) / m + 2 * T0**2 * D0 * m**-0.25) \
            + ETA**2 * LAM**2 * v * v / (4 * m)
        check(f"(8.19) m={m}", abs(eb - binf) <= Rb + 4 * seb,
              f"E b {eb:.5f}±{seb:.5f}  limit {binf:.5f}  |diff| {abs(eb - binf):.5f}  bound {Rb:.4f}")
        for sgn, X in ((1, r["Xp"]), (-1, r["Xm"])):
            T = r["F"] + sgn * r["Y"]
            e1, se1 = ms(np.abs(X - T))
            mis = np.mean(np.sign(X) != np.sign(T))
            check(f"(8.3)/(8.4){'+-'[sgn < 0]} m={m}", e1 <= C0 / math.sqrt(m) + 4 * se1 and mis <= D0 * m**-0.25,
                  f"E|X-(F±Y)| {e1:.4f} <= {C0 / math.sqrt(m):.4f};  mismatch {mis:.4f} <= {D0 * m**-0.25:.3f}"
                  f"  (sqrt(m)*mismatch {math.sqrt(m) * mis:.3f})")
        A = np.sign(r["F"]) * (np.abs(r["F"]) > np.abs(r["Y"]))
        W = -ETA * LAM * math.sqrt(2 / math.pi) * A  # (7.17) contrast, gamma = 0
        ew, sew = ms(np.abs(r["tdotAB"] - W))
        nz = A != 0
        print(f"    pathwise (7.17): E|tdot_AB - W(F,Y)| = {ew:.4f}±{sew:.4f}; sign mismatch where A != 0: "
              f"{np.mean(np.sign(r['tdotAB'][nz]) != np.sign(W[nz])):.4f}")
        ea1, sea1 = ms(r["a_first"])
        check(f"Prop 8 held gamma=1 m={m}", abs(ea1) <= 4 * sea1 + 1.0 / math.sqrt(m),
              f"held first-position A (W has an even part): E a {ea1:+.5f}±{sea1:.5f}, sqrt(m) E a {math.sqrt(m) * ea1:+.4f}")
        if m == widths[-1]:
            check(f"pathwise W m={m}", ew < 0.1, f"E|tdot - W| {ew:.4f} < 0.1 (2-dim environment (F, Y) suffices)")
            re = run_reduced(m, N, "block", sq, sk, sv, rng, tie="exact")
            ebe, sebe = ms(re["b"])
            bex = ETA**2 * LAM**2 / (2 * math.pi)
            check(f"(7.24) exact tie m={m}", abs(ebe - bex) <= 4 * sebe + 0.003 and abs(eb - ebe) > 10 * sebe,
                  f"exact-tie E b {ebe:.5f}±{sebe:.5f} vs {bex:.5f}; limit-tie {eb:.5f} (ratio {eb / ebe:.3f}, "
                  f"pred {PF:.3f})")


def gauss_case(sq, sk, sv, widths, N, rng):
    """Referee's replacement for Gaussian embeddings: W = -(2 eta lam/pi) F/sqrt(F^2+Y^2) (contrast, held AB/BA),
    E b -> eta^2 lam^2/pi^2 * v/(v+q), sqrt(m) E a -> eta lam E sqrt(F^2+Y^2)/(2 pi)."""
    v, q = LAM * sv, sq * sk
    g = np.random.default_rng(7).standard_normal((2, 4_000_000))
    rho = np.mean(np.hypot(v * g[0], q * g[1]))
    binf = ETA**2 * LAM**2 / math.pi**2 * v / (v + q)
    bblock = ETA**2 * LAM**2 / math.pi**2 * math.atan(v / q)
    print(f"gauss v={v} q={q}: referee limit E b = {binf:.5f} (answer's block formula {bblock:.5f}); "
          f"sqrt(m) E a -> {ETA * LAM * rho / (2 * math.pi):.5f}")
    for m in widths:
        r = run_reduced(m, N, "gauss", sq, sk, sv, rng)
        ea, sea = ms(r["a"])
        eb, seb = ms(r["b"])
        Fm, Ym = r["Fm"], r["Ym"]
        W = -2 * ETA * LAM / math.pi * Fm / np.hypot(Fm, Ym)
        ew, _ = ms(np.abs(r["tdotAB"] - W))
        print(f"    m={m}: sqrt(m) E a {math.sqrt(m) * ea:.4f}±{math.sqrt(m) * sea:.4f}; E b {eb:.5f}±{seb:.5f}; "
              f"E|tdot - W(F_m,Y_m)| {ew:.4f}")
        if m == widths[-1]:
            check(f"gauss E b m={m}", abs(eb - binf) <= 4 * seb + 0.002 and abs(eb - bblock) > 4 * seb + 0.002,
                  f"E b {eb:.5f}±{seb:.5f}: referee {binf:.5f}, answer's block formula {bblock:.5f} excluded")
            check(f"gauss E a m={m}", abs(math.sqrt(m) * ea - ETA * LAM * rho / (2 * math.pi)) <= 4 * math.sqrt(m) * sea + 0.02,
                  f"sqrt(m) E a {math.sqrt(m) * ea:.4f} vs {ETA * LAM * rho / (2 * math.pi):.4f}")
            check(f"gauss pathwise W m={m}", ew < 0.05, f"E|tdot - W(F_m, Y_m)| {ew:.4f} < 0.05")


def main():
    rng = np.random.default_rng(89)
    print("== 1. brute-force autograd vs the answer's exact reduction")
    for emb in ("block", "gauss"):
        full_check(64, 20 if QUICK else 100, emb, 1.0, 1.0, 1.0, 1)
        full_check(256, 5 if QUICK else 20, emb, 1.3, 0.8, 0.7, 2)
    widths = [64, 256, 1024] if QUICK else [64, 256, 1024, 4096, 16384]
    N = 20_000 if QUICK else 200_000
    print("== 2. block embeddings (the answer's model)")
    for sq, sk, sv in ((1.0, 1.0, 1.0), (1.0, 0.5, 1.0)):
        block_case(sq, sk, sv, widths, N, rng)
    print("== 3. Gaussian embeddings (engine default)")
    for sq, sk, sv in ((1.0, 1.0, 1.0), (1.0, 0.5, 1.0)):
        gauss_case(sq, sk, sv, widths[:-1] if not QUICK else widths, N // 4, rng)
    print("FAILED: " + ", ".join(FAILS) if FAILS else "ALL PASS")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
