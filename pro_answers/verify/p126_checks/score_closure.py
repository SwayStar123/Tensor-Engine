"""Referee check of P126 section 6 (second-order score closure, (67)-(82)).
Setup (P122): d = 8, C = 0.5 I + 0.5 exp(-|i-j|/3), R = R_of(C, 1e-6), q, k ~ N(0, R) per channel, scores theta q.k/d,
causal mask, a_t uniform on the prefix, Omega_theta = E[P R P^T]. All Monte Carlo uses common random numbers (CRN):
the exact second theta-derivative F''(0) and the antithetic residual r_theta are evaluated on the same heads."""
import math
import time
import numpy as np
from scipy import optimize, special
from common import check, summary, A_of, R_of

D = 8
EPS = 1e-6
T0 = time.time()


def cov_C(T):
    i = np.arange(T)
    return 0.5 * np.eye(T) + 0.5 * np.exp(-np.abs(i[:, None] - i[None, :]) / 3)


def causal_a(T):
    return np.tril(np.ones((T, T))) / np.arange(1, T + 1)[:, None]


# ------------------------------------------------------------------ closed form (67) (general Q, K, R, a)
def omega0(a, R):
    return a @ R @ a.T


def omega2(a, Q, K, R, d=D, drop_g=False, g_factor=0.5, use_Qtt=False):
    """(67). a: (Tq, Tk) rows a_t; Q: Tq x Tq query cov; K, R: Tk x Tk key/value cov. Controls via flags."""
    KA, RA = a @ K, a @ R
    aKa = np.einsum("tu,tu->t", a, KA)
    Qd = np.diag(Q)
    bKb = np.diag(K)[None, :] - 2 * KA + aKa[:, None]
    trDK = a @ np.diag(K) - aKa
    g = (Qd / d)[:, None] * a * (bKb - trDK[:, None])
    tr = ((a @ (R * K) @ a.T)
          - np.einsum("tv,sv,tv->ts", RA, a, KA)
          - np.einsum("su,tu,su->ts", KA, a, RA)
          + (a @ R @ a.T) * (a @ K @ a.T))
    Qf = np.broadcast_to(Qd[:, None], Q.shape) if use_Qtt else Q
    G = g @ R @ a.T
    return Qf / d * tr + (0 if drop_g else g_factor * (G + G.T))


def omega2_brute(a, Q, K, R, d=D):
    """(67) literally: tr(R D_s K D_t) with dense D, g_t as written (loop; for cross-checking the fast form)."""
    T = a.shape[0]
    Dm = [np.diag(a[t]) - np.outer(a[t], a[t]) for t in range(T)]
    g = np.zeros_like(a)
    for t in range(T):
        for u in range(a.shape[1]):
            b = np.eye(a.shape[1])[u] - a[t]
            g[t, u] = Q[t, t] / d * a[t, u] * (b @ K @ b - np.trace(Dm[t] @ K))
    out = np.zeros((T, T))
    for t in range(T):
        for s in range(T):
            out[t, s] = Q[t, s] / d * np.trace(R @ Dm[s] @ K @ Dm[t]) + 0.5 * (g[t] @ R @ a[s] + a[t] @ R @ g[s])
    return out


# ------------------------------------------------------------------ CRN Monte Carlo
class Acc:
    def __init__(self):
        self.s, self.s2, self.n = {}, {}, 0

    def add(self, name, x):
        self.s[name] = self.s.get(name, 0) + x.sum(0)
        self.s2[name] = self.s2.get(name, 0) + (x * x).sum(0)

    def mean(self, name):
        return self.s[name] / self.n

    def se(self, name):
        m = self.mean(name)
        return np.sqrt(np.maximum(self.s2[name] / self.n - m * m, 0) / self.n)

    def var(self, name):
        m = self.mean(name)
        return np.maximum(self.s2[name] / self.n - m * m, 0)


def softmax_masked(E, mask):
    E = np.where(mask, E, -np.inf)
    E = E - E.max(-1, keepdims=True)
    P = np.exp(E)
    return P / P.sum(-1, keepdims=True)


def mc_heads(C, thetas, N, seed, batch, d=D, want_ranges=True, extra_pathwise=False):
    T = C.shape[0]
    R = R_of(C, EPS)
    A = A_of(C, EPS)                       # q = A Z, so cov(q) = R channelwise
    a = causal_a(T)
    mask = np.tril(np.ones((T, T), bool))
    RAt = R @ a.T
    rng = np.random.default_rng(seed)
    acc = Acc()
    F0 = omega0(a, R)
    worst = {th: 0.0 for th in thetas}
    viol = {th: -1.0 for th in thetas}
    done = 0
    while done < N:
        B = min(batch, N - done)
        Q = A @ rng.standard_normal((B, T, d))
        K = A @ rng.standard_normal((B, T, d))
        X = Q @ K.swapaxes(-1, -2) / d
        Xm = np.where(mask, X, 0.0)
        m = (a * Xm).sum(-1, keepdims=True)
        dev = Xm - m
        p1 = a * dev
        p2 = a * (dev ** 2 - (a * dev ** 2).sum(-1, keepdims=True))
        Gm = p2 @ RAt
        Fpp = Gm + Gm.swapaxes(-1, -2) + 2 * (p1 @ R) @ p1.swapaxes(-1, -2)
        acc.add("S2", Fpp / 2)
        if want_ranges:
            rt = np.where(mask, X, -np.inf).max(-1) - np.where(mask, X, np.inf).min(-1)
            S = rt[:, :, None] + rt[:, None, :]
            acc.add("S4", S ** 4)
            acc.add("rt4", (rt ** 4)[:, :, None] * np.ones((1, 1, T)))
        for th in thetas:
            Pp, Pm = softmax_masked(th * X, mask), softmax_masked(-th * X, mask)
            Fp = (Pp @ R) @ Pp.swapaxes(-1, -2)
            Fm = (Pm @ R) @ Pm.swapaxes(-1, -2)
            Fe = (Fp + Fm) / 2
            r = Fe - F0 - th ** 2 / 2 * Fpp
            acc.add(f"Fp{th}", Fp)
            acc.add(f"r{th}", r)
            acc.add(f"Fe{th}", Fe)
            if extra_pathwise and want_ranges:
                osc = osc_matrix(R)
                bd = osc / 32 * th ** 4 * S ** 4
                big = bd > 1e-6
                worst[th] = max(worst[th], float((np.abs(r)[big] / bd[big]).max()) if big.any() else 0.0)
                viol[th] = max(viol[th], float((np.abs(r) - bd).max()))
        done += B
        acc.n = done
    acc.F0, acc.R, acc.a, acc.worst, acc.viol = F0, R, a, worst, viol
    return acc


def osc_matrix(R):
    """osc_ts(R) = max - min of R over the causal prefixes K_t x K_s (prefix t+1, s+1)."""
    mx = np.maximum.accumulate(np.maximum.accumulate(R, 0), 1)
    mn = np.minimum.accumulate(np.minimum.accumulate(R, 0), 1)
    return mx - mn


def bound68(theta, R, S4mean):
    return theta ** 4 / 32 * osc_matrix(R) * S4mean


def zscore(diff, se):
    """diff/se with a floor on se (entries with exactly zero variance, e.g. token 0's deterministic row, need |diff| ~ 1e-12)."""
    return diff / np.maximum(se, 1e-12)


def tri_idx(T):
    return np.triu_indices(T)


# ------------------------------------------------------------------ Part 1
print("=== Part 1: Omega_2 closed form (67) vs CRN Monte Carlo ===")
MCS = {}
for T, N, batch in ((8, 400_000, 8000), (32, 200_000, 2000)):
    C = cov_C(T)
    R = R_of(C, EPS)
    a = causal_a(T)
    o2 = omega2(a, R, R, R)
    if T == 8:
        bf = omega2_brute(a, R, R, R)
        check(f"T={T} fast (67) == literal dense (67)", np.abs(o2 - bf).max() < 1e-13, f"max diff {np.abs(o2 - bf).max():.2e}")
    check(f"T={T} Omega_2 symmetric", np.abs(o2 - o2.T).max() < 1e-13, f"{np.abs(o2 - o2.T).max():.2e}")
    ths = [0.05, 0.1, 0.3, 1.0]
    t1 = time.time()
    acc = mc_heads(C, ths, N, 100 + T, batch, extra_pathwise=True)
    MCS[T] = acc
    iu = tri_idx(T)
    # (a) exact second derivative (CRN)
    mcS2, seS2 = acc.mean("S2"), acc.se("S2")
    z = zscore(o2 - mcS2, seS2)[iu]
    check(f"T={T} (67) vs MC of exact F''(0)/2: max |z| over {len(z)} entries < 5", np.abs(z).max() < 5,
          f"max|diff| {np.abs(o2 - mcS2).max():.2e}, max se {seS2.max():.2e}, max|z| {np.abs(z).max():.2f} (N={N})")
    # (b) symmetric differences at theta = 0.05, 0.1, Richardson-extrapolated to remove the O(theta^2) bias (se: conservative triangle bound)
    sd1 = (acc.mean("Fe0.05") - acc.F0) / 0.05 ** 2
    sd2 = (acc.mean("Fe0.1") - acc.F0) / 0.1 ** 2
    ext = (4 * sd1 - sd2) / 3
    extse = (4 * acc.se("Fe0.05") / 0.05 ** 2 + acc.se("Fe0.1") / 0.1 ** 2) / 3
    z2 = ((o2 - ext) / np.maximum(extse, 1e-9))[iu]
    check(f"T={T} (67) vs Richardson-extrapolated symmetric differences (theta = 0.05, 0.1): max |z| < 5", np.abs(z2).max() < 5,
          f"max|diff| {np.abs(o2 - ext).max():.2e}, max se {extse.max():.2e}, max|z| {np.abs(z2).max():.2f} (se floor 1e-9 = round-off of the cancellation at theta=0.05)")
    # (c) the quoted numbers
    for th in (0.1, 0.3, 1.0):
        dm = (acc.mean(f"Fp{th}") - acc.F0) / th ** 2
        print(f"   T={T} theta={th}: max-entry |Omega_theta-Omega_0|/theta^2 (plain MC) = {np.abs(dm).max():.5f}")
    print(f"   T={T}: max |Omega_2| = {np.abs(o2).max():.5f}  (P122: 0.0128)")
    check(f"T={T} max-entry Omega_2 ~ 0.0128 (|x-0.0128| < 5e-4)", abs(np.abs(o2).max() - 0.0128) < 5e-4, f"{np.abs(o2).max():.5f}")
    # controls
    for nm, kw in (("drop g-term", dict(drop_g=True)), ("drop the 1/2", dict(g_factor=1.0)), ("Q_ts -> Q_tt", dict(use_Qtt=True))):
        oc = omega2(a, R, R, R, **kw)
        zc = zscore(oc - mcS2, seS2)[iu]
        check(f"T={T} control '{nm}' must FAIL (max|z| > 8)", np.abs(zc).max() > 8, f"max|z| {np.abs(zc).max():.1f}, max|diff| {np.abs(oc - mcS2).max():.2e}")
    print(f"   [{time.time() - t1:.0f}s]", flush=True)

# ------------------------------------------------------------------ Part 2
print("\n=== Part 2: remainder at theta = 0.5, 1, 2; bound (68); (69), (70) ===")
for T in (8, 32):
    C = cov_C(T)
    acc = MCS[T]
    R, a = acc.R, acc.a
    o2 = omega2(a, R, R, R)
    S4 = acc.mean("S4")
    for th in (1.0,):
        rem = acc.mean(f"r{th}")
        remse = acc.se(f"r{th}")
        Om = acc.mean(f"Fp{th}")
        Bd = bound68(th, R, S4)
        iu = tri_idx(T)
        mx = np.abs(th ** 2 * o2).max()
        print(f"   T={T} theta={th}: max|theta^2 Omega_2| {mx:.4e}, max|remainder| {np.abs(rem).max():.4e} (se {remse.max():.1e}), "
              f"max Omega_theta-Omega_0 {np.abs(Om - acc.F0).max():.4e}")
        mask = np.abs(o2) > 0.1 * np.abs(o2).max()
        fr = np.abs(rem[mask] / (th ** 2 * o2[mask]))
        print(f"      remainder / (theta^2 Omega_2) over entries with |Omega_2| > 10% max: median {np.median(fr):.3f}, max {fr.max():.3f}; "
              f"remainder / Omega_theta: max {np.abs(rem / Om).max():.4f}")
        ratio = Bd[iu] / np.maximum(np.abs(rem[iu]), 1e-300)
        sig = np.abs(rem[iu]) > 5 * remse[iu]
        print(f"      (68) bound(MC 4th moment) / |remainder| (entries > 5 se): median {np.median(ratio[sig]):.1f}, min {ratio[sig].min():.1f}, "
              f"max-entry bound {Bd.max():.3e} vs max-entry remainder {np.abs(rem).max():.3e} -> {Bd.max() / np.abs(rem).max():.1f}x")
        check(f"T={T} (68) holds entrywise at theta={th} (bound >= |remainder| - 5 se)", bool(np.all(Bd[iu] >= np.abs(rem[iu]) - 5 * remse[iu])),
              f"min (bound - |rem|) = {(Bd[iu] - np.abs(rem[iu])).min():.3e}")
        # pathwise (72)
        wst = acc.worst[th] if th in acc.worst else None
    for th in (0.1, 0.3, 1.0):
        check(f"T={T} (72) pathwise |r| <= c theta^4 S^4 at theta={th}", acc.viol[th] <= 1e-12, f"max (|r| - bound) {acc.viol[th]:.2e}; max ratio (bound > 1e-6) {acc.worst[th]:.4f}")

# theta = 0.5, 2 remainder (T=8, 32 reuse heads via new runs)
for T, N, batch in ((8, 100_000, 8000), (32, 40_000, 2000)):
    C = cov_C(T)
    acc = mc_heads(C, [0.5, 1.0, 2.0], N, 7 + T, batch)
    R, a = acc.R, acc.a
    o2 = omega2(a, R, R, R)
    S4 = acc.mean("S4")
    for th in (0.5, 1.0, 2.0):
        rem, remse = acc.mean(f"r{th}"), acc.se(f"r{th}")
        Om = acc.mean(f"Fp{th}")
        Bd = bound68(th, R, S4)
        mask = np.abs(o2) > 0.1 * np.abs(o2).max()
        fr = np.abs(rem[mask] / (th ** 2 * o2[mask]))
        sig = np.abs(rem) > 5 * remse
        iu = tri_idx(T)
        print(f"   T={T} theta={th}: remainder/(theta^2 Omega_2): median {np.median(fr):.3f} max {fr.max():.3f}; "
              f"remainder/Omega_theta max {np.abs(rem / Om).max():.4f}; (68) bound max-entry {Bd.max():.3e} vs |rem| {np.abs(rem).max():.3e} "
              f"({Bd.max() / np.abs(rem).max():.1f}x); bound/Omega_theta max {np.abs(Bd / Om).max():.3f}")
        check(f"T={T} (68) valid at theta={th}", bool(np.all(Bd[iu] >= np.abs(rem[iu]) - 5 * remse[iu])), f"min margin {(Bd[iu] - np.abs(rem[iu])).min():.3e}")

# (69), (70)
print("--- (69) E r_t^4 = Q_tt^2 (d+2)/d^3 E[range G]^4,  and (70)")
rng = np.random.default_rng(69)
T = 32
C = cov_C(T)
R = R_of(C, EPS)
acc = MCS[T]
for t in (3, 15, 31):
    Kt = R[: t + 1, : t + 1]
    Lk = np.linalg.cholesky(Kt)
    G = (Lk @ rng.standard_normal((t + 1, 2_000_000))).T
    rg = G.max(1) - G.min(1)
    e4 = (rg ** 4).mean()
    se_e4 = (rg ** 4).std() / math.sqrt(len(rg))
    pred = R[t, t] ** 2 * (D + 2) / D ** 3 * e4
    mc = acc.mean("rt4")[t, 0]
    se = acc.se("rt4")[t, 0]
    zz = (pred - mc) / math.hypot(se, R[t, t] ** 2 * (D + 2) / D ** 3 * se_e4)
    check(f"(69) t={t}: E r_t^4 formula vs direct head MC", abs(zz) < 4, f"formula {pred:.4e}, MC {mc:.4e} +- {se:.1e}, z {zz:.2f}")
    # (70)
    a_t = np.zeros(T)
    a_t[: t + 1] = 1 / (t + 1)
    Bm = np.eye(T)[: t + 1, : t + 1] - a_t[None, : t + 1]          # row u = b_tu (restricted to prefix)
    var_u = np.einsum("ui,ij,uj->u", Bm, Kt, Bm)
    v = var_u.max()
    At = 2 * (t + 1)
    bound70 = 4 * v ** 2 * (math.log(At) ** 2 + 2 * math.log(At) + 2)
    Y = G @ Bm.T
    m4 = (np.abs(Y).max(1) ** 4).mean()
    check(f"(70) t={t}: E max|b^T G|^4 <= bound", m4 <= bound70, f"MC {m4:.4f}, bound {bound70:.4f} ({bound70 / m4:.2f}x); range^4 MC {e4:.3f} vs 16*MC {16 * m4:.3f} vs 16*bound {16 * bound70:.3f} ({16 * bound70 / e4:.2f}x loose)")

print("--- (68) with the (69)/(70) explicit fallback in place of MC E(r_t+r_s)^4  [(r_t+r_s)^4 <= 8(r_t^4+r_s^4)]")
for T in (8, 32):
    C = cov_C(T)
    R = R_of(C, EPS)
    acc = MCS[T]
    rt4 = np.zeros(T)
    for t in range(T):
        Kt = R[: t + 1, : t + 1]
        a_t = np.full(t + 1, 1 / (t + 1))
        Bm = np.eye(t + 1) - a_t[None]
        v = np.einsum("ui,ij,uj->u", Bm, Kt, Bm).max()
        At = 2 * (t + 1)
        m4 = 4 * v ** 2 * (math.log(At) ** 2 + 2 * math.log(At) + 2)
        rt4[t] = R[t, t] ** 2 * (D + 2) / D ** 3 * 16 * m4
    S4fb = 8 * (rt4[:, None] + rt4[None, :])
    Bfb = bound68(1.0, R, S4fb)
    rem = acc.mean("r1.0")
    S4mc = acc.mean("S4")
    print(f"   T={T}: E(r_t+r_s)^4 MC median {np.median(S4mc):.3e}; fallback median {np.median(S4fb):.3e} ({np.median((S4fb / np.where(S4mc > 0, S4mc, np.nan))[S4mc > 0]):.1f}x); "
          f"max-entry bound MC-based {bound68(1.0, R, S4mc).max():.3e}, fallback {Bfb.max():.3e}, remainder {np.abs(rem).max():.3e} -> fallback {Bfb.max() / np.abs(rem).max():.0f}x loose; "
          f"P122's 160x for the old bound")

# ------------------------------------------------------------------ Part 3
print("\n=== Part 3: (71) counterexample d = 8, R = I_2 ===")
zg, wg = np.polynomial.hermite_e.hermegauss(200)
wg = wg / wg.sum()
xl, wl = special.roots_genlaguerre(200, D / 2 - 1)
wl = wl / wl.sum()                                          # |q|^2/2 ~ Gamma(d/2) => |q|^2 = 2 xl
qn = np.sqrt(2 * xl)


def Etanh2(theta):
    x = theta * qn[:, None] * math.sqrt(2) / 16 * zg[None, :]
    return (wl[:, None] * wg[None, :] * np.tanh(x) ** 2).sum()


Ex2 = (wl[:, None] * wg[None, :] * (qn[:, None] * math.sqrt(2) / 16 * zg[None, :]) ** 2).sum()
Ex4 = (wl[:, None] * wg[None, :] * (qn[:, None] * math.sqrt(2) / 16 * zg[None, :]) ** 4).sum()
Ex6 = (wl[:, None] * wg[None, :] * (qn[:, None] * math.sqrt(2) / 16 * zg[None, :]) ** 6).sum()
check("E x^2 = 1/16, E x^4 = 15/1024, E x^6 = 225/32768", abs(Ex2 - 1 / 16) < 1e-14 and abs(Ex4 - 15 / 1024) < 1e-14 and abs(Ex6 - 225 / 32768) < 1e-14,
      f"{Ex2:.12f} {Ex4:.12f} {Ex6:.12f}")
Om0, Om1 = 0.5, 0.5 + 0.5 * Etanh2(1.0)
# Omega_2 by (67): one query token, two key tokens, a = (1/2, 1/2), Q = [[1]], K = R = I_2
a2 = np.array([[0.5, 0.5]])
o2_toy = omega2(a2, np.eye(1), np.eye(2), np.eye(2))[0, 0]
check("Omega_2 = 1/32 by (67)", abs(o2_toy - 1 / 32) < 1e-15, f"{o2_toy:.15f}")
br = Om0 + o2_toy - Om1
print(f"   E tanh^2(x) = {Etanh2(1.0):.12f}; Omega_1 = {Om1:.12f}; bracket Omega_0+Omega_2-Omega_1 = {br:.8e}")
check("(71): 5/1344 <= bracket <= 5/1024", 5 / 1344 <= br <= 5 / 1024, f"{5 / 1344:.6e} <= {br:.6e} <= {5 / 1024:.6e}")
print(f"   bracket/Omega_2 = {br / o2_toy * 100:.3f}% (claim 11.90% - 15.625%)")
check("(71) percent bracket 11.90%..15.625%", 11.90 <= br / o2_toy * 100 <= 15.625, f"{br / o2_toy * 100:.3f}%")
# also the sharper relative-to-Omega_theta-Omega_0
print(f"   (Omega_1 - Omega_0)/Omega_2 = {(Om1 - Om0) / o2_toy:.4f}")
rng = np.random.default_rng(71)
Ns = 6_000_000
ps = []
for th in (0.5, 1.0, 2.0):
    acc_ = []
    for _ in range(6):
        q = rng.standard_normal((Ns // 6, D))
        k1, k2 = rng.standard_normal((2, Ns // 6, D))
        s = th * np.stack([(q * k1).sum(1), (q * k2).sum(1)], 1) / D
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        acc_.append((p * p).sum(1))
    v = np.concatenate(acc_)
    ex = 0.5 + 0.5 * Etanh2(th)
    zz = (v.mean() - ex) / (v.std() / math.sqrt(len(v)))
    check(f"Omega_theta = 1/2 + 1/2 E tanh^2(theta x) by direct 2-key attention MC, theta={th}", abs(zz) < 4, f"MC {v.mean():.6f} +- {v.std() / math.sqrt(len(v)):.1e} vs {ex:.6f}, z {zz:.2f}")
# theta scaling of the closure error in the toy
for th in (0.3, 1.0, 2.0):
    rem = 0.5 * Etanh2(th) - th ** 2 / 32
    print(f"   toy theta={th}: Omega_theta - Omega_0 - theta^2 Omega_2 = {rem:.4e} = {rem / (th ** 2 / 32) * 100:.2f}% of theta^2 Omega_2")

# ------------------------------------------------------------------ Part 4
print("\n=== Part 4: antithetic residual (72)-(74), variance reduction, (75) tail ===")
for T in (8, 32):
    acc = MCS[T]
    R = acc.R
    o2 = omega2(acc.a, R, R, R)
    for th in (0.3, 1.0):
        iu = tri_idx(T)
        # unbiasedness of r: E r = Omega_theta - Omega_0 - theta^2 Omega_2 with the plain estimator as reference (independent heads not needed:
        # compare means with the correlated-difference se from the same heads).  Use the paired quantity Fp - F0 - theta^2 Omega_2 - r, whose mean must be 0 for the
        # *population* identity E[(Fp - Fm)/2] = 0 (evenness): check evenness instead.
        r_m, r_se = acc.mean(f"r{th}"), acc.se(f"r{th}")
        Fp_m, Fp_se = acc.mean(f"Fp{th}"), acc.se(f"Fp{th}")
        # plain: Omega_theta - Omega_0 - theta^2 Omega_2 from Fp directly
        plain = Fp_m - acc.F0 - th ** 2 * o2
        okv = acc.var(f"r{th}")[iu] > 0
        vr = (acc.var(f"Fp{th}")[iu] / np.where(okv, acc.var(f"r{th}")[iu], 1))[okv]
        zz = zscore(plain - r_m, np.sqrt(Fp_se ** 2 + r_se ** 2))[iu]            # conservative (ignores positive correlation)
        check(f"T={T} theta={th}: E r_theta equals plain-MC Omega_theta-Omega_0-theta^2 Omega_2 (conservative z)", np.abs(zz).max() < 5,
              f"max|z| {np.abs(zz).max():.2f}; max|r mean| {np.abs(r_m).max():.2e}")
        sig = np.abs(Fp_m - acc.F0)[iu]
        print(f"   T={T} theta={th}: variance of plain F(theta) / variance of r_theta: median {np.median(vr):.0f}, min {vr.min():.0f}, max {vr.max():.0f}; "
              f"se(Omega_theta) plain max {Fp_se.max():.2e} vs se(r) max {r_se.max():.2e} (N={acc.n}); relative to signal max|Omega_t-Omega_0| {np.abs(Fp_m - acc.F0).max():.2e}")
        ve = (acc.var(f"Fe{th}")[iu] / np.where(okv, acc.var(f"r{th}")[iu], 1))[okv]
        print(f"      (even part Fe alone: var ratio to r median {np.median(ve):.0f})")

print("--- (75) Chernoff tail of X_ta - X_tb vs MC")
rng = np.random.default_rng(75)
T = 32
C = cov_C(T)
R = R_of(C, EPS)
for (t, ia, ib) in ((31, 0, 1), (31, 5, 20), (10, 3, 8)):
    tau2 = R[t, t] * (R[ia, ia] + R[ib, ib] - 2 * R[ia, ib])
    tau = math.sqrt(tau2)
    # X_ta-X_tb = q.(ka-kb)/d, q ~ N(0,Q_tt I_d), w=ka-kb ~ N(0, Kw I_d): exact sample as sum of d products
    Nn = 20_000_000
    q = rng.standard_normal((Nn // 4, D)) * math.sqrt(R[t, t])
    w = rng.standard_normal((Nn // 4, D)) * math.sqrt(R[ia, ia] + R[ib, ib] - 2 * R[ia, ib])
    x = np.abs((q * w).sum(1)) / D
    for xv in (0.5 * tau, 1.0 * tau, 2.0 * tau):
        y = xv / tau
        Sx = math.sqrt(1 + 4 * y * y)
        ch = 2 * math.exp(-D / 2 * (Sx - 1 - math.log((Sx + 1) / 2)))
        mc = (x > xv).mean()
        check(f"(75) tail t={t} keys ({ia},{ib}) x={y:.1f} tau", ch >= mc, f"Chernoff {ch:.3e} >= MC {mc:.3e} (ratio {ch / max(mc, 1e-12):.1f}); mgf exponent d tau^2/... tau = {tau:.3f}")
# mgf check exactness
s = 0.7
tau2 = 0.9
d_ = D
q = rng.standard_normal((4_000_000, d_))
w = rng.standard_normal((4_000_000, d_)) * math.sqrt(tau2)
mg = np.exp(s * (q * w).sum(1) / d_).mean()
print(f"   mgf check: MC {mg:.4f} vs (1 - tau^2 s^2/d^2)^(-d/2) = {(1 - tau2 * s * s / d_ ** 2) ** (-d_ / 2):.4f}")

# ------------------------------------------------------------------ Part 5
print("\n=== Part 5: tangents (77)-(79) ===")


def softmax1(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


rng = np.random.default_rng(77)
T = 32
C = cov_C(T)
R = R_of(C, EPS)
A_ = A_of(C, EPS)
nB = 4000
Q = A_ @ rng.standard_normal((nB, T, D))
K = A_ @ rng.standard_normal((nB, T, D))
V = A_ @ rng.standard_normal((nB, T, D))
dQ = rng.standard_normal((nB, T, D)) * 0.5
mask = np.tril(np.ones((T, T), bool))
a = causal_a(T)
th = 1.0
X = Q @ K.swapaxes(-1, -2) / D
P = softmax_masked(th * X, mask)
dX = dQ @ K.swapaxes(-1, -2) / D                                   # all rows perturbed simultaneously (row-wise independent)
dXm = np.where(mask, dX, 0.0)
tang = th * P * (dXm - (P * dXm).sum(-1, keepdims=True))           # exact d p / d eps
do_exact = tang @ V
eps_ = 1e-6
Pp = softmax_masked(th * (X + eps_ * dX), mask)
Pm = softmax_masked(th * (X - eps_ * dX), mask)
do_fd = ((Pp - Pm) @ V) / (2 * eps_)
check("exact softmax tangent vs finite difference", np.abs(do_exact - do_fd).max() < 1e-6, f"max diff {np.abs(do_exact - do_fd).max():.2e}, scale {np.abs(do_fd).max():.2f}")
lead = th * (a * (dXm - (a * dXm).sum(-1, keepdims=True))) @ V
# verify (77) written form equals this
kbar = (a[None] @ K)                                               # (nB, T, D)
o77 = np.zeros_like(lead)
for t in (5, 31):
    coef = np.einsum("bd,bud->bu", dQ[:, t], K - kbar[:, t:t + 1, :]) / D
    o77[:, t] = th * np.einsum("bu,bud->bd", a[t][None] * coef, V)
check("(77) written form equals th * Dp_0[dX] V", np.abs(o77[:, [5, 31]] - lead[:, [5, 31]]).max() < 1e-12, f"{np.abs(o77[:, [5, 31]] - lead[:, [5, 31]]).max():.2e}")
dP1 = np.abs(tang - th * a * (dXm - (a * dXm).sum(-1, keepdims=True))).sum(-1)       # (79) LHS, (nB, T)
rX = np.where(mask, X, -np.inf).max(-1) - np.where(mask, X, np.inf).min(-1)
rdX = np.where(mask, dX, -np.inf).max(-1) - np.where(mask, dX, np.inf).min(-1)
rhs = th ** 2 / 2 * rX * rdX
ratio = dP1 / np.maximum(rhs, 1e-300)
print(f"   (79) random heads theta={th}: max LHS/RHS {ratio.max():.4f}, median {np.median(ratio[:, 4:]):.4f}")
check("(79) on random heads (LHS <= RHS)", ratio.max() <= 1, f"max ratio {ratio.max():.4f}")
# adversarial search of (79) on n points
worst = 0.0
for n in (2, 3, 5, 8):
    def neg(z):
        X_, dX_ = z[:n], z[n:]
        th_ = 1.0
        p0 = np.full(n, 1 / n)
        pe = softmax1(th_ * X_)
        l = np.abs(th_ * pe * (dX_ - (pe * dX_).sum()) - th_ * p0 * (dX_ - (p0 * dX_).sum())).sum()
        r_ = th_ ** 2 / 2 * (X_.max() - X_.min()) * (dX_.max() - dX_.min())
        return -l / max(r_, 1e-12)
    for s in range(60):
        z0 = rng.standard_normal(2 * n) * rng.choice([0.5, 2, 6])
        res = optimize.minimize(neg, z0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-10, fatol=1e-14))
        worst = max(worst, -res.fun)
print(f"   (79) adversarial (Nelder-Mead, n=2..8, uniform a): sup LHS/RHS found {worst:.4f}")
check("(79) adversarial search finds no violation", worst <= 1, f"{worst:.4f}")
# remainders of the tangent as a fraction at theta = 0.3, 1, 3 (value-integrated gain)
print("--- gain G(theta) = E sum_t w_t^T R w_t, w_t = theta p (dX - p.dX); relative remainder vs theta^2 G1 (leading, p -> a)")
rem_g = {}
for th in (0.1, 0.3, 1.0, 2.0):
    P = softmax_masked(th * X, mask)
    w = th * P * (dXm - (P * dXm).sum(-1, keepdims=True))
    w1 = th * a * (dXm - (a * dXm).sum(-1, keepdims=True))
    G = np.einsum("btu,uv,btv->bt", w, R, w)
    G1 = np.einsum("btu,uv,btv->bt", w1, R, w1)
    rel = (G.mean() - G1.mean()) / G1.mean()
    se = np.std((G - G1).mean(1)) / math.sqrt(nB) / G1.mean()
    rem_g[th] = rel
    print(f"   theta={th}: exact gain / leading = {G.mean() / G1.mean():.4f} (relative remainder {rel:+.4f} +- {se:.4f}); rel/theta^2 = {rel / th ** 2:+.4f}, rel/theta^4 = {rel / th ** 4:+.4f}")
check("gain's relative remainder scales ~ theta^2 (rel/theta^2 within 25% between theta=0.1 and 0.3)", abs(rem_g[0.3] / 0.09 / (rem_g[0.1] / 0.01) - 1) < 0.25,
      f"{rem_g[0.1] / 0.01:+.4f} vs {rem_g[0.3] / 0.09:+.4f}")
check("gain's relative remainder is NOT O(theta^4): rel/theta^4 at 0.1 is large", abs(rem_g[0.1] / 1e-4) > 10 * abs(rem_g[1.0] / 1.0), f"rel/theta^4: {rem_g[0.1] / 1e-4:+.2f} (0.1) vs {rem_g[1.0]:+.2f} (1.0)")

# ------------------------------------------------------------------ Part 6
print("\n=== Part 6: does the deterministic closure certify? theta = 1, d = 8 ===")
for T, N, batch in ((8, 200_000, 8000), (32, 100_000, 2000), (256, 1_500, 50)):
    C = cov_C(T)
    t1 = time.time()
    acc = mc_heads(C, [1.0], N, 600 + T, batch)
    R, a = acc.R, acc.a
    o2 = omega2(a, R, R, R)
    rem, remse = acc.mean("r1.0"), acc.se("r1.0")
    Om = acc.mean("Fp1.0")
    S4 = acc.mean("S4")
    Bd = bound68(1.0, R, S4)
    nF = lambda M: np.linalg.norm(M)
    print(f"   T={T} (N={N}, {time.time() - t1:.0f}s): ||Omega_theta||_F {nF(Om):.3f}; ||theta^2 Omega_2||_F {nF(o2):.3f}; ||remainder||_F {nF(rem):.4f} "
          f"(se of entries <= {remse.max():.1e}); closure relative error ||rem||/||Omega_theta|| = {nF(rem) / nF(Om):.4f}; "
          f"max-entry rem / max-entry Omega_theta {np.abs(rem).max() / np.abs(Om).max():.4f}")
    print(f"      (68) bound: ||Bd||_F {nF(Bd):.3f} -> relative to ||Omega_theta||_F {nF(Bd) / nF(Om):.3f}; to ||Omega_theta - Omega_0||_F {nF(Bd) / nF(Om - acc.F0):.3f}; "
          f"measured/bound = {nF(rem) / nF(Bd):.4f}")
    thstar = (0.01 / (nF(Bd) / nF(Om))) ** 0.25
    thmeas = (0.01 / (nF(rem) / nF(Om))) ** 0.25 if nF(rem) > 0 else float("inf")
    print(f"      theta at which the (68) bound gives 1% (Frobenius, rel. to Omega_theta): {thstar:.3f} (measured closure error 1% at ~{thmeas:.2f} by theta^4 scaling from theta=1)")

# depth propagation (80) on L = 4 blocks
print("--- depth propagation (80), L = 4, alpha^2 = 1/L, Phi(C) = C + alpha^2 Omega(C)")
L_BLK = 4
AL2 = 1 / L_BLK
TH = 1.0


def closure_map(C, th=TH):
    R = R_of(C, EPS)
    a = causal_a(C.shape[0])
    return C + AL2 * (omega0(a, R) + th ** 2 * omega2(a, R, R, R))


def jac_norm(fun, C, h=1e-6):
    """Frobenius->Frobenius operator norm of the Jacobian restricted to symmetric directions (FD, orthonormal basis)."""
    T = C.shape[0]
    cols = []
    for i in range(T):
        for j in range(i, T):
            E = np.zeros((T, T))
            E[i, j] = E[j, i] = 1 if i == j else 1 / math.sqrt(2)
            cols.append(((fun(C + h * E) - fun(C - h * E)) / (2 * h)).ravel())
    return np.linalg.svd(np.array(cols).T, compute_uv=False)[0]


def fallback_S4(Rl):
    T = Rl.shape[0]
    rt4 = np.zeros(T)
    for t in range(T):
        Kt = Rl[: t + 1, : t + 1]
        Bm = np.eye(t + 1) - np.full((1, t + 1), 1 / (t + 1))
        v = np.einsum("ui,ij,uj->u", Bm, Kt, Bm).max()
        At = 2 * (t + 1)
        rt4[t] = Rl[t, t] ** 2 * (D + 2) / D ** 3 * 16 * 4 * v ** 2 * (math.log(At) ** 2 + 2 * math.log(At) + 2)
    return 8 * (rt4[:, None] + rt4[None, :])


def run_chain(T, N, th, verbose):
    C0 = cov_C(T)
    Ct, Cc = C0.copy(), C0.copy()                 # true chain (closure + measured residual) and closure chain
    C00 = C0.copy()                               # theta = 0 chain (signal of the score scale)
    e_mc = e_fb = 0.0
    bs = 4000 if T == 8 else 1000
    for l in range(L_BLK):
        acc = mc_heads(Cc, [th], N, 900 + 10 * l + T, bs)
        Rl = acc.R
        r_mc = AL2 * np.linalg.norm(bound68(th, Rl, acc.mean("S4")))
        r_fb = AL2 * np.linalg.norm(bound68(th, Rl, fallback_S4(Rl)))
        Lip = jac_norm(lambda C: closure_map(C, th), Cc)
        e_mc, e_fb = Lip * e_mc + r_mc, Lip * e_fb + r_fb
        accT = mc_heads(Ct, [th], N, 950 + 10 * l + T, bs, want_ranges=False)
        Ct = closure_map(Ct, th) + AL2 * accT.mean(f"r{th}")
        Cc = closure_map(Cc, th)
        C00 = closure_map(C00, 0.0)
        if verbose:
            print(f"   T={T} block {l}: Lip(closure map, local Jacobian) {Lip:.3f}; per-block bound r_l: MC-moment {r_mc:.3e}, explicit-fallback {r_fb:.3e}; "
                  f"measured per-block residual alpha^2||E r||_F {AL2 * np.linalg.norm(acc.mean(f'r{th}')):.3e}; e (MC-moment) {e_mc:.3e}, e (fallback) {e_fb:.3e}", flush=True)
    actual = np.linalg.norm(Ct - Cc)
    sig = np.linalg.norm(Cc - C00)
    nC = np.linalg.norm(Ct)
    return dict(actual=actual, e_mc=e_mc, e_fb=e_fb, sig=sig, nC=nC, Rdiff=np.abs(R_of(Ct, EPS) - R_of(Cc, EPS)).max())


for T, N in ((8, 200_000), (32, 60_000)):
    o = run_chain(T, N, TH, True)
    print(f"   T={T}: after L={L_BLK}: ||C_L||_F {o['nC']:.3f}; actual closure error ||C_true - C_closure||_F = {o['actual']:.3e} "
          f"({o['actual'] / o['nC'] * 100:.3f}% of ||C_L||); certified (80) bound: MC-moment {o['e_mc']:.3e} ({o['e_mc'] / o['nC'] * 100:.2f}%), "
          f"fallback {o['e_fb']:.3e} ({o['e_fb'] / o['nC'] * 100:.2f}%); bound/actual = {o['e_mc'] / o['actual']:.0f}x, {o['e_fb'] / o['actual']:.0f}x")
    print(f"      score-scale signal ||C_L(theta=1) - C_L(theta=0)||_F = {o['sig']:.4f}: closure error is {o['actual'] / o['sig'] * 100:.2f}% of it; "
          f"(82)-type certificate e/(sig - e): MC-moment {o['e_mc'] / (o['sig'] - o['e_mc']) if o['sig'] > o['e_mc'] else float('inf'):.3g} (inf = denominator not positive), "
          f"correlation max-entry diff true vs closure {o['Rdiff']:.2e}")
    check(f"T={T}: (80) bound is valid (certified >= actual closure error)", o["e_mc"] >= o["actual"] and o["e_fb"] >= o["actual"], f"{o['e_mc']:.2e}, {o['e_fb']:.2e} >= {o['actual']:.2e}")
    print(f"   INFO T={T}, theta=1, L=4: deterministic (80) bound certifies {o['e_mc'] / o['nC'] * 100:.1f}% (MC fourth moment) / {o['e_fb'] / o['nC'] * 100:.0f}% (explicit (70)) of ||C_L||_F -> 1% certified: "
          f"{'yes' if o['e_mc'] / o['nC'] < 0.01 else 'NO'}")
print("--- theta grid for the (80) bound, L = 4 (certified % of ||C_L||_F | actual % | certified error / score-scale signal)")
for T, N in ((8, 40_000), (32, 20_000)):
    for th in (0.1, 0.2, 0.3, 0.5, 1.0):
        o = run_chain(T, N, th, False)
        print(f"   T={T} theta={th}: certified {o['e_mc'] / o['nC'] * 100:.3f}% (MC-moment) / {o['e_fb'] / o['nC'] * 100:.2f}% (explicit) | actual {o['actual'] / o['nC'] * 100:.5f}% | "
              f"e_mc/signal {o['e_mc'] / o['sig']:.3f}, actual/signal {o['actual'] / o['sig']:.4f}  (signal {o['sig']:.4f})", flush=True)
# true-map Lipschitz estimate (fixed samples) vs closure map, T = 8
T = 8
C0 = cov_C(T)
rngj = np.random.default_rng(5)
Zq, Zk = rngj.standard_normal((2, 20000, T, D))
mask8 = np.tril(np.ones((T, T), bool))
R0 = R_of(C0, EPS)


def true_map_fixed(C):
    A = A_of(C, EPS)
    Rl = R_of(C, EPS)
    Q, K = A @ Zq, A @ Zk
    X = Q @ K.swapaxes(-1, -2) / D
    P = softmax_masked(TH * X, mask8)
    return C + AL2 * ((P @ Rl) @ P.swapaxes(-1, -2)).mean(0)


print(f"   Lipschitz at C_0, T=8: closure map {jac_norm(closure_map, C0):.4f}; true map (20000 fixed heads, FD) {jac_norm(true_map_fixed, C0, 1e-5):.4f}")
print("\n=== counts ===")
summary()
print(f"[total {time.time() - T0:.0f}s]")
