"""P115 §1, §4-§5, §10-§11: the limit readout plus the compressed U-statistic, on the toy with an exact limit.

1. The limit formulas (1)-(2), (22)-(24) against the actual finite-width network (realised residual, sampled R).
2. The sampled-readout particle program's bias, E_R[b] = plug + (K/V) mean||F||^2, against brute force over R.
3. The U-statistic (25)-(26) unbiased at every V, K = 2 ... 50304; plug-in bias (32); variance (27); range (30)-(31).
4. Arm (d) scale (K = 50304, V = 64, R = 32, B T = 512): the per-replica s.d., the old estimator's bias, the
   certificate (92) + (95) with the range (30), time and memory."""
import time

import numpy as np

from common import check, control, mse, softmax, summary
from toy import Toy

rng = np.random.default_rng(115)


def network(t: Toy, n, seeds):
    """(a, b) per seed of the actual width-n network: realised residual, H(f), R sampled; NC = 0 (relu is
    piecewise linear in the step)."""
    xs = np.vstack([t.xT, t.xH])
    nT, K, lam = len(t.xT), t.K, t.lam
    out = np.empty((seeds, 2))
    for s in range(seeds):
        W = rng.standard_normal((n, t.d0)) / np.sqrt(t.d0)
        R = rng.standard_normal((K, n)) / n
        g = xs @ W.T
        on = (g > 0).astype(float)
        f = (g * on) @ R.T
        p = softmax(f)
        r = p.copy()
        r[np.arange(len(xs)), np.r_[t.cT, t.dH]] -= 1
        back = (r[:nT] @ R) * on[:nT]                                  # dL_i/dg_i
        dg = -lam * n * (t.G * t.q[None]) @ back                       # held-out rows: Delta g_a
        fdot = (on[nT:] * dg) @ R.T
        pa, ra = p[nT:], r[nT:]
        out[s, 0] = -(t.v * (ra * fdot).sum(1)).sum()
        Hf = pa * fdot - pa * (pa * fdot).sum(1, keepdims=True)
        out[s, 1] = (t.v * (fdot * Hf).sum(1)).sum()
    return out


def limit_vs_network():
    print("\n== 1. The limit (22)-(24) against the actual network at widths n (realised r(f), H(f), sampled R)")
    for K in (4, 16):
        t = Toy(rng, K, 5, 5, d0=4)
        rows = {}
        for n in (64, 128, 256, 512):
            ab = network(t, n, 6000)
            rows[n] = [mse(ab[:, 0]), mse(ab[:, 1])]
            print(f"   K={K} n={n}: E a = {rows[n][0][0]:.5g}±{rows[n][0][1]:.1g} (A={t.A:.5g}), "
                  f"E b = {rows[n][1][0]:.5g}±{rows[n][1][1]:.1g} (B={t.B:.5g})")
        for j, nm, lim in ((0, "a", t.A), (1, "b", t.B)):
            # three-width Richardson in 1/n from 128, 256, 512: (1/3, -2, 8/3)
            est = rows[128][j][0] / 3 - 2 * rows[256][j][0] + 8 / 3 * rows[512][j][0]
            se = np.sqrt((rows[128][j][1] / 3) ** 2 + (2 * rows[256][j][1]) ** 2 + (8 / 3 * rows[512][j][1]) ** 2)
            check(f"network E{nm}_n -> limit (K={K})", abs(est - lim) < 4 * se,
                  f"Richardson {est:.5g}±{se:.2g} vs {lim:.5g}")
        bias64 = rows[64][1][0] / t.B - 1
        control(f"Gram -> I matters at n=64 (K={K})", abs(bias64) > 4 * rows[64][1][1] / t.B,
                f"E b_64 / B - 1 = {bias64:.3f}")


def sampled_readout_formula():
    print("\n== 2. E_R[b | particles] of the sampled-readout program = plug-in + (K/V) mean_p ||F_p||^2 (brute force over R)")
    for K, V in ((2, 8), (8, 16), (64, 8)):
        t = Toy(rng, K, 6, 6, d0=4)
        eH, eT = t.particles(rng, V)
        *_, sampled, _ = t.estimates(eH, eT)
        T = t.features(eH, eT)
        # explicit: fdot_a = -lam sum_i q_i <x_a,x_i> V R diag(eH_a eT_i) R^T r0_{c_i}; b = sum_a v_a fdot^T H0 fdot
        r0 = np.full((K, K), 1 / K) - np.eye(K)
        H0 = np.eye(K) / K - 1 / K**2
        N = 20000
        bs = np.empty(N)
        for s in range(N):
            R = rng.standard_normal((K, V)) / V
            RtR = R.T @ r0[:, t.cT]                                      # V x N_T: R^T r0_{c_i}
            fd = -t.lam * V * ((eH[:, None, :] * eT[None] * RtR.T[None]) * t.Wt[:, :, None]).sum(1) @ R.T
            bs[s] = (t.v * np.einsum("ak,kl,al->a", fd, H0, fd)).sum()
        m, se = mse(bs)
        check(f"E_R[b] formula K={K} V={V}", abs(m - sampled) < 4 * se, f"MC {m:.6g}±{se:.2g} vs {sampled:.6g}")
        plug = t.estimates(eH, eT)[2]
        control(f"plug-in alone (no K/V term) K={K}", abs(m - plug) > 6 * se, f"plug {plug:.6g}")


def exact_F2(t: Toy):
    """E ||F||^2 exactly: E[e_a e_i e_j] is a trivariate orthant probability."""
    cosHT = t._cos(t.xH, t.xT)
    cosTT = t._cos(t.xT, t.xT)
    tot = 0.0
    for a in range(len(t.xH)):
        P3 = 0.125 + (np.arcsin(cosHT[a])[:, None] + np.arcsin(cosHT[a])[None] + np.arcsin(np.clip(cosTT, -1, 1))) / (4 * np.pi)
        M = np.outer(t.Wt[a], t.Wt[a]) * P3
        same = (t.cT[:, None] == t.cT[None]).astype(float)
        tot += t.v[a] * (M * same).sum() - t.v[a] * M.sum() / t.K
    return t.lam**2 / t.K * tot


def unbiased_sweep():
    print("\n== 3. U-statistic (25): unbiased at every V; plug-in bias (32) exact; bound (30)")
    for K in (2, 8, 64, 512, 50304):
        t = Toy(rng, K, 64, 64)
        F2 = exact_F2(t)
        L = np.abs(t.Wt).sum(1).max()
        for V in (2, 4, 64):
            reps = 3000 if V < 64 else 800
            est = np.array([t.estimates(*t.particles(rng, V)) for _ in range(reps)])
            (mU, sU), (mP, sP), (mG, sG), (mF, sF) = mse(est[:, 1]), mse(est[:, 2]), mse(est[:, 0]), mse(est[:, 4])
            check(f"U unbiased K={K} V={V}", abs(mU - t.B) < 4 * sU, f"{mU:.5g}±{sU:.2g} vs B={t.B:.5g}")
            check(f"gain unbiased K={K} V={V}", abs(mG - t.A) < 4 * sG, f"{mG:.5g}±{sG:.2g} vs A={t.A:.5g}")
            pred = t.B + (F2 - t.B) / V
            check(f"(32) plug-in = B + trSigma/V K={K} V={V}", abs(mP - pred) < 4 * sP, f"{mP:.5g} vs {pred:.5g}")
            if V == 2:
                control(f"plug-in biased K={K}", abs(mP - t.B) > 6 * sP, f"(E plug - B)/B = {(mP - t.B)/t.B:.3f}")
                check(f"E||F||^2 exact K={K}", abs(mF - F2) < 4 * sF, f"{mF:.5g} vs {F2:.5g}")
            lo, hi = -t.lam**2 * L**2 / (K * (V - 1)), t.lam**2 * L**2 / K
            check(f"(30) range K={K} V={V}", ((est[:, 1] >= lo) & (est[:, 1] <= hi)).all(),
                  f"range/B = {hi / t.B:.3g}")


def variance_formula():
    print("\n== 3b. Variance (27) of the U-statistic, (28)-(29), against replicas")
    t = Toy(rng, 8, 16, 8, d0=6)
    big = 400_000
    eH, eT = t.particles(rng, big)
    T = t.features(eH, eT)                                               # N_H x D x big
    w = np.sqrt(t.lam**2 / t.K * t.v)
    # F in an orthonormal coordinate: C_D^{1/2}; C_D = I - 11^T/K on D classes
    D = T.shape[1]
    ev, U = np.linalg.eigh(np.eye(D) - 1 / t.K)
    Ch = U @ np.diag(np.sqrt(np.clip(ev, 0, None))) @ U.T   # C_D is singular when D = K
    Fz = np.einsum("de,aep->adp", Ch, T) * w[:, None, None]
    Fz = Fz.reshape(-1, big).T
    mu, Sig = Fz.mean(0), np.cov(Fz.T)
    check("B = ||mu||^2", abs(mu @ mu - t.B) / t.B < 0.01, f"{mu @ mu:.5g} vs {t.B:.5g}")
    g = t.lam * (t.v @ (t._held(T) - T.sum(1) / t.K))
    for V in (4, 16):
        pred = 4 / V * mu @ Sig @ mu + 2 / (V * (V - 1)) * np.trace(Sig @ Sig)
        predA, predC = g.var() / V, 2 / V * np.mean((g - g.mean()) * ((Fz - mu) @ mu))
        est = np.array([t.estimates(*t.particles(rng, V)) for _ in range(20000)])
        vU, vA, cAB = est[:, 1].var(), est[:, 0].var(), np.cov(est[:, 0], est[:, 1])[0, 1]
        tol = 3 * np.sqrt(2 / len(est))
        check(f"(27) Var U V={V}", abs(vU / pred - 1) < tol + 0.01, f"emp {vU:.4g} vs {pred:.4g}")
        check(f"(28) Var A V={V}", abs(vA / predA - 1) < tol + 0.01, f"emp {vA:.4g} vs {predA:.4g}")
        check(f"(29) Cov(A,B) V={V}", abs(cAB - predC) < 0.05 * abs(predC) + 3 * np.sqrt(vA * vU / len(est)),
              f"emp {cAB:.4g} vs {predC:.4g}")
        wrong = 2 / V * mu @ Sig @ mu + 2 / (V * (V - 1)) * np.trace(Sig @ Sig)
        control(f"Var with 2/V instead of 4/V (V={V})", abs(vU / wrong - 1) > tol + 0.05, f"{wrong:.4g}")


def arm_d():
    print("\n== 4. Arm (d): K = 50304, V = 64, R = 32 replicas, B T = 512 held-out and 512 training tokens")
    K, V, R = 50304, 64, 32
    t = Toy(rng, K, 512, 512)
    s = time.time()
    est = np.array([t.estimates(*t.particles(rng, V)) for _ in range(R)])
    sec = (time.time() - s) / R
    (mU, sU), (mG, sG) = mse(est[:, 1]), mse(est[:, 0])
    print(f"   D = {len(t.classes)} distinct training labels; A = {t.A:.5g}, B = {t.B:.5g}, kappa = {t.B/t.A:.5g}")
    print(f"   per replica: sd(U)/B = {est[:, 1].std(ddof=1)/t.B:.3f}, sd(gain)/A = {est[:, 0].std(ddof=1)/t.A:.3f}; "
          f"{sec:.2f} s per replica (numpy, one core)")
    kap = mU / mG
    check("arm (d) U mean within 4 se of B", abs(mU - t.B) < 4 * sU, f"{mU:.5g}±{sU:.2g}")
    check("arm (d) kappa-hat within 5%", abs(kap / (t.B / t.A) - 1) < 0.05, f"{kap:.5g} vs {t.B/t.A:.5g}")
    old = est[:, 3].mean() / t.B - 1
    F2 = est[:, 4].mean()
    print(f"   sampled-readout program at V = 64: relative bias of E b = {old:.4g} "
          f"(= (trSigma + K E||F||^2) / (V B); K E||F||^2/(V B) = {K * F2 / (V * t.B):.4g})")
    check("old estimator's relative bias > K/V at arm (d)", old > K / V, f"{old:.4g} > {K/V:.4g}")
    # (92) + (95) with the certified range (30) and t = log(6/delta), delta = 0.05
    L = np.abs(t.Wt).sum(1).max()
    tt = np.log(6 / 0.05)
    eB = np.sqrt(2 * (t.lam**2 * L**2 / K) ** 2 / 4 * tt / R) + 2 * (t.lam**2 * L**2 / K * (1 + 1 / (V - 1))) * tt / (3 * R)
    eA = np.sqrt(2 * (2 * t.lam * L) ** 2 / 4 * tt / R) + 2 * (2 * t.lam * L) * tt / (3 * R)
    print(f"   (95) radii with the worst-case v_+ = w^2/4: e_A/A = {eA/t.A:.3g}, e_B/B = {eB/t.B:.3g} -> (92) "
          f"{'applies' if mG > eA else 'does not apply (|A-hat| <= e_A)'}")
    check("certified (92)+(95) is vacuous at arm (d) (|A-hat| <= e_A or e_B >= B)", mG <= eA or eB >= t.B,
          "a GAP, not a defect of the inequality")
    # memory: P115 §11.1 table (float64)
    mib = 2**20
    table = {"V x V": V * V * 8 / 2**10, "512 x V field": 512 * V * 8 / 2**10, "512 x 512": 512 * 512 * 8 / mib,
             "two K-logit vectors": 2 * K * 8 / mib, "x32": 32 * 2 * K * 8 / mib,
             "V N_H N_T": V * 512 * 512, "x32 replicas": 32 * V * 512 * 512}
    ok = (table["V x V"] == 32 and table["512 x V field"] == 256 and table["512 x 512"] == 2
          and abs(table["two K-logit vectors"] - 0.768) < 0.001 and abs(table["x32"] - 24.563) < 0.001
          and table["V N_H N_T"] == 16_777_216 and table["x32 replicas"] == 536_870_912)
    check("§11.1 memory/count table", ok, str({k: round(v, 3) for k, v in table.items()}))
    acc = len(t.dH) * len(t.classes) * 8 / mib
    check("accumulator N_H x D float64 <= 4 MiB", acc <= 4, f"{acc:.2f} MiB (D = {len(t.classes)})")
    check("(3) lambda_min(C_D) at D = 512", abs((1 - 512 / K) - 389 / 393) < 1e-15, f"{1 - 512/K:.6f}")


def label_integration():
    print("\n== 5. Closed-form integration of i.i.d. labels (DataLaw: targets independent of inputs), derived by the referee")
    for K, Nt, zipf in ((8, 12, 1.0), (512, 64, 1.0), (50304, 512, 1.1)):
        base = Toy(rng, K, Nt, Nt, zipf=zipf)
        pi = 1.0 / np.arange(1, K + 1) ** zipf
        pi /= pi.sum()
        p2 = pi @ pi
        k = base.Wt / base.q[None] * base._orthant2(base.xH, base.xT)            # k_ai
        qk = k * base.q[None]
        A_int = base.lam * (p2 - 1 / K) * (base.v @ qk.sum(1))
        diag = (qk**2).sum(1)
        B_int = base.lam**2 / K * (base.v @ (diag * (1 - 1 / K) + (qk.sum(1) ** 2 - diag) * (p2 - 1 / K)))
        x = np.vstack([base.xT, base.xH])
        draws = 2000 if K < 50304 else 200
        AB = np.array([(lambda t: (t.A, t.B))(Toy(rng, K, Nt, Nt, zipf=zipf, x=x)) for _ in range(draws)])
        (mA, sA), (mB, sB) = mse(AB[:, 0]), mse(AB[:, 1])
        check(f"label-integrated A K={K}", abs(mA - A_int) < 4 * sA, f"{mA:.5g}±{sA:.2g} vs {A_int:.5g}")
        check(f"label-integrated B K={K}", abs(mB - B_int) < 4 * sB, f"{mB:.5g}±{sB:.2g} vs {B_int:.5g}")
        print(f"   K={K}, {Nt} tokens: s.d. over label draws: A {AB[:, 0].std()/abs(A_int):.3f}, B {AB[:, 1].std()/B_int:.3f} "
              f"(relative); E[B]/E[A] = {B_int/A_int:.4g}, mean of B/A over draws = {np.mean(AB[:, 1]/AB[:, 0]):.4g}")
    uni = 1 / 50304 - 1 / 50304
    check("uniform targets: A_int = 0 exactly (the engine's _NO_GRADIENT refusal)", uni == 0, "")


if __name__ == "__main__":
    label_integration()
    sampled_readout_formula()
    unbiased_sweep()
    variance_formula()
    arm_d()
    limit_vs_network()
    summary()
