"""Matrix Monte Carlo of the Adam action laws against the scalar law x token-kernel moments.

Model: atoms E_a ~ N(0, I_N) (V tokens + one shared direction), x_p = sqrt(1-lam) E_tok(p) + sqrt(lam) E_0,
cotangent of row i at a position with token v: d = mu_iv + tau_v * N(0,1). Fresh multinomial batch of P positions
each step, G_t = sum_p d_p x_p^T, entrywise bias-corrected Adam (eps = 0), constant lr.
Observables (per unit lr), each (1/m) E ||M x*||^2 for M = u_T (single step) or sum_{t<=T} u_t (accumulated),
x* fresh (token ~ p) or a position of batch T.
"""
import sys, json, time
import numpy as np
from adamlaw import chain

B1, B2 = 0.9, 0.95
N = 2048
WIDTHS = [64, 128, 256, 512, 1024, 2048]
TS = [1, 5, 20, 100, 500]
M_ROWS = 24


def zipf(V, a=1.0, q=2.7):
    p = 1.0 / (np.arange(V) + 1 + q) ** a
    return p / p.sum()


def cases(name):
    V = 2048
    pz = zipf(V)
    pu = np.full(V, 1.0 / V)
    one = np.ones(V)

    def gam(p, P, rho2):  # uniform signal fraction giving entry SNR^2 = rho2 (lam = 0)
        return rho2 / (P * np.sum(p * p))

    c = {
        "A_uniform_noise": dict(p=pu, P=256, mu=0 * one, tau=one, lam=0.0),
        "B_zipf_noise": dict(p=pz, P=1024, mu=0 * one, tau=one, lam=0.0),
        "C_zipf_weak": dict(p=pz, P=1024, mu=np.sqrt(gam(pz, 1024, 0.02)) * one, tau=one, lam=0.0),
        "D_rare_signal": dict(p=pz, P=1024, mu=None, tau=one, lam=0.0),
        "E_shared_dir": dict(p=pz, P=1024, mu=None, tau=one, lam=0.1),
        "F_zipf_saturated": dict(p=pz, P=1024, mu=np.sqrt(gam(pz, 1024, 4.0)) * one, tau=one, lam=0.0),
        "G_zipf_mid": dict(p=pz, P=1024, mu=np.sqrt(gam(pz, 1024, 0.3)) * one, tau=one, lam=0.0),
    }[name]
    if name == "D_rare_signal":  # population gradient spread evenly over tokens: abar_v = P p_v mu_v constant
        k = 0.05  # target rho2 ~ k ; solved below by scaling
        mu = 1.0 / (c["p"] * V)
        mu = mu / np.sqrt(np.mean(mu**2))
        lo, hi = 0.0, 1.0
        for _ in range(60):
            s = 0.5 * (lo + hi)
            if kernel(c["p"], s * mu, c["tau"], 0.0, c["P"])["rho2"] < k:
                lo = s
            else:
                hi = s
        c["mu"] = s * mu
    if name == "E_shared_dir":  # token-independent mean cotangent, same sign for the row
        lo, hi = 0.0, 1.0
        for _ in range(60):
            s = 0.5 * (lo + hi)
            if kernel(c["p"], s * one, c["tau"], c["lam"], c["P"])["rho2"] < 0.02:
                lo = s
            else:
                hi = s
        c["mu"] = s * one
        c["same_sign"] = True
    return c


def kernel(p, mu, tau, lam, P):
    """Exact kernel moments of the declared law (multinomial counts). All normalised by the noise energy sigma^2."""
    def parts(Pn):
        bbar = Pn * p * mu
        mbar = np.sum(p * mu)
        var = Pn * p * (1 - p) * mu**2 + Pn * p * tau**2
        var_s = Pn * (np.sum(p * (mu**2 + tau**2)) - mbar**2)
        cov_s = Pn * p * (mu**2 + tau**2 - mu * mbar)
        kbar = (1 - lam) * bbar + lam * bbar.sum()
        kvar = (1 - lam) ** 2 * var + 2 * lam * (1 - lam) * cov_s + lam**2 * var_s
        sig2 = (1 - lam) * var.sum() + lam * var_s
        signal = (1 - lam) * np.sum(bbar**2) + lam * bbar.sum() ** 2
        return bbar, kbar, kvar, sig2, signal
    _, kbar, kvar, sig2, signal = parts(P)
    _, kbar1, kvar1, _, _ = parts(P - 1)
    sbar = np.sum(p * (mu**2 + tau**2))
    omega = np.sum(p * kbar**2) / sig2
    inv_px = np.sum(p * kvar) / sig2
    k_tt = (np.sum(p * (kbar1**2 + kvar1)) + sbar + 2 * np.sum(p * mu * kbar1)) / sig2
    k_tx = np.sum(p * (kbar1 + mu) * kbar) / sig2
    return dict(rho2=signal / sig2, omega=omega, inv_px=inv_px, k_tt=k_tt, k_tx=k_tx,
                chi=omega / (signal / sig2) if signal > 0 else float("nan"))


def simulate(c, seed):
    rng = np.random.default_rng(seed)
    p, P, lam = c["p"], c["P"], c["lam"]
    V = len(p)
    E = rng.standard_normal((V + 1, N))
    signs = rng.choice([-1.0, 1.0], size=(M_ROWS, 1 if c.get("same_sign") else V))
    mu = signs * c["mu"][None, :]
    xtest = np.sqrt(1 - lam) * E[:V] + np.sqrt(lam) * E[V]
    m1 = np.zeros((M_ROWS, N))
    v2 = np.zeros((M_ROWS, N))
    acc = np.zeros((M_ROWS, N))
    res = np.zeros((len(TS), len(WIDTHS), 4))
    for t in range(1, TS[-1] + 1):
        cnt = rng.multinomial(P, p).astype(float)
        b = cnt * mu + np.sqrt(cnt) * c["tau"] * rng.standard_normal((M_ROWS, V))
        G = np.sqrt(1 - lam) * (b @ E[:V]) + np.sqrt(lam) * np.outer(b.sum(1), E[V])
        m1 = B1 * m1 + (1 - B1) * G
        v2 = B2 * v2 + (1 - B2) * G * G
        u = (m1 / (1 - B1**t)) / np.sqrt(v2 / (1 - B2**t))
        acc += u
        if t in TS:
            it = TS.index(t)
            for iw, n in enumerate(WIDTHS):
                nb = N // n
                for k in range(nb):
                    sl = slice(k * n, (k + 1) * n)
                    for j, mat in enumerate((u, acc)):
                        y2 = (mat[:, sl] @ xtest[:, sl].T) ** 2
                        res[it, iw, 2 * j] += np.mean(y2 @ (cnt / P)) / nb   # in-batch (batch T)
                        res[it, iw, 2 * j + 1] += np.mean(y2 @ p) / nb       # fresh
    return res


NCHAIN = 1_000_000


def formula(c, kern, sc):
    """A^2 = n D + n (n - 1 + e) C, C = sum_{t,t'} g_t g_t' K_tt'; e = 0 (sign step) or 2 (near-linear readout)."""
    out = np.zeros((len(TS), len(WIDTHS), 4))
    for it, T in enumerate(TS):
        o = sc[T]
        for j, (g, d) in enumerate(((o["gs"], o["eu2"]), (o["g"], o["ef2"]))):
            sg, sg2, gl = g.sum(), np.sum(g * g), g[-1]
            sg2 -= (len(g) * d + sg2) / NCHAIN  # remove the estimator's noise bias in sum g_t^2
            if kern["rho2"] > 0.1:  # Stein in r: sum_t g_t = E[r f] / rho2, the lower-variance estimator at high SNR
                sg = (o["eru"], o["erf"])[j] / kern["rho2"]
            c_fresh = kern["omega"] * sg**2 + kern["inv_px"] * sg2
            c_in = (kern["omega"] * (sg - gl) ** 2 + kern["inv_px"] * (sg2 - gl**2)
                    + gl**2 * kern["k_tt"] + 2 * gl * (sg - gl) * kern["k_tx"])
            e = 0.0 if T == 1 else 2.0
            for iw, n in enumerate(WIDTHS):
                out[it, iw, 2 * j] = n * d + n * (n - 1 + e) * c_in
                out[it, iw, 2 * j + 1] = n * d + n * (n - 1 + e) * c_fresh
    return out


if __name__ == "__main__":
    name = sys.argv[1]
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    c = cases(name)
    kern = kernel(c["p"], c["mu"], c["tau"], c["lam"], c["P"])
    p = c["p"]
    print(f"# case {name}: V={len(p)} P={c['P']} lam={c['lam']} sum p^2={np.sum(p*p):.5f} sum p^3={np.sum(p**3):.3e} "
          f"1/(1/P+sum p^2)={1/(1/c['P']+np.sum(p*p)):.1f}")
    print("# kernel moments:", {k: float(f"{v:.5g}") for k, v in kern.items()},
          f"P_x={1/kern['inv_px']:.1f} P_in={1/(kern['k_tt']-kern['omega']):.1f} P_Gbar={1/kern['chi'] if kern['rho2']>0 else float('inf'):.1f}")
    t0 = time.time()
    sc = chain(kern["rho2"], TS[-1], b1=B1, b2=B2, n=100_000, chunks=10, seed=123, checkpoints=TS)
    print(f"# scalar law: " + "; ".join(
        f"T={T}: D={sc[T]['ef2']:.4g} sum g={sc[T]['g'].sum():.4g} sum g^2={np.sum(sc[T]['g']**2):.4g} "
        f"| step: Eu2={sc[T]['eu2']:.4g} sum gs={sc[T]['gs'].sum():.4g} sum gs^2={np.sum(sc[T]['gs']**2):.4g}" for T in TS))
    f = formula(c, kern, sc)
    if "--formula-only" in sys.argv:
        mean, se, _ = np.load(f"mc_{name}.npy")
    else:
        runs = np.stack([simulate(c, s) for s in range(seeds)])
        mean, se = runs.mean(0), runs.std(0, ddof=1) / np.sqrt(seeds)
    names = ["step in-batch", "step fresh", "accum in-batch(T)", "accum fresh"]
    worst = 0.0
    for j, nm in enumerate(names):
        print(f"\n## {nm}: MC A^2/n (se) | formula A^2/n | ratio MC/formula (se of ratio)")
        for it, T in enumerate(TS):
            cells = []
            for iw, n in enumerate(WIDTHS):
                r = mean[it, iw, j] / f[it, iw, j]
                rs = se[it, iw, j] / f[it, iw, j]
                worst = max(worst, abs(r - 1) / max(rs, 1e-9) if abs(r - 1) > 0.03 else 0.0)
                cells.append(f"n={n}: {mean[it,iw,j]/n:.4g}({se[it,iw,j]/n:.2g}) | {f[it,iw,j]/n:.4g} | {r:.3f}({rs:.3f})")
            print(f"T={T}: " + " ; ".join(cells))
    np.save(f"mc_{name}.npy", np.stack([mean, se, f]))
    print(f"\n# seeds={seeds} rows={M_ROWS} time={time.time()-t0:.0f}s")
