"""Referee matrix MC (own code). Token atoms E_v ~ N(0, I_N), x_p = E_{v_p}. Row i cotangent at a token-v position:
d = s_iv mu_v + tau xi (s_iv = random sign). Fresh multinomial batch of P positions per step; G = sum_p d_p x_p^T;
entrywise bias-corrected Adam, eps = 0, constant lr. Observables A^2/n = (1/(m n)) E||M x*||^2, M = u_T or sum_{t<=T} u_t,
x* fresh (v ~ p) or a position of batch T. Widths = disjoint column blocks.
Formulas compared: the report's L5 (stationary in-batch single step), L4 closed (accumulated fresh), and L2 with my own
scalar-chain g_t (finite T).
"""
import sys
import numpy as np

B1, B2 = 0.9, 0.95
N = 2048
WIDTHS = [64, 256, 1024]
TS = [1, 10, 30, 100]
M = 48


def zipf(V, a, q):
    p = 1.0 / (np.arange(V) + 1 + q) ** a
    return p / p.sum()


def make(name):
    if name == "U_uniform_noise":
        V, P, p = 2048, 256, np.full(2048, 1 / 2048)
        mu = np.zeros(V)
    elif name == "Z1_zipf_collide_noise":
        V, P = 1024, 1024
        p = zipf(V, 1.0, 0.0)
        mu = np.zeros(V)
    elif name == "Z2_zipf_signal":
        V, P = 2048, 1024
        p = zipf(V, 1.0, 2.7)
        mu = np.ones(V)
    elif name == "Z3_rare_signal":
        V, P = 1024, 1024
        p = zipf(V, 1.0, 2.7)
        mu = 1.0 / p
        mu /= np.sqrt(np.sum(p * mu**2))
    target = {"Z2_zipf_signal": 0.1, "Z3_rare_signal": 0.03}.get(name)
    if target:
        lo, hi = 0.0, 50.0
        for _ in range(80):
            s = 0.5 * (lo + hi)
            lo, hi = (s, hi) if kernel(p, s * mu, P)["rho2"] < target else (lo, s)
        mu = s * mu
    return dict(V=V, P=P, p=p, mu=mu)


def kernel(p, mu, P):
    """Exact moments under multinomial counts, tau = 1; normalised by sigma^2 = E||alpha||^2."""
    s = mu**2 + 1.0
    abar = P * p * mu
    var = P * p * (1 - p) * mu**2 + P * p
    sig2 = var.sum()
    omega = np.sum(p * abar**2) / sig2
    inv_px = np.sum(p * var) / sig2
    # test position tau of the batch, token v: k = d_self + sum over the other P-1 positions with token v
    ek2 = s + 2 * (P - 1) * p * mu**2 + (P - 1) * p * s + (P - 1) * (P - 2) * p**2 * mu**2
    k_tt = np.sum(p * ek2) / sig2
    k_tx = np.sum(p * (mu + (P - 1) * p * mu) * abar) / sig2
    rho2 = np.sum(abar**2) / sig2
    return dict(rho2=rho2, omega=omega, inv_px=inv_px, inv_pin=k_tt - omega, k_tx_minus_omega=k_tx - omega,
                P_x=1 / inv_px, P_in=1 / (k_tt - omega), P_G=(rho2 / omega) if omega > 0 else np.inf)


def simulate(c, seed):
    rng = np.random.default_rng(seed)
    V, P, p = c["V"], c["P"], c["p"]
    E = rng.standard_normal((V, N))
    mu = rng.choice([-1.0, 1.0], size=(M, V)) * c["mu"][None, :]
    m1 = np.zeros((M, N))
    v2 = np.zeros((M, N))
    acc = np.zeros((M, N))
    res = np.zeros((len(TS), len(WIDTHS), 4))  # step-in, step-fresh, acc-in, acc-fresh
    for t in range(1, TS[-1] + 1):
        cnt = rng.multinomial(P, p).astype(float)
        bsum = cnt * mu + np.sqrt(cnt) * rng.standard_normal((M, V))
        G = bsum @ E
        m1 = B1 * m1 + (1 - B1) * G
        v2 = B2 * v2 + (1 - B2) * G * G
        u = (m1 / (1 - B1**t)) / np.sqrt(v2 / (1 - B2**t))
        acc += u
        if t in TS:
            it = TS.index(t)
            for iw, n in enumerate(WIDTHS):
                nb = N // n
                for kb in range(nb):
                    sl = slice(kb * n, (kb + 1) * n)
                    for j, mat in enumerate((u, acc)):
                        y2 = (mat[:, sl] @ E[:, sl].T) ** 2       # (M, V)
                        tok = y2.mean(0)
                        res[it, iw, 2 * j] += tok @ (cnt / P) / nb / n
                        res[it, iw, 2 * j + 1] += tok @ p / nb / n
    return res


def chain_consts(rho2, T, n=400_000, seed=7):
    """Own scalar chain with r ~ N(0, rho2): finite-T g_t for u_T and for f = sum u_t, E u_T^2, E f^2,
    E_r F^2 (two noise replicas sharing r), E_r F' = E[r u]/rho2 (Stein)."""
    rng = np.random.default_rng(seed)
    r = np.sqrt(rho2) * rng.standard_normal(n)
    out = {}
    st = []
    for rep in range(2):
        m = np.zeros(n)
        v = np.zeros(n)
        f = np.zeros(n)
        xis = np.empty((T, n), dtype=np.float32)
        us = np.empty((T, n), dtype=np.float32)
        for t in range(1, T + 1):
            xi = rng.standard_normal(n)
            z = r + xi
            m = B1 * m + (1 - B1) * z
            v = B2 * v + (1 - B2) * z * z
            u = (m / (1 - B1**t)) / np.sqrt(v / (1 - B2**t))
            xis[t - 1] = xi
            us[t - 1] = u
        st.append((xis, us))
    xis, us = st[0]
    for T_ in TS:
        u = us[T_ - 1].astype(float)
        f = us[:T_].astype(float).sum(0)
        gs = xis[:T_].astype(float) @ u / n
        ga = xis[:T_].astype(float) @ f / n
        # remove estimator noise bias in sum g^2: E[(est)^2] = g^2 + Var/n
        gs2 = np.sum(gs**2) - np.sum((xis[:T_].astype(float)**2) @ (u * u) / n) / n
        ga2 = np.sum(ga**2) - np.sum((xis[:T_].astype(float)**2) @ (f * f) / n) / n
        out[T_] = dict(gs=gs, gs2=gs2, ga=ga, ga2=ga2, eu2=np.mean(u * u), ef2=np.mean(f * f))
    u_inf = st[0][1][-1].astype(float)
    u_inf2 = st[1][1][-1].astype(float)
    out["EF2"] = np.mean(u_inf * u_inf2)
    out["EFp"] = np.mean(r * u_inf) / rho2 if rho2 > 0 else np.nan
    out["E1r"] = np.mean(1 / (1 + r * r))
    return out


# stationary quadrature constants (scalar.py / c2quad.py)
EU2, KAPPA, CC, SG2, C2 = 0.051102, 0.097157, 0.985347, 0.050468, 0.979326


if __name__ == "__main__":
    name = sys.argv[1]
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    c = make(name)
    k = kernel(c["p"], c["mu"], c["P"])
    print(f"# {name}: V={c['V']} P={c['P']} sum p^2={np.sum(c['p']**2):.5f} P*sum p^2={c['P']*np.sum(c['p']**2):.2f}")
    print("# kernel:", {a: float(f"{b:.5g}") for a, b in k.items()})
    runs = np.stack([simulate(c, s) for s in range(seeds)])
    mean, se = runs.mean(0), runs.std(0, ddof=1) / np.sqrt(seeds)
    rho2 = k["rho2"]
    ch = chain_consts(rho2, TS[-1]) if rho2 > 0 else chain_consts(1e-12, TS[-1])
    if rho2 > 0:
        print(f"# chain: E_r F^2={ch['EF2']:.5f} E_r F'={ch['EFp']:.5f} E[1/(1+r^2)]={ch['E1r']:.5f}")
    for iT, T in enumerate(TS):
        o = ch[T]
        # L2 with chain g (finite T), eps = 0
        for j, (g, g2, d) in enumerate(((o["gs"], o["gs2"], o["eu2"]), (o["ga"], o["ga2"], o["ef2"]))):
            sg, gl = g.sum(), g[-1]
            c_fresh = k["omega"] * sg**2 + k["inv_px"] * g2
            c_in = k["omega"] * sg**2 + k["inv_px"] * (g2 - gl**2) + gl**2 * k["inv_pin"] \
                + 2 * gl * (sg - gl) * k["k_tx_minus_omega"]
            for iw, n in enumerate(WIDTHS):
                for jj, cc in ((2 * j, c_in), (2 * j + 1, c_fresh)):
                    lawv = d + (n - 1) * cc
                    print(f"T={T:3d} n={n:4d} {['step-in','step-fresh','acc-in','acc-fresh'][jj]:10s} "
                          f"MC {mean[iT,iw,jj]:.5g}({se[iT,iw,jj]:.2g}) L2chain {lawv:.5g} ratio {mean[iT,iw,jj]/lawv:.3f}"
                          f"({se[iT,iw,jj]/lawv:.3f})")
    # closed formulas of the report
    print("\n## report closed formulas")
    T = 100
    iT = TS.index(T)
    if rho2 == 0:
        EF2, EFp, E1r = 0.0, CC, 1.0
        eu2, kap, sg2 = EU2, KAPPA, SG2
    else:
        EF2, EFp, E1r = ch["EF2"], ch["EFp"], ch["E1r"]
        o = ch[T]
        eu2, kap, sg2 = o["eu2"], o["gs"][-1], o["gs2"]
    C5 = kap**2 * (k["inv_pin"] - k["inv_px"]) + sg2 * k["inv_px"] + k["omega"] * EFp**2
    print(f"L5 stationary step in-batch: C={C5:.4e} h=Eu2/C-1={eu2/C5-1:.1f}; collision limit 1.0126 P_x-1="
          f"{1.0126*k['P_x']-1:.1f}; indep-history 3.446*pi*P_in/2-1={3.446*np.pi*k['P_in']/2-1:.1f}")
    S1, S2 = T, T
    D4 = S1**2 * EF2 + S2 * C2 * E1r
    if rho2 == 0:
        C4 = EFp**2 * S2 * k["inv_px"]
    else:
        C4 = EFp**2 * (S1**2 * k["omega"] + S2 * k["inv_px"])
    print(f"L4 closed acc fresh T={T}: D={D4:.4g} C={C4:.4g} h={D4/C4-1:.1f}")
    for iw, n in enumerate(WIDTHS):
        f5 = eu2 + (n - 1) * C5
        f4 = (D4 + (n - 1) * C4) / T**0  # A^2/n of the accumulated action
        print(f"n={n}: step-in MC {mean[iT,iw,0]:.5g}({se[iT,iw,0]:.2g}) L5 {f5:.5g} ratio {mean[iT,iw,0]/f5:.3f}({se[iT,iw,0]/f5:.3f})"
              f" | acc-fresh MC {mean[iT,iw,3]:.5g}({se[iT,iw,3]:.2g}) L4 {f4:.5g} ratio {mean[iT,iw,3]/f4:.3f}({se[iT,iw,3]/f4:.3f})")
    # MC fans from the n=64 / n=1024 pair: A^2/n = a + b n -> h = a/b - 1 + ... (h = D/C - 1 with a = D - C, b = C)
    for jj, nm in enumerate(['step-in', 'step-fresh', 'acc-in', 'acc-fresh']):
        hs = []
        for iT2, T2 in enumerate(TS):
            y = runs[:, iT2, :, jj]
            b_ = (y[:, 2] - y[:, 0]) / (WIDTHS[2] - WIDTHS[0])
            a_ = y[:, 0] - b_ * WIDTHS[0]
            hh = (a_.mean() + b_.mean()) / b_.mean() - 1
            hs.append(f"T={T2}: {hh:.1f}")
        print(f"MC fan h (two-width secant 64/1024) {nm}: " + ", ".join(hs))
    np.save(f"mc_{name}.npy", runs)
