"""Closed law of the accumulated Adam change, its check against the scalar chain, and the demo tables."""
import numpy as np
from adamlaw import moments, mean_readout, chain

B1, B2 = 0.9, 0.95
MO = moments(B1, B2)
C1 = MO["c"]            # F'(0)
C2 = 0.980              # long-run variance of u at r = 0 (quad.out: 0.977, 0.982; chain below)
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(60)
GH_W = GH_W / GH_W.sum()
R_GRID = np.concatenate([[0.0], np.geomspace(1e-3, 60, 140)])
F_GRID = np.array([mean_readout(r, B1, B2) if r > 0 else 0.0 for r in R_GRID])


def F(r):
    return np.sign(r) * np.interp(np.abs(r), R_GRID, F_GRID)


def r_moments(rho2):
    """E F(r)^2, E F'(r) (Stein: E[r F]/rho2), E 1/(1+r^2) for r ~ N(0, rho2)."""
    if rho2 == 0:
        return 0.0, C1, 1.0
    r = np.sqrt(rho2) * GH_X
    f = F(r)
    return float(GH_W @ f**2), float(GH_W @ (r * f)) / rho2, float(GH_W @ (1 / (1 + r * r)))


def h_acc(teff, rho2, p_x, p_g):
    """Fan at which the accumulated change's coherent part equals its incoherent part (fresh input)."""
    ef2, fp, inv = r_moments(rho2)
    d = teff * ef2 + C2 * inv
    c = fp**2 * (teff * rho2 / p_g + 1 / p_x)
    return d / c - 1


def h_step1(rho2, p_x, p_g):
    return (np.pi / 2) * (1 + rho2) / (rho2 / p_g + 1 / p_x) - 1


def schedule(T=512, warm=0.02, floor=0.1):
    w = max(1, int(round(warm * T)))
    t = np.arange(1, T + 1)
    eta = np.where(t <= w, t / w, floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * (t - w) / (T - w))))
    return eta


def weights(eta, lam_eta=0.0, ema_half=None):
    """omega_t: coefficient of u_t in the evaluated weights. lam_eta = peak lr x weight decay."""
    T = len(eta)
    keep = 1 - lam_eta * eta
    om = np.zeros(T)
    be = 0.5 ** (1 / ema_half) if ema_half else None
    for t in range(T):
        ret = np.concatenate([[1.0], np.cumprod(keep[t + 1:])])  # retention of update t in W_s, s >= t
        if be is None:
            om[t] = eta[t] * ret[-1]
        else:
            s = np.arange(t, T)
            om[t] = eta[t] * np.sum((1 - be) * be ** (T - 1 - s) * ret)
    return om


def teff(om):
    return om.sum() ** 2 / np.sum(om**2)


if __name__ == "__main__":
    print(f"constants (0.9,0.95): c=F'(0)={C1:.4f} c2={C2} c2/c^2={C2/C1**2:.4f} E u^2={MO['eu2']:.5f} kappa={MO['kappa']:.5f} sum g_l^2={MO['sumg2']:.5f}")
    print("\n## closed law vs scalar chain (constant lr): D_T and C-ingredients")
    for rho2 in [0.0, 0.02, 0.29, 2.63]:
        sc = chain(rho2, 500, n=100_000, chunks=4, seed=7, checkpoints=[100, 500])
        ef2, fp, inv = r_moments(rho2)
        for T in [100, 500]:
            o = sc[T]
            print(f"rho2={rho2} T={T}: D chain {o['ef2']:.5g} closed {T*T*ef2 + T*C2*inv:.5g} | sum g chain {o['g'].sum():.4g} / Stein-r {(o['erf']/rho2 if rho2 else float('nan')):.4g} closed {T*fp:.4g}"
                  f" | sum g^2 chain (debiased) {np.sum(o['g']**2) - T*o['ef2']/4e5:.4g} closed {T*fp*fp:.4g}")
    print("\n## demo schedule (512 steps, 2% warmup, cosine to 10%): T_eff = (sum w)^2 / sum w^2")
    eta = schedule()
    for lam_eta in [0.0, 1e-4, 1e-3]:
        for half in [None, 32]:
            om = weights(eta, lam_eta, half)
            print(f"peak lr*wd={lam_eta} ema_half={half}: T_eff={teff(om):.1f}  sum w={om.sum():.1f}  sum w^2={np.sum(om**2):.1f}"
                  f"  total retention of W0={np.prod(1-lam_eta*eta):.4f}")
    om = weights(np.ones(512), 0.0, 32)
    print(f"constant lr, EMA half-life 32: T_eff={teff(om):.1f} of 512; drift factor sum w/T={om.sum()/512:.4f}; noise factor sum w^2/T={np.sum(om**2)/512:.4f}")
    sc = chain(0.02, 512, omega=schedule(), n=100_000, chunks=4, seed=9, checkpoints=[512])[512]
    om = schedule()
    ef2, fp, inv = r_moments(0.02)
    print(f"schedule check rho2=0.02: D chain {sc['ef2']:.4g} closed {om.sum()**2*ef2 + np.sum(om**2)*C2*inv:.4g}; sum g^2 chain {np.sum(sc['g']**2):.4g} closed {np.sum(om**2)*fp**2:.4g}; sum g chain {sc['g'].sum():.4g} closed {om.sum()*fp:.4g}")
    TE = teff(weights(eta, 1e-4, 32))

    print("\n## check against the matrix MC cases (accum fresh, T=500, h = D/C - 1 from mc_*.out's 'h=D/C')")
    for nm, rho2, px, pg, mc in [("B", 0.0, 134.8, np.inf, 136.0), ("C", 0.019948, 134.8, 41.9, 46.22), ("D", 0.029052, 165.2, 2048.0, 1163),
                                 ("E", 0.02, 57.7, 9.3, 10.69), ("G", 0.28869, 134.9, 41.9, 43.93), ("F", 2.6272, 135.5, 41.9, 48.0)]:
        print(f"case {nm}: closed h_acc(500)={h_acc(500, rho2, px, pg):.4g} (+1 = D/C: {h_acc(500, rho2, px, pg)+1:.4g})  MC D/C={mc}")

    print(f"\n## crossover fan h of the accumulated change on a fresh input. Columns: T_eff = 1 (sign step), 20, 100, {TE:.0f} (demo run, EMA), inf")
    print("P_x  P_G  rho2 | h(1) h(20) h(100) h(run) h(inf) | T_mix=P_G/(rho2 P_x) | drift oct/doubling 256-2048 at run [premise F] | T*_eff(n=256,512,1024,2048)")
    def tstar(n, rho2, px, pg):
        if h_acc(1e9, rho2, px, pg) >= n:
            return np.inf
        lo, hi = 1e-3, 1e9
        if h_acc(lo, rho2, px, pg) < n:
            return 0.0
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            if h_acc(mid, rho2, px, pg) < n:
                hi = mid
            else:
                lo = mid
        return hi
    for px in [30, 100, 300, 1000, 3000]:
        for pg in [10, 30, 100, 1000]:
            for rho2 in [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]:
                hs = [h_step1(rho2, px, pg)] + [h_acc(t, rho2, px, pg) for t in (20, 100, TE, 1e12)]
                hr = hs[3]
                drift = 0.5 * np.log2((1 + hr / 256) / (1 + hr / 2048)) / 3
                ts = [tstar(n, rho2, px, pg) for n in (256, 512, 1024, 2048)]
                print(f"{px:5d} {pg:5d} {rho2:7.0e} | " + " ".join(f"{x:8.1f}" for x in hs) + f" | {pg/(rho2*px):9.3g} | {drift:.3f} | "
                      + " ".join("never" if np.isinf(x) else ("0" if x == 0 else f"{x:.3g}") for x in ts))
    print("\n## noise-only reference (rho2 = 0): h(1)=pi P_x/2 - 1, h(inf)=P_x c2/c^2 - 1; drift at run")
    for px in [30, 100, 300, 1000, 3000]:
        h1, hi = np.pi * px / 2 - 1, px * C2 / C1**2 - 1
        d = lambda h: 0.5 * np.log2((1 + h / 256) / (1 + h / 2048)) / 3
        print(f"P_x={px}: h(1)={h1:.0f} h(acc)={hi:.0f}  drift/doubling (256-2048): step-1 {d(h1):.3f}, accumulated {d(hi):.3f};"
              f" single-step in-batch stationary, independent histories h={3.4464*np.pi/2*px-1:.0f} drift {d(3.4464*np.pi/2*px-1):.3f}")
    print("\n## gate thresholds: local slope h/(2(n+h)) <= tau=0.083 needs h <= n*2tau/(1-2tau):", [round(n * 0.166 / 0.834, 1) for n in (256, 512, 1024, 2048)])
    lo, hi = 1.0, 1e5
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if 0.5 * np.log2((1 + mid / 256) / (1 + mid / 2048)) / 3 < 0.083:
            lo = mid
        else:
            hi = mid
    print(f"secant 256-2048 <= 0.083/doubling needs h <= {lo:.1f}")
