"""E1: the normed-read / block-norm feedback of forward noise into the time-1 backward vectors (T = 2, B = 1).
Statistic: Cm[l', l] = <g^0_l, sign(delta^1_{l'+1})>, l != l'  (g^0_l is pure noise at init).
Prediction (eta1 = 0): Gamma01_l * Rresp[l', l] * 2 p_{delta^1_{l'+1}}(0),
  Rresp[l', l] = -c F_1 / S_{L+1}^2 - c^2 sum_{k > max(l, l')} <g^1_k, delta^1_{k+1}> / S_k^2."""
import sys, numpy as np
from sim import simulate, gram_stats, off, tr
def run(n, L, c, e1, e2, y, seed):
    o = simulate(n, L, c, e1, e2, 2, np.full((2, 1), y), seed=seed)
    h0, h1 = o["hist"]
    F1, S1 = h1["F"], h1["S"]
    Cm = np.zeros((L, L)); Cp = np.zeros((L, L))
    gd = np.array(h1["gd"]); Sl = np.array(h1["Sl"])
    for lp in range(L):
        d1 = h1["delta"][lp][0].astype(np.float64)
        sd = d1.std(); hh = 0.25 * sd
        p2 = (np.abs(d1) < hh).mean() / hh          # 2 p(0)
        sg = np.sign(d1)
        for l in range(L):
            if l == lp: continue
            Cm[lp, l] = (h0["g"][l].astype(np.float64) @ sg) / n
            G01 = 1.3 ** 2 * (h0["a"][l].astype(np.float64) @ h1["a"][l]) / n
            k0 = max(l, lp) + 1
            Rr = -c * F1 / S1 ** 2 - c * c * (gd[k0:] / Sl[k0:] ** 2).sum()
            Cp[lp, l] = G01 * Rr * p2
    st, N, A = gram_stats(o, "init")
    m = ~np.eye(L, dtype=bool)
    return dict(F1=F1, F2=o["fin"]["F"], s1=float(np.sign(h1["chi"][0])), Cmeas=Cm[m].mean(), Cpred=Cp[m].mean(),
                top_only=(-c * F1 / S1 ** 2), rho=st["rho"], xa_over_aa=st["ND"] / st["DD"], S1sq=S1 ** 2,
                noise_frac=c * c * L * 1.2168 / S1 ** 2)
if __name__ == "__main__":
    n = int(sys.argv[1])
    for (name, cfun) in (("c=2/L", lambda L: 2.0 / L), ("c=L^-1/2", lambda L: L ** -0.5)):
        for (e1, e2) in ((0.0, 0.7), (0.5, 0.7)):
            for y in (1.0, 0.1):
                for L in (8, 16, 32):
                    rs = [run(n, L, cfun(L), e1, e2, y, sd) for sd in range(3)]
                    f = lambda k: " ".join(f"{r[k]:+.4f}" for r in rs)
                    print(f"{name} eta=({e1},{e2}) y={y} L={L}: F1 {rs[0]['F1']:+.3f} s1 {rs[0]['s1']:+.0f} | Cmeas {f('Cmeas')} | Cpred {f('Cpred')} | "
                          f"xa/aa(init split) {f('xa_over_aa')} | noise frac {rs[0]['noise_frac']:.3f} | rho {f('rho')}", flush=True)
