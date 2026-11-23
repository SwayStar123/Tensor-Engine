"""Demo-shape drift from NSR (Adam (0.9, 0.95), T = 512, demo schedule, widths 256..2048) on a declared family of
read spectra, and simulation checks of some members.
Member = (N atoms uniform, shared-direction share s, shared-target share b, rho0^2 at init). P = 262144.
Usage: python demo.py nsr | python demo.py sim <key> | python demo.py unigram"""
import sys
import numpy as np
import core
import toys

P, T, W = 262144, 512, [256, 512, 1024, 2048]
FAM = {  # key: (N, s, b)
    "mixed_s.6_N16_tgtShared": (16, 0.6, 0.9), "mixed_s.6_N16_tgtBulk": (16, 0.6, 0.0),
    "mixed_s.9_N8_tgtShared": (8, 0.9, 0.9), "mixed_s.9_N8_tgtBulk": (8, 0.9, 0.0),
    "mixed_s.3_N16_tgtShared": (16, 0.3, 0.9), "mixed_s.3_N16_tgtBulk": (16, 0.3, 0.0),
    "b0w2_s.1_N64_tgtShared": (64, 0.1, 0.9), "b0w2_s.1_N64_tgtBulk": (64, 0.1, 0.0),
    "token_s0_N128_tgtBulk": (128, 0.0, 0.0), "token_s0_N128_tgtShared": (128, 0.0, 0.9),
}


def member(key, rho0):
    N, s, b = FAM[key]
    cfg = dict(V=N, p=np.full(N, 1 / N), spike=s, tshare=b, m=min(64, 4096 // N), nmax=2048)
    lam, Q2, e0, null = core.spectrum(cfg, 256, 1000)
    tau = np.sqrt(max(P * (lam * e0).sum() / rho0 - e0.sum(), 1e-12))
    px = 1 / ((lam / lam.sum()) ** 2).sum()
    pg = (lam * e0).sum() / (lam**2 * e0).sum() * lam.sum()
    return cfg, tau, px, pg


def nsr_opts(cfg, tau, draws=2):
    o = np.zeros((draws, len(W)))
    for d in range(draws):
        for i, n in enumerate(W):
            lam, Q2, e0, null = core.spectrum(cfg, n, 1000 + d)
            o[d, i] = core.find_opt(lambda e: core.nsr(lam, Q2, e0, null, cfg["p"], n, e, "adam", T, P, tau), lo=-12.0, hi=8.0)[0]
    return o.mean(0)


if sys.argv[1] == "nsr":
    print("member                         rho0^2  P_x(256) P_G(256)   NSR log2 eta0* at 256..2048        drift per doubling        secant   F(h=pi/2 P_x-1)")
    for key in FAM:
        for rho0 in (0.3, 30.0):
            cfg, tau, px, pg = member(key, rho0)
            o = nsr_opts(cfg, tau)
            h = np.pi / 2 * px - 1
            F = 0.5 * np.log2((1 + h / 256) / (1 + h / 2048)) / 3
            print(f"{key:30s} {rho0:5.1f}  {px:7.1f} {pg:7.1f}   " + " ".join(f"{v:+.3f}" for v in o) + "   "
                  + " ".join(f"{v:+.3f}" for v in np.diff(o)) + f"   {(o[-1]-o[0])/3:+.3f}   {F:+.3f}", flush=True)
elif sys.argv[1] == "sim":
    key, rho0 = sys.argv[2], float(sys.argv[3])
    cfg, tau, px, pg = member(key, rho0)
    toys.WIDTHS, toys.SEEDS = W, 5
    toys.TOYS[f"demo_{key}_rho{rho0}"] = (cfg, "adam", T, P, tau)
    toys.run(f"demo_{key}_rho{rho0}")
elif sys.argv[1] == "unigram":
    # Token-input read on the counted unigram table (V = 50304 >> n), Gaussian fixed features, iid per-token targets.
    p = np.load("<scratch>/work/DATA/unigram.npy").astype(float)
    p = p[p > 0]
    p /= p.sum()
    V, m = len(p), 8

    def spec(n, seed):
        rng = np.random.default_rng(seed)
        trng = np.random.default_rng(20_000 + seed)
        S = np.zeros((n, n))
        ADE = np.zeros((m, n))
        tot = 0.0
        for a in range(0, V, 4096):
            pc = p[a:a + 4096]
            E = rng.standard_normal((len(pc), 2048))[:, :n]
            A = trng.standard_normal((m, len(pc)))
            S += E.T @ (pc[:, None] * E) / n
            ADE += (A * pc) @ E
            tot += ((A**2) * pc).sum() / m
        lam, U = np.linalg.eigh(S)
        z = -ADE @ U / np.sqrt(lam * n)
        e0 = (z**2).mean(0)
        return lam, e0, np.array([tot - e0.sum()])

    for rho0 in (0.3, 40.0):
        outs = []
        for n in W:
            lam, e0, null = spec(n, 1000)
            if n == W[0]:
                tau = np.sqrt(P * (lam * e0).sum() / rho0 - 1.0)
            fn = lambda e: core.nsr(lam, None, e0, null, p, n, e, "adam", T, P, tau, mult=False)
            o, edge, fo, ll = core.find_opt(fn, lo=-12.0, hi=10.0)
            outs.append(o)
            print(f"unigram rho0^2={rho0} n={n}: learnable share {e0.sum()/(e0.sum()+null[0]):.3f}  lam_max {lam.max():.4f} lam_med*n {np.median(lam)*n:.3f}"
                  f"  NSR opt {o:+.3f}  excess-over-unlearnable min {np.exp(ll.min())-0.5*null[0]:.4f}", flush=True)
        print(f"unigram rho0^2={rho0}: drift per doubling", " ".join(f"{v:+.3f}" for v in np.diff(outs)), f" secant {(outs[-1]-outs[0])/3:+.3f}", flush=True)
