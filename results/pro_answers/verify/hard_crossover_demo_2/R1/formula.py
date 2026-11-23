"""Check of the drift decomposition  d = -[<(kappa-1) delta>_w + f_n - <phi>_w] / <kappa>_w  against the NSR optimum
(SGD, uniform tokens, iid targets: g = 1, f_n = 0, phi from the instance). kappa_k = 2 a* S1 lam_k,
w_k = kappa_k e_k exp(-kappa_k), delta_k = dlog lam_k / dlog n, phi_k = dlog e_k / dlog n (sorted modes, per doubling).
Also the marginal curvature read by the late population gradient: lam_marg(T) = sum lam^2 e_T / sum lam e_T."""
import numpy as np
import core

for V, P, tau, T, widths in ((128, 64, 1.0, 128, [256, 512, 1024, 2048]), (32, 64, 4.0, 128, [64, 128, 256, 512]),
                             (128, 64, 1.0, 512, [256, 512, 1024, 2048])):
    cfg = dict(V=V, p=np.full(V, 1 / V), m=64, nmax=2048)
    S1 = core.schedule(T).sum()
    sp = [core.spectrum(cfg, n, 1000) for n in widths]
    opt = []
    for (lam, Q2, e0, null), n in zip(sp, widths):
        o, _, _, _ = core.find_opt(lambda e: core.nsr(lam, Q2, e0, null, cfg["p"], n, e, "sgd", T, P, tau), fine=0.0625)
        opt.append(o)
    print(f"V={V} tau={tau} T={T} SGD: NSR opt", " ".join(f"{o:+.3f}" for o in opt))
    for i in range(len(widths) - 1):
        lam0, lam1 = sp[i][0], sp[i + 1][0]
        e00, e01 = sp[i][2], sp[i + 1][2]
        am = 2.0 ** (0.5 * (opt[i] + opt[i + 1]))
        lm = np.sqrt(lam0 * lam1)
        kap = 2 * am * S1 * lm
        w = kap * np.sqrt(e00 * e01) * np.exp(-kap)
        delta = np.log2(lam1 / lam0)
        phi = 0.0 * delta                     # iid targets: E e_k = 1/V at every width
        d = -((w * (kap - 1) * delta).sum() - (w * phi).sum()) / (w * kap).sum()
        print(f"   {widths[i]}->{widths[i+1]}: NSR drift {opt[i+1]-opt[i]:+.3f}   formula {d:+.3f}   <kappa>_w {(w*kap).sum()/w.sum():.2f}"
              f"   lower-edge slope -dlog2 lam_min {-np.log2(lam1.min()/lam0.min()):+.3f}   F {V*np.pi/2/(2*(np.sqrt(widths[i]*widths[i+1])+V*np.pi/2)):+.3f}")
