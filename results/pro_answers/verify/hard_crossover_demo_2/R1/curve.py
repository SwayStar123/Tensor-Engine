"""Loss-vs-lr curve: simulation against NSR (instance spectrum) for one config. Usage: python curve.py cfg opt n T P tau"""
import sys
import numpy as np
import core

name, opt, n, T, P, tau = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
CFG = {
    "gaussA": dict(V=128, p=np.full(128, 1 / 128), m=16),
    "teacher": dict(V=1024, p=core.zipf(1024), m=16, target="teacher"),
    "orth": dict(V=256, p=np.full(256, 1 / 256), m=16, feat="orth"),
    "zipfA": dict(V=512, p=core.zipf(512), m=8),
}
cfg = CFG[name]
octs = np.arange(-6.0, 8.01, 1.0)
sim = np.mean([core.simulate(cfg, n, s, 2.0**octs, opt, T, P, tau) for s in range(2)], 0)
lam, Q2, e0, null = core.spectrum(cfg, n, 0)
pr = core.nsr(lam, Q2, e0, null, cfg["p"], n, 2.0**octs, opt, T, P, tau)
print(f"{name} {opt} n={n} T={T} P={P} tau={tau}  modes={len(lam)} lam[min,max]*K={lam.min()*len(lam):.3f},{lam.max()*len(lam):.3f}")
for o, a, b in zip(octs, sim, pr):
    print(f"  {o:+.1f}  sim {a:.5g}   nsr {b:.5g}   ratio {b/a:.3f}")
