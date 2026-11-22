import numpy as np
from rec_eps import recursion
from net_eps import run
e1_, e2_ = 0.5, 0.7
print("[G] rho = 0 end: c = L^-1/2, eta = (.5,.7) depth-free, sigma = 1, q0 = R = 1. e = eps_A n/(|chi| c): recursion")
print("    columns: L, makeup2 (total), drift2 = ||c sum D||^2/q0, |<r,sum U>|, rho1")
rows = {}
for name, ef in (("e=0 (sign)", lambda L: 0.0), ("e=0.1 (engine: depth-free ratio)", lambda L: 0.1),
                 ("e=1 (engine: depth-free ratio)", lambda L: 1.0), ("e=10 (engine: depth-free ratio)", lambda L: 10.0),
                 ("e=1*sqrt(L/4) (eps depth-free, beta=0)", lambda L: (L / 4) ** 0.5),
                 ("e=1*(L/4)^(1/4) (beta=1/4)", lambda L: (L / 4) ** 0.25),
                 ("e=1*(L/4) (beta=-1/2)", lambda L: L / 4)):
    print(" ", name)
    for L in (4, 16, 64, 128):
        e = ef(L); o = recursion(L, L ** -0.5, e1_, e2_, e, e)
        rows[(name, L)] = o
        print(f"    L={L:4d} e={e:7.3f} makeup2={o['makeup2']:.4f} drift2={o['drift2']:.4f} |rU|={abs(o['rU']):.4f} rho1={o['rho1']:.5f}")
print("[G'] network, n = 2000, 3 seeds, same end")
for name, ef in (("e=1", lambda L: 1.0), ("e=sqrt(L/4)", lambda L: (L / 4) ** 0.5)):
    for L in (4, 16, 32):
        e = ef(L); rs = [run(2000, L, L ** -0.5, e1_, e2_, e, e, seed=sd) for sd in (1, 2, 3)]
        o = recursion(L, L ** -0.5, e1_, e2_, e, e)
        print(f"  {name} L={L}: makeup2 net={np.mean([x['makeup2'] for x in rs]):.4f}+-{np.std([x['makeup2'] for x in rs]):.4f} rec={o['makeup2']:.4f};"
              f" |rU| net={abs(np.mean([x['rU'] for x in rs])):.4f}+-{np.std([x['rU'] for x in rs]):.4f} rec={abs(o['rU']):.4f}")
