import numpy as np
from rec_eps import recursion
from net_eps import run
L, c, s1, s2, e1_, e2_ = 4, 0.5, 1.2, 1.3, 0.5, 0.7
print("[A] B = 1: recursion vs network (3 seeds; mean +- sd). L=4 c=.5 sigma=(1.2,1.3) eta=(.5,.7) q0=R=1 chi=1")
for e in (0.0, 0.01, 1.0, 10.0):
    o = recursion(L, c, e1_, e2_, e, e, s1, s2)
    print(f" e={e}: recursion rho1={o['rho1']:.4f} makeup2={o['makeup2']:.4f} <r,sumU>={o['rU']:.4f} S2={o['S2']:.4f}")
    for n in (500, 2000):
        rs = [run(n, L, c, e1_, e2_, e, e, s1, s2, seed=sd) for sd in (1, 2, 3)]
        f = lambda k: (np.mean([x[k] for x in rs]), np.std([x[k] for x in rs]))
        offd = max(np.abs(np.mean([x['G'] for x in rs], 0) - o['G']).max(), 0)
        print(f"   n={n}: rho1={f('rho1')[0]:.4f}+-{f('rho1')[1]:.4f} makeup2={f('makeup2')[0]:.4f}+-{f('makeup2')[1]:.4f} "
              f"<r,sumU>={f('rU')[0]:.4f}+-{f('rU')[1]:.4f} S2={f('S2')[0]:.4f} max|G-G_rec|={offd:.4f}")
