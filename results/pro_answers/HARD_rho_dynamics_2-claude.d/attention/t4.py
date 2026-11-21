"""C/D: finite-n checks (torch autograd). MLP on S positions with mixed-sign chi; mixed units; dead attention at chibar=0."""
import sys, time, numpy as np, torch
from sim import run, embed
t0 = time.time()
q0, L = 1.0, 16
mp = dict(s1=1.2, s2=1.3, eta1=0.5, eta2=0.7)
ap = dict(sV=1.1, sO=0.9, etaV=0.4, etaO=0.5)
seeds = (1, 2, 3)
def row(n, kinds, c0, S, rho_c, chi, par, **kw):
    o = [run(n, kinds, c0 / L, embed(n, S, rho_c, q0, sd), chi, par, sd, **kw) for sd in seeds]
    return f"{np.round([x['rho'] for x in o], 4).tolist()} mean {np.mean([x['rho'] for x in o]):.4f} (mk2 {np.mean([x['makeup2'] for x in o]):.2f}, min cos {min(x['minoff'] for x in o):+.3f})"
part = sys.argv[1]
n = 1500
if part == 'a':
    z = dict(mp, eta1=0.0, eta2=0.0)
    print("null (no update), MLP-only S=2, c0=4:", row(n, ['m'] * L, 4.0, 2, .3, (1, 1), z))
    print("== MLP-only, S=2 positions, exchangeable kernel rho_c=.3, L=16, n=1500, sign step; rho_1 vs c0")
    for chi in ((1.0, 1.0), (1.0, -0.3), (1.0, -1.0)):
        for c0 in (1.0, 4.0, 16.0, 64.0, 256.0):
            print(f"chi={chi} c0={c0}: {row(n, ['m'] * L, c0, 2, .3, chi, mp)}", flush=True)
if part == 'b':
    par = dict(mp, **ap)
    print("== mixed unit (attention + MLP), S=4, rho_c=.3, L=16, n=1500; rho_1 vs c0")
    for chi in ((1.0, 1.0, 1.0, 1.0), (1.0, -0.5, 2.0, 1.0), (1.0, -1.0, 1.0, -1.0)):
        for c0 in (1.5, 6.0, 24.0, 96.0):
            print(f"chi={chi} c0={c0}: am: {row(n, ['am'] * L, c0, 4, .3, chi, par)}", flush=True)
    for chi in ((1.0, 1.0, 1.0, 1.0), (1.0, -1.0, 1.0, -1.0)):
        for c0 in (1.5, 24.0):
            print(f"chi={chi} c0={c0}: m*8 then a*8: {row(n, ['m'] * 8 + ['a'] * 8, c0, 4, .3, chi, par)}", flush=True)
if part == 'c':
    print("== attention-only (uniform), S=4, L=16, c0=1.5: mean loss derivative zero vs not; exact sign vs eps on the hidden-gradient scale")
    for nn in (500, 2000):
        for chi in ((1.0, 1.0, 1.0, 1.0), (1.0, -1.0, 1.0, -1.0)):
            for eh in (0.0, 1.0):
                par = dict(ap, eps_h=eh * (1.5 / L) / nn)
                print(f"n={nn} chi={chi} eps_h={eh}*c/n: {row(nn, ['a'] * L, 1.5, 4, .3, chi, par)}", flush=True)
        print(f"n={nn} null (no update): {row(nn, ['a'] * L, 1.5, 4, .3, (1, 1, 1, 1), dict(ap, etaV=0.0, etaO=0.0))}")
print("time", time.time() - t0)
