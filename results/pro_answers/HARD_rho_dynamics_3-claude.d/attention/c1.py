"""C(i): is rho_1 deterministic in the width limit when Q/K take the shipped step? Paired design: for each seed one
network, one time-0 backward pass, and the second forward pass under several Q/K steps. Mixed unit (attention + MLP),
all other matrices exact sign. Kernel: sqrt(w_i w_j), w from .05 to .9 (non-exchangeable, >= 0) unless 'exch'."""
import sys, time, numpy as np, torch
from sim3 import run, embed
t0 = time.time()
par = dict(sV=1.1, sO=.9, etaV=.4, etaO=.5, s1=1.2, s2=1.3, eta1=.5, eta2=.7)
cells = [(L, S, n) for L in (4, 16) for S in (4, 16) for n in ((256, 1024, 4096) if L == 4 else (256, 1024, 2048))]
kind = sys.argv[1] if len(sys.argv) > 1 else 'am'
exch = len(sys.argv) > 2
if exch: cells = [(4, 4, n) for n in (256, 1024, 4096)]
names = ['frozen', 'hidden eps c/n, eta .5', 'shipped eps c n^-1.5, eta .5', 'shipped eps, eta 2', 'sign, eta .5', 'sign, eta 2']
for L, S, n in cells:
    c = 1.5 / L
    modes = [None, dict(etaQ=.5, etaK=.5, eps=c / n), dict(etaQ=.5, etaK=.5, eps=c * n ** -1.5),
             dict(etaQ=2., etaK=2., eps=c * n ** -1.5), dict(etaQ=.5, etaK=.5, eps=0.), dict(etaQ=2., etaK=2., eps=0.)]
    chi = (1., -.5, 2., 1.) * (S // 4)
    w = .3 if exch else torch.linspace(.05, .9, S)
    seeds = range(1, 13 if n <= 1024 else 9)
    R, lg = [], []
    for sd in seeds:
        o = run(n, [kind] * L, c, embed(n, S, w, 1.0, sd), chi, par, sd, qk=dict(sQ=1., sK=1.), modes=modes)
        R.append([x['rho'] for x in o])
        cen = lambda A: (A - A.mean(1, keepdim=True)).pow(2).mean().sqrt().item()
        lg.append([np.mean([cen(A) for A in x['logits1']]) for x in o])
    R, lg = np.array(R), np.array(lg)
    d = R - R[:, :1]
    print(f"== {kind} L={L} S={S} n={n} seeds={len(seeds)}  frozen: mean rho_1 {R[:,0].mean():.4f} sd {R[:,0].std(ddof=1):.4f}")
    for j in range(1, len(names)):
        print(f"   {names[j]:32s} rho_1 mean {R[:,j].mean():.4f} sd {R[:,j].std(ddof=1):.4f} | paired diff vs frozen: mean {d[:,j].mean():+.5f} "
              f"sd {d[:,j].std(ddof=1):.5f} max|.| {np.abs(d[:,j]).max():.5f} | centred-logit rms {lg[:,j].mean():.4f}")
    print(f"   t={time.time()-t0:.0f}s", flush=True)
