"""B: the Q/K step at T=1. Real W_Q, W_K (logits q.k/n), step -eta/n * g/(|g|+eps). Scan n; three eps scalings."""
import time, numpy as np, torch
from sim import run, embed
t0 = time.time()
S, rho_c, q0 = 4, 0.3, 1.0
chi = (1.0, -0.5, 2.0, 1.0)
par = dict(sV=1.1, sO=0.9, etaV=0.4, etaO=0.5)
L, c = 2, 1.5 / 4
cen = lambda A: A - A.mean(1, keepdim=True)
seeds = (1, 2, 3, 4)
for n in (256, 1024, 4096):
    out = {}
    for mode, epsf in (("sign eps=0", lambda: 0.0), ("eps=1*c*n^-3/2 (engine exponent)", lambda: c * n ** -1.5),
                       ("eps=1*c*n^-1 (hidden exponent)", lambda: c / n)):
        rows = []
        for sd in seeds:
            o = run(n, ['a'] * L, c, embed(n, S, rho_c, q0, sd), chi, par, sd, qk=dict(sQ=1.0, sK=1.0, etaQ=0.5, etaK=0.5, eps=epsf()))
            A0, A1 = cen(o['logits0'][0]), cen(o['logits1'][0])
            rows.append((np.mean(o['gqk']) * n ** 1.5 / c, np.mean(o['gvo']) * n / c, A0.pow(2).mean().sqrt().item(),
                         A1.pow(2).mean().sqrt().item(), A1[0, 1].item(), o['rho'], o['minoff']))
        out[mode] = np.array(rows)
    fr = np.array([run(n, ['a'] * L, c, embed(n, S, rho_c, q0, sd), chi, par, sd)['rho'] for sd in seeds])
    r = out["sign eps=0"]
    print(f"n={n}: rms grad per entry: Q/K * n^1.5/c = {r[:,0].mean():.3f}, V/O * n/c = {r[:,1].mean():.3f}; "
          f"time-0 centred-logit rms (null) {r[:,2].mean():.4f}")
    for mode, r in out.items():
        print(f"   {mode}: time-1 centred-logit rms mean {r[:,3].mean():.4f} (seeds {np.round(r[:,3],3).tolist()}); entry[0,1] over seeds: "
              f"mean {r[:,4].mean():+.3f} sd {r[:,4].std(ddof=1):.3f}; rho_1 {np.round(r[:,5],4).tolist()} mean {r[:,5].mean():.4f}; min offdiag cos {r[:,6].min():.3f}")
    print(f"   Q/K absent (uniform): rho_1 {np.round(fr,4).tolist()} mean {fr.mean():.4f}", flush=True)
print("time", time.time() - t0)
