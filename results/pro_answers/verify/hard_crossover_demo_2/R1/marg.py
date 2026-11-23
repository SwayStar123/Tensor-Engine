"""The statistic the optimum reads, measurable on a run: the marginal curvature at the horizon
   lam_marg(n) = sum_k lam_k^2 e_k(T) / sum_k lam_k e_k(T)  ( = chi_Gbar(T) + 1/n: the late population gradient's Rayleigh
   share in the input covariance), evaluated by NSR at each width's optimum. Rule tested: drift ~ -c dlog lam_marg/dlog n."""
import numpy as np
import core

U = lambda V: np.full(V, 1.0 / V)
CASES = {
    "gaussA V128 adam T128": (dict(V=128, p=U(128)), "adam", 128, 64, 1.0, [256, 512, 1024, 2048]),
    "gaussA V128 sign T128": (dict(V=128, p=U(128)), "sign", 128, 64, 1.0, [256, 512, 1024, 2048]),
    "gaussA V128 adam T512": (dict(V=128, p=U(128)), "adam", 512, 64, 1.0, [256, 512, 1024, 2048]),
    "unif V32 sign tau4": (dict(V=32, p=U(32)), "sign", 128, 64, 4.0, [64, 128, 256, 512]),
    "zipf V512 adam (V>=n)": (dict(V=512, p=core.zipf(512)), "adam", 128, 64, 1.0, [64, 128, 256, 512]),
    "zipf V2048 adam P256": (dict(V=2048, p=core.zipf(2048)), "adam", 128, 256, 1.0, [64, 128, 256, 512]),
    "teacher V1024 adam": (dict(V=1024, p=core.zipf(1024), target="teacher"), "adam", 128, 256, 1.0, [64, 128, 256, 512]),
    "spike.6 N16 bulk tgt, T512": (dict(V=16, p=U(16), spike=0.6), "adam", 512, 4096, 1.0, [256, 512, 1024, 2048]),
    "spike.6 N16 shared tgt, T512": (dict(V=16, p=U(16), spike=0.6, tshare=0.9), "adam", 512, 4096, 1.0, [256, 512, 1024, 2048]),
}
rows = []
for name, (cfg, opt, T, P, tau, widths) in CASES.items():
    cfg = dict(cfg, m=32, nmax=2048)
    o, lm = [], []
    for n in widths:
        lam, Q2, e0, null = core.spectrum(cfg, n, 1000)
        fn = lambda e: core.nsr(lam, Q2, e0, null, cfg["p"], n, e, opt, T, P, tau)
        oo = core.find_opt(fn)[0]
        _, eT = core.nsr(lam, Q2, e0, null, cfg["p"], n, np.array([2.0**oo]), opt, T, P, tau, final=True)
        o.append(oo)
        lm.append((lam**2 * eT[0]).sum() / (lam * eT[0]).sum())
    d = np.diff(o)
    s = -np.diff(np.log2(lm))
    rows += list(zip(d, s))
    print(f"{name:30s} drift {' '.join(f'{v:+.3f}' for v in d)}   -dlog2 lam_marg {' '.join(f'{v:+.3f}' for v in s)}   ratio {' '.join(f'{a/b:.2f}' for a, b in zip(d, s))}", flush=True)
r = np.array(rows)
c = (r[:, 0] * r[:, 1]).sum() / (r[:, 1] ** 2).sum()
print(f"all doublings: corr {np.corrcoef(r.T)[0,1]:.3f}  least-squares slope through 0: {c:.3f}  rms residual {np.sqrt(((r[:,0]-c*r[:,1])**2).mean()):.3f}  sign agreement {np.mean(np.sign(r[:,0])==np.sign(r[:,1])):.2f}")
