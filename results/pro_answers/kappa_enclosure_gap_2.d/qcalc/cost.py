# Wall time (one thread) and peak memory of one evaluation of the majorant and of the exact formula.
import os, resource, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qcalc
torch.set_num_threads(1)
DT = torch.float64
for (r, D, H) in [(8, 64, 4), (32, 64, 4)]:
    T = 2 * r
    gen = torch.Generator().manual_seed(1)
    i = torch.arange(T, dtype=DT)
    C = 0.7 * torch.exp(-(i[:, None] - i[None, :]).abs() / 6.0) + 0.3 * torch.eye(T, dtype=DT)
    L = torch.linalg.cholesky(C)
    q = L @ torch.randn(H, T, D, generator=gen, dtype=DT)
    k = L @ torch.randn(T, D, generator=gen, dtype=DT)
    e = 0.01 * (1 - torch.eye(T, dtype=DT))
    out = {}
    for name, fn in (("Z2_Q fast", lambda: qcalc.Z2_Q(q, k, C, e, r)),
                     ("Z2_Q tight", lambda: qcalc.Z2_Q(q, k, C, e, r, tight=True)),
                     ("h_Q exact", lambda: qcalc.h_Q(q, k, C, e, r))):
        t0 = time.time()
        out[name] = fn()
        print(f"r={r} T={T} D={D} H={H}  {name:10s} {time.time() - t0:8.2f} s   peak RSS so far "
              f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB", flush=True)
    big = out['Z2_Q tight'] > 1e-16
    print(f"    this draw, e = 0.01 const:  max_uv Z2 fast/rho^2 {out['Z2_Q fast'].max() / 1e-4:.4f}  tight {out['Z2_Q tight'].max() / 1e-4:.4f}"
          f"  max_uv |h_Q(Delta = e)|/rho^2 {out['h_Q exact'].abs().max() / 1e-4:.4f}"
          f"  max_uv |h|/Z2: fast {(out['h_Q exact'].abs()[big] / out['Z2_Q fast'][big]).max():.4f}"
          f" tight {(out['h_Q exact'].abs()[big] / out['Z2_Q tight'][big]).max():.4f}", flush=True)
