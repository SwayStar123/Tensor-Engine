"""Task 1: rerun of the reference recursion, pattern (15, 0), `post` radii with the tube coverage (run_pattern.py's
`c` branch, same seeds as tag p15q0c), saving each attention layer's (C^, e, ...).
Usage (from the repo root, one layer per call): python3 .../refnum/ref_states.py <layer 0..3> <N> <N_J> <mode>, mode `ld`
(ld.heads as in the reference run: RoPE by row index, i.e. NoPE scores) or `rope` (ld_rope: RoPE by position).
Writes state_<mode>_l<layer>.pt and run_state_<mode>.pt.
Logic copied from HARD_kappa_certificate.d/limit_direct/run_pattern.py (crude branch and final functional dropped).
"""
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ld  # noqa: E402

torch.set_num_threads(1)
layer = int(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 400000
nj = int(sys.argv[3]) if len(sys.argv) > 3 else 100
mode = sys.argv[4] if len(sys.argv) > 4 else "ld"
if mode == "rope":
    import ld_rope  # noqa: F401  (patches ld.heads)
TAG = "p15q0c"                      # seed tag of the reference run
P, T = ld.P, ld.T
LOG = math.log(2 * 20000 / 1e-3)
run_path = os.path.join(HERE, f"run_state_{mode}.pt")


def causal_max(c):
    out = c.clone()
    for i in (slice(0, P), slice(P, T)):
        for j in (slice(0, P), slice(P, T)):
            out[i, j] = c[i, j].cummax(0).values.cummax(1).values
    return out


if layer == 0:
    ids = torch.arange(T)
    ids[P + 15] = 0
    k = (ids[:, None] == ids[None]).to(torch.float64)
    post = torch.zeros(T, T, dtype=torch.float64)
else:
    st = torch.load(run_path)
    assert st["next_layer"] == layer
    k, post = st["k"], st["post"]
gen = torch.Generator().manual_seed(1000 * layer + 17 + sum(TAG.encode()) % 1000)
t0 = time.time()
c = ld.normalise(k)
e = ld.normalise_radii(k, post)
mean, var = ld.attention_kernel(c, n, gen)
width = causal_max(c)
r = torch.minimum(ld.bernstein(var, n, width, LOG), width)
lam = torch.linalg.eigvalsh(c)[0].item()
rec = dict(layer=layer, n=n, nj=nj, k=k, post_in=post, C=c, e=e, att_mean=mean, att_var=var, r=r, lam_min=lam)
print(f"layer {layer}: N = {n}, kernel {time.time() - t0:.0f} s, lambda_min(C^) = {lam:.4f}, r max/mean = "
      f"{r.max():.3e}/{r.mean():.3e}", flush=True)
z_post = torch.zeros(T, T, dtype=torch.float64)
if layer:
    t0 = time.time()
    rho = e.max().item()
    z, zvar, z2, parts = ld.lipschitz_bound(c, e, rho, nj, gen)
    zse = (zvar / nj).sqrt()
    fro = e.norm().item()
    alpha = fro / lam
    theta = math.sqrt(math.expm1(160 * alpha ** 2 / (1 - alpha ** 2)))
    z_post = z + 3 * zse + theta * z2.sqrt()
    rec.update(rho=rho, e_fro=fro, alpha=alpha, theta=theta, Z_mean=z, Z_var=zvar, Z2=z2, Z_parts=parts, z=z_post)
    print(f"  N_J = {nj}, {time.time() - t0:.0f} s; rho = {rho:.4e}, |e|_F = {fro:.4e}, alpha = {alpha:.4f}, "
          f"theta = {theta:.4f}; E Z mean (SS, HH, HS) = {z[:P, :P].mean():.3e}, {z[P:, P:].mean():.3e}, "
          f"{z[P:, :P].mean():.3e}; z max = {z_post.max():.3e}", flush=True)
torch.save(rec, os.path.join(HERE, f"state_{mode}_l{layer}.pt"))
k = k + mean
post = post + z_post + r
c = ld.normalise(k)
ec = ld.normalise_radii(k, post)
post = post + ld.gprime_majorant((c.abs() + ec).clamp_max(1)) * ec
k = k + ld.g(c)
print(f"  after MLP {layer}: post SS max/mean {post[:P, :P].max():.3e}/{post[:P, :P].mean():.3e}, "
      f"HS max/mean {post[P:, :P].max():.3e}/{post[P:, :P].mean():.3e}", flush=True)
torch.save(dict(k=k, post=post, next_layer=layer + 1), run_path)
