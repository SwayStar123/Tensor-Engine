"""The frozen-feature dynamics with true CE evolved in logit space on a pilot set (task 2): per-tensor kernels
K_g = J_g diag(1/s_g) J_g^T and K~_g = J_g diag(1/s_g^2) J_g^T on the pilot's m*T*V logits, then for every lr the
deterministic Adam dynamics of `run.py`'s PG<m> (momentum is exact in logit space: m_g = J_g^T rho with rho the EMA of
the logit residual; the per-tensor bounded response needs only rho.K~_g.rho), weight decay included. The parameters
are never stepped: d_T = -a theta0 - P J^T z_g is rebuilt once at the end for the held-out read-out.

Usage: python logit_ode.py VARIANT SEED M LOG2_LR [LOG2_LR ...]   (prints JSON lines: timings, then one per lr)
"""
import json
import math
import sys
import time

import torch
from torch.func import functional_call, jvp, vjp, vmap

from common import BETAS, STEPS, WD, Frozen, ce, lr_at, make_model, pilot_set, val_set
from run import noise_var


def kernels(model, p0, s2, x, chunk):
    """{tensor: (K_g, K~_g)} on the pilot logits (O = x.numel() * V rows), by row chunks: one batched VJP gives the
    chunk's Jacobian rows; one batched JVP per tensor with the D_g-weighted rows gives the kernels' columns."""
    names = list(p0)
    fn = lambda p: functional_call(model, p, (x,)).flatten()
    f0, pull = vjp(fn, p0)
    O = f0.numel()
    K = {n: (torch.zeros(O, O), torch.zeros(O, O)) for n in names}
    zeros = {n: torch.zeros_like(p) for n, p in p0.items()}
    push = lambda t: jvp(fn, (p0,), (t,))[1]
    for start in range(0, O, chunk):
        rows = torch.eye(O)[start:start + chunk]
        J = vmap(pull)(rows)[0]                      # {name: (chunk, *shape)}
        c = rows.shape[0]
        for n in names:
            t = {m: zeros[m].expand(2 * c, *zeros[m].shape) for m in names}
            t[n] = torch.cat([J[n] / s2[n].sqrt(), J[n] / s2[n]])
            cols = vmap(push, in_dims=({m: 0 for m in names},))(t)
            K[n][0][:, start:start + c] = cols[:c].T
            K[n][1][:, start:start + c] = cols[c:].T
    return f0.detach(), K, pull


def dynamics(f0, y, K, jt0, lr, sizes, V):
    """Deterministic PG dynamics in logit space; returns per-tensor z_g and the decay coefficient a (module doc)."""
    n = y.numel()
    Y = torch.nn.functional.one_hot(y.flatten(), V).float().flatten()
    f, rho, a = f0.clone(), torch.zeros_like(f0), 0.0
    z = {g: torch.zeros_like(f0) for g in K}
    for s in range(STEPS):
        eta = lr_at(s, lr)
        r = (f.view(n, V).softmax(-1).flatten() - Y) / n
        rho.mul_(BETAS[0]).add_(r, alpha=1 - BETAS[0])
        rh = rho / (1 - BETAS[0] ** (s + 1))
        df = torch.zeros_like(f)
        for g, (Kg, Kt) in K.items():
            scale = 1 / math.sqrt(1 + float(rh @ (Kt @ rh)) / sizes[g])
            df += scale * (Kg @ rh)
            z[g].mul_(1 - eta * WD).add_(rh, alpha=eta * scale)
        a = (1 - eta * WD) * a + eta * WD
        f = f - eta * WD * (jt0 + f - f0) - eta * df
        if not torch.isfinite(f).all():
            return None, None
    return z, a


def main():
    variant, seed, m = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    log2_lrs = [float(v) for v in sys.argv[4:]]
    torch.set_num_threads(1)
    t0 = time.time()
    model = make_model(variant, seed)
    fz = Frozen(model)
    p0 = fz.p0
    s2, _ = noise_var(model, seed)
    x, y = pilot_set(m)
    t_noise = time.time() - t0
    f0, K, pull = kernels(model, p0, s2, x, 65)
    V = f0.numel() // y.numel()
    jt0 = jvp(lambda p: functional_call(model, p, (x,)).flatten(), (p0,), (p0,))[1].detach()
    t_kernel = time.time() - t0 - t_noise
    sizes = {g: p.numel() for g, p in p0.items()}
    xv, yv = val_set()
    print(json.dumps(dict(variant=variant, seed=seed, m=m, O=f0.numel(), noise_secs=t_noise,
                          kernel_secs=t_kernel)), flush=True)
    for l2 in log2_lrs:
        t1 = time.time()
        z, a = dynamics(f0, y, K, jt0, 2.0 ** l2, sizes, V)
        out = dict(kind=f"LK{m}", arch=variant, seed=seed, lr=2.0 ** l2)
        if z is None:
            print(json.dumps(dict(out, val=float("inf"), diverged=True, secs=time.time() - t1)), flush=True)
            continue
        t_ode = time.time() - t1
        with torch.no_grad():
            d = {}
            for g in p0:
                d[g] = -a * p0[g] - pull(z[g])[0][g] / s2[g].sqrt()
            vals = [ce(torch.add(*fz.logits(d, xv[i:i + 64])), yv[i:i + 64]).item() for i in range(0, len(xv), 64)]
        print(json.dumps(dict(out, val=sum(vals) / len(vals), ode_secs=t_ode, secs=time.time() - t1)), flush=True)


if __name__ == "__main__":
    main()
