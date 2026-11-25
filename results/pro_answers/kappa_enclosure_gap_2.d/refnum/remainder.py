"""Task 3: the true second-order remainder R = Att(C^ + Delta) - Att(C^) - J(C^)[Delta] at a saved state, by common
random numbers X_s = chol(C_s) xi (same xi), J by the pathwise derivative (forward-mode AD along s -> chol(C^ + s Delta)
xi, the matrix factor C^ + s Delta included). Also the second difference S2 = Att(C^+Delta) + Att(C^-Delta) - 2 Att(C^)
(= Phi''(0) + O(rho^4)) for Delta = +-e. Usage: python3 .../remainder.py <state file> <n groups> [seed]."""
import math
import os
import sys
import time

import torch
from torch.func import jvp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zsampler as zs  # noqa: E402

torch.set_num_threads(1)
state_path, n = sys.argv[1], int(sys.argv[2])
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 7
st = torch.load(state_path)
C, e = st["C"], st["e"]
P, T, H, D = zs.P, zs.T, zs.H, zs.D
BLOCKS = {"SS": (slice(0, P), slice(0, P)), "HH": (slice(P, T), slice(P, T)), "HS": (slice(P, T), slice(0, P))}
gen = torch.Generator().manual_seed(seed)


def sym_signs(g):
    s = torch.randint(0, 2, (T, T), generator=g, dtype=torch.float64) * 2 - 1
    s = s.triu(1)
    return s + s.T


deltas = {"+e": e, "-e": -e}
for i in range(4):
    deltas[f"rand{i}"] = e * sym_signs(gen)
L = torch.linalg.cholesky(C)
Li = torch.linalg.inv(L)
setup = {}
for name, dl in deltas.items():
    cp = C + dl
    lam = torch.linalg.eigvalsh(cp)[0].item()
    assert lam > 0 and (cp.diagonal() - 1).abs().max() < 1e-12
    phi = (Li @ dl @ Li.T).tril()
    phi.diagonal().mul_(0.5)
    setup[name] = (cp, torch.linalg.cholesky(cp), L @ phi)          # C', chol(C'), d/ds chol(C + s delta) at 0
    print(f"{name}: lambda_min(C^ + Delta) = {lam:.4f}, max|C^ + Delta| offdiag = {(cp - torch.eye(T, dtype=cp.dtype)).abs().max():.4f}")


def forward(Lm, M, xq, xk):
    q = (xq @ Lm.T).transpose(-1, -2)
    k = (xk @ Lm.T).transpose(-1, -2)
    return zs.F(q, k, M)


acc = {name: [torch.zeros(T, T, dtype=torch.float64) for _ in range(4)] for name in deltas}   # s1 R, s2 R, s1 J, s1 S2
batch = 100
t0 = time.time()
done = 0
while done < n:
    b = min(batch, n - done)
    xq = torch.randn(b, H, D, T, generator=gen, dtype=torch.float64)
    xk = torch.randn(b, D, T, generator=gen, dtype=torch.float64)
    f0 = forward(L, C, xq, xk)
    for name, (cp, lp, dl_chol) in setup.items():
        dl = deltas[name]
        _, jp = jvp(lambda s: forward(L + s * dl_chol, C + s * dl, xq, xk), (torch.zeros((), dtype=torch.float64),),
                    (torch.ones((), dtype=torch.float64),))
        r = forward(lp, cp, xq, xk) - f0 - jp
        acc[name][0] += r.sum(0)
        acc[name][1] += (r * r).sum(0)
        acc[name][2] += jp.sum(0)
        if name == "+e":
            cm, lm = C - e, torch.linalg.cholesky(C - e)
            acc[name][3] += (forward(lp, cp, xq, xk) + forward(lm, cm, xq, xk) - 2 * f0).sum(0)
    done += b
rho = st["rho"]
zfile = os.path.join(HERE, f"zmoments_{os.path.basename(state_path)}")
z1 = torch.load(zfile)["mean"]["Z1"] if os.path.exists(zfile) else None
print(f"== {os.path.basename(state_path)} (layer {st['layer']}): n = {n} groups, {time.time() - t0:.0f} s; rho = {rho:.4e},"
      f" rho^2 = {rho ** 2:.4e}" + ("" if z1 is None else f"; E Z1 from {os.path.basename(zfile)}"))
res = {}
for name in deltas:
    s1, s2, sj, ss = acc[name]
    rm = s1 / n
    rse = ((s2 / n - rm ** 2).clamp_min(0) / (n - 1)).sqrt()
    jm = sj / n
    res[name] = dict(R=rm, R_se=rse, J=jm)
    for b, sl in BLOCKS.items():
        rb, sb, jb = rm[sl], rse[sl], jm[sl]
        i = rb.abs().argmax()
        line = (f"  {name:6s} {b}: max|E R| = {rb.abs().max():.3e} (se there {sb.flatten()[i]:.1e}, max se {sb.max():.1e}),"
                f" mean|E R| = {rb.abs().mean():.3e}; max|E R|/rho^2 = {rb.abs().max() / rho ** 2:.3f}; max|J| = "
                f"{jb.abs().max():.3e}; max|R|/max|J| = {rb.abs().max() / jb.abs().max():.2e}")
        if z1 is not None:
            zb = z1[sl]
            line += f"; max(|E R|/E Z1) = {(rb.abs() / zb.clamp_min(1e-300))[zb > 0].max():.2e}, mean|E R|/mean E Z1 = {rb.abs().mean() / zb.mean():.2e}"
        print(line)
s2nd = acc["+e"][3] / n
res["S2"] = s2nd
for b, sl in BLOCKS.items():
    d = (res["+e"]["R"] - s2nd / 2)[sl]
    print(f"  check {b}: max|S2/2| = {(s2nd[sl] / 2).abs().max():.3e}, max|R(+e) - S2/2| = {d.abs().max():.3e},"
          f" max|R(+e) + R(-e) - S2| = {(res['+e']['R'] + res['-e']['R'] - s2nd)[sl].abs().max():.3e}")
torch.save(res, os.path.join(HERE, f"remainder_{os.path.basename(state_path)}"))
