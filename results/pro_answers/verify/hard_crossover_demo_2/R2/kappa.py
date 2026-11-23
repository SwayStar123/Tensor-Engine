"""Coherence kappa of the first sign step on the mean input, per matrix, at the Engine init, against
kappa^2 = E_z[ a z^2 / (a z^2 + 1 - a_hat) ] built from measured batch ingredients (sigma, tau)."""
import sys, os, math
os.environ["OMP_NUM_THREADS"] = "1"
SP = "<scratch>"
sys.path.insert(0, SP + "/work/TRAIN")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.special import erfc
import common
torch.set_num_threads(1)
width, B, S = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
common.SEQ = S
cfg = common.cfg_for(width, -8.0, 1, B, 256, head_dim=16)
model, groups, info = common.build(cfg)
lin = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear) and n != "out"}


def psi(c):
    return c * math.sqrt(math.pi / 2) * math.exp(c * c / 2) * erfc(c / math.sqrt(2))


def capture(x, y=None):
    xin, dout, hs = {}, {}, []
    for n, m in lin.items():
        def fwd(mod, i, o, n=n):
            xin[n] = i[0].detach().reshape(-1, i[0].shape[-1]).double()
            if y is not None:
                o.register_hook(lambda g, n=n: dout.__setitem__(n, g.detach().reshape(-1, g.shape[-1]).double()))
        hs.append(m.register_forward_hook(fwd))
    z = model(x)
    if y is not None:
        F.cross_entropy(z.flatten(0, 1), y.flatten()).backward()
        model.zero_grad(set_to_none=True)
    for h in hs:
        h.remove()
    return xin, dout


with torch.no_grad():
    held, _ = capture(common.windows(np.random.default_rng(4242), 32, val=True)[0])
abar = {n: v.mean(0) for n, v in held.items()}
res = {n: [] for n in lin}
for rep in range(4):
    x, y = common.windows(np.random.default_rng(10 + rep), B)
    xin, dout = capture(x, y)
    for n in lin:
        X, D, a = xin[n], dout[n], abar[n]
        P = X.shape[0]
        G = D.T @ X
        coh = float(((torch.sign(G) @ a) ** 2).mean().sqrt() / a.abs().sum())
        base = float(a.norm() / a.abs().sum())                     # incoherent baseline
        cos2 = float((((G @ a) ** 2) / ((G * G).sum(1) * (a @ a))).mean())
        sigma = float(a @ a) / float((X * X).sum(1).mean())
        tau = float((D.sum(0) ** 2).sum() / (D * D).sum())          # |sum_p delta|^2 / sum |delta_p|^2
        gbulk = float(((D.T @ (X - a)) ** 2).sum() / ((D * D).sum() * float(((X - a) ** 2).sum(1).mean())))  # bulk energy factor
        c2 = (1 - sigma) * gbulk / (sigma * tau)
        pred = math.sqrt(1 - psi(math.sqrt(c2)))
        roe = math.sqrt(sigma * tau / (sigma * tau + (1 - sigma) * gbulk))
        res[n].append((coh, base, math.sqrt(cos2), sigma, tau, gbulk, pred, roe))
print(f"# width {width} B {B} S {S}: mean over 4 batches")
print("name                     coh_sign  baseline  rms_cos  sigma    tau   bulk   pred_EoR pred_RoE")
for n, v in res.items():
    if "blocks.2" in n:
        continue
    m = np.mean(v, 0)
    print(f"{n:24s} {m[0]:.3f}     {m[1]:.3f}     {m[2]:.3f}    {m[3]:.4f}  {m[4]:6.2f} {m[5]:5.2f}  {m[6]:.3f}    {m[7]:.3f}")
