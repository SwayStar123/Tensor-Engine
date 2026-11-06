"""Measure P_eff for HDiT's hidden layers and predict the engine's lr drift from the sign-update formula.

With inputs correlated across positions (rho_pq = cosine similarity of the feature vectors x_p, x_q),
Stein's lemma gives the coherent amplitude c_qi = (rho g)_qi / sqrt((g^T rho g)_i), and
P_eff = 1 / < c^2 > (P for independent positions, 1 for a fully shared feature vector). Also reports
the shared-mean fraction of the layer's input. The formula (experiments/sign_update_theory.py) gives the
maximal-update lr eta* ~ n^-1/2 (1 + (2/pi) n / P_eff)^-1/2, while the engine uses eta ~ 1/n; the
predicted drift of the engine's best base lr from width 64 to 512 is log2(8 eta*(512)/eta*(64)).

    python -m experiments.peff_hdit
"""
import math
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine.model_zoo.hdit import HDiT
from experiments.lr_transfer import hdit_task

LAYERS = ["down.0.attn.qkv_proj", "down.0.ff.up_proj", "mid.0.attn.qkv_proj", "merge.proj", "split.proj"]


def measure(width: int, steps: int = 0, lr: float = 2 ** -9):
    """P_eff per layer after ``steps`` Adam steps; returns {layer: (P, P_eff, fan_in, shared mean)}
    and the mean loss over the last 10 steps (check the run is healthy: a stalled run collapses
    features and P_eff with them)."""
    task = hdit_task(1)
    torch.manual_seed(0)
    model = HDiT(width).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(0)
    losses = []
    for _ in range(steps):
        inputs, target = task.batch(rng, False)
        loss = task.loss(model(*inputs), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    store = {}
    mods = dict(model.named_modules())
    hooks = []
    for name in LAYERS:
        def fwd(mod, inp, out, name=name):
            store[name + ".x"] = inp[0].detach()
            out.register_hook(lambda g, name=name: store.__setitem__(name + ".g", g.detach()))
        hooks.append(mods[name].register_forward_hook(fwd))
    inputs, target = task.batch(rng, False)
    task.loss(model(*inputs), target).backward()
    for h in hooks:
        h.remove()
    out = {}
    for name in LAYERS:
        g = store[name + ".g"].flatten(0, -2).double()          # (positions, fan_out)
        x = store[name + ".x"].flatten(0, -2).double()          # (positions, fan_in)
        xn = x / x.norm(dim=1, keepdim=True)
        rho = (xn @ xn.T).float()                              # (P, P) correlation of positions
        rg = rho @ g.float()                                   # (P, fan_out)
        norm = (g.float() * rg).sum(0).clamp_min(1e-30)        # g^T rho g per output unit
        p_eff = 1.0 / (rg.pow(2) / norm).mean().item()
        shared_mean = (x.mean(0).pow(2).mean() / x.pow(2).mean()).sqrt().item()
        out[name] = (g.shape[0], p_eff, x.shape[1], shared_mean)
    return out, float(np.mean(losses[-10:])) if losses else float("nan")


def eta_star(n: float, p_eff: float) -> float:
    return n ** -0.5 * (1 + (2 / math.pi) * n / p_eff) ** -0.5


def main():
    for steps in (100,):
        print(f"\nafter {steps} steps: layer, positions P, P_eff, fan-in n, shared-mean fraction of the input")
        rows = {w: measure(w, steps)[0] for w in (64, 512)}
        for name in LAYERS:
            (P, pe64, n64, m64), (_, pe512, n512, m512) = rows[64][name], rows[512][name]
            drift = math.log2(8 * eta_star(n512, pe512) / eta_star(n64, pe64))
            print(f"  {name:22s} P {P:6d}  P_eff {pe64:7.0f} / {pe512:7.0f}  n {n64:4d} / {n512:4d}  "
                  f"mean {m64:.2f} / {m512:.2f}   predicted drift {drift:+.2f} octaves")


if __name__ == "__main__":
    main()
