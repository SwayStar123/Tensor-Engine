"""Which part of residual blocks' updates is shared across blocks? (validation of the sign-update theory)

An earlier experiment (`depth_dilution.py`, removed in f7e4a9c) measured the coherence of each block's
*total* output change, which mixes the change caused by the block's own weight update (dW x) with changes
propagated from earlier blocks through the block's random weights. This isolates the own-update part after Adam's first
step, which is a sign update dW = -lr sign(G), G = sum_p g_p x_p^T:

    D_l = x_l @ dW_l^T      (per block l, positions x outputs)

Theory (Stein's lemma, docs/findings.md): D_l(q) = coherent part proportional to the output
gradient g_q (per output unit, normalised), plus a fluctuation from the block's own inputs. The
gradient reaching every block's output is (nearly) the same stream gradient, so the coherent part
is shared across blocks and the fluctuation is not. Its share of the variance is

    c^2 = a / (1 + a),   a = (2/pi) fan_in / P_eff,   P_eff = 1 / <c_q^2>,   c_q = (rho g)_q / sqrt(g' rho g)

and the blocks' coherence is |sum_l D_l|^2 / sum_l |D_l|^2 = 1 + (L - 1) c^2.

    python -m experiments.block_coherence
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.torch_model import GraphModel, Shape, loss_fn
from tensor_engine.model_zoo.models import deep_transformer

VOCAB = 8192
BASE = {"vocab": VOCAB, "d_model": 64, "heads": 2, "head_dim": 32, "d_ff": 256}
BASE_DEPTH = {"stream": 2}
LAYERS = {"W_o": "merge", "W_down": "act"}      # weight -> its input tensor


def p_eff(x: torch.Tensor, g: torch.Tensor) -> float:
    """P_eff of a sign update from inputs x (P, fan_in) and output gradients g (P, fan_out)."""
    xn = x / x.norm(dim=1, keepdim=True).clamp_min(1e-30)
    rg = (xn @ xn.T) @ g
    norm = (g * rg).sum(0).clamp_min(1e-30)
    return 1.0 / (rg.pow(2) / norm).mean().item()


def measure(batch: int, seq: int, depth: float = 8.0, width: float = 4.0, seed: int = 0):
    graph = deep_transformer()
    d = derive_for(graph, ADAM, init_independent_of=("depth",))
    torch.manual_seed(seed)
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(BASE, {"width": width, "depth": depth}, BASE_DEPTH)).cuda()
    gen = torch.Generator(device="cuda").manual_seed(1234 + seed)
    tokens = torch.randint(0, VOCAB, (batch, seq), device="cuda", generator=gen)
    targets = torch.randint(0, VOCAB, (batch, seq), device="cuda", generator=gen)
    logits, rec = model(tokens, record=True, retain_grad=True)
    loss_fn(logits, targets).backward()
    out = {}
    for w, inp in LAYERS.items():
        contributions, predicted = [], []
        for layer, (x, y) in enumerate(zip(rec[inp], rec[w])):
            x = x.detach().flatten(0, 1).double()                       # (P, fan_in)
            g = y.grad.flatten(0, 1).double()                            # (P, fan_out)
            step = -torch.sign(model.params[model.key(w, layer)].grad).double()   # (fan_out, fan_in)
            contributions.append(x @ step.T)
            a = (2 / math.pi) * x.shape[1] / p_eff(x, g)
            predicted.append(a / (1 + a))
        D = torch.stack([c.flatten() for c in contributions])
        L = len(D)
        coherence2 = (D.sum(0).norm() ** 2 / D.norm(dim=1).pow(2).sum()).item()
        out[w] = ((coherence2 - 1) / (L - 1), sum(predicted) / L, x.shape[1])
    return out


def main():
    print("own-update shared fraction c^2 across blocks: measured / predicted (fan_in)")
    for batch, seq in ((1, 8), (1, 32), (4, 32), (16, 32), (64, 32)):
        cells = []
        for w, (measured, predicted, fan_in) in measure(batch, seq).items():
            cells.append(f"{w}: {measured:.3f} / {predicted:.3f} (n={fan_in})")
        print(f"P = {batch * seq:5d}   " + "   ".join(cells))


if __name__ == "__main__":
    main()
