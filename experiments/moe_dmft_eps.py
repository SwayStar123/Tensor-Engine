"""How the gradient of arXiv 2601.20205's MoE layer scales (`docs/papers/moe_dmft.md` 9a, the Adam eps column).

One MoE layer at the paper's init (router std n^-1, up n^-1/2, down n^-1/2 alpha^-1), sigmoid gates, top-n_act routing
at n_act = n_exp/4, tanh experts, output / n_act, and an assumed stream gradient of size 1/(n L) per entry. Printed:
the log-log slope of the RMS per-entry gradient of router, up and down in n, alpha, n_exp and L (the others at
n = 64, alpha = 1, n_exp = 8, L = 1), mean log over seeds, batch 256. `init`: stream gradient independent of the layer;
`aligned`: its sign is that of each expert's output (a crude stand-in for training).

    python -m experiments.moe_dmft_eps [--batch B] [--seeds S]
"""
from __future__ import annotations

import argparse

import numpy as np

BASE = {"n": 64, "alpha": 1, "n_exp": 8, "L": 1}
SWEEPS = {"n": (32, 64, 128), "alpha": (1, 2, 4), "n_exp": (8, 16, 32), "L": (1, 2, 4)}


def log_rms_grads(n: int, alpha: int, n_exp: int, L: int, batch: int, seed: int, aligned: bool) -> np.ndarray:
    """log RMS entry of the router, up and down gradients."""
    rng = np.random.default_rng(seed)
    n_act, m = n_exp // 4, alpha * n
    h = rng.standard_normal((batch, n))
    router = rng.standard_normal((n_exp, n)) / n
    up = rng.standard_normal((n_exp, n, m)) / np.sqrt(n)
    down = rng.standard_normal((n_exp, m, n)) / np.sqrt(n) / alpha
    gates = 1 / (1 + np.exp(-h @ router.T))
    chosen = np.argsort(-(gates + 0.01 * rng.standard_normal(gates.shape)), axis=1)[:, :n_act]
    stream = rng.standard_normal((batch, n)) / (n * L)
    d_router, d_up, d_down = np.zeros_like(router), np.zeros_like(up), np.zeros_like(down)
    for i in range(n_exp):
        tokens = np.where((chosen == i).any(axis=1))[0]
        x = h[tokens]
        hidden = np.tanh(x @ up[i])
        expert = hidden @ down[i]
        d = np.sign(expert) / (n * L) if aligned else stream[tokens]
        d_expert = d * gates[tokens, i:i + 1] / n_act
        d_down[i] = hidden.T @ d_expert / batch
        d_up[i] = x.T @ ((d_expert @ down[i].T) * (1 - hidden**2)) / batch
        d_gate = (d * expert).sum(axis=1) / n_act
        d_router[i] = (d_gate * gates[tokens, i] * (1 - gates[tokens, i])) @ x / batch
    return np.log([np.sqrt(np.mean(g**2)) for g in (d_router, d_up, d_down)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    print(f"{'axis':6} {'mode':8} {'router':>7} {'up':>7} {'down':>7}")
    for axis, values in SWEEPS.items():
        for aligned in (False, True):
            logs = [np.mean([log_rms_grads(**{**BASE, axis: v}, batch=args.batch, seed=s, aligned=aligned)
                             for s in range(args.seeds)], axis=0) for v in values]
            slopes = np.polyfit(np.log(values), np.array(logs), 1)[0]
            print(f"{axis:6} {'aligned' if aligned else 'init':8} " + " ".join(f"{s:7.2f}" for s in slopes), flush=True)


if __name__ == "__main__":
    main()
