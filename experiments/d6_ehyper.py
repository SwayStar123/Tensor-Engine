"""E-hyper: does d6's error scale like L^-1 or L^-1/2 under standard init? (`d6_ehyper_preregistration.md`)

An untied pre-norm tanh MLP stack at alpha = 1 (CompleteP): h_(l+1) = h_l + (a / L) W2_l tanh(W1_l rms(h_l)), both
matrices i.i.d. N(0, 1/n), the embedding frozen (rows N(0, 1/d), inputs of RMS 1, so h_0 has RMS about 1), a frozen
i.i.d. N(0, 1) head read through the final RMS norm over sqrt(n). Trained: every W1, W2, by Adam with the same lr
eta / n at every depth and eps eps0 / (n L) outside the root ("plain": m / (sqrt v + eps)) or smoothed inside it
("smoothed": m / sqrt(v + eps^2)), bias-corrected, betas (0.9, 0.99), T full-batch steps on N_TRAIN examples of a
fixed teacher. R(a): held-out squared error; R'(a): its central difference in a at the same draws (seed-paired); the
floor statistic: min over held-out examples of the final norm input's RMS.

    python -m experiments.d6_ehyper OUT.jsonl --depths 4,8,16,32,64,256 --a 2 --steps 1 --update smoothed --seeds 0:16
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

D_IN, N_VAL, ETA, EPS0, BETAS, DELTA = 16, 512, 0.05, 1.0, (0.9, 0.99), 0.01


def rms(h: torch.Tensor) -> torch.Tensor:
    return h.pow(2).mean(-1, keepdim=True).sqrt()


def data(seed: int, n_train: int):
    """The teacher's training and held-out sets: x ~ N(0, I), y = tanh(2 u . x / sqrt(d))."""
    g = torch.Generator().manual_seed(10_000 + seed)
    u = torch.randn(D_IN, generator=g)
    x = torch.randn(n_train + N_VAL, D_IN, generator=g)
    y = torch.tanh(2 * x @ u / math.sqrt(D_IN))
    return (x[:n_train], y[:n_train]), (x[n_train:], y[n_train:])


def draws(seed: int, width: int, depth: int):
    """Embedding, head and the blocks' (W1, W2): each block from its own stream, so depths share their first blocks."""
    g = torch.Generator().manual_seed(seed)
    embed, head = torch.randn(width, D_IN, generator=g) / math.sqrt(D_IN), torch.randn(width, generator=g)
    blocks = []
    for layer in range(depth):
        b = torch.Generator().manual_seed(1_000_003 * (seed + 1) + layer)
        blocks.append([torch.randn(width, width, generator=b) / math.sqrt(width) for _ in range(2)])
    return embed, head, blocks


def forward(x, embed, head, blocks, a):
    h = x @ embed.T
    for w1, w2 in blocks:
        h = h + (a / len(blocks)) * torch.tanh((h / rms(h)) @ w1.T) @ w2.T
    return (h / rms(h)) @ head / math.sqrt(len(head)), rms(h).squeeze(-1)


def risk(a: float, seed: int, width: int, depth: int, steps: int, update: str, n_train: int) -> dict:
    (xt, yt), (xv, yv) = data(seed, n_train)
    embed, head, blocks = draws(seed, width, depth)
    params = [w.requires_grad_() for b in blocks for w in b]
    lr, eps = ETA / width, EPS0 / (width * depth)
    m, v = [torch.zeros_like(p) for p in params], [torch.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        out, _ = forward(xt, embed, head, blocks, a)
        grads = torch.autograd.grad(0.5 * (out - yt).pow(2).mean(), params)
        with torch.no_grad():
            for p, g, mi, vi in zip(params, grads, m, v):
                mi.mul_(BETAS[0]).add_(g, alpha=1 - BETAS[0])
                vi.mul_(BETAS[1]).addcmul_(g, g, value=1 - BETAS[1])
                mh, vh = mi / (1 - BETAS[0] ** t), vi / (1 - BETAS[1] ** t)
                p.sub_(lr * (mh / (vh.sqrt() + eps) if update == "plain" else mh / (vh + eps * eps).sqrt()))
    with torch.no_grad():
        train, _ = forward(xt, embed, head, blocks, a)
        out, floor = forward(xv, embed, head, blocks, a)
    return {"R": 0.5 * float((out - yv).pow(2).mean()), "train residual": float((train - yt).abs().mean()),
            "floor": float(floor.min())}


def point(seed: int, width: int, depth: int, a: float, steps: int, update: str, n_train: int) -> dict:
    torch.set_num_threads(1)
    start = time.time()
    lo, mid, hi = (risk(x, seed, width, depth, steps, update, n_train) for x in (a - DELTA, a, a + DELTA))
    return {"seed": seed, "width": width, "depth": depth, "a": a, "steps": steps, "update": update,
            "n_train": n_train, "R": mid["R"], "R'": (hi["R"] - lo["R"]) / (2 * DELTA),
            "R''": (hi["R"] - 2 * mid["R"] + lo["R"]) / DELTA ** 2, "train residual": mid["train residual"],
            "floor": mid["floor"], "secs": round(time.time() - start, 1)}


def main():
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--depths", required=True)
    ap.add_argument("--a", type=float, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--update", choices=("plain", "smoothed"), required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--n-train", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split(":"))
    jobs = [(s, a.width, int(d), a.a, a.steps, a.update, a.n_train) for d in a.depths.split(",") for s in range(lo, hi)]
    with ProcessPoolExecutor(a.workers) as pool, Path(a.out).open("a") as f:
        for row in pool.map(point, *zip(*sorted(jobs, key=lambda j: -j[2]))):
            f.write(json.dumps(row) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
