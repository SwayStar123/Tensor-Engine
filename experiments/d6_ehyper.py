"""E-hyper: does d6's error scale like L^-1 or L^-1/2 under standard init? (`d6_ehyper_preregistration.md`)

An untied pre-norm tanh MLP stack at alpha = 1 (CompleteP): h_(l+1) = h_l + (a / L) W2_l tanh(W1_l rms(h_l)), both
matrices i.i.d. N(0, 1/n), the embedding frozen (rows N(0, 1/d), inputs of RMS 1, so h_0 has RMS about 1), a frozen
i.i.d. N(0, 1) head read through the final RMS norm over sqrt(n). Trained: every W1, W2, by Adam with the same lr
eta / n at every depth and eps eps0 / (n L) outside the root ("plain": m / (sqrt v + eps)) or smoothed inside it
("smoothed": m / sqrt(v + eps^2)), bias-corrected, betas (0.9, 0.99), T full-batch steps on N_TRAIN examples of a
fixed teacher. R(a): held-out squared error; R'(a): its central difference in a at the same draws (seed-paired); the
floor statistic: min over held-out examples of the final norm input's RMS.

    python -m experiments.d6_ehyper OUT.jsonl --depths 4,8,16,32,64,256 --a 0.5 --steps 1 --update smoothed --seeds 0:16
    python -m experiments.d6_ehyper OUT.jsonl --analyze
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
    moments = [[torch.zeros_like(p) for p in params] for _ in range(2)] if steps > 1 else None
    for t in range(1, steps + 1):
        out, _ = forward(xt, embed, head, blocks, a)
        grads = torch.autograd.grad(0.5 * (out - yt).pow(2).mean(), params)
        with torch.no_grad():
            for i, (p, g) in enumerate(zip(params, grads)):
                if moments is None:         # one step: the bias-corrected moments are g and g^2 (no buffers)
                    mh, vh = g, g * g
                else:
                    mi, vi = moments[0][i], moments[1][i]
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


def analyze(rows: list[dict], reference: int = 256, resamples: int = 2000) -> dict:
    """Per (steps, update, width): Delta_L = mean_s (R_L' - R_ref') and the slope of log |Delta_L| on log L (the
    pre-registered estimator), the Newton optimum displacement and the reference-corrected power p, with whole-seed
    bootstrap 95 % intervals; the floor per depth."""
    import warnings
    import numpy as np
    warnings.simplefilter("ignore", np.exceptions.RankWarning)       # a resample whose |Delta_L| is 0 somewhere
    out = {}
    for cfg in sorted({(r["steps"], r["update"], r["width"]) for r in rows}):
        by = {(r["depth"], r["seed"]): r for r in rows if (r["steps"], r["update"], r["width"]) == cfg}
        depths = sorted({d for d, _ in by} - {reference})
        seeds = sorted(s for s in {s for _, s in by} if all((d, s) in by for d in [*depths, reference]))
        if not seeds or not depths:
            continue
        x = np.log(depths)

        def table(f):
            return np.array([[f(by[d, s]) - f(by[reference, s]) for s in seeds] for d in depths])
        grad = table(lambda r: r["R'"])
        curvature = np.array([[by[d, s]["R''"] for s in seeds] for d in [*depths, reference]])
        boots = np.random.default_rng(0).integers(0, len(seeds), (resamples, len(seeds)))
        res = {"seeds": len(seeds)}
        for name, t in (("R'", grad),):
            mean = t.mean(1)
            slopes = [np.polyfit(x, np.log(np.abs(t[:, b].mean(1))), 1)[0] for b in boots]
            res[name] = {"Delta": dict(zip(depths, mean.round(6).tolist())),
                         "se": dict(zip(depths, (t.std(1, ddof=1) / len(seeds) ** 0.5).round(6).tolist())),
                         "slope": float(np.polyfit(x, np.log(np.abs(mean)), 1)[0]), "slope se": float(np.std(slopes)),
                         "ci95": [float(np.quantile(slopes, 0.025)), float(np.quantile(slopes, 0.975))]}
        # the optimum displacement as a ratio of seed means (a - mean R' / mean R''), and the reference-corrected fit
        # Delta_L = c (L^-p - L_ref^-p) of the seed-mean R' differences (secondary, added after review)
        r_mean = np.array([[by[d, s]["R'"] for s in seeds] for d in [*depths, reference]])

        def displacement(idx):
            a_l = -r_mean[:, idx].mean(1) / curvature[:, idx].mean(1)
            return np.abs(a_l[:-1] - a_l[-1])

        grid = np.linspace(0.05, 3.0, 296)
        basis = np.array([np.array(depths, float) ** -q - reference ** -q for q in grid])

        def power(idx):                 # the profile fit: c in closed form at each p of the grid
            mean = grad[:, idx].mean(1)
            sse = (mean ** 2).sum() - (basis @ mean) ** 2 / (basis ** 2).sum(1)
            return grid[np.argmin(sse)]
        shifts = displacement(np.arange(len(seeds)))
        slopes = [np.polyfit(x, np.log(displacement(b)), 1)[0] for b in boots]
        res["a_L (ratio of means)"] = {"|a_L - a_ref|": dict(zip(depths, shifts.round(6).tolist())),
                                       "slope": float(np.polyfit(x, np.log(shifts), 1)[0]),
                                       "ci95": [float(np.quantile(slopes, 0.025)), float(np.quantile(slopes, 0.975))]}
        ps = np.array([power(b) for b in boots])
        res["fit p in c (L^-p - L_ref^-p)"] = {"point": float(power(np.arange(len(seeds)))),
                                               "ci95": [float(np.quantile(ps, 0.025)), float(np.quantile(ps, 0.975))],
                                               "at the grid's ends": float(np.mean((ps <= grid[0]) | (ps >= grid[-1])))}
        res["floor"] = {d: float(min(by[d, s]["floor"] for s in seeds)) for d in [*depths, reference]}
        res["train residual"] = {d: float(np.mean([by[d, s]["train residual"] for s in seeds]))
                                 for d in [*depths, reference]}
        out[f"T={cfg[0]} {cfg[1]} n={cfg[2]}"] = res
    return out


def main():
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--reference", type=int, default=256)
    ap.add_argument("--depths")
    ap.add_argument("--a", type=float)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--update", choices=("plain", "smoothed"))
    ap.add_argument("--seeds")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--n-train", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.analyze:
        rows = [json.loads(line) for line in Path(a.out).read_text().splitlines()]
        print(json.dumps(analyze(rows, a.reference), indent=1))
        return
    lo, hi = map(int, a.seeds.split(":"))
    jobs = [(s, a.width, int(d), a.a, a.steps, a.update, a.n_train) for d in a.depths.split(",") for s in range(lo, hi)]
    with ProcessPoolExecutor(a.workers) as pool, Path(a.out).open("a") as f:
        for row in pool.map(point, *zip(*sorted(jobs, key=lambda j: -j[2]))):
            f.write(json.dumps(row) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
