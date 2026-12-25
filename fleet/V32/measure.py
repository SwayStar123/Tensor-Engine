"""First-step (and step-two) changes on the zero-init-branch fixture and its control, against predict.py."""
import json
import math
import sys

import torch

import predict

K = IN = 32
ETA, EPS, B1, B2 = 1e-3, 1e-30, 0.9, 0.999
WIDTHS, SEEDS = (64, 128, 256, 512, 1024, 2048, 4096), (0, 1, 2)
LR = {"W_in": 0.0, "W_up": -0.5, "W_down": -1.0, "W_out": -1.0}       # the engine's lr exponents (rules.txt)


def forward(p, x):
    v = p["W_in"] @ x
    h = v / v.norm()
    a = torch.relu(p["W_up"] @ h)
    y = h + p["W_down"] @ a
    return h, a, y, p["W_out"] @ y


def grads(p, x, target):
    q = {k: t.clone().requires_grad_(True) for k, t in p.items()}
    loss = torch.nn.functional.cross_entropy(forward(q, x)[3][None], target[None])
    return dict(zip(q, torch.autograd.grad(loss, list(q.values()))))


def rms(t):
    return t.pow(2).mean().sqrt().item()


def run(n: int, seed: int, zero: bool) -> dict:
    gen = torch.Generator().manual_seed(1000 * seed + n)
    draw = lambda *shape: torch.randn(*shape, generator=gen, dtype=torch.float64)
    x, target = draw(IN), torch.tensor(0)
    p = {"W_in": draw(n, IN), "W_up": draw(n, n), "W_down": draw(n, n) * (0.0 if zero else n ** -0.5),
         "W_out": draw(K, n) / n}
    lr = {k: ETA * n ** e for k, e in LR.items()}
    h0, a0, y0, f0 = forward(p, x)
    g1 = grads(p, x, target)
    d1 = {k: -lr[k] * g / (g.abs() + EPS) for k, g in g1.items()}       # Adam's bias-corrected first step
    p1 = {k: p[k] + d1[k] for k in p}
    h1, a1, y1, f1 = forward(p1, x)
    only = lambda name: forward({**p, name: p1[name]}, x)[3] - f0
    out = {"delta": rms(f1 - f0) / ETA, "own": rms(d1["W_out"] @ y0) / ETA, "grown": rms(only("W_down")) / ETA,
           "stream": rms(only("W_in")) / ETA, "via_up": rms(only("W_up")) / ETA, "up_step1": rms(d1["W_up"])}
    g2 = grads(p1, x, target)["W_up"]
    m = (1 - B1) * (B1 * g1["W_up"] + g2) / (1 - B1 ** 2)
    s = (1 - B2) * (B2 * g1["W_up"] ** 2 + g2 ** 2) / (1 - B2 ** 2)
    out["up_own_step2"] = rms((-lr["W_up"] * m / (s.sqrt() + EPS)) @ h1) / ETA
    return out


def fit(widths, values) -> float:
    xs, ys = [math.log(w) for w in widths], [math.log(v) for v in values]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)


if __name__ == "__main__":
    torch.set_num_threads(4)
    data = {str(zero): {n: [run(n, seed, zero) for seed in SEEDS] for n in WIDTHS} for zero in (True, False)}
    json.dump(data, open(sys.argv[1], "w"), indent=1)
    for zero, rows in data.items():
        print(f"## zero_init={zero}")
        keys = list(rows[WIDTHS[0]][0])
        mean = {k: [sum(r[k] for r in rows[n]) / len(SEEDS) for n in WIDTHS] for k in keys}
        for i, n in enumerate(WIDTHS):
            want = predict.zero_init(n) if zero == "True" else predict.control()
            seeds = " ".join(f"{r['delta']:.4f}" for r in rows[n])
            print(n, f"delta {mean['delta'][i]:.4f} (seeds {seeds}) predicted {want:.4f} ratio {mean['delta'][i] / want:.3f} |",
                  " ".join(f"{k} {mean[k][i]:.4g}" for k in keys[1:]))
        print("slopes 64-4096:", " ".join(f"{k} {fit(WIDTHS, mean[k]):+.3f}" for k in keys if min(mean[k]) > 0))
        print("delta slope 64-1024:", f"{fit(WIDTHS[:5], mean['delta'][:5]):+.3f}")
