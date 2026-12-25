"""Blind check, convolutions and pooling: first-step constants E||G||_F^2 (SGD's gain per unit lr).

Closed form (independent of the engine), the infinite-width law by a kernel recursion over the positions. Channels
are iid given the input, so every tensor is described by its position kernel (N x N, N = batch x positions), and
the head's logits vanish (std ~ 1/n), so the loss gradients l_b = (1/V - e_target) / B are independent and mean
zero across examples:

    conv           K_out = s^2 fan sum_j S_j K_in S_j^T        (S_j: tap j's zero-padded shift, fan = channels in)
    relu           A = arc-cosine kernel of K;   D = E[relu' relu'] = (pi - theta) / (2 pi)
    average pool   A_out = P A P^T                             (P: the 1/4 block mean)
    backward       Delta_in = s^2 fan_out sum_j S_j^T Delta_out S_j,  through relu: Delta * D,  through P: P^T Delta P
    weight         E||G||^2 = (out x in channels) sum_j sum(Delta_out * S_j A_in S_j^T)

with the loss seed Delta(mean) = s_o^2 (V-1)/(V B^2) on equal examples. The kernels are computed per input draw and
averaged over draws. Max pooling has no kernel closed form (the max of four correlated half-Gaussians): Monte Carlo
only. The engine refuses every first-step constant of these graphs (`engine` column: its refusal).

    python experiments/blind_moe_conv_rec/run_conv_constants.py [--seeds 300] [--block 1] [--out results.json]
"""
from __future__ import annotations

import argparse
import json
import math

import torch
import torch.nn.functional as F

import cases_conv
from common import draw_weights, engine_numbers, engine_step, first_step_stats, fmt, hashed_seeds, monte_carlo
from tensor_engine import SGD, derive_for, parameterize

BATCH = 8
WIDTHS = (64, 256, 1024)


def shifts(kind: str, side: int) -> list[torch.Tensor]:
    """The 0/1 matrices S_j (positions out x positions in) of a 3-tap (1d) or 3x3-tap (2d) zero-padded convolution
    over one example's positions."""
    if kind == "conv1d":
        return [torch.diag(torch.ones(side - abs(j)), j) for j in (-1, 0, 1)]
    index = torch.arange(side * side).view(side, side)
    out = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            s = torch.zeros(side * side, side * side)
            for y in range(side):
                for x in range(side):
                    if 0 <= y + dy < side and 0 <= x + dx < side:
                        s[index[y, x], index[y + dy, x + dx]] = 1.0
            out.append(s)
    return out


def pool_matrix(side: int) -> torch.Tensor:
    index = torch.arange(side * side).view(side, side)
    p = torch.zeros((side // 2) ** 2, side * side)
    for y in range(side):
        for x in range(side):
            p[(y // 2) * (side // 2) + x // 2, index[y, x]] = 0.25
    return p


def batched(m: torch.Tensor) -> torch.Tensor:
    """A per-example position map on the whole batch's positions (block diagonal)."""
    return torch.block_diag(*[m] * BATCH)


def relu_kernels(k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(E relu(y) relu(y'), E relu'(y) relu'(y')) of a zero-mean Gaussian pair of covariance ``k``."""
    sd = k.diagonal().clamp_min(1e-300).sqrt()
    cos = (k / torch.outer(sd, sd)).clamp(-1.0, 1.0)
    theta = torch.acos(cos)
    return (torch.outer(sd, sd) * (torch.sin(theta) + (math.pi - theta) * cos) / (2 * math.pi),
            (math.pi - theta) / (2 * math.pi))


def closed_form(kind: str, numbers, width: int, draws: int, seed: int) -> dict[str, float]:
    gen = torch.Generator().manual_seed(seed)
    side = cases_conv.SEQ if kind == "conv1d" else cases_conv.SIDE
    taps = [batched(s) for s in shifts(kind, side)]
    s1, s2, so = (numbers[name]["std"] for name in ("c1.weight", "c2.weight", "head.weight"))
    v = cases_conv.OUT
    pooled = kind == "conv2d_avg"
    pool = batched(pool_matrix(side)) if pooled else None
    taps2 = [batched(s) for s in shifts(kind, side // 2)] if pooled else taps
    positions = taps2[0].shape[0] // BATCH
    same = torch.block_diag(*[torch.ones(positions, positions)] * BATCH)       # pairs within one example
    seed_kernel = so ** 2 * (v - 1) / (v * BATCH ** 2) / positions ** 2 * same
    total = {"c1.weight": 0.0, "c2.weight": 0.0, "head.weight": 0.0}
    for _ in range(draws):
        shape = (BATCH, cases_conv.IN, side) if kind == "conv1d" else (BATCH, cases_conv.IN, side, side)
        x = torch.randn(*shape, generator=gen).flatten(2).transpose(1, 2).reshape(-1, cases_conv.IN)   # (N, in)
        gram = x @ x.T
        k1 = s1 ** 2 * sum(s @ gram @ s.T for s in taps)
        a1, d1 = relu_kernels(k1)
        a1_in = pool @ a1 @ pool.T if pooled else a1
        k2 = s2 ** 2 * width * sum(s @ a1_in @ s.T for s in taps2)
        a2, d2 = relu_kernels(k2)
        total["head.weight"] += width * (v - 1) / (v * BATCH ** 2) * float((a2 * same).sum()) / positions ** 2
        delta2 = seed_kernel * d2                                               # per channel, at the second conv
        total["c2.weight"] += width ** 2 * float(sum((delta2 * (s @ a1_in @ s.T)).sum() for s in taps2))
        back = s2 ** 2 * width * sum(s.T @ delta2 @ s for s in taps2)
        delta1 = (pool.T @ back @ pool if pooled else back) * d1
        total["c1.weight"] += width * float(sum((delta1 * (s @ gram @ s.T)).sum() for s in taps))
    return {name: value / draws for name, value in total.items()}


def run(seeds: int, block: int) -> list[dict]:
    rows = []
    for kind in ("conv1d", "conv2d_none", "conv2d_avg", "conv2d_max"):
        traced, shape = cases_conv.traced(kind, BATCH)
        derivation = derive_for(traced.graph, SGD)
        rules = parameterize(derivation, SGD)
        for width in WIDTHS if kind == "conv1d" else WIDTHS[:2] + (512,):
            model = traced.engine_model({"width": width}, rules, derivation)
            numbers = engine_numbers(model, SGD)
            engine = engine_step(model, SGD, BATCH, shape[2])
            shapes = cases_conv.conv_shapes(kind, width)

            def run_seed(seed):
                torch.manual_seed(seed)
                w = draw_weights(shapes, numbers)
                x = torch.randn(*shape)
                targets = torch.randint(0, cases_conv.OUT, (BATCH,))
                return first_step_stats(lambda w: F.cross_entropy(cases_conv.conv_forward(w, x, kind)[0], targets),
                                        w, numbers)
            mc = monte_carlo(run_seed, hashed_seeds(seeds, 1000 * block + width))
            closed = None if kind == "conv2d_max" else closed_form(kind, numbers, width, 40, seed=block)
            for name in shapes:
                rows.append({"case": kind, "n": width, "param": name, "closed": closed and closed[name],
                             "mc": mc[name]["f2"][0], "mc_se": mc[name]["f2"][1],
                             "mc_l1": mc[name]["l1"][0], "mc_l1_se": mc[name]["l1"][1],
                             "engine": engine if isinstance(engine, str) else engine[name][1]})
                r = rows[-1]
                ratio = "-" if closed is None else f"{r['closed'] / r['mc']:.3f}±{r['closed'] / r['mc'] ** 2 * r['mc_se']:.3f}"
                print(f"{kind:12} n={width:5} {name:12} E||G||_F^2 closed {'-' if closed is None else fmt(r['closed'])} "
                      f"MC {fmt(r['mc'], r['mc_se'])} closed/MC {ratio} | E||G||_1 MC {fmt(r['mc_l1'], r['mc_l1_se'])} "
                      f"| engine {r['engine'] if isinstance(r['engine'], str) else fmt(r['engine'])}", flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=300)
    parser.add_argument("--block", type=int, default=1, help="the seed block (three before a claim)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    results = run(args.seeds, args.block)
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(results, handle, indent=1)
