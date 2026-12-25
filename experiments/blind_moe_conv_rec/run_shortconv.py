"""Blind check, shortconv (a K-tap causal depthwise convolution over positions): first-step constants.

x (B, T, in) iid N(0, 1) -> h = W_in x -> y_t[c] = sum_{j<K} w[c, j] h_{t-j}[c] -> relu -> head, mean cross-entropy
over the B T uses on uniform random targets. Per parameter: E||G||_F^2 (the SGD gain per unit lr), E||G||_1 (Adam's).

Closed form (independent of the engine), the infinite-width law: the logits vanish (head std ~ 1/n), so the loss
gradient is l_u = (1/V - e_target) / N per use, independent and mean zero across uses, and the channels decouple:

    head  E||G||^2 = n (V-1)/(V N^2) (1/2) s_c^2 s_i^2 d_in B sum_t min(K, t+1)
    taps  E||G||^2 = n s_o^2 (V-1)/(V N^2) (1/2) s_i^2 d_in B sum_{j<K} (T-j)
    W_in  E||G||^2 = n s_o^2 (V-1)/(V N^2) (1/2) s_c^2 d_in B sum_{j<K} (T-j)

(s_i, s_c, s_o the entry stds of W_in, the taps, the head; the relu's gate drops out of every second moment by the
sign symmetry w -> -w of the taps given h). E||G||_1 has no closed form (a sum over N uses of products with skewed
two-point loss gradients): it is the same law of ONE channel, evaluated by sampling that channel (`one_channel`), which
also re-derives the second moments. Finite width adds the logits' part (the target mean p - 1/V summed coherently
over the uses), O(N s_o^2 n / V) relative: the Monte Carlo runs three widths to show it vanish.

    python experiments/blind_moe_conv_rec/run_shortconv.py [--config main] [--seeds 2000] [--block 1] [--out results.json]
"""
from __future__ import annotations

import argparse
import json
import math

import torch
import torch.nn.functional as F

import cases_seq
from common import (engine_model, engine_numbers, engine_step, effective_weights, draw_weights, first_step_stats,
                    fmt, hashed_seeds, monte_carlo)
from tensor_engine import ADAM, SGD
from tensor_engine.validate import draw_inputs

WIDTHS = (2, 8, 32)          # ratios of the base width 32: n = 64, 256, 1024
# name -> (base sizes, batch, sequence). ``main``: the case. The controls move what the entries of G share across
# their uses: ``uses`` 16x the uses (a per-use kurtosis would average out), ``one_tap`` one tap per channel (a
# Gaussian gain shared by all its positions), ``many`` more taps, input dims and classes (the shared factors' own
# degrees of freedom grow)
CONFIGS = {"main": ({"in": 16, "d": 32, "out": 8, "taps": 3}, 4, 8),
           "uses": ({"in": 16, "d": 32, "out": 8, "taps": 3}, 16, 32),
           "one_tap": ({"in": 16, "d": 32, "out": 8, "taps": 1}, 16, 8),
           "many": ({"in": 64, "d": 32, "out": 32, "taps": 16}, 4, 32)}


def closed_form(numbers, sizes, batch, seq) -> dict[str, float]:
    n, v, k, d_in = sizes["d"], sizes["out"], sizes["taps"], sizes["in"]
    uses = batch * seq
    s_i, s_c, s_o = (numbers[name]["std"] for name in ("W_in", "conv", "head"))
    loss = (v - 1) / (v * uses ** 2)
    windows = sum(min(k, t + 1) for t in range(seq))
    shifts = sum(seq - j for j in range(k))
    return {"head": n * loss * 0.5 * s_c ** 2 * s_i ** 2 * d_in * batch * windows,
            "conv": n * s_o ** 2 * loss * 0.5 * s_i ** 2 * d_in * batch * shifts,
            "W_in": n * s_o ** 2 * loss * 0.5 * s_c ** 2 * d_in * batch * shifts}


def one_channel(numbers, sizes, batch, seq, draws: int, seed: int) -> dict[str, dict[str, float]]:
    """The infinite-width law of one channel c, sampled: {parameter: {f2, l1}} summed over the parameter's entries of
    that channel, times n. Per draw: a batch x and targets, the channel's W_in row, taps and head column z; the
    backward signal at use s is s_o (z[target_s] - mean z) / N."""
    n, v, k, d_in = sizes["d"], sizes["out"], sizes["taps"], sizes["in"]
    uses = batch * seq
    s_i, s_c, s_o = (numbers[name]["std"] for name in ("W_in", "conv", "head"))
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(draws, batch, seq, d_in, generator=gen)
    row = torch.randn(draws, 1, 1, d_in, generator=gen) * s_i
    taps = torch.randn(draws, k, generator=gen) * s_c
    z = torch.randn(draws, v, generator=gen)
    targets = torch.randint(0, v, (draws, batch, seq), generator=gen)
    h = (x * row).sum(-1)                                                        # (draws, B, T)
    shifted = torch.stack([F.pad(h, (j, 0))[..., :seq] for j in range(k)], -1)   # h_{t-j}
    y = (shifted * taps[:, None, None]).sum(-1)
    a, gate = torch.relu(y), (y > 0).double()
    loss = (1.0 / v - F.one_hot(targets, v).double()) / uses                     # (draws, B, T, V)
    head = torch.einsum("dbtv,dbt->dv", loss, a)
    signal = gate * s_o * (z.gather(1, targets.flatten(1)).view_as(h) - z.mean(1)[:, None, None]) * -1 / uses
    conv = torch.einsum("dbt,dbtj->dj", signal, shifted)
    back = sum(F.pad(signal * taps[:, j, None, None], (0, j))[..., j:] for j in range(k))   # dL/dh_t
    w_in = torch.einsum("dbt,dbti->di", back, x)
    return {name: {"f2": n * float(g.pow(2).sum(1).mean()), "l1": n * float(g.abs().sum(1).mean()),
                   "f2_se": n * float(g.pow(2).sum(1).std()) / math.sqrt(draws),
                   "l1_se": n * float(g.abs().sum(1).std()) / math.sqrt(draws)}
            for name, g in (("head", head), ("conv", conv), ("W_in", w_in))}


def run(seeds: int, block: int, config: str) -> list[dict]:
    base, batch, seq = CONFIGS[config]
    rows = []
    graph = cases_seq.shortconv_graph()
    for optimizer in (SGD, ADAM):
        for ratio in WIDTHS:
            model, _, _ = engine_model(graph, optimizer, base, {"width": float(ratio), "seq": 1.0})
            sizes = {name: model.shape.size(graph, name) for name in base}
            numbers = engine_numbers(model, optimizer)
            inputs = draw_inputs(model, batch, seq)
            with torch.no_grad():
                gap = float((model(None, inputs=inputs)[0][0]
                             - cases_seq.shortconv_forward(effective_weights(model), inputs["x"])).abs().max())
            assert gap < 1e-9, gap                 # the plain forward is the shipped model's
            engine = engine_step(model, optimizer, batch, seq)
            shapes = cases_seq.shortconv_shapes(sizes)

            def run_seed(seed):
                torch.manual_seed(seed)
                w = draw_weights(shapes, numbers)
                x = torch.randn(batch, seq, sizes["in"])
                targets = torch.randint(0, sizes["out"], (batch * seq,))
                return first_step_stats(
                    lambda w: F.cross_entropy(cases_seq.shortconv_forward(w, x).flatten(0, 1), targets), w, numbers)
            mc = monte_carlo(run_seed, hashed_seeds(seeds, 1000 * block + ratio))
            limit_f2 = closed_form(numbers, sizes, batch, seq)
            limit = one_channel(numbers, sizes, batch, seq, 400_000 if batch * seq <= 64 else 60_000, seed=block)
            for name in shapes:
                lr = numbers[name]["lr"]
                quantity, engine_value = ("f2", engine[name][1]) if optimizer is SGD else ("l1", engine[name][2])
                closed = limit_f2[name] if optimizer is SGD else limit[name]["l1"]
                rows.append({"config": config, "optimizer": optimizer.name, "n": sizes["d"], "param": name, "quantity": quantity,
                             "lr": lr, "closed": closed, "sampled_limit": limit[name][quantity],
                             "sampled_limit_se": limit[name][quantity + "_se"],
                             "mc": mc[name][quantity][0], "mc_se": mc[name][quantity][1], "engine": engine_value,
                             "engine_gain": engine[name][0], "mc_gain": lr * mc[name][quantity][0]})
                r = rows[-1]
                print(f"{r['optimizer']:5} n={r['n']:5} {name:5} E||G||_{'F^2' if quantity == 'f2' else '1  '} "
                      f"closed {fmt(r['closed'])} (1-channel {fmt(r['sampled_limit'], r['sampled_limit_se'])}) "
                      f"MC {fmt(r['mc'], r['mc_se'])} engine {fmt(r['engine'])} "
                      f"engine/MC {r['engine'] / r['mc']:.3f}±{r['engine'] / r['mc'] * r['mc_se'] / r['mc']:.3f} "
                      f"closed/MC {r['closed'] / r['mc']:.3f}", flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=2000)
    parser.add_argument("--block", type=int, default=1, help="the seed block (three before a claim)")
    parser.add_argument("--config", default="main", choices=sorted(CONFIGS))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    results = run(args.seeds, args.block, args.config)
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(results, handle, indent=1)
