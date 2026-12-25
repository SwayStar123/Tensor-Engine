"""Blind check, first-step constants of the MoE and recurrence cases: E||G||_F^2 (SGD) and E||G||_1 (Adam) of the
stored-parameter gradient, closed form (infinite width) against a torch Monte Carlo and the engine.

    python experiments/blind_moe_conv_rec/run_gated_constants.py [--seeds 200] [--block 1] [--out table.json]

Closed forms (logits -> 0, so the loss gradient of use u is l_u = (1/V - e_target)/N, independent mean-zero across
uses, E|l_u|^2 = c = (V-1)/(V N^2); effective entry stds s_*; stored F2 = mult^2 x effective F2):

MoE, routing weights w_e (soft: softmax; top-k: s_e / sum of the selected), a_e = dw-path factor (soft: w_e; top-k:
s_e (1 - s_e) / sum of the selected), kappa = E sum_e w_e^2, q = E sum_e a_e^2 (1 - 2 w_e + sum w^2), over the gate
logits' law N(0, s_g^2 |h|^2) given x (sampled with |x|^2, one dimension per expert; the gate terms are quadratic in
|x|^2), |h|^2 = d s_in^2 |x|^2, |v|^2 = d s_D^2 ff s_U^2 |h|^2 / 2, each line averaged over x:
  head  B c kappa |v|^2                     down  B c kappa d s_o^2 ff s_U^2 |h|^2 / 2
  up    B c kappa ff s_D^2 d s_o^2 |h|^2 / 2    gate  B c q |v|^2 s_o^2 |h|^2
  W_in  B c |x|^2 (kappa d s_U^2 ff s_D^2 d s_o^2 / 2 + d s_g^2 q |v|^2 s_o^2)
Linear recurrence o_t = sum_{s<=t} (q_t . k_s) v_s, T3 = sum_{b,t} |h_t|^2 sum_{s,s'<=t} <h_s, h_s'>^2 with
<h_s, h_s'> = d s_in^2 <x_s, x_s'>, P = heads dk dv:
  head  c P (s_q s_k s_v)^2 T3      W_v / W_q / W_k  c P s_o^2 T3 x the other two of s_q^2, s_k^2, s_v^2
The erasing delta rule and the recurrence's W_in are Monte Carlo only."""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

import cases_moe
import cases_rec
from common import (draw_weights, engine_model, engine_numbers, engine_step, first_step_stats, fmt, hashed_seeds,
                    monte_carlo)
from tensor_engine import ADAM, SGD

WIDTHS = (1, 4, 16)
IN, OUT = 16, 8
MOE_BATCH, EXPERTS = 64, 4
REC_BATCH, REC_SEQ, REC_SCALE = 8, 6, 0.4


def routing_moments(kind: str, logit_var_per_x2: float, draws: int = 400_000) -> tuple[float, float]:
    """(E[kappa |x|^2], E[q |x|^4]) of the docstring, the gate logits N(0, ``logit_var_per_x2`` |x|^2) given x."""
    gen = torch.Generator().manual_seed(0)
    x2 = torch.randn(draws, IN, generator=gen).pow(2).sum(-1, keepdim=True)
    g = (logit_var_per_x2 * x2).sqrt() * torch.randn(draws, EXPERTS, generator=gen)
    if kind == "soft":
        w = a = torch.softmax(g, -1)
    else:
        s = torch.sigmoid(g)
        mask = torch.zeros_like(s).scatter(-1, s.topk(cases_moe.TOP, -1).indices, 1.0)
        total = (s * mask).sum(-1, keepdim=True)
        w, a = s * mask / total, s * (1 - s) * mask / total
    k = w.pow(2).sum(-1, keepdim=True)
    q = (a.pow(2) * (1 - 2 * w + k)).sum(-1, keepdim=True)
    return float((k * x2).mean()), float((q * x2.pow(2)).mean())


def moe_closed(kind: str, n: dict, sizes: dict) -> dict[str, float]:
    s = {name: n[name]["std"] ** 2 for name in n}
    d, ff, c = sizes["d"], sizes["ff"], (OUT - 1) / (OUT * MOE_BATCH ** 2)
    h = d * s["W_in"]                                                           # |h|^2 / |x|^2
    v = d * s["down"] * ff * s["up"] * h / 2                                    # |v|^2 / |x|^2
    kx, qxx = routing_moments(kind, s["gate"] * h)
    eff = {"head": kx * v, "down": kx * d * s["head"] * ff * s["up"] * h / 2,
           "up": kx * ff * s["down"] * d * s["head"] * h / 2, "gate": qxx * v * s["head"] * h,
           "W_in": kx * d * s["up"] * ff * s["down"] * d * s["head"] / 2 + d * s["gate"] * qxx * v * s["head"]}
    return {name: MOE_BATCH * c * value * n[name]["mult"] ** 2 for name, value in eff.items()}


def rec_closed(n: dict, sizes: dict, draws: int = 4000) -> dict[str, float]:
    s = {name: n[name]["std"] ** 2 for name in n}
    x = REC_SCALE * torch.randn(draws, REC_SEQ, IN, generator=torch.Generator().manual_seed(0))
    gram = sizes["d"] * s["W_in"] * x @ x.transpose(1, 2)
    partial = gram.pow(2).cumsum(1).cumsum(2).diagonal(dim1=1, dim2=2)          # sum_{s,s'<=t} <h_s,h_s'>^2
    t3 = REC_BATCH * float((gram.diagonal(dim1=1, dim2=2) * partial).sum(1).mean())
    c = (OUT - 1) / (OUT * (REC_BATCH * REC_SEQ) ** 2)
    common = c * sizes["heads"] * sizes["dk"] * sizes["dv"] * t3
    qkv = {"W_q": s["W_q"], "W_k": s["W_k"], "W_v": s["W_v"]}
    eff = {"head": s["W_q"] * s["W_k"] * s["W_v"]}
    for name in qkv:
        eff[name] = s["head"] * s["W_q"] * s["W_k"] * s["W_v"] / qkv[name]
    return {name: common * value * n[name]["mult"] ** 2 for name, value in eff.items()}


def cases():
    """(label, graph, base sizes, ratios of a width ratio, shapes, forward, input draw, closed form, batch, seq)."""
    moe_base = {"in": IN, "d": 64, "ff": 64, "out": OUT, "experts": EXPERTS}
    for kind in ("soft", "topk"):
        base = dict(moe_base, topk=cases_moe.TOP) if kind == "topk" else moe_base
        yield (f"moe_{kind}", cases_moe.moe_graph(kind, EXPERTS), base, lambda r: {"width": r, "experts": 1.0},
               cases_moe.moe_shapes, lambda w, x, kind=kind: cases_moe.moe_forward(w, x, kind)[0],
               lambda: torch.randn(MOE_BATCH, 1, IN), lambda n, sizes, kind=kind: moe_closed(kind, n, sizes),
               MOE_BATCH, 1)
    rec_base = {"in": IN, "d": 64, "heads": 2, "dk": 32, "dv": 32, "hv": 64, "out": OUT}
    for erase in (False, True):
        yield ("rec_delta" if erase else "rec_linear", cases_rec.recurrence_graph(erase), rec_base,
               (lambda r: {"width": r}) if erase else (lambda r: {"width": r, "seq": 1.0}),
               cases_rec.recurrence_shapes, lambda w, x, erase=erase: cases_rec.recurrence_forward(w, x, erase)[0],
               lambda: (1.0 if erase else REC_SCALE) * torch.randn(REC_BATCH, REC_SEQ, IN),
               (lambda n, sizes: {}) if erase else rec_closed, REC_BATCH, REC_SEQ)


def run(seeds: int, block: int) -> list[dict]:
    rows = []
    for label, graph, base, ratios, shapes_of, forward, draw, closed_of, batch, seq in cases():
        for ratio in WIDTHS:
            model, _, _ = engine_model(graph, SGD, base, ratios(float(ratio)))
            sizes = {name: model.shape.size(model.graph, name) for name in base}
            numbers = engine_numbers(model, SGD)
            engine = {opt.name: engine_step(engine_model(graph, opt, base, ratios(float(ratio)))[0], opt, batch, seq)
                      for opt in (SGD, ADAM)}
            shapes = shapes_of(sizes)

            def run_seed(seed):
                torch.manual_seed(seed)
                w = draw_weights(shapes, numbers)
                x = draw()
                targets = torch.randint(0, OUT, (batch * seq,))
                return first_step_stats(lambda w: F.cross_entropy(forward(w, x).flatten(0, -2), targets), w, numbers)
            mc = monte_carlo(run_seed, hashed_seeds(seeds, 1000 * block + ratio))
            closed = closed_of(numbers, sizes)
            for name in shapes:
                f2, f2_se = mc[name]["f2"]
                row = {"case": label, "n": sizes["d"], "param": name, "closed": closed.get(name), "mc": f2,
                       "mc_se": f2_se, "mc_l1": mc[name]["l1"][0], "mc_l1_se": mc[name]["l1"][1], "engine": engine}
                rows.append(row)
                ratio_text = "-" if row["closed"] is None else f"{row['closed'] / f2:.3f}±{row['closed'] / f2 ** 2 * f2_se:.3f}"
                print(f"{label:10} n={sizes['d']:5} {name:5} E||G||_F^2 closed "
                      f"{'-' if row['closed'] is None else fmt(row['closed'])} MC {fmt(f2, f2_se)} closed/MC {ratio_text}"
                      f" | E||G||_1 MC {fmt(*mc[name]['l1'])}", flush=True)
            for opt, text in engine.items():
                print(f"{label:10} n={sizes['d']:5} engine {opt}: {text}", flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=200)
    parser.add_argument("--block", type=int, default=1, help="the seed block (three before a claim)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    results = run(args.seeds, args.block)
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(results, handle, indent=1)
