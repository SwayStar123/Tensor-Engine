"""Blind check, exponents: the engine's rules and per-tensor exponents against an independent torch Monte Carlo.

    python experiments/blind_moe_conv_rec/run_exponents.py CASE [--seeds 24] [--block 1] [--out table.json]

CASE: topk_experts, topk_width, soft_experts, soft_width (MoE, `cases_moe`); lin_width, delta_width (the linear
recurrence and the erasing delta rule, `cases_rec`); conv1d, conv2d_none, conv2d_avg, conv2d_max (`cases_conv`,
along width). Prints the rules table, then per optimizer the Monte Carlo slope of every quantity beside the engine's
exponent. The Monte Carlo runs its own plain-torch forward, checked equal to the shipped model once per size."""
from __future__ import annotations

import argparse
import json

import torch

import cases_conv
import cases_moe
import cases_rec
from common import engine_model
from exponents import Case, run, show
from tensor_engine import ADAM, SGD, derive_for, format_table, parameterize

RATIOS = (1, 2, 4, 8)


def sizes_of(model, names):
    return {name: model.shape.size(model.graph, name) for name in names}


def moe_case(kind: str, axis: str) -> tuple[Case, object]:
    """Experts axis: 512 tokens over 4 to 32 experts (32 or more tokens per expert, top 2); width axis: 4 experts."""
    width = 64 if axis == "experts" else 32
    base = {"in": 16, "d": width, "ff": width, "out": 8, "experts": 4}
    graph = cases_moe.moe_graph(kind, 4)
    if kind == "topk":
        base["topk"] = cases_moe.TOP
    batch = 512 if axis == "experts" else 64
    other = "width" if axis == "experts" else "experts"

    def build(optimizer, ratio):
        ratios = {axis: float(ratio), other: 1.0}
        return (*engine_model(graph, optimizer, base, ratios), ratios)
    return Case(build, lambda model: cases_moe.moe_shapes(sizes_of(model, base)),
                lambda w, x: cases_moe.moe_forward(w, x, kind), lambda model: torch.randn(batch, 1, base["in"]),
                axis, RATIOS, base["out"]), graph


def recurrence_case(erase: bool) -> tuple[Case, object]:
    """The input at RMS 0.4 (a data normalisation, no exponent reads it): the cubic read then leaves the logits
    below 1 at every size run, so the softmax is not saturated."""
    base = {"in": 16, "d": 32, "heads": 2, "dk": 16, "dv": 16, "hv": 32, "out": 8}
    graph = cases_rec.recurrence_graph(erase)
    scale = 1.0 if erase else 0.4

    def build(optimizer, ratio):
        ratios = {"width": float(ratio)} if erase else {"width": float(ratio), "seq": 1.0}
        return (*engine_model(graph, optimizer, base, ratios), ratios)
    return Case(build, lambda model: cases_rec.recurrence_shapes(sizes_of(model, base)),
                lambda w, x: cases_rec.recurrence_forward(w, x, erase),
                lambda model: scale * torch.randn(8, 6, base["in"]), "width", RATIOS, base["out"]), graph


def conv_case(kind: str) -> tuple[Case, object]:
    batch = 8
    traced, shape = cases_conv.traced(kind, batch)

    def build(optimizer, ratio):
        derivation = derive_for(traced.graph, optimizer)
        rules = parameterize(derivation, optimizer)
        width = 16 * ratio
        model = traced.engine_model({"width": width}, rules, derivation)
        return model, derivation, rules, {"width": width / traced.bases["width"]}
    return Case(build, lambda model: cases_conv.conv_shapes(kind, model.params["c1.weight__0"].shape[0]),
                lambda w, x: cases_conv.conv_forward(w, x, kind), lambda model: torch.randn(*shape), "width", RATIOS,
                cases_conv.OUT), traced.graph


CASES = {"topk_experts": lambda: moe_case("topk", "experts"), "topk_width": lambda: moe_case("topk", "width"),
         "soft_experts": lambda: moe_case("soft", "experts"), "soft_width": lambda: moe_case("soft", "width"),
         "lin_width": lambda: recurrence_case(False), "delta_width": lambda: recurrence_case(True),
         **{kind: (lambda kind=kind: conv_case(kind)) for kind in ("conv1d", "conv2d_none", "conv2d_avg", "conv2d_max")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=sorted(CASES))
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--block", type=int, default=1, help="the seed block (three before a claim)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    case, graph = CASES[args.case]()
    results = {}
    for optimizer in (SGD, ADAM):
        print(f"# {args.case} {optimizer.name} rules")
        print(format_table(parameterize(derive_for(graph, optimizer), optimizer)), flush=True)
        table = run(case, optimizer, args.seeds, args.block)
        show(f"{args.case} {optimizer.name}: slopes along {case.axis}, sizes x{case.ratios}", table)
        results[optimizer.name] = table
    if args.out:
        with open(args.out, "w") as handle:
            json.dump(results, handle, indent=1)
