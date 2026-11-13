"""Derive one MoE-granularity variant and report: python -m experiments.moe_variants.probe <variant> [--rules]."""
import argparse
import json
import sys
import time
import traceback

import torch

from experiments.moe_variants.model import MoE
from tensor_engine import ADAM, derive_for
from tensor_engine.frontend import trace

VOCAB, SEQ, HEAD = 64, 32, 8
VARIANTS = {   # name: (norm, expert, shared, depth_traced)
    "A_sigmoid_swiglu_depth": ("sigmoid", "swiglu", False, True),     # task 131's
    "B_softmax_swiglu_depth": ("softmax", "swiglu", False, True),
    "C_none_swiglu_depth": ("none", "swiglu", False, True),
    "D_sigmoid_swiglu_shared_depth": ("sigmoid", "swiglu", True, True),
    "E_none_swiglu_shared_depth": ("none", "swiglu", True, True),
    "F_sigmoid_gelu_depth": ("sigmoid", "gelu", False, True),
    "G_sigmoid_swiglu_nodepth": ("sigmoid", "swiglu", False, False),
    "H_softmax_swiglu_nodepth": ("softmax", "swiglu", False, False),
    "I_none_swiglu_nodepth": ("none", "swiglu", False, False),
    "J_sigmoid_swiglu_shared_nodepth": ("sigmoid", "swiglu", True, False),
    "K_none_swiglu_shared_nodepth": ("none", "swiglu", True, False),
    "L_sigmoid_gelu_nodepth": ("sigmoid", "gelu", False, False),
}


def build(name):
    norm, expert, shared, depth_traced = VARIANTS[name]
    axes = {"width": [32, 64], "granularity": [1, 2]}
    if depth_traced:
        axes["depth"] = [1, 2]
    builder = ((lambda width, depth, granularity: MoE(width, depth, VOCAB, SEQ, HEAD, granularity, norm, expert, shared))
               if depth_traced else
               (lambda width, granularity: MoE(width, 1, VOCAB, SEQ, HEAD, granularity, norm, expert, shared)))
    traced = trace(builder, lambda m: (torch.randint(0, VOCAB, (8, SEQ)),), None, {"idx": "BT"}, axes=axes,
                   scale_bases={"batch": 4, "tokens": 256})
    return traced.graph


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    args = ap.parse_args()
    out = {"variant": args.variant}
    start = time.time()
    try:
        graph = build(args.variant)
        out["trace_s"] = round(time.time() - start, 1)
        d = derive_for(graph, ADAM)
        out.update(derives=True, unresolved=[str(u)[:300] for u in d.unresolved],
                   issues=[str(i)[:300] for i in getattr(d, "issues", [])],
                   capped_shares=str(getattr(d, "capped_shares", None))[:300])
    except BaseException as e:
        out.update(derives=False, exc_type=type(e).__name__, exc=str(e)[:600], tb=traceback.format_exc()[-1500:])
    out["wall_s"] = round(time.time() - start, 1)
    print(json.dumps(out))
