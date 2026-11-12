"""Item 8: Llama-MoE (FFN -> DeepSeek replica's MoE: sqrt-softplus router, top-k, SwiGLU routed experts + one shared
expert). (a) N=8 vs 32 at k=2, same expert width (granularity 1, experts N). (b) granularity g=1,2,4: N=8g, k=2g,
width ∝ 1/g. Each derived at its fixed N on width/depth axes; derive_for.unresolved reported."""
import sys
from common import *

import os
vocab, seq = int(os.environ.get("VOCAB", "256")), 128
cases = {"N8k2": dict(experts=8, granularity=1, k=2), "N32k2": dict(experts=32, granularity=1, k=2),
         "g1": dict(experts=8, granularity=1, k=2), "g2": dict(experts=8, granularity=2, k=2),
         "g4": dict(experts=8, granularity=4, k=2)}
rules = {}
for tag, moe in cases.items():
    if tag == "g1":
        rules[tag] = rules["N8k2"]; continue
    builder = lambda width, depth, moe=moe: VLlama(width, depth, vocab, seq, 64, True, "silu", False, moe)
    try:
        traced, d, r, sec = derive_rules(builder, vocab, seq, {"width": [256, 512], "depth": [1, 2]})
    except Exception:
        import traceback
        print(f"CRASH {tag}"); traceback.print_exc(); continue
    report_derivation(f"{tag} {moe}", traced, d, sec)
    dump_rules(tag, r["mup"])
    rules[tag] = r["mup"]
if "N8k2" in rules and "N32k2" in rules:
    diff_rules(rules["N8k2"], rules["N32k2"], "N=8,k=2", "N=32,k=2")
for g in ("g2", "g4"):
    if g in rules:
        diff_rules(rules["g1"], rules[g], "g=1 (N=8,k=2)", f"{g}")
