"""Item 9: SiLU vs GELU vs ReLU in Llama's gated FFN (act(w1 z) * w3 z), MultiplierFree and unit gauge."""
from common import *

import os
vocab, seq = int(os.environ.get("VOCAB", "256")), 128
res = {}
for act in ("silu", "gelu", "relu"):
    builder = lambda width, depth, act=act: VLlama(width, depth, vocab, seq, 64, True, act)
    traced, d, r, sec = derive_rules(builder, vocab, seq, {"width": [256, 512], "depth": [1, 2]}, gauges=("mup", "unit"))
    report_derivation(act, traced, d, sec)
    for g in ("mup", "unit"):
        dump_rules(f"{act}/{g}", r[g])
    res[act] = r
for g in ("mup", "unit"):
    diff_rules(res["silu"][g], res["gelu"][g], f"silu[{g}]", f"gelu[{g}]")
    diff_rules(res["silu"][g], res["relu"][g], f"silu[{g}]", f"relu[{g}]")
