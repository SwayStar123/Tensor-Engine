"""Item 8 extra: the same Llama-MoE traced with `experts` as a scaling axis ([4, 8] -> third build 16; granularity 1,
k=2 fixed, width [256,512], depth [1,2]); the rule's experts exponents (what N=8 vs 32 changes along the experts axis)."""
import os
from common import *

vocab, seq = int(os.environ.get("VOCAB", "256")), 128
builder = lambda width, depth, experts: VLlama(width, depth, vocab, seq, 64, True, "silu", False,
                                                {"experts": experts, "granularity": 1, "k": 2})
traced, d, r, sec = derive_rules(builder, vocab, seq, {"width": [256, 512], "depth": [1, 2], "experts": [4, 8]})
report_derivation("experts-axis MoE", traced, d, sec)
dump_rules("experts-axis MoE (mup)", r["mup"])
