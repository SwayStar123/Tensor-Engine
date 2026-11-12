"""Item 7: Llama with QK-norm vs without."""
from common import *

import os
vocab, seq = int(os.environ.get("VOCAB", "256")), 128
results = {}
for qk in (True, False):
    builder = lambda width, depth, qk=qk: VLlama(width, depth, vocab, seq, 64, qk)
    traced, d, rules, sec = derive_rules(builder, vocab, seq, {"width": [256, 512], "depth": [1, 2]})
    tag = f"qk_norm={qk}"
    report_derivation(tag, traced, d, sec)
    dump_rules(tag, rules["mup"])
    results[qk] = rules["mup"]
diff_rules(results[True], results[False], "qk_norm=True", "qk_norm=False")
