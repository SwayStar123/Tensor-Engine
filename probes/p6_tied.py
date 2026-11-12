"""Item 6: Llama untied vs tied embedding/head (head.weight = embed.weight, tied here, not in master), at the release
vocab 50304 and vocab 256. Width and depth traced (256/512, 1/2), as the release engine arm."""
import sys
from common import *

import os
for vocab in [int(v) for v in os.environ.get("VOCABS", "50304,256").split(",")]:
    results = {}
    for tie in (False, True):
        builder = lambda width, depth, tie=tie, vocab=vocab: VLlama(width, depth, vocab, 128, 64, True, "silu", tie)
        traced, d, rules, sec = derive_rules(builder, vocab, 128, {"width": [256, 512], "depth": [1, 2]})
        tag = f"vocab{vocab} {'tied' if tie else 'untied'}"
        report_derivation(tag, traced, d, sec)
        dump_rules(tag, rules["mup"])
        results[tie] = rules["mup"]
        print("    aliases:", getattr(traced, "aliases", None))
    diff_rules(results[False], results[True], f"vocab{vocab} untied", f"vocab{vocab} tied")
