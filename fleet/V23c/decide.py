"""Decide the attention disagreement: python decide.py <kind> <base_lr>. Prints slopes of the attention-block stats."""
import sys
from coordcheck import slopes
from rules import blind, engine
kind, lr = sys.argv[1], float(sys.argv[2])
KEYS = ("qkv.weight", "qkv.bias", "proj.weight", "LOGITS", "OUTPUT", "fc2.weight", "out.weight")
for label, rule, mup in [("blind+sdpa(1/sqrt d)", blind(kind), False), ("blind+mup(1/d)", blind(kind), True),
                         ("engine+sdpa(1/sqrt d)", engine(kind), False)]:
    s = slopes(kind, rule, lr, mup_attention=mup)
    print(kind, label, " ".join(f"{k}={s[k][0]:+.2f}{s[k][1]}" for k in KEYS), flush=True)
    print("  all:", " ".join(f"{k}={v[0]:+.2f}" for k, v in s.items()), flush=True)
