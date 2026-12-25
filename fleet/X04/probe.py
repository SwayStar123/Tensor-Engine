"""Follow-ups: which side of each coincidence the changed readings sit on."""
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from collide import gpt, mlp, table

PROBES = {
    "headgrow heads=1 lo=24": gpt(grow_head=1), "headgrow heads=1 lo=40": gpt(lo=40, grow_head=1),
    "headgrow heads=2": gpt(grow_head=2), "headgrow heads=3": gpt(grow_head=3),
    "mlp batch=6 d_in=7": mlp(batch=6), "mlp batch=7 d_in=7": mlp(batch=7), "mlp batch=8 d_in=7": mlp(batch=8),
    "mlp d_out=23": mlp(d_out=23), "mlp d_out=24": mlp(d_out=24), "mlp d_out=25": mlp(d_out=25),
    "mlp d_out=2": mlp(d_out=2),
}
base = {"headgrow": table(PROBES["headgrow heads=3"]), "mlp": table(mlp())}
for label in sys.argv[1:] or PROBES:
    got, ref = table(PROBES[label]), base[label.split()[0]]
    if "rules" not in got:
        print(label, got)
        continue
    rules = {n: {f: (ref["rules"][n][f], v) for f, v in r.items() if ref["rules"][n][f] != v}
             for n, r in got["rules"].items() if r != ref["rules"][n]}
    print(label, json.dumps(rules), "stated -", sorted(set(ref["stated"]) - set(got["stated"])),
          "+", sorted(set(got["stated"]) - set(ref["stated"])), flush=True)
