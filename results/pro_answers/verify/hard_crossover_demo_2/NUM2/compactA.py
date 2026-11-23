"""Compact task-A table: s_t / P_x for b2.w1 and head at the requested t; first t with P_x < 20 -> A/compact.md."""
import json, math, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
TS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 32, 64]
ORDER = ["base_s1", "base_s2", "lr-9", "lr-7", "B2", "B32", "w128", "w512", "w256hd16", "nowarm", "demowarm",
         "ctl_shuffle", "ctl_uniform"]
out = ["| run | input | " + " | ".join(f"t={t}" for t in TS) + " | first P_x<20 | first s>0.5 | Σlr·2⁸ at P_x<20 |",
       "|---|---|" + "---|" * (len(TS) + 3)]
for name in ORDER:
    r = json.load(open(f"A/{name}.json"))
    rows = {int(t): v["real"] for t, v in r["rows"].items()}
    for key in ("b2.w1", "head"):
        cells = [f"{rows[t][key]['s_share']:.3f}/{rows[t][key]['P_x']:.3g}" if t in rows else "–" for t in TS]
        first = next((t for t in sorted(rows) if rows[t][key]["P_x"] < 20), None)
        half = next((t for t in sorted(rows) if rows[t][key]["s_share"] > 0.5), None)
        cum = None if first is None else round(sum(r["schedule"][:first]) * 2 ** r["args"]["lr"] * 2 ** 8, 2)
        out.append(f"| {name} | {key} | " + " | ".join(cells) + f" | {first} | {half} | {cum} |")
open("A/compact.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
