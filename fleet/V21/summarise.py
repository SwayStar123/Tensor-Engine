"""Counts per class of the coincidence check's outputs. usage: python fleet/V21/summarise.py OUTDIR
hard move: a bounded permuted order, a permuted desiderata tuple or an unboxed rival criterion gives another value;
soft move: only through an unbounded permuted order's ray or a rival criterion boxed below (no rival optimum on P)."""
import collections
import glob
import json
import sys

CLASSES = ("criterion-free", "upstream-first", "order-dependent")


def hard(label):
    return ":unbounded" not in label and ":boxed" not in label


total = collections.Counter()
print("graph | calls (skipped) | class: n / hard-moved / soft-only-moved")
for path in sorted(glob.glob(sys.argv[1] + "/*.json")):
    data = json.load(open(path))
    count = collections.Counter()
    skipped = sum("vars" not in call and call.get("n", 1) > 0 for call in data["calls"])
    runs = collections.Counter()
    for call in data["calls"]:
        for label in call.get("runs", ()):
            kind = label.split(":", 1)
            runs[("order" if kind[0].startswith(("perm", "reverse")) else kind[0].rstrip("01"))
                 + (":" + kind[1] if len(kind) > 1 else ":ok")] += 1
        for name, var in call.get("vars", {}).items():
            moved = var["moved"]
            state = "hard" if any(map(hard, moved)) else "soft" if moved else "still"
            count[var["class"], state] += 1
            if var["class"] != "order-dependent" and var["traded_against"]:
                count[var["class"], "traded"] += 1
            if var["class"] == "criterion-free" and not var["traded_against"]:
                count["refined", state] += 1
            if var["class"] == "criterion-free" and state == "hard":
                print(f"  KILL {data['graph']} [{call['axis']}] {name} = {var['value']} "
                      f"(max {var['unconditional_max']}, traded_against={var['traded_against']}): "
                      f"{[m for m in moved if hard(m)]}")
    total.update(count)
    cells = [f"{c}: {sum(count[c, s] for s in ('hard', 'soft', 'still'))} / {count[c, 'hard']} / {count[c, 'soft']}"
             for c in CLASSES]
    print(f"{data['graph']} | {len(data['calls'])} ({skipped}) | " + " | ".join(cells))
    print(f"    runs: {dict(runs)}")
print("TOTAL | " + " | ".join(
    f"{c}: {sum(total[c, s] for s in ('hard', 'soft', 'still'))} / {total[c, 'hard']} / {total[c, 'soft']}"
    f" (still {total[c, 'still']}, traded-against {total[c, 'traded']})" for c in CLASSES))
print("criterion-free and not traded against by a later stage's dual: "
      f"{sum(total['refined', s] for s in ('hard', 'soft', 'still'))} / {total['refined', 'hard']} / {total['refined', 'soft']}")
