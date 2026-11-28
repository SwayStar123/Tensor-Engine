"""Compare two kappa record directories: per test, outcome and every recorded return value, exactly."""
import glob, json, sys
def load(d):
    """Worker files only when xdist ran: the controller's main.jsonl repeats each report with no calls."""
    out = {}
    paths = glob.glob(f"{d}/gw*.jsonl") or glob.glob(f"{d}/main.jsonl")
    for p in paths:
        for line in open(p):
            r = json.loads(line); out[(r["test"], r["when"])] = r
    return out
a, b = load(sys.argv[1]), load(sys.argv[2])
calls = sum(len(r["calls"]) for r in a.values())
print(f"tests {len({k[0] for k in a})} vs {len({k[0] for k in b})}; recorded return values (base): {calls}")
diff = 0
for k in sorted(set(a) | set(b)):
    ra, rb = a.get(k), b.get(k)
    if ra is None or rb is None:
        print("MISSING", k, "base" if ra is None else "branch"); diff += 1; continue
    if ra["outcome"] != rb["outcome"]:
        print("OUTCOME", k, ra["outcome"], "->", rb["outcome"]); diff += 1
    if ra["calls"] != rb["calls"]:
        n = next((i for i, (x, y) in enumerate(zip(ra["calls"], rb["calls"])) if x != y), min(len(ra["calls"]), len(rb["calls"])))
        print("VALUES", k, f"{len(ra['calls'])} vs {len(rb['calls'])} calls; first difference at call {n}:",
              (ra["calls"][n][0] if n < len(ra["calls"]) else None)); diff += 1
print("IDENTICAL" if diff == 0 else f"{diff} differences")
