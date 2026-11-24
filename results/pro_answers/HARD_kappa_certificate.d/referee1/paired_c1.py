"""Paired (same seed: same limit draws, same step row; held row differs at one position) differences coinc - disjoint."""
import glob, json, math, sys
for f in sorted(glob.glob("c1_*_disjoint.jsonl")):
    g = f.replace("_disjoint", "_coinc")
    try:
        d = {r["seed"]: r for r in map(json.loads, open(f)) if "row" in r}
        c = {r["seed"]: r for r in map(json.loads, open(g)) if "row" in r}
    except FileNotFoundError:
        continue
    seeds = sorted(set(d) & set(c))
    if len(seeds) < 3:
        continue
    out = [f.replace("_disjoint.jsonl", ""), f"pairs={len(seeds)}"]
    for j, name in ((0, "a"), (1, "b")):
        xs = [c[s]["row"][j] - d[s]["row"][j] for s in seeds]
        m = sum(xs) / len(xs)
        sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
        out.append(f"d{name} {m:+.4g} +- {sd / math.sqrt(len(xs)):.2g} (sd {sd:.3g})")
    print("  ".join(out))
