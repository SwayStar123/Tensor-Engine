"""Summaries of the engine rows: mean +- se of a_h, b_h (columns 0, 1) per (variant, group, virtual, mode)."""
import glob, json, math, sys
pat = sys.argv[1] if len(sys.argv) > 1 else "c1_*.jsonl"
for f in sorted(glob.glob(pat)):
    rows = [json.loads(l) for l in open(f)]
    ok = [r for r in rows if "row" in r]
    ref = [r for r in rows if "refusal" in r]
    if not ok:
        print(f, "no rows;", len(ref), "refusals", ref[:1])
        continue
    out = [f.replace(".jsonl", ""), f"R={len(ok)}" + (f" refused={len(ref)}" if ref else "")]
    for j, name in ((0, "a"), (1, "b")):
        xs = [r["row"][j] for r in ok]
        m = sum(xs) / len(xs)
        sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1))
        out.append(f"{name} {m:+.4g} +- {sd / math.sqrt(len(xs)):.2g} (sd {sd:.3g})")
    zero = sum(1 for r in ok if r["row"][0] == 0 and r["row"][1] == 0)
    if zero:
        out.append(f"exact zeros {zero}")
    print("  ".join(out))
