"""b - (K - 1 - D)/K per replica (norm.weight rows), i.e. b0 plus the eps/psi^2 and K~_aa corrections."""
import glob, json, math, sys
for f in sorted(glob.glob(sys.argv[1])):
    rs = [json.loads(l) for l in open(f)]
    rs = [r for r in rs if "row" in r and "D" in r]
    if not rs:
        continue
    d = [r["row"][1] - (r["vocab"] - 1 - r["D"]) / r["vocab"] for r in rs]
    b = [r["row"][1] for r in rs]
    m = sum(d) / len(d)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1))
    print(f"{f}: R={len(d)} mean b {sum(b)/len(b):.6f}; b - (K-1-D)/K: mean {m:+.3e} +- {sd/len(d)**.5:.1e} (sd {sd:.2e}), "
          f"max |.| {max(map(abs, d)):.2e}; K={rs[0]['vocab']}")
