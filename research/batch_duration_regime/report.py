"""Tables of REPORT.md: per point the optimum; per pre-registered pair the measured shift in the base c against the
engine's 0, and the premise checks R1 / R2 from the noise-scale probes (PREREGISTRATION.md §1, §3).

    python report.py > logs/report.txt
"""
import json
import math
import os

from sweep import PROBES, optimum

# (name, source, target, required log2 B_simple ratio under R2, lead forecast)
PAIRS = [("D1", "b16_s100_cw", "b16_s400_cw", 2, 0.6), ("D2", "b16_s400_cw", "b16_s1600_cw", 2, 0.60),
         ("D3", "b16_s1600_cw", "b16_s6400_cw", 2, 0.6), ("S1", "b4_s400_cw", "b16_s400_cw", 2, 0.7),
         ("S2", "b16_s400_cw", "b64_s400_cw", 2, 0.85), ("S3", "b64_s400_cw", "b256_s400_cw", 2, 0.3),
         ("T1", "b4_s6400_cw", "b16_s1600_cw", 0, 0.2), ("T2", "b16_s1600_cw", "b64_s400_cw", 0, 0.25),
         ("T3", "b64_s400_cw", "b256_s100_cw", 0, 0.5)]
for sched, fc in (("cn", (0.6, 0.85, 0.25)), ("kw", (0.3, 0.55, 0.25))):
    PAIRS += [(f"D2-{sched}", f"b16_s400_{sched}", f"b16_s1600_{sched}", 2, fc[0]),
              (f"S2-{sched}", f"b16_s400_{sched}", f"b64_s400_{sched}", 2, fc[1]),
              (f"T2-{sched}", f"b16_s1600_{sched}", f"b64_s400_{sched}", 0, fc[2])]
TAUS = (0.25, 0.5)


def probes():
    if not os.path.exists(PROBES):
        return {}
    return {r["arch"]: {p["frac"]: p for p in r["probes"]} for r in map(json.loads, open(PROBES))}


def batch(point):
    return int(point.split("_")[0][1:])


def main():
    pr = probes()
    opt = {}
    print("Points (engine arm, log2 c; seed-mean vertex ± SE of per-seed vertices):")
    for point in dict.fromkeys(p for _, a, b, _, _ in PAIRS for p in (a, b)):
        try:
            opt[point] = optimum(point)
        except ValueError:
            print(f"  {point:14s} no complete sweep")
            continue
        o = opt[point]
        ns = " ".join(f"tau{t:g}:{pr[point][t]['B_simple']:.0f}" for t in (0.0, 0.25, 0.5, 1.0)) if point in pr else ""
        print(f"  {point:14s} vertex {o['vertex']:6.2f} ± {o['se']:.2f} seeds [{' '.join(f'{v:.2f}' for v in o['per_seed'])}]"
              f" val {o['val']:.4f}  B_simple {ns}")
        print("      ", " ".join(f"{h:+.1f}:{v}" for h, v in o["curve"].items()))
    print("\nPairs (shift = target - source vertex in c; engine predicts 0; pass |shift| <= 0.5):")
    print(f"  {'pair':7s} {'shift':>14s} {'engine':>6s} {'forecast':>8s}  {'R1 B/Bs(1/2)':>12s} {'R2 log2 ratio (need)':>20s}")
    for name, a, b, need, fc in PAIRS:
        if a not in opt or b not in opt:
            print(f"  {name:7s} incomplete")
            continue
        shift = opt[b]["vertex"] - opt[a]["vertex"]
        se = math.hypot(opt[a]["se"], opt[b]["se"])
        mark = "pass" if abs(shift) <= 0.5 else "FAIL"
        r1 = r2 = "n/a"
        if a in pr:
            r1 = f"{batch(a) / pr[a][0.5]['B_simple']:.2f} {'ok' if batch(a) < pr[a][0.5]['B_simple'] else 'no'}"
        if a in pr and b in pr:
            ratio = sum(math.log2(pr[b][t]["B_simple"] / pr[a][t]["B_simple"]) for t in TAUS) / len(TAUS)
            r2 = f"{ratio:+.2f} ({need}) {'ok' if abs(ratio - need) <= 0.5 else 'no'}"
        print(f"  {name:7s} {shift:+6.2f} ± {se:.2f} {mark:4s} {0:>4d} {fc:+8.2f}  {r1:>12s} {r2:>20s}")


if __name__ == "__main__":
    main()
