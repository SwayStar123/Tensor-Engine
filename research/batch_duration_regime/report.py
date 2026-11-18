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


SEED2 = os.path.join(os.path.dirname(PROBES), "probe_seed2.jsonl")   # post hoc: a second probe seed


def probes(path=PROBES):
    if not os.path.exists(path):
        return {}
    return {r["arch"]: {p["frac"]: p for p in r["probes"]} for r in map(json.loads, open(path))}


def r2(pr, a, b):
    """log2 B_simple(target) / B_simple(source), averaged over TAUS, or None."""
    if a not in pr or b not in pr:
        return None
    return sum(math.log2(pr[b][t]["B_simple"] / pr[a][t]["B_simple"]) for t in TAUS) / len(TAUS)


def engine_log2_lr(point):
    """log2 of the engine's lr factor at the point (lr x (B/D)^1/2 against b16 s400): its actual-lr shift is c's
    plus this."""
    b, s, _ = point.split("_")
    return 0.5 * (math.log2(int(b[1:]) / 16) - math.log2(int(b[1:]) * int(s[1:]) / 6400))


def batch(point):
    return int(point.split("_")[0][1:])


def main():
    pr, pr2 = probes(), probes(SEED2)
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
    post = []
    for name, a, b, need, fc in PAIRS:
        if a not in opt or b not in opt:
            print(f"  {name:7s} incomplete")
            continue
        shift = opt[b]["vertex"] - opt[a]["vertex"]
        se = math.hypot(opt[a]["se"], opt[b]["se"])
        mark = "pass" if abs(shift) <= 0.5 else "FAIL"
        r1 = r2s = "n/a"
        if a in pr:
            r1 = f"{batch(a) / pr[a][0.5]['B_simple']:.2f} {'ok' if batch(a) < pr[a][0.5]['B_simple'] else 'no'}"
        ratio = r2(pr, a, b)
        if ratio is not None:
            r2s = f"{ratio:+.2f} ({need}) {'ok' if abs(ratio - need) <= 0.5 else 'no'}"
        print(f"  {name:7s} {shift:+6.2f} ± {se:.2f} {mark:4s} {0:>4d} {fc:+8.2f}  {r1:>12s} {r2s:>20s}")
        actual = shift + engine_log2_lr(b) - engine_log2_lr(a)
        ratio2 = r2(pr2, a, b)
        both = None if ratio2 is None else (ratio + ratio2) / 2
        tgt = f"{batch(b) / pr[b][0.5]['B_simple']:.2f}" if b in pr else "n/a"
        post.append(f"  {name:7s} actual-lr shift {actual:+6.2f} (engine {engine_log2_lr(b) - engine_log2_lr(a):+.0f})  "
                    f"target B/Bs(1/2) {tgt:>5s}  R2 seed 2 {'n/a' if ratio2 is None else f'{ratio2:+.2f}':>5s}  "
                    f"mean {'n/a' if both is None else f'{both:+.2f}':>5s}"
                    f"{'' if both is None else (' ok' if abs(both - need) <= 0.5 else ' no')}")
    print("\nPost hoc: the actual-lr shift, the target end of R1, and R2 with a second probe seed:")
    print("\n".join(post))
    print("\nPost hoc: D / B_simple(1/2) in sequences (the iso-horizon family holds it fixed), seeds 1 | 2:")
    for point in opt:
        seqs = batch(point) * int(point.split("_")[1][1:])
        cells = [f"{seqs / q[point][0.5]['B_simple']:.0f}" if point in q else "-" for q in (pr, pr2)]
        print(f"  {point:14s} D {seqs:6d}  {' | '.join(cells)}")


if __name__ == "__main__":
    main()
