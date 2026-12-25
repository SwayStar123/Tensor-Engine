"""Verdicts of PREREG.md from run.py's JSON: python fleet/V08/analyze.py OUT.json"""
import json
import math
import sys
from statistics import mean

READS, RUNS = ("fc1", "fc2", "head"), ("sign_T1", "sign_T64", "adam_T64")


def fan(widths, values):
    """h of the least-squares line values = a (1 + h / n) in 1/n."""
    xs = [1 / n for n in widths]
    mx, my = mean(xs), mean(values)
    slope = sum((x - mx) * (v - my) for x, v in zip(xs, values)) / sum((x - mx) ** 2 for x in xs)
    return slope / (my - slope * mx)


def ols(xs, ys):
    mx, my = mean(xs), mean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def spread(widths, logs, h):
    rho = [v + math.log2(1 + h / n) for n, v in zip(widths, logs)]
    centre = mean(rho)
    return max(abs(r - centre) for r in rho), math.sqrt(mean((r - centre) ** 2 for r in rho))


cells = json.load(open(sys.argv[1]))["cells"]
widths = sorted({c["n"] for c in cells})
seeds = sorted({c["seed"] for c in cells})
at = {(c["control"], c["seed"], c["n"]): c for c in cells}
p1, p2 = [], []
for control in (False, True):
    label = "control" if control else "main"
    print(f"\n## {label}")
    fans = {k: fan(widths, [mean(at[control, s, n]["action"][k] for s in seeds) for n in widths])
            for k in ("joint", *READS)}
    print("step-one action fans: " + ", ".join(f"{k} {h:.2f}" for k, h in fans.items()))
    print("A^2 joint by width: " + ", ".join(f"{mean(at[control, s, n]['action']['joint'] for s in seeds):.4g}" for n in widths))
    print("first-order decrease by width: " + ", ".join(f"{mean(at[control, s, n]['first_order'] for s in seeds):.4g}" for n in widths))
    differ = all(abs(fans["joint"] - fans[k]) >= 2 for k in ("fc2", "head"))
    print(f"P1a |h_J - h_l| >= 2 for fc2, head: {'PASS' if differ else 'FAIL'} "
          f"(differences {fans['joint'] - fans['fc2']:+.2f}, {fans['joint'] - fans['head']:+.2f}; ratios "
          f"{fans['joint'] / fans['fc2']:.2f}, {fans['joint'] / fans['head']:.2f})")
    if not control:
        p1.append(differ)
    for run in RUNS:
        got = {key: [[at[control, s, n]["runs"][run][key] for n in widths] for s in seeds]
               for key in ("break_even", "edge10", "edge100")}
        print(f"\n{label} {run}")
        for key, rows in got.items():
            print(f"  log2 {key} by width, per seed: " + " | ".join(
                " ".join("None" if v is None else f"{v:+.2f}" for v in row) for row in rows))
        if any(v is None for row in got["break_even"] for v in row):
            verdict = "UNDETERMINED (no break-even in the grid)"
            ok = False
        else:
            logs = [mean(row[i] for row in got["break_even"]) for i in range(len(widths))]
            worst, rms = spread(widths, logs, fans["joint"])
            others = {k: spread(widths, logs, h)[1] for k, h in (("none", 0.0), *((k, fans[k]) for k in READS))}
            moved = max(logs) - min(logs)
            fitted = fan(widths, [2.0 ** -v for v in logs])
            ok = worst <= 0.10 and all(rms < other for other in others.values())
            verdict = "NO POWER" if moved < 0.20 else "PASS" if ok else "FAIL"
            ok = ok and moved >= 0.20
            print(f"  break-even moves {moved:.2f} oct; under h_J max dev {worst:.3f}, rms {rms:.3f}; rms under "
                  + ", ".join(f"{k} {v:.3f}" for k, v in others.items())
                  + f"; descriptive: the fan the break-even itself fits is {fitted:.2f}, "
                    f"OLS slope {ols([math.log2(n) for n in widths], logs):+.3f}")
        print(f"  P1b: {verdict}")
        if not control:
            p1.append(ok)
        for key in ("edge10", "edge100"):
            rows = got[key]
            if any(v is None for row in rows for v in row):
                rises, text = False, "UNDETERMINED (edge beyond the grid)"
            else:
                logs = [mean(row[i] for row in rows) for i in range(len(widths))]
                slopes = [ols([math.log2(n) for n in widths], row) for row in rows]
                rises = all(b > a for a, b in zip(logs, logs[1:])) and all(s > 0 for s in slopes)
                text = (f"{'PASS' if rises else 'FAIL'} (seed-mean {' '.join(f'{v:+.2f}' for v in logs)}; seed slopes "
                        f"{' '.join(f'{s:+.3f}' for s in slopes)})")
            print(f"  P2 {key}{'' if key == 'edge10' else ' (descriptive)'}: {text}")
            if key == "edge10" and not control:
                p2.append(rises)
print(f"\nP1 (main cells): {'HOLDS' if all(p1) else 'FAILS'}; P2 (main cells): {'HOLDS' if all(p2) else 'FAILS'}")
