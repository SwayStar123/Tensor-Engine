"""Tables of the referee's runs (fans_*.json, trained_*.json, demo_steps_*.json) for HARD_crossover_demo.md."""
import glob
import json
import math
import sys
from collections import defaultdict

import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/ref/out"
KINDS = ("wq", "wk", "wv", "wo", "w1", "w3", "w2")


def kind_of(name):
    if name == "out":
        return "head"
    block = int(name.split(".")[1])
    return ("b0." if block == 0 else "b1-3.") + name.split(".")[-1]


def gmean(values):
    values = [v for v in values if math.isfinite(v) and v > 0]
    return math.exp(np.mean(np.log(values))) if values else math.inf


def h(p):
    return math.pi * p / 2 - 1


def fans():
    print("## step-1 fans at the demo shape (256 x 1024 positions), per kind: P_eff of the executed step (h)")
    runs, hybrids = defaultdict(dict), {}
    for path in sorted(glob.glob(f"{OUT}/fans_*.json")):
        data = json.load(open(path))
        a = data["args"]
        if a.get("variant", "dense") != "dense":
            hybrids[a["variant"]] = data
            continue
        runs[(a["law"], a["width"])][a["seed"]] = data
    order = ["b0." + k for k in KINDS] + ["b1-3." + k for k in KINDS] + ["head", "head target-weighted"]
    for (law, width), seeds in sorted(runs.items()):
        table = defaultdict(lambda: defaultdict(list))
        for seed, data in seeds.items():
            per = defaultdict(lambda: defaultdict(list))
            for name, entry in data["matrices"].items():
                kind = kind_of(name)
                per[kind]["executed"].append(entry["executed"]["step"])
                per[kind]["sign"].append(entry["sign"]["step"])
                per[kind]["rayleigh"].append(entry["sign"]["rayleigh"])
                per[kind]["centred"].append(entry["sign_centred"]["step"])
                per[kind]["top"].append(entry["top_share"])
                per[kind]["eps"].append(entry["eps_saturation"])
                if "action_executed" in entry:
                    per[kind]["action"].append(entry["action_executed"])
                if name == "out":
                    per["head target-weighted"]["executed"].append(entry["sign_target_weighted"]["step"])
                    per["head target-weighted"]["sign"].append(entry["sign_target_weighted"]["step"])
            for kind, columns in per.items():
                for column, values in columns.items():
                    table[kind][column].append(gmean(values))
        print(f"\n### law {law}, width {width}, seeds {sorted(seeds)} (losses {[round(d['loss'], 3) for d in seeds.values()]})")
        print("| kind | executed P_eff per seed | h | sign | rayleigh est. | centred inputs | top eigen-share | E[|g|/(|g|+eps)] | rms own-output change per base lr |")
        print("|---|---|---|---|---|---|---|---|---|")
        for kind in order:
            if kind not in table:
                continue
            t = table[kind]
            executed = t["executed"]
            cell = lambda c, f="%.1f": f % gmean(t[c]) if t.get(c) else "-"
            action = "%.4g" % math.sqrt(gmean(t["action"])) if t.get("action") else "-"
            print(f"| {kind} | {' / '.join('%.1f' % v for v in executed)} | {h(gmean(executed)):.0f} | {cell('sign')} | "
                  f"{cell('rayleigh')} | {cell('centred')} | {cell('top', '%.3f')} | {cell('eps', '%.4f')} | {action} |")
    for variant, data in sorted(hybrids.items()):
        print(f"\n### hybrid {variant}, real text, width {data['args']['width']}, seed {data['args']['seed']}: executed P_eff (h) per matrix name, range over its blocks")
        names = defaultdict(list)
        for name, entry in data["matrices"].items():
            block = int(name.split(".")[1]) if name != "out" else -1
            mixer = "attention block" if block == 3 else "delta blocks"
            names["head" if name == "out" else f"{mixer} {name.split('.')[-1]}"].append(entry["executed"]["step"])
        print("| matrix | P_eff | h |")
        print("|---|---|---|")
        for name, values in names.items():
            low, high = min(values), max(values)
            print(f"| {name} | {low:.1f}" + (f"-{high:.1f}" if len(values) > 1 else "") + f" | {h(low):.0f}" + (f"-{h(high):.0f}" if len(values) > 1 else "") + " |")
    return runs


def width_scan(runs):
    widths = sorted(w for (law, w) in runs if law == "real")
    if len(widths) < 2:
        return
    print("\n## executed first step across widths, real text, demo shape: rms own-output change per unit base lr, over width 256's")
    print("(seed-matched; law: sqrt((1 + h/n)/(1 + h/256)) with h from width 256's executed P_eff)")
    print("| kind | " + " | ".join(f"measured {w} | law {w}" for w in widths[1:]) + " | slope (oct/doubling, -drift under F) measured / law |")
    print("|---" * (2 * len(widths) - 1 + 1) + "|")
    for kind in ["b0." + k for k in KINDS] + ["b1-3." + k for k in KINDS] + ["head"]:
        cells, last = [], None
        for w in widths[1:]:
            common = sorted(set(runs[("real", 256)]) & set(runs[("real", w)]))
            common = [s for s in common if all("action_executed" in next(iter(runs[("real", x)][s]["matrices"].values())) for x in (256, w))]
            if not common:
                cells += ["-", "-"]
                continue
            ratios, laws = [], []
            for s in common:
                a = {x: gmean([e["action_executed"] for n, e in runs[("real", x)][s]["matrices"].items() if kind_of(n) == kind]) for x in (256, w)}
                p = gmean([e["executed"]["step"] for n, e in runs[("real", 256)][s]["matrices"].items() if kind_of(n) == kind])
                fan = {x: next(e["n"] for n, e in runs[("real", x)][s]["matrices"].items() if kind_of(n) == kind) for x in (256, w)}
                ratios.append(math.sqrt(a[w] / a[256]))
                laws.append(math.sqrt((1 + h(p) / fan[w]) / (1 + h(p) / fan[256])))
            cells += ["%.3f" % gmean(ratios), "%.3f" % gmean(laws)]
            last = (math.log2(gmean(ratios)) / math.log2(w / 256), math.log2(gmean(laws)) / math.log2(w / 256))
        print(f"| {kind} | " + " | ".join(cells) + (f" | {last[0]:+.3f} / {last[1]:+.3f} |" if last else " | - |"))


def trained():
    paths = sorted(glob.glob(f"{OUT}/trained_*.json"))
    for column, title in (("in", "in-batch sign P_eff, probe batch 32 x 128"), ("in_small", "in-batch sign P_eff, 8 x 128 (the training batch size)"),
                          ("in_c", "the same at 32 x 128 with the inputs' batch mean removed"), ("fresh", "fresh sign P_eff (other batch's inputs)"),
                          ("fresh_c", "fresh, inputs' mean removed"), ("px", "unweighted input count P_x"), ("px_c", "P_x, mean removed"),
                          ("pg", "population-gradient count P_G"), ("rho2", "rho^2 at 32 x 128"),
                          ("top", "top eigen-share of the input second moment"), ("top_c", "top eigen-share, mean removed"),
                          ("mean_share", "share of the input second moment in the batch mean")):
        print(f"\n## trained regime, CPU shape: {title}")
        for path in paths:
            data = json.load(open(path))
            steps = sorted(data["probes"], key=int)
            shown = [s for s in steps if int(s) in (0, 2, 8, 32, 128, 256)]
            print(f"\n{data['args']['law']} seed {data['args']['seed']} (probe loss " + ", ".join(f"{s}: {data['probes'][s]['loss']:.2f}" for s in shown) + ")")
            print("| kind | " + " | ".join(f"t={s}" for s in shown) + " |")
            print("|---" * (len(shown) + 1) + "|")
            kinds = defaultdict(lambda: defaultdict(list))
            for s in shown:
                for name, entry in data["probes"][s]["matrices"].items():
                    kinds[kind_of(name)][s].append(entry[column])
            for kind in ["b0." + k for k in KINDS] + ["b1-3." + k for k in KINDS] + ["head"]:
                fmt = "%.3f" if column in ("top", "top_c", "mean_share", "rho2") else "%.1f"
                agg = (lambda v: float(np.median(v))) if column in ("rho2", "pg") else gmean
                print(f"| {kind} | " + " | ".join(fmt % agg(kinds[kind][s]) for s in shown) + " |")
    print("\n## M2: population-gradient correlation across steps, <G_t^A, G_{t+d}^B> / sqrt(<G_t^A,G_t^B><G_{t+d}^A,G_{t+d}^B>), median over matrices [min, max]")
    for path in paths:
        data = json.load(open(path))
        cells = []
        for key, dots in sorted(data["grad_dots"].items(), key=lambda kv: [int(x) for x in kv[0].split("+")]):
            values = [d[0] / math.sqrt(d[1] * d[2]) for d in dots.values() if d[1] > 0 and d[2] > 0]
            cells.append(f"t={key}: {np.median(values):+.2f} [{min(values):+.2f}, {max(values):+.2f}] ({len(values)}/{len(dots)})")
        print(f"{data['args']['law']} seed {data['args']['seed']}: " + "; ".join(cells))


def demo_steps():
    for path in sorted(glob.glob(f"{OUT}/demo_steps_*.json")):
        data = json.load(open(path))
        steps = data["steps"]
        for column, title in (("in", "sign P_eff of the batch gradient"), ("executed", "P_eff of the executed Adam update (memory included)"),
                              ("in_c", "sign P_eff, inputs' batch mean removed"), ("executed_c", "executed, inputs' mean removed"),
                              ("top", "top eigen-share of the input second moment"), ("mean_share", "share of the second moment in the batch mean")):
            print(f"\n## demo shape, first {len(steps)} steps of the dense Engine arm at width {data['args']['width']}: {title}")
            print("| kind | " + " | ".join(f"t={r['step']}" for r in steps) + " |")
            print("|---" * (len(steps) + 1) + "|")
            for kind in ["b0." + k for k in KINDS] + ["b1-3." + k for k in KINDS] + ["head"]:
                fmt = "%.2f" if column in ("top", "mean_share") else "%.0f"
                print(f"| {kind} | " + " | ".join(fmt % gmean([e[column] for n, e in r["matrices"].items() if kind_of(n) == kind]) for r in steps) + " |")
        print("\nloss per step: " + ", ".join(f"{r['loss']:.3f}" for r in steps))


runs = fans()
width_scan(runs)
trained()
demo_steps()
