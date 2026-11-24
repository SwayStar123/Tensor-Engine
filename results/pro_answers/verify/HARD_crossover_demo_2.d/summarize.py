"""Tables of the report from out/*.json. Usage: summarize.py [probe_dir]  (probe_dir: cl-probe-demo-fans' out/)"""
import glob
import json
import sys

import numpy as np


def load(pattern):
    found = {}
    for path in sorted(glob.glob(pattern)):
        try:
            found[path] = json.load(open(path))
        except json.JSONDecodeError:
            print(f"  (unreadable: {path})")
    return found


def kind(name):
    if name == "out":
        return "head"
    block, leaf = name.split(".")[1], name.split(".")[-1]
    return ("b0." if block == "0" else "b1-3.") + leaf


def crossing(values, lam, level=0.5):
    for i in range(1, len(values)):
        if values[i] >= level:
            f = (level - values[i - 1]) / (values[i] - values[i - 1])
            return i - 1 + f, lam[i - 1] + f * (lam[i] - lam[i - 1])
    return None, None


print("== step-1 executed sign count, demo shape 256 x 1024, width 256 (fans.py) ==")
fans = load("out/fans_w256_demo_s*.json")
table = {}
for d in fans.values():
    for name, value in d["P_eff"].items():
        table.setdefault(kind(name), []).append(value)
for k in sorted(table):
    v = np.array(table[k])
    per_seed = v.reshape(len(fans), -1).mean(1) if len(v) % max(len(fans), 1) == 0 else v
    print(f"  {k:9s} per seed " + " / ".join(f"{x:5.1f}" for x in per_seed) + f"   mean {v.mean():5.1f}  h {np.pi * v.mean() / 2 - 1:5.1f}")

if len(sys.argv) > 1:
    print("== probe (cl-probe-demo-fans), in-batch P_eff at t = 0, mean (sd) over 3 seeds x widths 256/512/1024 ==")
    probe = load(sys.argv[1] + "/w*_s*.json")
    table = {}
    for d in probe.values():
        for name, value in d["inbatch"]["0"].items():
            table.setdefault(kind(name), []).append(value["P_eff_in_row"])
    for k in sorted(table):
        print(f"  {k:9s} {np.mean(table[k]):5.1f} ({np.std(table[k], ddof=1):.1f})")
    print("  first update t at which the median in-batch P_eff of blocks 1-3 and the head is below 12, and the head input's top eigen-share:")
    for path, d in probe.items():
        first = next(t for t in sorted(map(int, d["inbatch"])) if np.median(
            [v["P_eff_in_row"] for n, v in d["inbatch"][str(t)].items() if kind(n).startswith("b1-3") or n == "out"]) < 12)
        shares = {t: round(d["full"][t]["out"]["eig_top1"], 2) for t in ("2", "4", "8") if t in d["full"]}
        print(f"    {path.split('/')[-1]:16s} t = {first}   eig share {shares}")

print("== collapse on the shipped arm, 8 x 128 (collapse.py): head input's mean share s, step and Lambda at s = 1/2 ==")
rows = {}
for path, d in load("out/collapse_*.json").items():
    c, steps = d["config"], d["steps"]
    lam = np.concatenate([[0], np.cumsum([2.0 ** (c["log2_lr"] + 8) * s["sched"] for s in steps])])
    out = {}
    for label in ("head", "b2.w1"):
        out[label] = crossing([s[label]["mean_share"] for s in steps], lam)
    top = [s["head"]["eig_top"] for s in steps]
    late = {label: max(s[label]["mean_share"] for s in steps) for label in ("b0.wq", "b0.w1")}
    rows.setdefault((c["law"], c["log2_lr"], c["width"]), []).append((out, max(s["rate_max"] for s in steps), top, late, d))
for (law, lr, width), runs in sorted(rows.items()):
    fmt = lambda xs: " / ".join("  -  " if x is None else f"{x:5.2f}" for x in xs)
    print(f"  {law:7s} lr 2^{lr} width {width:4d}: head t {fmt([r[0]['head'][0] for r in runs])}  Lambda {fmt([r[0]['head'][1] for r in runs])}"
          f" | b2.w1 Lambda {fmt([r[0]['b2.w1'][1] for r in runs])} | max top eig share {fmt([max(r[2]) for r in runs])}"
          f" | b0.wq max s {fmt([r[3]['b0.wq'] for r in runs])} | rate max {max(r[1] for r in runs):.5f}")
any_run = next(iter(rows.values()), [None])[0]
if any_run:
    d = any_run[4]
    print("  lr x fan-in / base over the groups:", sorted(set(round(v, 3) for v in d["lr_times_fan_in_over_base"].values())),
          " betas:", d["betas"], " embedding lr / base:", d["tok_lr_over_base"])
    by_width = {}
    for (law, lr, width), runs in rows.items():
        by_width[width] = sorted(set(round(v, 3) for v in runs[0][4]["lr_times_fan_in_over_base"].values()))
    print("  per width:", by_width)

print("== joint logits row (joint_rows.py): cross-group share of the first-order row ==")
for path, d in load("out/joint_*.json").items():
    print(f"  w{d['width']:4d} s{d['seed']} {d['law']:7s}: Frobenius {d['sign_frobenius']['cross_share']:.3f} (x{d['sign_frobenius']['total_over_quadrature']:.2f}, "
          f"cos {d['sign_frobenius']['mean_pair_cosine']:+.3f})  Fisher {d['sign_fisher']['cross_share']:.3f} (x{d['sign_fisher']['total_over_quadrature']:.2f})"
          f" | random signs {d['random_frobenius']['cross_share']:+.3f} / {d['random_fisher']['cross_share']:+.3f}"
          f" | executed / first order " + ", ".join(f"{k}: {v:.2f}" for k, v in d["executed_over_first_order"].items())
          + f" | largest row {d['largest_rows'][0][0]} {d['largest_rows'][0][1]:.2f}")
