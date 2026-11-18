"""Hypothesis 2 (c*_g = D r_g, r_g = 1/kappa_g) against the uniform lr, the engine's per-group rules at one shared base
lr, and the free reference (the best 3-seed configuration of all: coordinate sweep and every family's best); regrets
paired by seed. Markdown to stdout, numbers to logs/h2_summary.json."""
import json
import math
from collections import defaultdict

import numpy as np

import qrisk

ARCHS = ("dense", "gdn", "kda")
FAMILIES = {"uniform": "logs/sweep_{}.jsonl", "kappa": "logs/h2_kappa_{}.jsonl", "engine": "logs/h2_engine_{}.jsonl"}


def load(path):
    try:
        return [json.loads(line) for line in open(path)]
    except FileNotFoundError:
        return []


def curve(runs):
    """{lr: {seed: excess}} for runs without class factors."""
    by = defaultdict(dict)
    for r in runs:
        if not r.get("mults"):
            by[r["lr"]][r["seed"]] = r["excess"]
    return dict(sorted(by.items()))


def stats(vals):
    v = np.array(vals)
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else math.nan


def paired(a: dict, b: dict):
    """Mean and SE of a - b over common seeds."""
    seeds = sorted(set(a) & set(b))
    return stats([a[s] - b[s] for s in seeds]) if seeds else (math.nan, math.nan)


def best(cur):
    full = {lr: v for lr, v in cur.items() if len(v) == 3}
    lr = min(full, key=lambda k: np.mean(list(full[k].values())))
    lrs = np.array(sorted(full))
    c = qrisk.argmin_c(lrs, np.array([np.mean(list(full[k].values())) for k in lrs]))[0]
    return lr, c


def main():
    out = {}
    curves = {f: {a: curve(load(p.format(a))) for a in ARCHS} for f, p in FAMILIES.items()}
    coord = {a: [r for r in load(f"logs/h2_coord_{a}.jsonl")] for a in ARCHS}
    print("| arch | family | best grid lr / D | parabola optimum | best loss (mean +- SE) |")
    print("|---|---|---|---|---|")
    for a in ARCHS:
        for f in FAMILIES:
            if not curves[f][a]:
                continue
            lr, c = best(curves[f][a])
            m, se = stats(list(curves[f][a][lr].values()))
            out[f"{a}/{f}"] = dict(lr=lr, c=c, loss=m, se=se)
            print(f"| {a} | {f} | {lr:.4g} | {c:.4g} | {m:.4f} +- {se:.4f} |")
    refs = {}
    print("\n| arch | free reference (best of all configurations) | loss | regret of best D (paired) | uniform | engine |")
    print("|---|---|---|---|---|---|")
    for a in ARCHS:
        free = defaultdict(dict)
        for r in coord[a]:
            free[json.dumps(r["mults"], sort_keys=True)][r["seed"]] = r["excess"]
        cand = {k: v for k, v in free.items() if len(v) == 3}
        k_lr = {f: best(curves[f][a])[0] for f in FAMILIES if curves[f][a]}
        for f, lr in k_lr.items():
            cand[f"{f} at {lr:.4g}"] = curves[f][a][lr]
        if not cand:
            continue
        key = min(cand, key=lambda k: np.mean(list(cand[k].values())))
        ref = refs[a] = cand[key]
        regrets = {f: paired(curves[f][a][lr], ref) for f, lr in k_lr.items()}
        out[f"{a}/free"] = dict(mults=key, loss=stats(list(ref.values())), regrets=regrets)
        print(f"| {a} | {key} | {np.mean(list(ref.values())):.4f} | "
              + " | ".join(f"{regrets[f][0]:+.4f} +- {regrets[f][1]:.4f}" for f in ("kappa", "uniform", "engine")
                           if f in regrets) + " |")
    print("\n| family | hybrid | transferred value (dense best grid point) | regret vs own best (paired) | "
          "vs free reference (paired) | own best octaves away |")
    print("|---|---|---|---|---|---|")
    for f in FAMILIES:
        if not curves[f]["dense"]:
            continue
        lr_d, c_d = best(curves[f]["dense"])
        for a in ("gdn", "kda"):
            if not curves[f][a] or lr_d not in curves[f][a]:
                continue
            lr_h, c_h = best(curves[f][a])
            reg = paired(curves[f][a][lr_d], curves[f][a][lr_h])
            reg_free = paired(curves[f][a][lr_d], refs[a]) if a in refs else (math.nan, math.nan)
            octv = math.log2(c_h / c_d)
            out[f"transfer/{f}/{a}"] = dict(value=lr_d, regret=reg, regret_free=reg_free, octaves=octv)
            print(f"| {f} | {a} | {lr_d:.4g} | {reg[0]:+.4f} +- {reg[1]:.4f} | "
                  f"{reg_free[0]:+.4f} +- {reg_free[1]:.4f} | {octv:+.2f} |")
    with open("logs/h2_summary.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
