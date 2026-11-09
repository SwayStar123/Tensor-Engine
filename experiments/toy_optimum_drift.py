"""The toy's optimum drift along width (task 96 Goal 2): `coupled_optimum`'s registered-design toy over arms, steps,
widths, lr grids and seeds (`run`), and the vertices, local slopes and weight-decay decomposition of the runs (`analyse`).

    python -m experiments.toy_optimum_drift run --arm engine --steps 200 --widths 32 64 128 --grid -6 -5.5 -5 --seeds 1 2 3
    python -m experiments.toy_optimum_drift run --arm engine --tag=-nowd --set '{"weight_decay": 0.0}' ...
    python -m experiments.toy_optimum_drift analyse [--root DIR]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments import coupled_optimum as co

OUT = Path(__file__).parents[1] / "results" / "toy_optimum_drift"
NO_WD = "engine-nowd"


def make(arm, steps, width, lr, seed, data, tag="", extra=None):
    """The registered-design toy config of one run; the engine arm is unclipped, the others clip at 1."""
    c = co.config("registered", width, lr, seed, 0, 0, data)
    tokens = steps * co.BATCH * co.SEQ
    c.update(arm=arm, tokens=tokens, reference={"batch_seqs": co.BATCH, "tokens": tokens},
             clip=None if arm == "engine" else 1.0, name=f"{arm}{tag}-T{steps}-d{width}-lr{lr:g}-s{seed}")
    c.update(extra or {})
    return c


def run(args):
    root = Path(args.root)
    data = co.write_data(root.parent / "data")
    os.environ["RELEASE_ROOT"] = str(root)
    (root.parent / "configs").mkdir(parents=True, exist_ok=True)
    jobs = []
    for width, lr, seed in product(args.widths, args.grid, args.seeds):
        c = make(args.arm, args.steps, width, lr, seed, data, args.tag, json.loads(args.set))
        if (root / "runs" / c["name"] / "final.json").exists():
            continue
        path = root.parent / "configs" / f"{c['name']}.json"
        path.write_text(json.dumps(c))
        jobs.append(((args.arm, args.steps, width, lr, seed), str(path)))
    jobs.sort(key=lambda job: -job[0][2])
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, (key, loss, sec) in enumerate(pool.imap_unordered(co.run_one, jobs)):
            print(key, loss, f"{sec:.1f}s", f"{i + 1}/{len(jobs)}", flush=True)


def load(root):
    """{(label, steps): {(width, log2 lr, seed): final val loss}} of the finished runs under ``root``/runs, where label
    is the run name before its `-T<steps>` (arm plus tag)."""
    data = defaultdict(dict)
    for directory in Path(root, "runs").iterdir():
        if not (directory / "final.json").exists():
            continue
        c = json.loads((directory / "config.json").read_text())
        loss = json.loads((directory / "final.json").read_text())["val_loss"]
        label, steps = c["name"].split("-T")[0], c["tokens"] // (co.BATCH * co.SEQ)
        data[label, steps][c["width"], c["log2_lr"], c["seed"]] = loss
    return data


def vertices(losses, widths, seeds):
    """{width: seed-mean-curve vertex or None (edge)} over the lrs every seed ran at that width."""
    out = {}
    for width in widths:
        grid = sorted({lr for w, lr, _ in losses if w == width and all((w, lr, s) in losses for s in seeds)})
        ys = [float(np.mean([losses[width, lr, s] for s in seeds])) for lr in grid]
        out[width] = co.vertex(grid, ys)[0] if len(grid) >= 3 else None
    return out


def slope(losses, widths, seeds):
    """Least-squares slope (octaves per doubling) of the seed-mean vertices over ``widths``; None for an edge vertex."""
    v = vertices(losses, widths, seeds)
    return None if None in v.values() else float(np.polyfit(np.log2(widths), list(v.values()), 1)[0])


def windows(widths):
    """The adjacent pairs, then the widths from each of 64 and 128 up (where three or more)."""
    return [list(p) for p in zip(widths, widths[1:])] + [[w for w in widths if w >= lo] for lo in (64, 128) if sum(w >= lo for w in widths) > 2]


def window_slopes(losses, ws, seeds):
    """(mean-curve slope, per-seed slopes) over the widths ``ws``."""
    return slope(losses, ws, seeds), [slope(losses, ws, [s]) for s in seeds]


def t_interval(values, level=0.95):
    """(mean, lo, hi) of ``values``' t interval over seeds; None if an entry is missing or there are under two."""
    if len(values) < 2 or None in values:
        return None
    m, se = np.mean(values), np.std(values, ddof=1) / np.sqrt(len(values))
    q = stats.t.ppf(0.5 + level / 2, len(values) - 1)
    return float(m), float(m - q * se), float(m + q * se)


def common_seeds(*runs):
    """The seeds every width of every ``runs`` (loss dicts) has."""
    return sorted(set.intersection(*(set(s for w, _, s in losses if w == width) for losses in runs
                                     for width in {w for w, _, _ in losses})))


def decomposition(losses, wd0, ws, seeds):
    """(engine slope, wd 0 slope, difference, per-seed difference interval) over ``ws`` on ``seeds``."""
    (a, per_a), (b, per_b) = window_slopes(losses, ws, seeds), window_slopes(wd0, ws, seeds)
    diffs = [None if x is None or y is None else x - y for x, y in zip(per_a, per_b)]
    return a, b, None if a is None or b is None else a - b, t_interval(diffs)


def fmt(x):
    return "edge" if x is None else f"{x:+.3f}"


def interval(t):
    return "n/a" if t is None else f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"


def analyse(args):
    data = load(args.root)
    for (label, steps), losses in sorted(data.items()):
        widths = sorted({w for w, _, _ in losses})
        seeds = common_seeds(losses)
        print(f"\n== {label} steps {steps}: seeds {seeds}")
        print("  vertices:", {w: None if v is None else round(v, 2) for w, v in vertices(losses, widths, seeds).items()})
        for ws in windows(widths):
            mean, per_seed = window_slopes(losses, ws, seeds)
            print(f"  widths {ws}: slope {fmt(mean)}, per-seed t {interval(t_interval(per_seed))}")
        wd0 = data.get((NO_WD, steps))
        if label == "engine" and wd0:
            both = common_seeds(losses, wd0)
            gap = {w: None if None in (a, b) else round(a - b, 2) for w, a, b in zip(
                widths, vertices(losses, widths, both).values(), vertices(wd0, widths, both).values())}
            print(f"  weight decay part (engine - wd 0), seeds {both}: vertex gap {gap}")
            for ws in windows(sorted({w for w, _, _ in wd0})):
                a, b, d, t = decomposition(losses, wd0, ws, both)
                print(f"  widths {ws}: engine {fmt(a)}, wd 0 {fmt(b)}, difference {fmt(d)}, per-seed t {interval(t)}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    for name in ("run", "analyse"):
        s = sub.add_parser(name)
        s.add_argument("--root", default=str(OUT / "root"))
    r = sub.choices["run"]
    r.add_argument("--arm", default="engine")
    r.add_argument("--steps", type=int, default=200)
    r.add_argument("--widths", type=int, nargs="+", required=True)
    r.add_argument("--grid", type=float, nargs="+", required=True)
    r.add_argument("--seeds", type=int, nargs="+", required=True)
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--set", default="{}", help="JSON config overrides")
    r.add_argument("--tag", default="", help="run-name suffix keeping an overridden arm apart (decomposition reads -nowd)")
    args = p.parse_args()
    {"run": run, "analyse": analyse}[args.mode](args)


if __name__ == "__main__":
    main()
