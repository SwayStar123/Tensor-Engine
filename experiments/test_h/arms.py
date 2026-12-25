"""Regret of each frozen predictor: loss at the predicted multipliers minus loss at the optimizer's own optimum.

    python -m experiments.test_h.arms --sweep DIR --predictions FILE --out DIR [--models lm,mlp]

Reads the measured optima (``DIR/cells.json`` of `sweep`) and the frozen ratios (`predict freeze`), runs every arm
of `PREDICTIONS.md` on seeds 100-107 at every horizon, and writes ``arms.json``: per (model, optimizer, horizon) the
arms' multipliers, per-seed losses, and regret against ``own`` paired by seed. ``stat_geo`` / ``stat_perm*`` (the
`geo` / `perm` controls on the `stat_gain` ratios) are not in the frozen list.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from experiments.test_h import common
from experiments.test_h.predict import PREDICTORS
from experiments.test_h.sweep import Runner

SEEDS = tuple(range(100, 108))


def arms(adam: dict, own: dict, ratios: dict) -> dict[str, dict]:
    out = {"own": own, "copy": dict(adam)}
    for name in PREDICTORS:
        out[name] = {c: adam[c] * ratios[c][name] for c in common.CLASSES}
    # the controls on `gain` are the frozen ones; those on `stat_gain` were added after the MLP's frozen arms were read
    for base, tag in (("gain", ""), ("stat_gain", "stat_")):
        r = [ratios[c][base] for c in common.CLASSES]
        geo = math.exp(sum(map(math.log, r)) / len(r))
        out[f"{tag}geo"] = {c: adam[c] * geo for c in common.CLASSES}
        for shift in (1, 2, 3):
            out[f"{tag}perm{shift}"] = {c: adam[c] * r[(i + shift) % len(r)] for i, c in enumerate(common.CLASSES)}
    return out


def stats(xs):
    n = len(xs)
    if not all(math.isfinite(x) for x in xs):
        return {"mean": math.inf, "sd": math.inf}
    m = sum(xs) / n
    return {"mean": m, "sd": math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="lm,mlp")
    ap.add_argument("--workers", type=int, default=15)
    args = ap.parse_args()
    cells = json.loads((Path(args.sweep) / "cells.json").read_text())
    frozen = json.loads(Path(args.predictions).read_text())["models"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = args.models.split(",")
    for m in models:
        for o in common.OPTIMIZERS:
            common.setup(m, o)
        common.eval_batch(m)
    runner, result = Runner(out, args.workers), {}
    for name, rec in cells.items():
        model, optimizer, steps = name.split("/")
        adam = cells.get(f"{model}/adam/{steps}")
        if model not in models or adam is None:
            continue
        table = ({"own": rec["optimum"]} if optimizer == "adam" else
                 arms(adam["optimum"], rec["optimum"], frozen[model]["ratios"][optimizer]))
        labels = list(table)
        losses = runner.losses(model, optimizer, [table[a] for a in labels], SEEDS, int(steps))
        own = losses[0]
        result[name] = {a: {"multipliers": table[a], "loss": stats(ls),
                            "regret": stats([x - y for x, y in zip(ls, own)]), "per_seed": ls}
                        for a, ls in zip(labels, losses)}
        (out / "arms.json").write_text(json.dumps(result))
        print(name, " ".join(f"{a} {r['regret']['mean']:+.4f}" for a, r in result[name].items()),
              f"| own sd {result[name]['own']['loss']['sd']:.4f}", flush=True)


if __name__ == "__main__":
    main()
