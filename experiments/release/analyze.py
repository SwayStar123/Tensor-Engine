"""Analyze release landscapes and pre-registered gates."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class ExperimentIdentity:
    stage: str
    arch: str
    arm: str
    width: int
    depth: int
    experts: int
    tokens: int
    batch: int
    gauge: str
    role_lr: str
    engine_hold_betas: bool
    transfer_source: str

    @classmethod
    def from_row(cls, row):
        return cls(
            row["stage"],
            row["arch"],
            row["arm"],
            row["width"],
            row["depth"],
            row.get("experts", 0),
            row["tokens"],
            row["batch_seqs"],
            row.get("gauge", "mup"),
            json.dumps(row.get("role_lr", {}), sort_keys=True),
            row.get("engine_hold_betas", False),
            row.get("transfer_source") or "",
        )


def measured_loss(row, field="val_loss"):
    value = row.get(field)
    return float(value) if value is not None and math.isfinite(value) else math.inf


def plot_landscapes(rows, output):
    """Write one compact landscape plot per architecture from completed rows."""
    import matplotlib.pyplot as plt

    output = Path(output)
    for arch in ("llama", "deepseek"):
        figure, axis = plt.subplots()
        found = False
        for arm in ("sp", "mup", "engine"):
            points = [
                (row["log2_lr"], row["val_loss"])
                for row in rows
                if row.get("arch") == arch
                and row.get("arm") == arm
                and "val_loss" in row
            ]
            if points:
                found = True
                points.sort()
                axis.plot(*zip(*points), marker="o", label=arm)
        axis.set(xlabel="log2 peak learning rate", ylabel="validation loss", title=arch)
        if found:
            axis.legend()
        figure.savefig(output / f"landscape-{arch}.png", dpi=120, bbox_inches="tight")
        plt.close(figure)


def parabola_optimum(xs, ys):
    i = min(range(len(ys)), key=lambda j: (ys[j], xs[j]))
    lo = max(0, i - 1)
    hi = min(len(xs), i + 2)
    if hi - lo < 3:
        return float(xs[i])
    a, b, _ = np.polyfit(np.asarray(xs[lo:hi]), np.asarray(ys[lo:hi]), 2)
    return float(-b / (2 * a)) if a > 0 else float(xs[i])


def drift_slope(sizes, optima):
    return float(np.polyfit(np.log2(sizes), optima, 1)[0])


def claim_verdict(engine, sp):
    em, sm = np.mean(engine), np.mean(sp)
    er = np.ptp(engine)
    sr = np.ptp(sp)
    gap = em - sm
    return {
        "gap": float(gap),
        "matches": bool(abs(gap) <= max(er, sr)),
        "engine_range": float(er),
        "sp_range": float(sr),
    }


def load_runs(root):
    result = []
    for p in (Path(root) / "runs").glob("*/final.json"):
        row = json.loads(p.read_text())
        row["path"] = p.parent
        result.append(row)
    return result


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--bench", action="store_true")
    p.add_argument("--reference-gpt2")
    p.add_argument("--data")
    a = p.parse_args(argv)
    rows = load_runs(a.root)
    out = Path(a.root) / "analysis" / a.variant
    out.mkdir(parents=True, exist_ok=True)
    curves = {}
    for r in rows:
        if "val_loss" in r:
            curves.setdefault(ExperimentIdentity.from_row(r), {}).setdefault(
                r["log2_lr"], []
            ).append(r["val_loss"])
    opt = []
    for key, points in curves.items():
        xs = sorted(points)
        ys = [
            float(
                np.mean([math.inf if value is None else value for value in points[x]])
            )
            for x in xs
        ]
        optimum = (
            math.nan
            if not all(math.isfinite(value) for value in ys)
            else parabola_optimum(xs, ys)
        )
        opt.append((*key.__dict__.values(), optimum))
    with (out / "optima.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*ExperimentIdentity.__dataclass_fields__, "log2_lr_optimum"])
        w.writerows(opt)
    t = {}
    for r in rows:
        if r.get("stage") == "T" and r.get("test_loss") is not None:
            t.setdefault(
                (r["arch"], r["arm"], r.get("engine_hold_betas", False)), []
            ).append(r["test_loss"])
    lines = ["# Transfer", ""]
    for key, values in sorted(t.items()):
        lines.append(
            f"- {key}: {np.mean(values):.6g} [{min(values):.6g}, {max(values):.6g}]"
        )
    (out / "transfer.md").write_text("\n".join(lines) + "\n")
    (out / "gates.md").write_text(
        "# Gates\n\nGate statuses are written by `collect.py`; absent inputs are MISSING.\n"
    )
    exploratory = [row for row in rows if row.get("stage") in ("X", "XT")]
    lines = ["# Exploratory cross-architecture constants", ""]
    if not exploratory:
        lines.append("No exploratory results are available.")
    else:
        for row in sorted(exploratory, key=lambda item: item["name"]):
            lines.append(
                f"- `{row['name']}`: test loss {measured_loss(row, 'test_loss'):.6g}"
            )
    (out / "exploratory.md").write_text("\n".join(lines) + "\n")
    if a.bench:
        with (out / "bench.csv").open("w", newline="") as f:
            csv.writer(f).writerow(
                ["arch", "width", "depth", "tokens_per_s_per_gpu", "mfu"]
            )
    print(f"analyzed {len(rows)} runs")


if __name__ == "__main__":
    main()
