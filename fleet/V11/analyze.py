"""F200-V11 analysis: the preregistered selections, clock transfers and verdict inputs (PREREG.md).

    python fleet/V11/analyze.py
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from warmup import CONDITIONS

HERE = Path(__file__).resolve().parent
TOLERANCE, MEASURABLE = 0.02, 0.01
ARMS = {"duration up": ("ref", "duration4"), "duration down": ("duration4", "ref"),
        "batch": ("duration4", "batch16"), "width": ("ref", "width8")}


def cells():
    roles = {lr: role for role, lr in json.loads((HERE / "roles.json").read_text()).items()}
    names = {(width, batch, steps): name for name, (width, batch, steps, _) in CONDITIONS.items()}
    table = defaultdict(dict)
    for line in open(HERE / "results" / "runs.jsonl"):
        r = json.loads(line)
        table[roles[r["lr"]], names[r["width"], r["batch"], r["steps"]], r["warmup"]][r["seed"]] = r["loss"]
    return {key: np.array([seeds[s] for s in (0, 1, 2)]) for key, seeds in table.items()}


def selected(losses, role, condition):
    """W_opt (profile) or W_min (stability) on the condition's grid."""
    grid = CONDITIONS[condition][3]
    means = {w: losses[role, condition, w].mean() for w in grid}
    best = min(means.values())
    if role == "profile":
        return min(grid, key=means.get)
    return min(w for w in grid if means[w] <= best + TOLERANCE)


def snap(w, grid):
    return min(grid, key=lambda g: abs(math.log(g / w)))


def main():
    losses = cells()
    print("seed-mean loss (sd) per warmup W")
    for role in ("profile", "stability"):
        for condition, (*_, grid) in CONDITIONS.items():
            row = "  ".join(f"{w}:{losses[role, condition, w].mean():.3f}({losses[role, condition, w].std(ddof=1):.3f})"
                            for w in grid)
            print(f"{role:9} {condition:9} sel W={selected(losses, role, condition):<4} {row}")
    print("\ntransfers: regret of each clock at the target, and paired clock differences (per seed)")
    for role in ("profile", "stability"):
        for arm, (source, target) in ARMS.items():
            w = selected(losses, role, source)
            t_ratio = CONDITIONS[target][2] / CONDITIONS[source][2]
            grid = CONDITIONS[target][3]
            clocks = {"steps": w, "fraction": w * t_ratio}
            if arm == "batch":
                clocks["slope"] = w * math.sqrt(CONDITIONS[target][1] / CONDITIONS[source][1])
            if arm == "width":
                clocks = {"unchanged": w}
            best = min(losses[role, target, g].mean() for g in grid)
            mapped = {clock: snap(value, grid) for clock, value in clocks.items()}
            direct = selected(losses, role, target)
            exponent = math.log(direct / w) / math.log(t_ratio) if t_ratio != 1 else float("nan")
            print(f"{role:9} {arm:13} source W={w:<4} target direct W={direct:<4} exponent={exponent:+.2f}  " + "  ".join(
                f"{clock}->W={g} regret={losses[role, target, g].mean() - best:+.3f}" for clock, g in mapped.items()))
            names = list(mapped)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    diff = losses[role, target, mapped[a]] - losses[role, target, mapped[b]]
                    measurable = abs(diff.mean()) > MEASURABLE and (np.all(diff > 0) or np.all(diff < 0))
                    print(f"{'':24}{a} - {b}: {np.round(diff, 3).tolist()} mean {diff.mean():+.3f} "
                          f"{'MEASURABLE' if measurable else 'not measurable'}")


if __name__ == "__main__":
    main()
