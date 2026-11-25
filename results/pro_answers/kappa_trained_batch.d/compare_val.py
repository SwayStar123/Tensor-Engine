"""Paired comparison engine (V/2, V, 2V rows and the engine's own 3-point limit (8 f(2V) - 6 f(V) + f(V/2)) / 3,
`KAPPA_PARTICLE_BIAS`) - recursion on the same batches, per role and batch size.

    python compare_val.py runs/val_*.json
"""
import json
import sys

import numpy as np


def main():
    rows = {}
    for f in sys.argv[1:]:
        v = json.load(open(f))
        if "wd0" in f:
            continue
        for g, key in (("out.weight", "out"), ("norm.weight", "norm")):
            e = v["engine"][g]
            for x in ("a", "b"):
                mine = np.array([m[f"{x}_{key}"] for m in v["mine"]])
                for i, width in enumerate(("V/2", "V", "2V")):
                    rows.setdefault((g, x, v["batch"], width), []).append(np.array(e[f"{x}_rep"][i]) - mine)
                rows.setdefault((g, x, v["batch"], "mine"), []).append(mine)
                v2, v1, v0 = (np.array(e[f"{x}_rep"][i]) for i in (2, 1, 0))
                rows.setdefault((g, x, v["batch"], "3-point"), []).append((8 * v2 - 6 * v1 + v0) / 3 - mine)
    for (g, x, b, w), d in sorted(rows.items()):
        d = np.concatenate(d)
        if w == "mine":
            print(f"{g} {x} B={b} mine mean {d.mean():.5g} (n {len(d)})")
        else:
            print(f"{g} {x} B={b} engine({w}) - mine: mean {d.mean():+.4g} se {d.std(ddof=1) / np.sqrt(len(d)):.2g} "
                  f"(n {len(d)})")


if __name__ == "__main__":
    main()
