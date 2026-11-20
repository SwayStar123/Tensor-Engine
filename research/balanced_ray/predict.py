"""Pre-registered numeric predictions (no training): the equal-movement embedding multiplier per cell, probed in the
training dtype (float32, its norm eps) and, for the record, in P132's float64. Writes predictions.json.

    CORPUS_ROOT=<checkout of b984aea> python predict.py
"""
import json
import os

import torch

import run
import tiny

P132 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "p132_results")
CELLS = ("gdn_prose", "gdn_code", "kda_prose", "kda_code", "dense_prose", "dense_code")


def p132_D(cell):
    return json.load(open(os.path.join(P132, f"{cell}.summary.json")))["rays"]["uniform"]["D"]


def main():
    out = {"lambda": {"coherent": 51.1, "incoherent_floor": 8.0}}
    for cell in CELLS:
        arch, ds = cell.split("_")
        data = tiny.corpus(ds)
        D = p132_D(cell)
        row = {"D_p132": D}
        for name, dtype in (("float32", torch.float32), ("float64", torch.float64)):
            m, target, mv = run.equal_movement_multiplier(arch, data, D, dtype)
            row[name] = {"m_eq": m, "median_movement": target, "movement_at_D": mv}
        out[cell] = row
        print(cell, D, row["float32"]["m_eq"], row["float64"]["m_eq"], flush=True)
    json.dump(out, open("predictions.json", "w"), indent=1)


if __name__ == "__main__":
    main()
