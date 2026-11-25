"""Bring batches to the corrected b_perp factor (K - 1)/K (D-free): from the engine's (K - 1 - D)/K (D from the batch's
json) or from the interim (K - 2)/K (perp_fixed = 1); real-text
batches also get their coincidence counts (`run_batch.coincidences`), from their windows re-drawn by seed.

    python fix_old.py runs/text/batch_300.npz runs/text/batch_301.npz runs/h256/batch_2*.npz
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from run_batch import HERE, coincidences

K, ROWS, POS = 50304, 256, 32


def main():
    stream = None
    for f in map(Path, sys.argv[1:]):
        z = dict(np.load(f))
        fixed = int(z.get("perp_fixed", 0))
        if fixed == 2:
            continue
        if fixed == 1:
            z["b_perp"] = z["b_perp"] * (K - 1) / (K - 2)
            z["perp_fixed"] = np.array(2)
            np.savez(f, **z)
            print(f, "(K-2) -> (K-1)")
            continue
        d = json.loads(f.with_suffix(".json").read_text())["out"]["D"]
        z["b_perp"] = z["b_perp"] * (K - 1) / (K - 1 - d)
        z["perp_fixed"] = np.array(2)
        if f.parent.name == "text":
            if stream is None:
                stream = torch.from_numpy(np.load(HERE / "data" / "stream.npy").astype(np.int64))
            gen = torch.Generator().manual_seed(int(f.stem.split("_")[1]))
            starts = torch.randint(0, len(stream) - POS - 1, (2 * ROWS,), generator=gen)
            win = torch.stack([stream[s:s + POS + 1] for s in starts.tolist()])
            c = coincidences(win[:ROWS, :-1], win[:ROWS, 1:], win[ROWS:, :-1], win[ROWS:, 1:], K)
            assert np.array_equal(c.pop("n_in").numpy(), z["count"])
            z.update({k: v.numpy() for k, v in c.items()})
        np.savez(f, **z)
        print(f, "fixed")


if __name__ == "__main__":
    main()
