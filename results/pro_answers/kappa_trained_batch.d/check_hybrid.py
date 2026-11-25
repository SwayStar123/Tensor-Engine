"""`gram.Recursion` (joint draw over all rows, held rows conditional) against the refereed hybrid_ld.proxy_gram (direct
T-token recursion) on one 4 x 32 batch of real text windows: 3 step rows + 1 held row, R replicates each.

    python check_hybrid.py gdn|kda R heads    -> logs/check_hybrid_<variant>.log
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/home/user/wt-hybrid/results/pro_answers/kappa_limit_direct_hybrid.d")
import hybrid_ld   # noqa: E402

from gram import Recursion, law_from_base   # noqa: E402


def main():
    variant, reps, heads = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    torch.set_num_threads(2)
    stream = np.load(HERE / "data" / "stream.npy")
    rng = np.random.default_rng(5)
    starts = rng.integers(0, len(stream) - 33, 4)
    ids = torch.from_numpy(stream[starts[:, None] + np.arange(32)].astype(np.int64))
    hybrid = json.loads((HERE / "law_hybrid.json").read_text())[variant]
    rec = Recursion(law_from_base(hybrid["base_init"], hybrid["mixers"]), heads)
    gen = torch.Generator().manual_seed(1)
    mine, ref = [], []
    for _ in range(reps):
        g, _ = rec(ids[:3], ids[3:], gen)
        mine.append(torch.cat((g["ss"].reshape(-1), g["hs"].reshape(-1), g["hh_diag"])))
        full = hybrid_ld.proxy_gram(variant, ids, heads, heads, gen)[0]
        ref.append(torch.cat((full[:96, :96].reshape(-1), full[96:, :96].reshape(-1), full.diagonal()[96:])))
    mine, ref = torch.stack(mine), torch.stack(ref)
    se = (mine.var(0) / reps + ref.var(0) / reps).sqrt()
    d = mine.mean(0) - ref.mean(0)
    off = torch.ones(96, 96, dtype=torch.bool).triu(1).reshape(-1)
    sel = {"ss off-diag": torch.cat((off, torch.zeros(96 * 32 + 32, dtype=torch.bool))),
           "hs": torch.cat((torch.zeros(96 * 96, dtype=torch.bool), torch.ones(96 * 32, dtype=torch.bool),
                            torch.zeros(32, dtype=torch.bool)))}
    print(f"{variant}: {reps} replicates x {heads} heads each side; ids share {int((ids[3][:, None] == ids[:3].reshape(-1)).sum())} held-step coincidences")
    for name, m in sel.items():
        z = (d[m] / se[m])
        print(f"  {name}: mean entry {ref.mean(0)[m].mean():.4f}, diff rms {d[m].pow(2).mean().sqrt():.2e}, mean diff "
              f"{d[m].mean():+.2e}, mean z^2 {z.pow(2).mean():.2f}, max |z| {z.abs().max():.2f} ({int(m.sum())} entries)")


if __name__ == "__main__":
    main()
