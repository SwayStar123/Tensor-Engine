"""F200-X09b task 1, exploratory (not preregistered, run after S1-S3 were read): the step-1 target read and its
channels at width 2048, B*T = 4096, bigram data, V up to 1024, where the embedding channel's share is no longer small.
Run: python fleet/X09b/readout_wide.py <seed> (writes out/readout_wide_seed<seed>.json)"""
import json
import sys

import torch

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from readout import readout_run  # noqa: E402

WIDTH, BT, VOCABS = 2048, 4096, (16, 64, 256, 1024)

if __name__ == "__main__":
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    results = {f"{vocab}|{init}": readout_run(WIDTH, vocab, BT, init, "bigram", seed, steps=(1,))
               for vocab in VOCABS for init in ("engine", "blind")}
    with open(__file__.rsplit("/", 1)[0] + f"/out/readout_wide_seed{seed}.json", "w") as f:
        json.dump(results, f)
