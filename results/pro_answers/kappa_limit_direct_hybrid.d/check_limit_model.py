"""Check (a): the engine's `LimitModel` init forward (r^0 coefficients at virtual width V, the law of
`graph_model(cfg).base_init`) against the limit recursion, on the same ids: the readout input's Gram over the stream
particles. The model objects come pickled from pickle_model.py (the trace's 5 GB peak in its own process).

    python check_limit_model.py model.pkl gdn|kda V B [seeds]
"""
import math
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloudpickle
import torch

from tensor_engine import ADAM
from tensor_engine.tp.program import LimitModel

import hybrid_ld as H

torch.set_num_threads(2)
path, variant, V, B = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
seeds = int(sys.argv[5]) if len(sys.argv) > 5 else 1
o = cloudpickle.load(open(path, "rb"))
P = 32
gen = torch.Generator().manual_seed(7)
ids = torch.randint(0, 50304, (B, P), generator=gen)
ids[0, 17] = ids[0, 9]
if B > 1:
    ids[1, 5] = ids[0, 5]
    ids[B - 1, 20] = ids[0, 3]


def mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


grams = []
for seed in range(seeds):
    t = time.time()
    lim = LimitModel(o["graph"], o["derivation"], o["rules"], ADAM, o["base"], o["base_depth"], o["ratios"],
                     base_lr=1.0, base_eps=o["eps"], betas=o["betas"], virtual=V, seed=seed, base_init=o["base_init"])
    out = next(op for op in lim.graph.ops if op.param is not None and op.param.name == "out.weight")
    key = lim._key(out.inputs[0], lim._final_layer(out.output), None)
    print(f"V={V} seed {seed}: built {time.time() - t:.0f}s, maxrss {mb():.0f} MB", flush=True)
    lim.tape.recording = False          # a forward only (`tp.kappa._Line`)
    t = time.time()
    node = lim.forward(ids, keep={key})[key]
    x = node.value.coef(0)
    print(f"  forward {time.time() - t:.0f}s, axes {node.axes}, shape {tuple(x.shape)}, maxrss {mb():.0f} MB", flush=True)
    x = x.reshape(B * P, -1)
    grams.append(x @ x.T / x.shape[1])
    del lim, node, x
g = torch.stack(grams)
torch.save({"ids": ids, "grams": g}, Path(__file__).resolve().parent / "logs" / f"limit_model_{variant}_V{V}_B{B}.pt")
mask = torch.ones(B * P, B * P, dtype=torch.bool).triu(1)
print(f"V={V}: diag mean {g.diagonal(dim1=1, dim2=2).mean():.5f}, off-diagonal mean {g[:, mask].mean():.5f}")
