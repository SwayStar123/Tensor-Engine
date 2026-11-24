"""Executed step-1 sign count of every nn.Linear of the dense Engine arm. Usage: fans.py width batch seq seed micro [law]"""
import json
import sys
import time

import numpy as np
import torch

import common

width, batch, seq, seed, micro = (int(a) for a in sys.argv[1:6])
law = sys.argv[6] if len(sys.argv) > 6 else "real"
torch.set_default_dtype(torch.float64)
t0 = time.time()
model, groups, info, cfg = common.build(width, -8, seed, batch, 512, seq)
model.double()
x, y = common.windows(np.random.default_rng(1000 + seed), batch, seq, law)
moments = common.InputMoments(model)
loss = common.batch_gradient(model, x, y, micro)
moments.close()
out = {"loss": loss, "width": width, "batch": batch, "seq": seq, "seed": seed, "law": law, "P_eff": {}}
for name, mod in common.linears(model).items():
    out["P_eff"][name] = common.sign_count(torch.sign(mod.weight.grad), moments.c[name])
out["seconds"] = time.time() - t0
print(json.dumps(out))
