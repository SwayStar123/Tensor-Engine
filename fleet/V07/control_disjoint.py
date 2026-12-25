"""F200-V07 control: two readouts on disjoint losses over a shared trunk, SGD, batch 1 (plain torch, float64).

The engine refuses a function-space reading over two loss inputs (`StepConstants.loss`), so this is not the shipped path.
J = rms_AB / sqrt(rms_A^2 + rms_B^2) over both losses' logits; quadrature predicts 1. ``shared``: the same J for the two
groups {trunk, readout 1} on loss 1 alone (one use: not disjoint).
"""
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

D_IN, V_OUT, SEEDS, ETA = 8, 8, 48, 1e-6


def run(n, seed):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)   # noqa: E731
    P = dict(W=r(n, D_IN) / math.sqrt(D_IN), A=r(V_OUT, n) / math.sqrt(n), B=r(V_OUT, n) / math.sqrt(n))
    for p in P.values():
        p.requires_grad_()
    x, ta, tb = r(1, D_IN), torch.randint(0, V_OUT, (1,), generator=g), torch.randint(0, V_OUT, (1,), generator=g)

    def f(q):
        h = torch.relu(x @ q["W"].T)
        return torch.cat([h @ q["A"].T, h @ q["B"].T], 1)
    y = f(P)
    (F.cross_entropy(y[:, :V_OUT], ta) + F.cross_entropy(y[:, V_OUT:], tb)).backward()

    def df(names, sl=slice(None)):
        with torch.no_grad():
            return ((f({k: p - ETA * p.grad * (k in names) for k, p in P.items()}) - y) / ETA)[:, sl].flatten().numpy()
    one = slice(0, V_OUT)
    return {k: float(np.mean(v ** 2)) for k, v in dict(
        A=df("A"), B=df("B"), AB=df("AB"), W1=df("W", one), A1=df("A", one), WA1=df("WA", one)).items()}


out = {}
for n in (64, 256, 1024):
    m = {k: np.mean([r[k] for r in runs]) for runs in [[run(n, s) for s in range(SEEDS)]] for k in runs[0]}
    out[n] = dict(J_disjoint=math.sqrt(m["AB"] / (m["A"] + m["B"])), J_shared=math.sqrt(m["WA1"] / (m["W1"] + m["A1"])),
                  S_shared=math.sqrt(m["WA1"]) / (math.sqrt(m["W1"]) + math.sqrt(m["A1"])))
    print(n, json.dumps(out[n]))
