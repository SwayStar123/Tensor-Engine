"""Softmax (max -> keys_l1, constant 1) and attend (probs in keys_l1, values in RMS): attained / certified ratio at a
two-way near-tie of the scores (a shift of +d / -d between the tied keys), and attend moving mass between two keys
with opposite constant values; plus the executed init point under a small random perturbation."""
import json

import torch

from tensor_engine.model_zoo import models
from fleet.V22.common import check, make, ratio
from tests.lipschitz_harness import HEADS, KEY_AXIS

m = make(models.gpt(n_layers=1), {**HEADS, "d_model": 6, "d_ff": 6, "head_dim": 2})
model, cert, values = m
gen = torch.Generator().manual_seed(0)
rows = []
for op in model.graph.ops:
    if op.kind not in ("softmax", "attend"):
        continue
    c = check(m, op.output.name)
    print(op.kind, op.output.name, [tuple(x.shape) for x in c.x0], flush=True)
    out = {}
    if op.kind == "softmax":
        s0 = c.x0[0]
        for gap in (0.0, 1.0, 5.0):
            s = torch.full_like(s0, -30.0)
            s.select(KEY_AXIS, 0).fill_(gap)
            s.select(KEY_AXIS, 1).fill_(0.0)
            ds = torch.zeros_like(s)
            ds.select(KEY_AXIS, 0).fill_(1.0)
            ds.select(KEY_AXIS, 1).fill_(-1.0)
            causal = s0.isneginf()
            s, ds = s.masked_fill(causal, float("-inf")), ds.masked_fill(causal, 0.0)
            out[f"tie_gap={gap:g}"] = max(ratio(c, [s], [s + d * ds]) for d in (1e-6, 1e-3))
        u = torch.randn(s0.shape, generator=gen, dtype=s0.dtype).masked_fill(s0.isneginf(), 0.0)
        out["init"] = max(ratio(c, [s0], [s0 + d * u]) for d in (1e-6, 1e-3))
    else:
        p0, v0 = c.x0
        # every query splits its mass between keys 0 and 1 (key 0 is visible to all under a causal mask)
        p = torch.zeros_like(p0)
        p.select(KEY_AXIS, 0).fill_(0.5)
        p.select(KEY_AXIS, 1).fill_(0.5)
        p.select(1, 0).select(KEY_AXIS - 1, 0).fill_(1.0)    # query 0 sees only key 0
        p.select(1, 0).select(KEY_AXIS - 1, 1).fill_(0.0)
        dp = torch.zeros_like(p)
        dp.select(KEY_AXIS, 0).fill_(1.0)
        dp.select(KEY_AXIS, 1).fill_(-1.0)
        dp.select(1, 0).zero_()
        v = torch.ones_like(v0)
        v.select(1, 1).fill_(-1.0)                    # key 1's value is opposite to the rest
        out["opposite_values_dp"] = max(ratio(c, [p, v], [p + d * dp, v]) for d in (1e-6, 1e-3))
        dv = torch.ones_like(v0)                      # every value moved by the same constant: dout = dv
        out["common_dv"] = max(ratio(c, [p, v], [p, v + d * dv]) for d in (1e-6, 1e-3))
        dv1 = torch.zeros_like(v0)                    # one head's values only (the spread premise's worst case)
        dv1[..., 0, :] = 1.0
        out["one_head_dv"] = max(ratio(c, [p, v], [p, v + d * dv1]) for d in (1e-6, 1e-3))
        # head h of every query (from query 2 on) puts its mass on key h, whose value change sits in head h only:
        # dout has RMS sqrt(H) times every key's RMS (the spread premise's worst case, s = sqrt(H))
        heads = p0.shape[-1]
        pr, dvr = torch.zeros_like(p0), torch.zeros_like(v0)
        for h in range(heads):
            pr[:, heads - 1:, h, h] = 1.0
            dvr[:, h, h, :] = 1.0
        for q in range(heads - 1):
            pr[:, q, 0, :] = 1.0
        out["head_routed_dv"] = max(ratio(c, [pr, v], [pr, v + d * dvr]) for d in (1e-6, 1e-3))
        u = [torch.randn(x.shape, generator=gen, dtype=x.dtype) * (x != 0) for x in (p0, v0)]
        out["init"] = max(ratio(c, [p0, v0], [p0 + d * u[0], v0 + d * u[1]]) for d in (1e-6, 1e-3))
    out["ascent"] = c.worst(trials=6, steps=40)[0]
    rows.append(dict(kind=op.kind, op=op.output.name, **out))
    print(rows[-1], flush=True)
json.dump(rows, open("fleet/V22/attention.json", "w"), indent=1)
