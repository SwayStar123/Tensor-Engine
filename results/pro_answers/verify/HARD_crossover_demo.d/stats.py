"""Focus 1, declared inputs: the token law recounted on a different shard (007_00003 of FineWeb-Edu sample-100BT; the
answer counted 000_00000), and the token-level step-1 estimands evaluated on real windows.

Power sums pi_k = sum p^k, target collisions b_k = sum_v p_v^k beta_v (beta_v = sum_y q(y|v)^2, unbiased), and from
them the ratio-of-expectations count at P positions (T1.4 with the declared target law, re-derived by the referee):
    1/P_eff = (P b_3 + pi_2 - b_2) / (P b_2 + 1 - b_1).
Exact estimand on sampled real batches (Gaussian readout rows, T1.2): 1/P_eff = mean_i sum_v c_v D_iv^2 / (P sum_v D_iv^2),
D_iv = sum_y N_vy w_iy (centred); `modulated`: D_iv times a token-determined factor silu'(a_iv) b_iv (w1's rows).
Controls: targets shuffled over the batch (collision only), uniform ids.
"""
import json
import math
import sys

import numpy as np
import scipy.sparse as sp

tokens = np.load(sys.argv[1], mmap_mode="r")
V = 50304
out = {}


def law(t):
    n = len(t) - 1
    p = np.bincount(t[:-1], minlength=V) / n
    key = t[:-1].astype(np.uint32) << 16 | t[1:].astype(np.uint32)
    pairs, counts = np.unique(key, return_counts=True)
    v = (pairs >> 16).astype(np.int64)
    c = np.bincount(t[:-1], minlength=V).astype(float)
    num = np.bincount(v, weights=counts * (counts - 1.0), minlength=V)
    beta = np.where(c >= 2, num / np.maximum(c * (c - 1), 1), 0.0)
    return {"tokens": n, "pi2": float((p ** 2).sum()), "pi3": float((p ** 3).sum()), "pi4": float((p ** 4).sum()),
            "entropy": float(-(p[p > 0] * np.log(p[p > 0])).sum()),
            "b1": float(p @ beta), "b2": float(p ** 2 @ beta), "b3": float(p ** 3 @ beta)}


def roe(s, P):
    return (P * s["b2"] + 1 - s["b1"]) / (P * s["b3"] + s["pi2"] - s["b2"])


half = len(tokens) // 2
for name, part in (("full", tokens[:]), ("first half", tokens[:half]), ("second half", tokens[half:])):
    s = law(np.asarray(part))
    s.update({"1/pi2": 1 / s["pi2"], "pi2/pi3": s["pi2"] / s["pi3"], "b2/b3": s["b2"] / s["b3"],
              "roe P_eff at 262144": roe(s, 262144), "roe P_eff at 1024": roe(s, 1024)})
    out[name] = s
    print(name, json.dumps({k: (round(v, 7) if isinstance(v, float) else v) for k, v in s.items()}), flush=True)


def silu_grad(a):
    sig = 1 / (1 + np.exp(-a))
    return sig * (1 + a * (1 - sig))


def exact(batch, seq, seed, rows=256, mode="real"):
    rng = np.random.default_rng(seed)
    offsets = rng.integers(0, len(tokens) - seq - 2, size=batch)
    w = np.stack([np.asarray(tokens[o:o + seq + 1], dtype=np.int64) for o in offsets])
    ids, targets = w[:, :-1].ravel(), w[:, 1:].ravel()
    if mode == "shuffled":
        targets = rng.permutation(targets)
    if mode == "uniform":
        ids, targets = rng.integers(0, V, size=ids.size), rng.integers(0, V, size=ids.size)
    P = ids.size
    present, inverse = np.unique(ids, return_inverse=True)
    seen, target_index = np.unique(targets, return_inverse=True)
    N = sp.csr_matrix((np.ones(P), (inverse, target_index)), shape=(len(present), len(seen)))
    c = np.asarray(N.sum(1)).ravel()
    readout = rng.standard_normal((len(seen), rows))
    D = N @ readout - np.outer(c, readout.mean(0) * len(seen) / V)     # centring by the uniform softmax (order 1/V)
    values = {}
    for kind, factor in (("gaussian", 1.0),
                         ("modulated", silu_grad(rng.standard_normal(D.shape) / math.sqrt(3))
                          * rng.standard_normal(D.shape) / math.sqrt(3))):
        energy = (D * factor) ** 2
        values[kind] = P / float((c @ energy / energy.sum(0)).mean())
    values["collision roe"] = P * P / float(c @ c)
    return values


for batch, seq in ((1, 1024), (4, 1024), (8, 1024), (16, 1024), (256, 1024), (8, 128)):
    for mode in ("real", "shuffled") + (("uniform",) if batch == 256 else ()):
        seeds = range(3 if batch == 256 else 12)
        draws = [exact(batch, seq, seed, mode=mode) for seed in seeds]
        summary = {k: (float(np.mean([d[k] for d in draws])), float(np.std([d[k] for d in draws], ddof=1) / math.sqrt(len(draws))))
                   for k in draws[0]}
        out[f"{mode} B{batch} S{seq}"] = summary
        print(f"{mode:9s} B {batch:3d} S {seq}: " + "  ".join(f"{k} {m:.1f} +- {e:.1f} (h {math.pi * m / 2 - 1:.0f})"
                                                              for k, (m, e) in summary.items()), flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
