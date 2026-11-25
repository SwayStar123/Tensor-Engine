"""The single-coincidence kernel library: per pattern (held position a', step position t sharing one id, every other id
distinct) the limit's final tangent Gram blocks Pi^HS (held x step) and Pi^SS (step x step), limit_tok.recursion at
the proxy's dense Llama (depth 4, head dim 64, 4 query heads per KV head, nn.Linear's law N(0, 1/(3 fan_in)),
embedding N(0, 1)). With uniform tokens these patterns are every coincidence of B = 1 (but the ~1% with a repeat) and
of B = 256 (a coincident id in one step row): strata.py assembles a, b from them.

    patterns.py S seed i0 i1    -> patterns/p_<a'>_<t>.pt for the stratified list's entries i0..i1-1
"""
import os
import sys
import time

import torch

sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d")
import limit_tok as L  # noqa: E402

HERE = "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d/patterns"
P = 32


def pattern_list(per_row: int = 2, seed: int = 7) -> list[tuple[int, int]]:
    """Stratified over the held position a' (each of the 32, ``per_row`` step positions t uniform without replacement)."""
    g = torch.Generator().manual_seed(seed)
    return [(a, int(t)) for a in range(P) for t in torch.randperm(P, generator=g)[:per_row]]


def kernels(a: int, t: int, samples: int, seed: int):
    ids = torch.cat([torch.arange(P), 1000 + torch.arange(P)])
    ids[P + a] = t
    final = L.recursion(ids, ids == t, [slice(0, P), slice(P, 2 * P)], L.Arch(), samples,
                        torch.Generator().manual_seed(seed))
    tangent = final[2 * P:, 2 * P:]
    return {"hs": tangent[P:, :P].clone(), "ss": tangent[:P, :P].clone(), "a": a, "t": t, "samples": samples,
            "seed": seed}


if __name__ == "__main__":
    S, seed, i0, i1 = map(int, sys.argv[1:5])
    os.makedirs(HERE, exist_ok=True)
    for a, t in pattern_list()[i0:i1]:
        path = f"{HERE}/p_{a}_{t}_{S}_{seed}.pt"
        if os.path.exists(path):
            continue
        t0 = time.time()
        torch.save(kernels(a, t, S, seed), path)
        print(a, t, round(time.time() - t0, 1), flush=True)
