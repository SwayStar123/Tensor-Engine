"""Check (b) for the whole proxy: the readout input's Gram N(K_8) of the limit recursion (R independent replicates: the
se carries the Monte Carlo error propagated through the layers) against the real llama.py blocks at widths 1024, 2048,
4096 under the same law, on B x 32 ids with planted coincidences.

    python check_proxy.py gdn|kda B limit [replicates heads]     # writes logs/proxy_limit_<variant>_B<B>.pt
    python check_proxy.py gdn|kda B <width> [seeds [exact]]    # exact: the embedding Gram conditioned on its limit
"""
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

import finite
import hybrid_ld as H

torch.set_num_threads(2)
variant, B, what = sys.argv[1], int(sys.argv[2]), sys.argv[3]
saved = Path(__file__).resolve().parent / "logs" / f"proxy_limit_{variant}_B{B}.pt"
P = 32
gen = torch.Generator().manual_seed(7)
ids = torch.randint(0, 50304, (B, P), generator=gen)
ids[0, 17] = ids[0, 9]                  # a within-sequence repeat
if B > 1:
    ids[1, 5] = ids[0, 5]               # cross-sequence coincidences
    ids[B - 1, 20] = ids[0, 3]
print(f"{variant} B={B}: {len(torch.unique(ids))} distinct ids of {ids.numel()}")
if what == "limit":
    reps, heads = (int(x) for x in (sys.argv[4:6] if len(sys.argv) > 5 else (4, 10000)))
    runs, times = [], []
    for r in range(reps):
        t = time.time()
        runs.append(H.proxy_gram(variant, ids, heads, heads, gen)[0])
        times.append(time.time() - t)
    lim = torch.stack(runs)
    torch.save({"ids": ids, "runs": lim, "heads": heads, "seconds": times}, saved)
found = torch.load(saved)
assert torch.equal(found["ids"], ids)
lim, reps = found["runs"], len(found["runs"])
limit, limit_se = lim.mean(0), lim.std(0) / math.sqrt(reps)
mask = torch.ones_like(limit, dtype=torch.bool).triu(1)
seq = torch.arange(B * P) // P
cross = mask & (seq[:, None] != seq[None])
print(f"  limit: {reps} replicates x {found['heads']} heads / kv groups per layer, "
      f"{sum(found['seconds']) / reps:.1f}s each;"
      f" off-diagonal mean {limit[mask].mean():.5f}, cross-sequence mean "
      f"{limit[cross].mean() if B > 1 else float('nan'):.5f}; entry se rms {limit_se[mask].pow(2).mean().sqrt():.2e}")
for n in () if what == "limit" else (int(what),):
    seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 24
    exact = len(sys.argv) > 5 and sys.argv[5] == "exact"
    t = time.time()
    errs = []
    for s in range(seeds):
        g = torch.Generator().manual_seed(1000 * n + s)
        errs.append((finite.proxy_forward(variant, ids, n, g, exact) - limit)[mask])
    e = torch.stack(errs)
    bias, fl = e.mean(0), e - e.mean(0)
    bias_se = (fl.pow(2).sum(0) / (seeds - 1) / seeds + limit_se[mask] ** 2).sqrt()
    z = bias / bias_se
    rms = e.pow(2).mean().sqrt().item()
    print(f"  n={n}{' (exact embedding Gram)' if exact else ''}: rms error {rms:.3e} (x sqrt(n) = {rms * math.sqrt(n):.3f}); fluctuation rms x sqrt(n) "
          f"{fl.pow(2).mean().sqrt().item() * math.sqrt(n):.3f}; bias rms {bias.pow(2).mean().sqrt():.2e}"
          f" (se rms {bias_se.pow(2).mean().sqrt():.2e}), mean z^2 {z.pow(2).mean():.2f} over {z.numel()} entries,"
          f" max |z| {z.abs().max():.2f}; {seeds} seeds {time.time() - t:.0f}s")
