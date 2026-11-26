"""Run time of one forward Gram (the readout input's N(K_8)) at B x 32 positions, 2 threads, at a given number of heads /
kv groups per layer; at B = 4 the direct recursion against the pair closure (`proxy_gram_pairs`, entrywise equal in law); at
B = 256 the pair closure's class count on uniform ids over the 50304-id vocabulary, and the time of one recursion.

    python bench.py gdn|kda heads
"""
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

import hybrid_ld as H

torch.set_num_threads(2)
variant, heads = sys.argv[1], int(sys.argv[2])
gen = torch.Generator().manual_seed(11)
P = 32
for B in (1, 4):
    ids = torch.randint(0, 50304, (B, P), generator=gen)
    if B == 4:
        ids[1, 5] = ids[0, 5]
        ids[3, 20] = ids[0, 3]
    t = time.time()
    direct = torch.stack([H.proxy_gram(variant, ids, heads, heads, gen)[0] for _ in range(2)])
    print(f"{variant} B={B}: direct recursion {(time.time() - t) / 2:.1f}s per Gram at {heads} heads / groups", flush=True)
    if B == 4:
        t = time.time()
        pairs = torch.stack([H.proxy_gram_pairs(variant, ids, heads, heads, gen)[0] for _ in range(2)])
        print(f"  pair closure {(time.time() - t) / 2:.1f}s per Gram ({len(H.pair_classes(ids)[0])} pair classes,"
              f" {len(H.pair_classes(ids)[1])} sequence classes)")
        se = (direct.var(0) / 2 + pairs.var(0) / 2).sqrt()
        mask = torch.ones(B * P, B * P, dtype=torch.bool).triu(1)
        z = ((direct.mean(0) - pairs.mean(0)) / se)[mask]
        print(f"  direct - pairs: rms {(direct.mean(0) - pairs.mean(0))[mask].pow(2).mean().sqrt():.2e},"
              f" mean z^2 {z.pow(2).mean():.2f} (2 + 2 replicates: z^2 has a heavy null tail), median |z| "
              f"{z.abs().median():.2f}")
for trial in range(3):
    ids = torch.randint(0, 50304, (256, P), generator=gen)
    pairs, singles = H.pair_classes(ids)
    print(f"B=256 draw {trial}: {len(pairs)} pair classes of {256 * 255 // 2} pairs, {len(singles)} sequence classes")
