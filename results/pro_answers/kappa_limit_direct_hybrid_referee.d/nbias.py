"""Nested-MC bias check: the recursion at 500 heads (16 replicates) vs 20000 heads (4 replicates), GDN 1 x 8."""
import math, sys, torch
sys.path.insert(0, ".")
import hybrid_ld as H
torch.set_num_threads(2)
big = torch.load("logs/rec_gdn_P8.pt")
ids = big["ids"]
g = torch.Generator().manual_seed(99)
small = torch.stack([H.proxy_gram("gdn", ids, 500, 500, g)[0] for _ in range(16)])
m = torch.ones(8, 8, dtype=torch.bool).triu(1)
d = small.mean(0) - big["runs"].mean(0)
se = (small.var(0) / 16 + big["runs"].var(0) / 4).sqrt()
z = d[m] / se[m]
print(f"500 vs 20000 heads: diff rms {d[m].pow(2).mean().sqrt():.2e}, mean diff {d[m].mean():+.2e}, mean z^2 {z.pow(2).mean():.2f}, max |z| {z.abs().max():.2f} over {m.sum()} entries; one 500-head replicate's entry sd rms {small.std(0)[m].pow(2).mean().sqrt():.2e}")
