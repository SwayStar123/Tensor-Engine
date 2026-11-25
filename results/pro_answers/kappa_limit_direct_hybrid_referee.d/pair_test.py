"""Pair closure on a case built to break it: 3 sequences, the third sharing ids with both others (and 0, 1 sharing one
at different positions): direct T = 96 recursion vs `proxy_gram_pairs`, R independent replicates each.
    python pair_test.py gdn|kda heads R"""
import math, sys, time
import torch
sys.path.insert(0, ".")
import hybrid_ld as H
torch.set_num_threads(2)
variant, heads, R = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
gen = torch.Generator().manual_seed(11)
ids = torch.randint(0, 50304, (3, 32), generator=gen)
ids[1, 20] = ids[0, 7]          # 0-1 cross coincidence, different positions
ids[2, 4] = ids[0, 4]           # 2 shares with 0 (equal position)
ids[2, 10] = ids[1, 25]         # 2 shares with 1
ids[2, 30] = ids[0, 12]
ids[2, 31] = ids[1, 20]         # = ids[0, 7]: one id in all three sequences
ids[0, 15] = ids[0, 3]          # a within-sequence repeat
pairs, singles = H.pair_classes(ids)
print(f"{len(singles)} sequence classes, {len(pairs)} pair classes")
d, p = [], []
for r in range(R):
    t = time.time()
    d.append(H.proxy_gram(variant, ids, heads, heads, gen)[0])
    t1 = time.time()
    p.append(H.proxy_gram_pairs(variant, ids, heads, heads, gen)[0])
    print(f"rep {r}: direct {t1 - t:.0f}s, pairs {time.time() - t1:.0f}s", flush=True)
d, p = torch.stack(d), torch.stack(p)
diff = d.mean(0) - p.mean(0)
se = (d.var(0) / R + p.var(0) / R).sqrt()
mask = torch.ones(96, 96, dtype=torch.bool).triu(1)
seq = torch.arange(96) // 32
for nm, m in (("within", mask & (seq[:, None] == seq[None])), ("cross", mask & (seq[:, None] != seq[None]))):
    z = diff[m] / se[m]
    idx = torch.nonzero(m)
    top = z.abs().argsort(descending=True)[:3]
    print("   top |z| entries:", [(tuple(idx[k].tolist()), round(float(z[k]), 2), f"{float(diff[m][k]):+.1e}", f"se {float(se[m][k]):.1e}") for k in top])
    print(f"{nm}: {m.sum()} entries, |diff| rms {diff[m].pow(2).mean().sqrt():.2e}, entry mean {d.mean(0)[m].mean():.4f},"
          f" mean z^2 {z.pow(2).mean():.2f} (null for t_{2*R-2}: {(2*R-2)/(2*R-4) if R>2 else float('nan'):.2f}), max |z| {z.abs().max():.2f}, mean diff {diff[m].mean():+.2e}")
