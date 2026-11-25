"""Recursion limit on engine_gram.py's ids (B = 1, P positions): R independent replicates -> logs/rec_<variant>_P<P>.pt
    python limit_p.py gdn|kda P R heads"""
import sys, time
import torch
sys.path.insert(0, ".")
import hybrid_ld as H
torch.set_num_threads(2)
variant, P, R, heads = sys.argv[1], *map(int, sys.argv[2:5])
gen = torch.Generator().manual_seed(7)
ids = torch.randint(0, 50304, (1, P), generator=gen)
ids[0, 17 if P > 17 else P - 1] = ids[0, 9 if P > 17 else P // 2]
g2 = torch.Generator().manual_seed(1234 + P)
t = time.time()
runs = torch.stack([H.proxy_gram(variant, ids, heads, heads, g2)[0] for _ in range(R)])
torch.save({"ids": ids, "runs": runs, "heads": heads}, f"logs/rec_{variant}_P{P}.pt")
print(variant, P, R, heads, f"{time.time() - t:.0f}s")
