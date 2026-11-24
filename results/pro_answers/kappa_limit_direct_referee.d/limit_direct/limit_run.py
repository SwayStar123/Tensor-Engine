# limit recursion (own implementation), pattern (15,0); reps independent recursions for an error bar
import sys, time, torch, math
sys.path.insert(0, "results/pro_answers/kappa_limit_direct_referee.d/limit_direct")
from common import *
reps, n = int(sys.argv[1]), int(sys.argv[2])
K0 = pattern_K0()
out = []
t0 = time.time()
for r in range(reps):
    g = torch.Generator().manual_seed(77 + r)
    out.append(recursion(K0, n, g))
    print(r, round(time.time() - t0, 1), flush=True)
torch.save(torch.stack(out), f"results/pro_answers/kappa_limit_direct_referee.d/limit_direct/limit_{reps}x{n}.pt")
