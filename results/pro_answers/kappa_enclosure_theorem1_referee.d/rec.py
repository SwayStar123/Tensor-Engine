from pathlib import Path
# one independent limit recursion of pattern (15,0) with the earlier referee's common.py (own seeds)
import sys, torch
sys.path.insert(0, "/home/user/Tensor-Engine/results/pro_answers/kappa_limit_direct_referee.d/limit_direct")
from common import *
seed, n = int(sys.argv[1]), int(sys.argv[2])
Kt = recursion(pattern_K0(), n, torch.Generator().manual_seed(1000 + seed))
torch.save(Kt, Path(__file__).parent / f"Kt_{seed}.pt")
print("done", seed)
