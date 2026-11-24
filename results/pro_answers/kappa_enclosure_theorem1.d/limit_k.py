# One limit recursion for pattern (15, 0) with the referee's code (common.py); saves K~ for the small checks here.
import sys, torch
sys.path.insert(0, "/home/user/Tensor-Engine/results/pro_answers/kappa_limit_direct_referee.d/limit_direct")
from common import pattern_K0, recursion
reps, n = int(sys.argv[1]), int(sys.argv[2])
out = [recursion(pattern_K0(), n, torch.Generator().manual_seed(177 + r)) for r in range(reps)]
torch.save(torch.stack(out), "/home/user/Tensor-Engine/results/pro_answers/kappa_enclosure_theorem1.d/Kt_p15q0.pt")
print("saved", reps, n)
