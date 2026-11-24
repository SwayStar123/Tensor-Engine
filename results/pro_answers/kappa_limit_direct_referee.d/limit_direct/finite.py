# finite-width materialised dense Llama (experiments/models/llama.py blocks), engine init law: tok N(0,1),
# linear N(0, 1/fan_in), norm gains 1. Returns the final normed stream's Gram / n for pattern (15,0).
import sys, math, time, torch
sys.path.insert(0, "/home/user/Tensor-Engine"); sys.path.insert(0, "results/pro_answers/kappa_limit_direct_referee.d/limit_direct")
torch.set_num_threads(1)
import torch.nn as nn
from experiments.models.llama import LlamaBlock
from common import T, R
n, seeds = int(sys.argv[1]), int(sys.argv[2])
ids = list(range(T)); ids[R + 15] = 0
grams = []
t0 = time.time()
for seed in range(seeds):
    torch.manual_seed(1000 + seed)
    emb = torch.randn(T, n)
    x = emb[torch.tensor(ids)].reshape(2, R, n)        # row 0 = step S, row 1 = held H
    with torch.no_grad():
        for l in range(4):
            blk = LlamaBlock(n, 64, True)
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0, m.in_features ** -0.5)
            x = blk(x)
            del blk
        z = nn.functional.rms_norm(x, (n,))
    z = z.reshape(T, n).double()
    grams.append(z @ z.T / n)
    print(seed, round(time.time() - t0, 1), flush=True)
torch.save(torch.stack(grams), f"results/pro_answers/kappa_limit_direct_referee.d/limit_direct/finite_{n}.pt")
