"""Head rows absent from the targets (uniform ids, as-constructed init): the parts of d'Sd and d'S^2d."""
import sys, math
import numpy as np, torch
sys.path.insert(0, "/home/user/Tensor-Engine")
from experiments.models.llama import Llama
torch.set_num_threads(1)
S, n, V = 1024, 256, 50304
for batch in (1, 4):
    for seed in (0, 1, 2):
        torch.manual_seed(seed * 100 + batch)
        model = Llama(width=n, depth=4, vocab=V, seq=S)
        P = batch * S
        with torch.no_grad():
            x = model.tok(torch.randint(0, V, (batch, S)))
            for b in model.blocks:
                x = b(x)
            X = model.norm(x).reshape(P, n).double()
            W = model.out.weight.double()
            rows = torch.randperm(V)[:512]
            L = X @ W[rows].T                                    # logits of 512 rows (all absent w.h.p. is not needed: use the softmax part only)
            D = torch.exp(L)                                     # softmax up to the per-position normaliser (same for all rows; ~constant)
            half = torch.randperm(n)
            a, b2 = X[:, half[:n // 2]], X[:, half[n // 2:]]
            def quad(Dm):
                SD = X @ (X.T @ Dm) / n
                num = ((a @ (a.T @ Dm) / (n / 2)) * (b2 @ (b2.T @ Dm) / (n / 2))).sum(0)
                return (Dm * SD).sum(0), num
            one = torch.ones(P, 1, dtype=torch.double)
            w1, n1 = quad(one)
            w, num = quad(D)
            m = float(D.mean())
            U = torch.sign(D.T @ X)
            a2 = float((U @ X.T).pow(2).mean())
            U1 = torch.sign(torch.randn(64, 1, dtype=torch.double).abs() * (one.T @ X))
            print(f"B={batch} seed={seed}: d=1: 1'S1/P={float(w1)/P:.3f} 1'S1S2 1/P={float(n1)/P:.3f} P_eff(d=1)={P*float(w1)/float(n1):.0f} | "
                  f"softmax rows: d'Sd/(P m^2)={float(w.mean())/P/m**2:.3f} d'S1S2d/(P m^2)={float(num.mean())/P/m**2:.3f} "
                  f"P_eff_est={1/float((num/w).mean()/P):.0f} P_eff_direct={(2/math.pi)*(n-1)/(a2/n-1):.0f} "
                  f"| theory denominators: 1'S1/P + (1/3)(1 + P/n)={float(w1)/P + (1 + P/n)/3:.3f}")
