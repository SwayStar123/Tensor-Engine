"""The referee's replica: 3 step rows, one held row; a cross-row id (rows 0, 2) held twice, a within-row repeat, an id
in all three step rows held at position 0, a single coincidence. Zipf targets over K = 50304."""
import math, sys, torch
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_real.d")
sys.path.insert(0, "/home/user/wt-tok/results/pro_answers/kappa_tok_jvp.d")
import limit_tok as L
P, K = 32, 50304
OMEGA, ETA, EPS, NB = math.sqrt(256 / 3), 1.0, 1e-8, 256
w = 1 / torch.arange(1, K + 1, dtype=torch.float64)
LAW = w / w.sum()
step = torch.arange(3 * P).view(3, P)
held = 96 + torch.arange(P)                  # held-only ids 96..127 (a small vocab for the finite network)
step[2, 20] = step[0, 3]
step[0, 12] = step[0, 30]
step[1, 5] = step[2, 5] = step[0, 7]
held[5] = held[25] = step[0, 3]
held[8] = step[0, 30]
held[20] = step[1, 10]
held[0] = step[0, 7]
Y = torch.multinomial(LAW, 3 * P, True, generator=torch.Generator().manual_seed(5)).view(3, P)
COINC = sorted(set(held.tolist()) & set(step.reshape(-1).tolist()))
