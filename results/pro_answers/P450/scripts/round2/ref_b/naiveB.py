"""Model B: variance with the transpose / projection scalars (A, B, E3, Dr) frozen at their limits (author: 0.2219)
vs the full row system (author theory 0.2562)."""
import numpy as np
from rowsys import rowsB, chunked
rng = np.random.default_rng(77)
Drl = chunked(rowsB, 1, 1, 1, 0.7, 1.0, rng)  # warm-up
# Dr limit from one very wide row system: Dr = mean(dx1 * (x1p - c x1)); recompute directly
import rowsys as R
U, v, e1, e2, e3 = (rng.standard_normal(4_000_000) for _ in range(5))
x1 = np.tanh(U); q1 = (x1 ** 2).mean(); h2 = np.sqrt(q1) * e1; dh2 = v * R.dphi(h2); D = (dh2 ** 2).mean()
dx1 = np.sqrt(D) * e2; x1p = np.tanh(U + 0.7 * R.dphi(U) * dx1)
c = (x1 * x1p).mean() / q1; Dr = (dx1 * (x1p - c * x1)).mean()
print('Dr limit %.4f' % Dr)
n, reps = 20000, 20000
f0, f1 = chunked(rowsB, n, reps, 250, 0.7, 1.0, rng, freeze={'A': 0.0, 'B': 0.0, 'E3': 0.0, 'Dr': Dr})
print('naive B: Var sqrt n f1 = %.4f (se %.4f)' % (n * f1.var(), n * f1.var() * np.sqrt(2 / reps)))
