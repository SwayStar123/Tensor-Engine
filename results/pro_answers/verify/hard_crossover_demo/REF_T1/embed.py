"""Referee: embedding coverage, multinomial vs real windows (held-out = a position of a different window)."""
import numpy as np, math
D = '<scratch>/work/DATA/'
T = np.load(D + 'tokens.npy', mmap_mode='r'); p = np.load(D + 'unigram.npy'); p /= p.sum()
V, S = 50304, 1024; NW = (len(T) - 1) // S
rng = np.random.default_rng(9)
for B in (1, 4, 256):
    P = B * S
    mult = (p * -np.expm1(P * np.log1p(-p))).sum()
    cov = []
    for _ in range(64 if B < 256 else 16):
        idx = rng.choice(NW, B + 8, replace=False)
        w = np.concatenate([np.asarray(T[i * S:i * S + S], dtype=np.int64) for i in idx[:B]])
        held = np.concatenate([np.asarray(T[i * S:i * S + S], dtype=np.int64) for i in idx[B:]])
        present = np.zeros(V, bool); present[w] = True
        cov.append((present[held].mean(), (p * present).sum(), present.sum()))
    cov = np.array(cov)
    print(f'B={B}: multinomial coverage {mult:.4f} | real windows: held-out positions {cov[:,0].mean():.4f}, p-weighted {cov[:,1].mean():.4f}, distinct {cov[:,2].mean():.0f}')
