"""Within-context token collision rate of real text vs the unigram Sum p^2 used in S2's pooling factor."""
import numpy as np
SP = "<scratch>"
tok = np.load(f"{SP}/work/DATA/tokens_8M.npy", mmap_mode="r")
p = np.load(f"{SP}/work/DATA/unigram.npy").astype(float); p /= p.sum()
rng = np.random.default_rng(5)
S = 1024; i = np.arange(1, S + 1)
col_u, col_all = [], []
for st in rng.integers(0, len(tok) - S, 400):
    w = np.asarray(tok[st:st + S]).astype(np.int64)
    eq = (w[:, None] == w[None, :])
    low = np.tril(eq, -1)                        # pairs j<i, causal
    cnt = low.sum(1); n = np.arange(S)          # position i (0-based) has i earlier tokens
    col_all.append(np.where(n > 0, cnt / np.maximum(n, 1), 0.0))
c = np.array(col_all).mean(0)
print("unigram sum p^2 =", (p ** 2).sum())
print("real-text P(t_j = t_i), j < i, averaged over positions 2..1024 =", c[1:].mean())
# pooled-norm share with real collisions (query-to-key collisions only; approx, pairs j,k both before i use the same rate)
u = 1 / i
print("uniform-attention pooled share: unigram law %.4f, real-text collision rate %.4f" % (np.mean(u + (1 - u) * (p ** 2).sum()), np.mean(u + (1 - u) * c[1:].mean())))
