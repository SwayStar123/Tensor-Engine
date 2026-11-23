"""Referee: head rows on REAL windows, collision Gram of the input token, uniform softmax 1/V at init.
Row y's cotangent token sums D_yu = c_u/V - N_uy (N_uy the in-batch pair count). R_y = sum_u c_u D^2 / sum_u D^2.
Exact per row given the batch (Gaussian embeddings); no Poissonisation, no bigram table.
usage: python head_real.py B nbatch seed"""
import sys, math
import numpy as np

T = np.load('<scratch>/work/DATA/tokens.npy', mmap_mode='r')
V, S = 50304, 1024


def main():
    B, nb, seed = map(int, sys.argv[1:4])
    rng = np.random.default_rng(seed)
    NW = (len(T) - 1) // S
    uni, tw, absent_frac = [], [], []
    for _ in range(nb):
        idx = rng.choice(NW, B, replace=False)
        w = np.stack([np.asarray(T[i * S:i * S + S + 1], dtype=np.int64) for i in idx])
        x, y = w[:, :-1].ravel(), w[:, 1:].ravel()
        P = len(x)
        c = np.bincount(x, minlength=V).astype(np.float64)
        key, N = np.unique(x * V + y, return_counts=True)
        u, yy = key // V, key % V
        N = N.astype(np.float64)
        cu = c[u]
        s3, s2 = (c ** 3).sum(), (c ** 2).sum()
        num = s3 / V ** 2 - 2 / V * np.bincount(yy, cu ** 2 * N, V) + np.bincount(yy, cu * N ** 2, V)
        den = s2 / V ** 2 - 2 / V * np.bincount(yy, cu * N, V) + np.bincount(yy, N ** 2, V)
        R = num / den / P
        k = np.bincount(y, minlength=V)
        uni.append(R.mean())
        tw.append((k * R).sum() / k.sum())
        absent_frac.append((k == 0).mean())
    for name, v in (('uniform rows', uni), ('target-weighted', tw)):
        v = np.array(v)
        m, se = v.mean(), v.std(ddof=1) / math.sqrt(nb)
        print(f"head B={B}: {name:16s} P_eff {1/m:8.2f} [{1/(m+2*se):.2f},{1/(m-2*se):.2f}] (2SE)", flush=True)
    print(f"head B={B}: absent fraction {np.mean(absent_frac):.3f}")


if __name__ == '__main__':
    main()
