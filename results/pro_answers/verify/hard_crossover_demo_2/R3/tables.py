"""Declared tables for part A: the cross-token target-collision matrix K_uv = sum_y q(y|u) q(y|v) restricted to the m
most frequent input tokens, counted on the 134M-token shard (the same source as unigram.npy / beta.npy).
Diagonal: the unbiased N(N-1) estimate (= beta.npy's definition). Output: K_head.npz (order, p, K)."""
import numpy as np, scipy.sparse as sp, time
D = '<scratch>/work/DATA/'
V, M = 50304, 8192
t0 = time.time()
T = np.load(D + 'tokens.npy', mmap_mode='r')
p = np.load(D + 'unigram.npy')
order = np.argsort(-p, kind='stable')[:M]
rank = np.full(V, -1, np.int64)
rank[order] = np.arange(M)
acc = sp.csr_matrix((M, V), dtype=np.float64)
CH = 8_000_000
for i in range(0, len(T) - 1, CH):
    w = np.asarray(T[i:i + CH + 1], dtype=np.int64)
    r = rank[w[:-1]]
    k = r >= 0
    code, cnt = np.unique(r[k] * V + w[1:][k], return_counts=True)
    acc = acc + sp.csr_matrix((cnt.astype(np.float64), (code // V, code % V)), shape=(M, V))
    print(i, acc.nnz, round(time.time() - t0, 1), flush=True)
n = np.asarray(acc.sum(1)).ravel()
Q = sp.diags(1 / n) @ acc
K = (Q @ Q.T).toarray()
diag_unb = (np.asarray(acc.multiply(acc).sum(1)).ravel() - n) / (n * (n - 1))
np.fill_diagonal(K, diag_unb)
beta = np.load(D + 'beta.npy')
print('nnz', acc.nnz, 'max |diag - beta.npy|', np.abs(diag_unb - beta[order]).max(), 'mass', p[order].sum())
np.savez(D.replace('work/DATA/', 'work2/R3/') + 'K_head.npz', order=order, K=K.astype(np.float32), n=n)
sp.save_npz(D.replace('work/DATA/', 'work2/R3/') + 'Q_head.npz', Q.tocsr().astype(np.float32))
print('done', time.time() - t0)
