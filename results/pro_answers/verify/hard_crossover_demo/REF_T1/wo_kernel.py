"""Referee: wo's per-sequence Gram at init (uniform ids, unit values), c(S) = P_eff per sequence for white cotangents.
(a) expected kernel K: diag k_p (participation, MC), off-diag 1/max(p, q); (b) realised A A' with iid N(0,1) logits;
(c) realised with shared keys (QK-norm, d = 64: logit = q.k/sqrt(d), |q| = |k| = sqrt(d)); heads averaged (H)."""
import numpy as np, math
rng = np.random.default_rng(3)
S = 1024
pos = np.arange(1, S + 1.0)
mask = np.tril(np.ones((S, S), bool))

def attn(L):
    L = np.where(mask, L, -np.inf)
    L = L - L.max(1, keepdims=True)
    A = np.exp(L)
    return A / A.sum(1, keepdims=True)

def e_ratio(K, draws=400):
    lam = np.clip(np.linalg.eigvalsh(K), 0, None)
    z2 = rng.standard_normal((draws, S)) ** 2
    R = (z2 * lam ** 2).sum(1) / (z2 * lam).sum(1)
    return lam.sum() / R.mean(), lam.sum() ** 2 / (lam ** 2).sum()

# (a) expected kernel; participation by MC
kp = np.zeros(S)
for _ in range(40):
    kp += (attn(rng.standard_normal((S, S))) ** 2).sum(1)
kp /= 40
K = 1 / np.maximum(pos[:, None], pos[None, :])
K[np.diag_indices(S)] = kp
print('k_p * p at p = 10, 100, 1000:', kp[9] * 10, kp[99] * 100, kp[999] * 1000, '(e = 2.718)')
print('tr K =', kp.sum(), ' tr K^2 =', (K ** 2).sum(), ' 2 ln S =', 2 * math.log(S), ' diag part of tr K^2 =', (kp ** 2).sum())
ex, roe = e_ratio(K)
print(f'(a) expected kernel: c(S) exact {ex:.2f}, roe (trK)^2/trK^2 {roe:.2f}, (e^2/2) ln S {math.e**2/2*math.log(S):.2f}')
# (b), (c)
for H in (1, 4):
    for shared in (False, True):
        vals, offs = [], []
        for t in range(6):
            G = np.zeros((S, S))
            for h in range(H):
                if shared:
                    q = rng.standard_normal((S, 64)); q *= 8 / np.linalg.norm(q, axis=1, keepdims=True)
                    k = rng.standard_normal((S, 64)); k *= 8 / np.linalg.norm(k, axis=1, keepdims=True)
                    L = q @ k.T / 8
                else:
                    L = rng.standard_normal((S, S))
                A = attn(L)
                G += A @ A.T / H
            vals.append(e_ratio(G, 200)[0])
            offs.append((G * (1 - np.eye(S))).sum() / (K * (1 - np.eye(S))).sum())
        print(f'(b/c) H={H} shared_keys={shared}: c(S) realised {np.mean(vals):.2f} +- {np.std(vals)/math.sqrt(6):.2f}; off-diag mass / 1/max model {np.mean(offs):.3f}')
