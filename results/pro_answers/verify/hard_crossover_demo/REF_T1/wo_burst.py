"""Referee: wo Gram level with within-window burstiness. S = pi2 11' + eps (I_B x 11') + (1-pi2)(I_B x K),
eps = same-window excess collision level over the multinomial (DATA2: 0.012306 measured vs pi2 + E[1/max] model).
White cotangent (roe and exact on the per-sequence + sequence-symmetric spectrum) and a row-random global mean."""
import numpy as np, math
S = 1024; pi2 = 0.0077317
pos = np.arange(1, S + 1.0)
K = 1 / np.maximum(pos[:, None], pos[None, :])
t = np.arange(1, S + 1.0)
# participation k_p, closed quadrature-free approximation is not needed: reuse MC value from wo_kernel (tr K = 15.46)
rng = np.random.default_rng(5)
def attn(L):
    L = np.where(np.tril(np.ones((S, S), bool)), L, -np.inf); L -= L.max(1, keepdims=True); A = np.exp(L); return A / A.sum(1, keepdims=True)
kp = sum((attn(rng.standard_normal((S, S))) ** 2).sum(1) for _ in range(20)) / 20
K[np.diag_indices(S)] = kp
Emax = (1 / np.maximum(t[:, None], t[None, :])).mean()
eps = 0.012306 - (pi2 + (1 - pi2) * Emax)
print(f'E[1/max] = {Emax:.5f}, multinomial same-window level {pi2 + (1-pi2)*Emax:.5f}, measured 0.012306, eps = {eps:.5f}')
one = np.ones(S)
def peff(B, e, draws=300):
    # spectrum: B-1 copies of Kw = e 11' + (1-pi2) K ; one copy of Kw + B pi2 11'
    Kw = e * np.outer(one, one) + (1 - pi2) * K
    l1 = np.clip(np.linalg.eigvalsh(Kw), 0, None)
    l2 = np.clip(np.linalg.eigvalsh(Kw + B * pi2 * np.outer(one, one)), 0, None)
    tr = (B - 1) * l1.sum() + l2.sum()
    roe = tr ** 2 / ((B - 1) * (l1 ** 2).sum() + (l2 ** 2).sum())
    R = []
    for _ in range(draws):
        a = (rng.standard_normal((max(B - 1, 1), S)) ** 2 @ l1) if B > 1 else np.zeros(1)
        b = (rng.standard_normal((max(B - 1, 1), S)) ** 2 @ l1 ** 2) if B > 1 else np.zeros(1)
        z = rng.standard_normal(S) ** 2
        R.append((b.sum() + z @ l2 ** 2) / (a.sum() + z @ l2))
    return tr / np.mean(R), roe
for B in (1, 4, 256):
    a, ar = peff(B, 0.0)
    b, br = peff(B, eps)
    print(f'B={B}: white cotangent wo P_eff  multinomial {a:7.2f} (roe {ar:7.2f})   with burstiness {b:7.2f} (roe {br:7.2f})  ratio {b/a:.3f}')
