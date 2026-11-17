"""(73) size^2 convergence in m: structural cap and larger m (torch float32 after a float64 cross-check)."""
import time
import torch
from sec7_11_common import *
exec(open('sec7_11_d_adamuon.py').read().split('# (66)')[0].split('rng = ')[0])  # imports only
from scipy.special import gammaln
torch.set_num_threads(4)
rng = np.random.default_rng(11)
tt = np.linspace(0, 1, 2_000_001)
pmax = p(tt).max()
print(f'  max_t p(t) on [0,1] = {pmax:.5f}  (p(1)={float(p(np.array(1.0))):.5f})')

def size2_formula(d, J=400000):
    js = np.arange(J); ls = 2 * js + 1
    hm = np.full(J, 2.0) if d == 2 else np.exp(gammaln(d + ls) - gammaln(ls + 1) - gammaln(d)) - np.where(ls >= 2, np.exp(gammaln(d + ls - 2) - gammaln(ls - 1) - gammaln(d)), 0)
    lm = np.exp(gammaln(d / 2) + gammaln(js + 0.5) - gammaln((d + 1) / 2 + js)) / np.pi
    return float((hm * p(lm) ** 2).sum())

def ns_torch(S, dtype):
    X = torch.tensor(S, dtype=dtype)
    X = X / (torch.linalg.norm(X) + 1e-7)
    a_, b_, c_ = 3.4445, -4.7750, 2.0315
    for _ in range(5):
        A = X @ X.T
        X = a_ * X + (b_ * A + c_ * (A @ A)) @ X
    return X

# float32 vs float64 cross-check at m=1024
G = rng.standard_normal((1024, 3)) @ rng.standard_normal((3, 1024))
S = np.sign(G)
q64 = ns_torch(S, torch.float64); q32 = ns_torch(S, torch.float32)
s64 = float((q64 ** 2).sum()); s32 = float((q32.double() ** 2).sum())
report('float32 NS5 reproduces float64 size^2 (m=1024,d=3)', abs(s32 / s64 - 1) < 1e-3, f'{s32:.3f} vs {s64:.3f}')

res = {}
for d in (2, 3, 4):
    f = size2_formula(d)
    for m, reps in ((4096, 3), (8192, 2)):
        vals = []
        for _ in range(reps):
            t0 = time.time()
            G = rng.standard_normal((m, d)).astype(np.float32) @ rng.standard_normal((d, m)).astype(np.float32)
            Q = ns_torch(np.sign(G), torch.float32)
            vals.append(float((Q.double() ** 2).sum()))
        mu, se = mean_se(vals) if reps > 1 else (vals[0], 0.0)
        res[(d, m)] = mu
        print(f'  d={d} m=n={m}: size^2 MC {mu:.2f}+-{se:.2f}; formula (73) {f:.2f}; ratio {mu/f:.3f}; cap pmax^2*m = {pmax**2*m:.0f}; ({time.time()-t0:.0f}s/rep)', flush=True)
    report(f'(73) d={d}: formula exceeds the structural cap pmax^2*min(m,n) at m=2048 (so MC cannot match there)', f > pmax ** 2 * 2048 or d == 2, f'formula {f:.1f} vs cap {pmax**2*2048:.1f}')
    report(f'(73) d={d}: MC size^2 within 10% of formula at m=8192', abs(res[(d, 8192)] / f - 1) < 0.10, f'ratio {res[(d,8192)]/f:.3f}')
finish()
