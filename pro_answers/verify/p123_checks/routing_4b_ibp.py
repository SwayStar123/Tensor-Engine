"""(6.4) hard-selection boundary: Gaussian IBP discrepancy with a fixed Y realisation and a non-shift-invariant weighting.
Note sum_j E[z_j y] and sum_j d_j y are trivially 0 (shift invariance), so weights w_j (non-constant) are used."""
import sys
sys.path.insert(0, '.')
import routing_common as rc
from routing_common import *
for (N, k, sg) in [(8, 2, 1.0), (16, 1, 2.0), (5, 5, 1.0), (32, 8, 3.0)]:
    Yfix = np.random.default_rng(77).standard_normal(N)
    w = Yfix.copy()
    def fn(rng, z, p, m):
        a = np.where(m, p, 0.0)
        yf = a @ Yfix
        dyf = a * Yfix[None, :] - p * yf[:, None]
        Y = rng.standard_normal(a.shape)
        y = np.sum(a * Y, 1, keepdims=True)
        dy = a * Y - p * y
        return {'l_fix': np.sum(w * z * yf[:, None], 1), 'r_fix': sg ** 2 * np.sum(w * dyf, 1),
                'l_rnd': np.sum(w * z * y, 1), 'r_rnd': sg ** 2 * np.sum(w * dy, 1),
                'l_j0': z[:, 0] * yf, 'r_j0': sg ** 2 * dyf[:, 0]}
    acc = mc_run(N, k, sg, 4_000_000, fn, seed=41)
    print(f"(N,k,sigma)=({N},{k},{sg})")
    for nm, lab in (('fix', 'fixed Y, weights w_j=Y_j: sum_j w_j z_j y'), ('rnd', 'random Y (mean 0), same weights'), ('j0', 'fixed Y, single j=0: z_0 y')):
        l, sl = acc.get('l_' + nm); r, sr = acc.get('r_' + nm)
        print(f"   {lab}: E[lhs]={l:+.5f}+-{sl:.1e}  sigma^2 E[a.e. derivative]={r:+.5f}+-{sr:.1e}  surface term={l - r:+.5f} ({abs(l - r) / math.hypot(sl, sr):.1f} SE)")
