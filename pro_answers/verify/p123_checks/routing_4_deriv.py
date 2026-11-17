"""Claims (6.7)-(6.10) and the hard-selection boundary (Gaussian IBP discrepancy)."""
import sys
sys.path.insert(0, '.')
import routing_common as rc
from routing_common import *

rng = np.random.default_rng(5)


def a_of(z, k):
    p = softmax(z[None])[0]
    m = topk_mask(z[None], k)[0]
    return np.where(m, p, 0.0), p


# ---- A. single-draw derivative checks (away from ties)
bad = {'67': 0.0, '68': 0.0, '69': 0.0, 'ctrl67': 0.0}
for trial in range(200):
    N = int(rng.integers(3, 9)); k = int(rng.integers(1, N + 1)); c = 1.7
    z = rng.standard_normal(N) * 1.3
    Y = rng.standard_normal(N)
    e = 1e-6
    a, p = a_of(z, k)
    y = c * a @ Y
    g_fd = np.zeros(N)
    for j in range(N):
        zp, zm = z.copy(), z.copy(); zp[j] += e; zm[j] -= e
        g_fd[j] = c * (a_of(zp, k)[0] @ Y - a_of(zm, k)[0] @ Y) / (2 * e)
    g_formula = c * a * Y - p * y
    bad['67'] = max(bad['67'], np.max(np.abs(g_fd - g_formula)))
    g_wrong = c * a * Y                      # drop -p_j y
    bad['ctrl67'] = max(bad['ctrl67'], np.max(np.abs(g_fd - g_wrong)))
    # Hessian of a_i via FD of the formula-gradient of a_i, and via second differences
    def grad_a(zz):
        aa, pp = a_of(zz, k)
        return aa[None, :] * (np.eye(N) - pp[:, None]).T      # G[j,i] = a_i (delta_ij - p_j)  -> shape (j,i)
    Gm = np.array([[a[i] * ((i == j) - p[j]) for i in range(N)] for j in range(N)])
    # check (6.7) for a_i itself
    G_fd = np.zeros((N, N))
    for j in range(N):
        zp, zm = z.copy(), z.copy(); zp[j] += e; zm[j] -= e
        G_fd[j] = (a_of(zp, k)[0] - a_of(zm, k)[0]) / (2 * e)
    bad['67'] = max(bad['67'], np.max(np.abs(G_fd - Gm)))
    H_formula = np.zeros((N, N, N))   # [j,l,i]
    for j in range(N):
        for l in range(N):
            for i in range(N):
                H_formula[j, l, i] = a[i] * ((((i == j) - p[j]) * ((i == l) - p[l])) - p[j] * ((j == l) - p[l]))
    H_fd = np.zeros((N, N, N))
    e2 = 1e-5
    for l in range(N):
        zp, zm = z.copy(), z.copy(); zp[l] += e2; zm[l] -= e2
        def G_at(zz):
            aa, pp = a_of(zz, k)
            return np.array([[aa[i] * ((i == j) - pp[j]) for i in range(N)] for j in range(N)])
        H_fd[:, l, :] = (G_at(zp) - G_at(zm)) / (2 * e2)
    bad['68'] = max(bad['68'], np.max(np.abs(H_fd - H_formula)))
    # (6.9): cov of grad y over Y (iid var v) = c^2 v G^T-structure
    v = 2.0
    # grad y_j = c sum_i Y_i G[j,i]; cov_jl = c^2 v sum_i G[j,i]G[l,i]
    cov_exact = c ** 2 * v * Gm @ Gm.T
    Q2 = np.sum(a ** 2)
    cov_formula = c ** 2 * v * (np.diag(a ** 2) - np.outer(a ** 2, p) - np.outer(p, a ** 2) + np.outer(p, p) * Q2)
    bad['69'] = max(bad['69'], np.max(np.abs(cov_exact - cov_formula)))
for key, tol in (('67', 1e-6), ('68', 1e-5), ('69', 1e-12)):
    ok = bad[key] < tol
    rc.FAILS += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'} (6.{ {'67':7,'68':8,'69':9}[key] }) max |FD or exact - formula| over 200 random draws = {bad[key]:.3e} (tol {tol})")
ok = bad['ctrl67'] > 1e-3
rc.FAILS += 0 if ok else 1
print(f"{'PASS' if ok else 'FAIL'} control (drop -p_j y): max deviation from FD = {bad['ctrl67']:.3e} (must be large)")
# (6.7) off-selection: I_j=0 => d_j y = -p_j y
a, p = a_of(rng.standard_normal(6), 2)
print('off-selection spot check done in loop above (formula used for all j)')

# ---- B. E||grad y||^2
CFG = [(8, 2, 1.0), (16, 1, 2.0), (16, 4, 0.5), (64, 2, 1.5), (5, 5, 1.0), (32, 8, 3.0)]
ND = 4_000_000
c, v = 1.7, 1.0
for (N, k, sg) in CFG:
    EQ2 = M([2], [], N, k, sg); EQ3 = M([3], [], N, k, sg)
    EQ22 = M([4], [], N, k, sg) + (M([2, 2], [], N, k, sg) if k >= 2 else 0.0)
    EQ2P2 = EQ22 + (M([2], [2], N, k, sg) if k < N else 0.0)
    f = c ** 2 * v * (EQ2 - 2 * EQ3 + EQ2P2)

    def fn(rng, z, p, m):
        a = np.where(m, p, 0.0)
        Y = rng.standard_normal(a.shape)
        y = c * np.sum(a * Y, 1, keepdims=True)
        g = c * a * Y - p * y
        return {'g2': np.sum(g ** 2, 1), 'zy': np.sum(z * g, 1), 'zay': np.sum(z * a * a, 1)}
    acc = mc_run(N, k, sg, ND, fn, seed=21)
    mean, se = acc.get('g2')
    ctrls = [('drop -p_j y term (sum a_j^2 only: c^2 v EQ2)', c ** 2 * v * EQ2),
             ('Q2P2 -> Q2 (omit P2)', c ** 2 * v * (EQ2 - 2 * EQ3 + EQ2)),
             ('omit -2Q3', c ** 2 * v * (EQ2 + EQ2P2))]
    if k == N:
        ctrls = ctrls[:1] + ctrls[2:]
    check(f"6.10 E|grad y|^2 ({N},{k},{sg})", f, mean, se, controls=ctrls)
    # decomposition: E[Q2P2] by MC separately
    def fn2(rng, z, p, m):
        Q2 = np.sum(np.where(m, p ** 2, 0), 1); P2 = np.sum(p ** 2, 1)
        return {'q2p2': Q2 * P2, 'q3': np.sum(np.where(m, p ** 3, 0), 1)}
    acc2 = mc_run(N, k, sg, ND, fn2, seed=22)
    mean, se = acc2.get('q2p2')
    check(f"6.10 E[Q2 P2]=M(4)+M(2,2)+M(2;2) ({N},{k},{sg})", EQ2P2, mean, se)
    mean, se = acc2.get('q3')
    check(f"6.10 E Q3=M((3)) ({N},{k},{sg})", EQ3, mean, se)

# ---- C. Gaussian IBP and the hard-selection surface term
print('--- IBP: E[z_j F] vs sigma^2 E[d_j F] (a.e. derivative), F one of: y (Y averaged), y with FIXED Y, a_j Y_j-type test')
for (N, k, sg) in [(8, 2, 1.0), (16, 1, 2.0), (5, 5, 1.0), (32, 8, 3.0)]:
    c = 1.0
    Yfix = np.random.default_rng(77).standard_normal(N)

    def fn(rng, z, p, m):
        a = np.where(m, p, 0.0)
        Y = rng.standard_normal(a.shape)
        y = np.sum(a * Y, 1, keepdims=True)
        dy = a * Y - p * y
        yf = a @ Yfix
        dyf = a * Yfix[None, :] - p * yf[:, None]
        out = {
            'lhs_y': np.sum(z * y, 1), 'rhs_y': sg ** 2 * np.sum(dy, 1),             # F = y (random Y, mean zero)
            'lhs_yf': np.sum(z * yf[:, None], 1), 'rhs_yf': sg ** 2 * np.sum(dyf, 1),   # F = y with a fixed Y realisation
            'lhs_ay': np.sum(z * a, 1), 'rhs_ay': sg ** 2 * np.sum(a * (1 - p), 1),     # F_j = a_j  (jumping coefficient)
            'lhs_yy': np.sum(z * y * y, 1)[:] , 'rhs_yy': sg ** 2 * 2 * np.sum(y * dy, 1),   # F=y^2 (Y averaged, exchangeable)
            'lhs_yYj': np.sum(z * y * Y, 1), 'rhs_yYj': sg ** 2 * np.sum(dy * Y, 1),        # F_j = y Y_j  (non-exchangeable test fn)
        }
        return out
    acc = mc_run(N, k, sg, 4_000_000, fn, seed=31)
    print(f"(N,k,sigma)=({N},{k},{sg})")
    for name in ('y', 'yf', 'ay', 'yy', 'yYj'):
        l, sl = acc.get('lhs_' + name); r, sr = acc.get('rhs_' + name)
        # paired SE of difference
        print(f"   F={name:3s}: sum_j E[z_j F_j] = {l:+.6f}+-{sl:.1e}   sigma^2 sum_j E[d_j F_j] = {r:+.6f}+-{sr:.1e}   "
              f"difference (surface term) = {l - r:+.6f}   (|diff|/SE ~ {abs(l - r) / math.hypot(sl, sr):.1f})")
# exact surface term for F_j = a_j (k<N): sum_j E[z_j a_j] - sigma^2 E[sum a_j(1-p_j)]  vs formula via M? E[Q1]=M(1)
print(f"FAILS: {rc.FAILS}")
