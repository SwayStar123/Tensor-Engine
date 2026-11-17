"""(7.5)-(7.9): M2 formula, theta_K, M3 bound, vacuity, size cap."""
from adamuon_common import *
from scipy import integrate
from scipy.special import gamma as Gm
rng = np.random.default_rng(4)


def theta(K):
    if K == 1:
        return 1.0
    if K == 2:
        return integrate.quad(lambda t: (4 / np.pi ** 2) * np.arcsin(t) ** 2 / (np.pi * np.sqrt(1 - t * t)), -1, 1, limit=200)[0]
    c = Gm(K / 2) / (np.sqrt(np.pi) * Gm((K - 1) / 2))
    return integrate.quad(lambda t: (4 / np.pi ** 2) * np.arcsin(t) ** 2 * c * (1 - t * t) ** ((K - 3) / 2), -1, 1, limit=400)[0]


def moments(m, n, K, N, js=(2, 3)):
    """MC E tr(HH^T)^j, H=Sign(Z1 Z2^T)/sqrt(mn), batch over N draws"""
    out = {j: [] for j in js}
    B = 5000
    for s in range(0, N, B):
        b = min(B, N - s)
        S = np.sign(rng.standard_normal((b, m, K)) @ rng.standard_normal((b, K, n))) / np.sqrt(m * n)
        T = S @ S.transpose(0, 2, 1) if m <= n else S.transpose(0, 2, 1) @ S
        for j in js:
            P = np.linalg.matrix_power(T, j)
            out[j].append(np.trace(P, axis1=1, axis2=2))
    return {j: np.concatenate(v) for j, v in out.items()}


def M2f(m, n, K):
    return (m + n - 1) / (m * n) + (m - 1) * (n - 1) / (m * n) * theta(K)


for (m, n, K) in [(3, 4, 1), (5, 7, 2), (6, 6, 3), (20, 30, 5), (4, 4, 2), (2, 3, 2)]:
    v = moments(m, n, K, 400000, (2,))[2]
    mu, se = v.mean(), v.std() / np.sqrt(len(v))
    f = M2f(m, n, K)
    z = (mu - f) / se if se > 0 else 0.0
    report(f'(7.7) M2 (m,n,K)=({m},{n},{K})', abs(z) < 3.5 or abs(mu - f) < 1e-12, f'formula {f:.6f} MC {mu:.6f}+-{se:.6f} z={z:+.2f}')
# control: wrong theta (drop the arcsin: linear 2/pi) 
v = moments(20, 30, 5, 400000, (2,))[2]
wr = (20 + 30 - 1) / 600 + 19 * 29 / 600 * (2 / np.pi) / 5
print(f'  control wrong theta=(2/pi)/K at (20,30,5): {wr:.6f} vs MC {v.mean():.6f}+-{v.std()/np.sqrt(len(v)):.6f}')
print(f'  theta_K for K=2..6: {[round(theta(K),6) for K in range(2, 7)]}')
ok = all(4 / (np.pi ** 2 * K) - 1e-12 <= theta(K) <= 1 / K + 1e-12 for K in range(2, 51))
report('theta_K bounds 4/(pi^2 K)<=theta<=1/K, K=2..50', ok)
print(f'  ratio theta_K*K for K=2,3,5,10,50: {[round(theta(K)*K,5) for K in (2,3,5,10,50)]}; 4/pi^2={4/np.pi**2:.5f}')
for K in (1,):
    v = moments(5, 5, 1, 2000, (2, 3))
    report('K=1 M2=M3=1 (rank one sign, theta=1)', np.allclose(v[2], 1) and np.allclose(v[3], 1) and abs(M2f(5, 5, 1) - 1) < 1e-12)

# M3 <= 3(1/m+1/n+1/K)^2
worst = []
shapes = [(m, n, K) for m in (1, 2, 3, 5) for n in (1, 2, 3, 6) for K in (1, 2, 3, 5)] + [(10, 10, 2), (20, 20, 1), (20, 20, 2), (50, 50, 2), (50, 50, 3), (100, 100, 2), (100, 150, 4), (200, 200, 3), (10, 10, 100), (50, 50, 50), (100, 100, 100), (200, 200, 200), (3, 3, 2), (2, 2, 2), (8, 8, 1), (30, 30, 2)]
viol = 0
for (m, n, K) in shapes:
    N = 40000 if max(m, n) <= 10 else (4000 if max(m, n) <= 100 else 600)
    v = moments(m, n, K, N, (3,))[3]
    mu, se = v.mean(), v.std() / np.sqrt(len(v))
    bd = 3 * (1 / m + 1 / n + 1 / K) ** 2
    worst.append((mu / bd, (m, n, K), mu, se, bd))
    if mu - 3 * se > bd:
        viol += 1
worst.sort(reverse=True)
print('  top M3/bound ratios:', [(round(r, 3), s) for r, s, *_ in worst[:6]])
report('(7.8) M3 <= 3(1/m+1/n+1/K)^2 (no violation at 3 SE)', viol == 0, f'max ratio {worst[0][0]:.3f} at {worst[0][1]}')
# is the bound tight at small shapes? also test the 1/m+1/n+1/K -> 0 consequences: large shapes ratio
for (m, n, K) in [(100, 100, 2), (200, 200, 3)]:
    print('   ', [(round(r, 3), s, round(mu, 4), round(bd, 4)) for r, s, mu, se, bd in worst if s == (m, n, K)])

# vacuity at 8192,K=4
Aa = ns.A if False else 3.4445 ** 5 * 0 + float(ns.dp(np.array(0.0)))
a, b, c = ns.A, ns.B, ns.C
A = a ** 5
# the answer writes q(t) = a t - b t^3 + c t^5 with b = +4.7750 (ns.py stores the coefficient -4.775)
C3_lit = abs(b) * a ** 4 * (a ** 10 - 1) / (a ** 2 - 1)
C3 = C3_lit
print(f'  A={A:.7f} A^2={A**2:.4f} C3={C3:.7e} (answer: 484.8762871, 235105.0138, 1.4545385e7); p\'(0)={Aa:.6f}')
report('constants A, A^2, C3 as stated', abs(A - 484.8762871) < 1e-6 and abs(A ** 2 - 235105.0138) < 1e-3 and abs(C3 / 1.4545385e7 - 1) < 1e-7, f'{A:.7f} {A**2:.4f} |C3|={C3:.7e}')
for K in (3, 4):
    m = n = 8192
    M2 = M2f(m, n, K)
    b75 = 2 * A * C3 * M2
    b75s = 2 * A * C3 * (1 / m + 1 / n + 1 / K)
    print(f'  m=n=8192 K={K}: (7.5) bound 2*A*C3*M2={b75:.4e}; simplified {b75s:.4e}; A^2={A**2:.4e}; ratio {b75/A**2:.1f}x')
    ak = 2 * Gm((K + 1) / 2) / (np.sqrt(np.pi * K) * Gm(K / 2))
    b76 = C3 * np.sqrt(3) * (1 / m + 1 / n + 1 / K)
    print(f'     (7.6) bound C3*sqrt3*(..)={b76:.4e} vs A*alpha_K={A*ak:.2f} and true normalised gain ~O(1)')
    report(f'(7.5) bound vacuous at 8192,K={K} (exceeds A^2)', b75 > A ** 2, f'{b75/A**2:.1f}x A^2')

# validity of (7.5)/(7.6) at moderate shape where NS5 is cheap
for (m, K) in [(64, 3), (256, 4)]:
    sz, gn = [], []
    for _ in range(30):
        G = sample_G(rng, m, m, K)
        U = ns.ns_matrix(np.sign(G))
        sz.append(np.sum(U * U))
        gn.append(np.sum(G * U) / np.sqrt(m * m * K))
    ak = 2 * Gm((K + 1) / 2) / (np.sqrt(np.pi * K) * Gm(K / 2))
    M2 = M2f(m, m, K)
    report(f'(7.5) 0<=A^2-E size<=2AC3M2 at m={m},K={K}', 0 <= A ** 2 - np.mean(sz) <= 2 * A * C3 * M2, f'A^2-size={A**2-np.mean(sz):.1f}')
    report(f'(7.6) |gain/sqrt(mnK)-A*alpha_K|<=C3 sqrt(M3bd) at m={m},K={K}', abs(np.mean(gn) - A * ak) <= C3 * np.sqrt(3) * (2 / m + 1 / K), f'gain {np.mean(gn):.3f} A*aK {A*ak:.2f}')

# size cap
t = np.linspace(0, 1, 4_000_001)
pm = ns.p(t).max()
print(f'  max p on [0,1] = {pm:.6f} at t={t[ns.p(t).argmax()]:.5f}; pmax^2={pm**2:.5f}; (25/16)={25/16}; p<=5/4? {pm<=1.25}')
report('p(t)<=5/4 on [0,1] so ||U||_F^2<=(25/16)min(m,n)', pm <= 1.25)
# actual: also with float matrices: max size/min(m,n) over trials
mx = 0
for _ in range(20):
    G = sample_G(rng, 64, 64, 3)
    U = ns.ns_matrix(np.sign(G))
    mx = max(mx, np.sum(U * U) / 64)
print(f'  max observed ||U||^2/min(m,n) over trials {mx:.4f}; also (7.9): J>=log(c r)/(2 log a) with a={ns.A**5**0 if False else 3.4445:.4f}')
print(f'  A^2 vs 25/16*8192: {25/16*8192:.0f} <  {A**2:.0f}')
report('25/16*8192=12800 < A^2', 25 / 16 * 8192 < A ** 2)
# (7.9): q(t)<=a t on [0,1]
tt = np.linspace(0, 1, 100001)
report('q(t)<=a t on [0,1] (so p(t)<=a^5 t)', bool(np.all(ns.q(tt) <= ns.A * tt + 1e-12)) and bool(np.all(ns.p(tt) <= A * tt + 1e-9)))
finish()
