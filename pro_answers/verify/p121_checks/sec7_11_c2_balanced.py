from sec7_11_common import *
from scipy.optimize import minimize
rng = np.random.default_rng(3)


def sinkhorn(G, L=11, tau=1e-3, rows_last=True):
    m, n = G.shape
    rn = np.linalg.norm(G, axis=1)
    keep = rn > tau * rn.mean()
    X = np.where(keep[:, None], G, 0.0)
    for l in range(1, L + 1):
        if l % 2 == 1:
            nr = np.linalg.norm(X, axis=1, keepdims=True)
            X = X / np.where(nr > 0, nr, 1)
        else:
            nc = np.linalg.norm(X, axis=0, keepdims=True)
            X = X / np.where(nc > 0, nc, 1)
    return X * np.sqrt(n), keep


from scipy.sparse.linalg import svds
from scipy import integrate
# 8.2: A = I_d, m=n=2000, L=11 -> nonzero squared sv of U/sqrt(mn) -> 1/d
def sv2_of_U(m, n, lam, L=11):
    K = len(lam)
    Z1 = rng.standard_normal((m, K)); Z2 = rng.standard_normal((n, K))
    G = (Z1 * np.sqrt(lam)) @ Z2.T
    U, keep = sinkhorn(G, L)
    s = svds(U / np.sqrt(m * n), k=K, return_singular_vectors=False)
    return np.sort(s)[::-1] ** 2, keep.mean()

REPS = {500: 12, 2000: 5, 6000: 2}
for d in (2, 3):
    devs = {}
    for m in (500, 2000, 6000):
        res = np.array([sv2_of_U(m, m, np.ones(d))[0] for _ in range(REPS[m])])
        mu = res.mean(0)
        devs[m] = np.sqrt(((res - 1 / d) ** 2).sum(1)).mean()
        print(f'  d={d} m=n={m}: top sv^2 mean {np.round(mu,5)}; mean ||sv^2-1/d||_2={devs[m]:.5f}; trace={res.sum(1).mean():.6f}; sqrt(m)*dev={devs[m]*np.sqrt(m):.3f}', flush=True)
    report(f'§8.2 A=I_{d}: squared sv of U/sqrt(mn) -> 1/d, deviation is O(1/sqrt m) fluctuation (dev*sqrt(m) ~ const within 1.5x, shrinks >2.5x 500->6000)', devs[6000] < devs[500] / 2.5 and max(devs[m] * np.sqrt(m) for m in devs) < 1.5 * min(devs[m] * np.sqrt(m) for m in devs), f'dev {devs[500]:.4f} -> {devs[2000]:.4f} -> {devs[6000]:.4f}')
# negative control: non-identity Lambda is not balanced
res = np.array([sv2_of_U(2000, 2000, np.array([2.0, 0.3]))[0] for _ in range(3)]).mean(0)
report('CONTROL(fires) Lambda=diag(2,0.3) is not balanced at 1/2', abs(res[0] - 0.5) > 0.02, f'sv^2 = {np.round(res[:2],4)}')

# recursion (60)-(62) for Lambda = diag(1.5,0.5): compare with MC
from scipy import integrate
def Phi(T):
    d = T.shape[0]
    w, V = np.linalg.eigh(T)
    def comp(k):
        def f(x):
            t = np.exp(x)
            return t * np.prod((1 + 2 * t * w) ** -0.5) * w[k] * 0 + 0
    # Phi = V diag(phi_k) V^T, phi_k = int prod_l (1+2t w_l)^(-1/2) (1+2 t w_k)^(-1) dt
    ph = np.zeros(d)
    for k in range(d):
        f = lambda t: np.prod((1 + 2 * t * w) ** -0.5) / (1 + 2 * t * w[k])
        a, _ = integrate.quad(f, 0, 1, limit=200)
        b, _ = integrate.quad(lambda y: f(1 / y) / y ** 2, 0, 1, limit=200)
        ph[k] = a + b
    return (V * ph) @ V.T

for lam in (np.array([1.5, 0.5]), np.array([1.0, 1.0, 1.0])):
    Am = np.diag(np.sqrt(lam)); d = len(lam)
    B = np.eye(d)
    for ell in range(1, 7):
        Al = Phi(Am @ B @ Am.T)
        Bprev = B
        if ell < 6:
            B = Phi(Am.T @ Al @ Am)
    ev = np.sort(np.linalg.eigvals(Al @ Am @ Bprev @ Am.T).real)[::-1]
    ev = ev / ev.sum()
    dv = {}
    for m, reps in ((500, 12), (4000, 3)):
        res = np.array([sv2_of_U(m, m, lam)[0] for _ in range(reps)])
        mu = res.mean(0)
        dv[m] = np.abs(mu - ev).max()
        print(f'  lam={lam}: recursion (62) normalised eig {np.round(ev,5)}; MC m={m} {np.round(mu,5)}; max dev {dv[m]:.4f}', flush=True)
    report(f'(61)-(62) recursion vs MC lam={lam} (dev shrinks with m, <0.01 at m=4000)', dv[4000] < dv[500] and dv[4000] < 0.01, f'{dv[500]:.4f} -> {dv[4000]:.4f}')
finish()
