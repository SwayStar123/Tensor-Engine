"""Target 2/engine: actual Adam on small quadratics (Gaussian noise, 20000 replicas) vs Sol's linear comparison (10)
(D=1/(sigma+eps) on noise-dominated coords, sign on signal-dominated) and vs the frozen-P0 model (P0=1/sqrt(mu0^2+sigma^2)).
Prints R_S(eta) on a grid and each model's argmin. Also the quasistatic check of target 1 along a trajectory."""
import numpy as np
from scipy import integrate

rng = np.random.default_rng(1)
REPS = 20000


def adam_risk(H, x0, sig, eta_sched, p, q, eps, reps=REPS, track=None):
    d = len(x0)
    x = np.tile(x0, (reps, 1)).astype(float)
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    rec = []
    for s, eta in enumerate(eta_sched, 1):
        mu = x @ H
        g = mu + sig * rng.standard_normal(x.shape)
        m = p * m + (1 - p) * g
        v = q * v + (1 - q) * g * g
        U = (m / (1 - p ** s)) / (np.sqrt(v / (1 - q ** s)) + eps)
        if track is not None and s in track:
            rec.append((s, mu.mean(0), U.mean(0)))
        x = x - eta * U
    R = 0.5 * np.einsum('ri,ij,rj->r', x, H, x)
    return R.mean(), R.std() / np.sqrt(reps), rec


def linear_risk(H, x0, sig, eta_sched, p, D, u):
    """Sol eq. (10): exact mean/covariance propagation of the affine comparison system on (x, m)."""
    d = len(x0)
    I = np.eye(d)
    Dm = np.diag(D)
    z = np.concatenate([x0, np.zeros(d)])
    P = np.zeros((2 * d, 2 * d))
    G = np.diag(sig ** 2)
    for s, eta in enumerate(eta_sched, 1):
        k = eta / (1 - p ** s)
        T = np.block([[I - k * (1 - p) * Dm @ H, -k * p * Dm], [(1 - p) * H, p * I]])
        B = (1 - p) * np.vstack([-k * Dm, I])
        z = T @ z - eta * np.concatenate([u, np.zeros(d)])
        P = T @ P @ T.T + B @ G @ B.T
    xm = z[:d]
    return 0.5 * (xm @ H @ xm + np.trace(H @ P[:d, :d]))


def scenario(name, H, x0, sig, p, q, eps, S, etas, sched=None):
    H = np.asarray(H, float)
    x0 = np.asarray(x0, float)
    sig = np.asarray(sig, float)
    mu0 = H @ x0
    noise = np.abs(mu0) <= sig
    D_sol = np.where(noise, 1 / (sig + eps), 0.0)
    u_sol = np.where(noise, 0.0, mu0 / (np.abs(mu0) + eps))
    P0 = 1 / (np.sqrt(mu0 ** 2 + sig ** 2) + eps)
    w = np.ones(S) if sched is None else sched(S)
    print(f"== {name}: d={len(x0)} p={p} q={q} eps={eps} S={S} r0={np.round(mu0/sig,3)} noise-dominated={noise}")
    rows = []
    for eta in etas:
        ra, se, _ = adam_risk(H, x0, sig, eta * w, p, q, eps)
        rs = linear_risk(H, x0, sig, eta * w, p, D_sol, u_sol)
        rf = linear_risk(H, x0, sig, eta * w, p, P0, np.zeros_like(x0))
        rows.append((eta, ra, se, rs, rf))
        print(f"   eta={eta:.4g}  R_adam={ra:.5g}±{se:.2g}  R_sol10={rs:.5g}  R_frozen={rf:.5g}")
    rows = np.array(rows)
    ia, isol, ifr = np.argmin(rows[:, 1]), np.argmin(rows[:, 3]), np.argmin(rows[:, 4])
    print(f"   ARGMIN eta*: adam={rows[ia,0]:.4g}  sol10={rows[isol,0]:.4g} ({np.log2(rows[isol,0]/rows[ia,0]):+.2f} oct)"
          f"  frozen={rows[ifr,0]:.4g} ({np.log2(rows[ifr,0]/rows[ia,0]):+.2f} oct)")


def cosine(S, warm=0.1):
    s = np.arange(1, S + 1)
    Sw = max(1, int(warm * S))
    return np.where(s <= Sw, s / Sw, 0.5 * (1 + np.cos(np.pi * (s - Sw) / (S - Sw))))


g = lambda lo, hi, n=17: np.geomspace(lo, hi, n)
scenario("A noise-dominated 1D", [[1.0]], [0.3], [1.0], 0.9, 0.999, 1e-8, 200, g(1e-3, 0.3))
scenario("B signal-dominated 1D", [[1.0]], [10.0], [0.1], 0.9, 0.999, 1e-8, 50, g(0.01, 2.0))
scenario("C noise-dominated 1D, p=0 q=0.99", [[1.0]], [1.0], [3.0], 0.0, 0.99, 1e-8, 100, g(1e-3, 0.5))
Hd = np.array([[2.0, 0.6, 0.0, 0.1], [0.6, 1.0, 0.2, 0.0], [0.0, 0.2, 0.3, 0.05], [0.1, 0.0, 0.05, 0.05]])
scenario("D 4D non-diagonal, all noise-dominated", Hd, [0.2, -0.3, 0.5, 1.0], [1.0, 1.0, 0.5, 0.3], 0.9, 0.99, 1e-8, 100, g(1e-3, 0.3))
scenario("E 2D mixed signal/noise", [[1.0, 0.0], [0.0, 1.0]], [5.0, 0.2], [0.5, 1.0], 0.9, 0.999, 1e-8, 100, g(1e-3, 1.0))
scenario("F 2D stiff tiny-gradient coord (frozen-P0 pathology)", [[1.0, 0.0], [0.0, 1.0]], [1.0, 1e-3], [0.05, 1e-3], 0.9, 0.999, 1e-8, 100, g(1e-4, 0.3))
scenario("G 2D tiny-gradient coord, warmup+cosine", [[1.0, 0.0], [0.0, 1.0]], [1.0, 1e-3], [0.05, 1e-3], 0.9, 0.999, 1e-8, 100, g(1e-4, 0.3), sched=cosine)
scenario("H 3D signal-dominated init, long horizon", np.diag([1.0, 0.3, 0.1]), [3.0, 3.0, 3.0], [0.1, 0.1, 0.1], 0.9, 0.999, 1e-8, 300, g(1e-3, 0.3))

print("== target 1 along a trajectory: mean U_s vs F(E[mu_s]/sigma) (finite-s bias-corrected weights) and slow-v ==")


def F_finite(r, p, q, s):
    j = np.arange(s)
    a = (1 - p) * p ** j / (1 - p ** s)
    b = (1 - q) * q ** j / (1 - q ** s)
    f = lambda t: np.exp(-0.5 * np.sum(np.log1p(2 * t * b)) - r * r * np.sum(t * b / (1 + 2 * t * b))) * np.sum(a / (1 + 2 * t * b)) / np.sqrt(np.pi * t)
    return r * integrate.quad(lambda u: f(np.exp(u)) * np.exp(u), -40, 40, limit=400)[0]


for p, q, x0, sig, eta in [(0.9, 0.999, 3.0, 1.0, 0.01), (0.9, 0.99, 3.0, 1.0, 0.02), (0.0, 0.9, 2.0, 1.0, 0.02)]:
    _, _, rec = adam_risk(np.eye(1), np.array([x0]), np.array([sig]), np.full(300, eta), p, q, 0.0, track={5, 30, 100, 300})
    for s, mu, U in rec:
        r = mu[0] / sig
        print(f"   p={p} q={q} s={s}: E[mu]/sig={r:.3f}  E[U]={U[0]:.4f}  F_fixed-signal={F_finite(r, p, q, s):.4f}  slowv={r/np.sqrt(1+r*r):.4f}")
