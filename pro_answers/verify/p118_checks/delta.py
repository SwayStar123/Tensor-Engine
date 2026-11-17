"""Delta rule: (6.1) tangent scan, (6.2) reverse scan, KDA (6.3), (6.4), (6.7), Th 9 (6.10)-(6.11), sphere moments, (6.14)-(6.15)."""
import numpy as np
from itertools import permutations
from common import check, summary

rng = np.random.default_rng(4)
T, dk, dv = 6, 4, 3


def scan(q, k, v, a, b, kda=False):
    S = np.zeros((dv, dk))
    Ss, os_ = [], []
    for t in range(T):
        A = np.eye(dk) - b[t] * np.outer(k[t], k[t])
        St = (a[t][:, None] * S if kda else a[t] * S)   # KDA: left-diagonal (per value channel) decay
        S = St @ A + b[t] * np.outer(v[t], k[t])
        Ss.append(S)
        os_.append(S @ q[t])
    return np.array(Ss), np.array(os_)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


q, k = unit(rng.normal(size=(T, dk))), unit(rng.normal(size=(T, dk)))
v = rng.normal(size=(T, dv))
a, b = rng.uniform(0.5, 1, T), rng.uniform(0.1, 0.9, T)
Ss, os_ = scan(q, k, v, a, b)

# Th 9: unrolled sum and B_t recurrence
errU, errB = 0, 0
Bm = np.zeros((0, 0))
for t in range(T):
    A_ = [np.eye(dk) - b[s] * np.outer(k[s], k[s]) for s in range(T)]
    tot = np.zeros((dv, dk))
    for j in range(t + 1):
        P = np.eye(dk)
        for s in range(j + 1, t + 1):
            P = P @ A_[s]
        tot += b[j] * np.prod(a[j + 1:t + 1]) * np.outer(v[j], k[j]) @ P
    errU = max(errU, np.abs(tot - Ss[t]).max())
    if t == 0:
        Bm = np.array([[b[0]]])
    else:
        Kp = k[:t].T
        top = np.hstack([a[t] * Bm, (-a[t] * b[t] * Bm @ (Kp.T @ k[t]))[:, None]])
        Bm = np.vstack([top, np.hstack([np.zeros(t), [b[t]]])])
    errB = max(errB, np.abs(v[:t + 1].T @ Bm @ k[:t + 1] - Ss[t]).max())
check("Th9 (6.10) unrolled scan", errU < 1e-12, f"max err {errU:.1e}")
check("Th9 (6.11) S_t = V_t B_t K_t^T recurrence", errB < 1e-12, f"max err {errB:.1e}")
check("Th9 rank bound", all(np.linalg.matrix_rank(Ss[t]) <= min(dv, dk, t + 1) for t in range(T)), "rank S_t <= min(dv,dk,t+1)")


# (6.2) reverse scan vs finite differences of L = sum_t obar_t . o_t, for GDN and KDA
def loss(q, k, v, a, b, ob, kda=False):
    return (scan(q, k, v, a, b, kda)[1] * ob).sum()


def reverse(q, k, v, a, b, ob, kda=False):
    Ss, _ = scan(q, k, v, a, b, kda)
    Sprev = [np.zeros((dv, dk))] + list(Ss[:-1])
    G = np.zeros((dv, dk))
    out = {n: [] for n in ["q", "k", "v", "a", "b"]}
    for t in reversed(range(T)):
        A = np.eye(dk) - b[t] * np.outer(k[t], k[t])
        if t + 1 < T:
            An = np.eye(dk) - b[t + 1] * np.outer(k[t + 1], k[t + 1])
            fut = G @ An.T                                    # G_{t+1} A_{t+1}^T
            fut = a[t + 1][:, None] * fut if kda else a[t + 1] * fut
        else:
            fut = 0
        G = np.outer(ob[t], q[t]) + fut
        St = a[t][:, None] * Sprev[t] if kda else a[t] * Sprev[t]
        e = v[t] - St @ k[t]
        out["q"].append(Ss[t].T @ ob[t])
        out["v"].append(b[t] * G @ k[t])
        out["b"].append(e @ G @ k[t])
        out["a"].append(np.diag(G @ (Sprev[t] @ A).T) if kda else np.sum(G * (Sprev[t] @ A)))
        out["k"].append(b[t] * G.T @ e - b[t] * St.T @ G @ k[t])
    return {n: np.array(x[::-1]) for n, x in out.items()}


for kda in [False, True]:
    aa = rng.uniform(0.5, 1, (T, dv)) if kda else a
    ob = rng.normal(size=(T, dv))
    g = reverse(q, k, v, aa, b, ob, kda)
    args = dict(q=q, k=k, v=v, a=aa, b=b)
    h = 1e-6
    worst = 0
    for name in args:
        X = args[name]
        fd = np.zeros_like(X, dtype=float)
        for idx in np.ndindex(X.shape):
            Xp, Xm = X.copy().astype(float), X.copy().astype(float)
            Xp[idx] += h
            Xm[idx] -= h
            fd[idx] = (loss(**{**args, name: Xp}, ob=ob, kda=kda) - loss(**{**args, name: Xm}, ob=ob, kda=kda)) / (2 * h)
        worst = max(worst, np.abs(fd - g[name]).max())
    check(f"(6.2){' KDA (6.3) left-diagonal' if kda else ''} reverse-scan gradients q,k,v,alpha,beta", worst < 1e-7, f"max err {worst:.1e}")

# (6.4) RMS derivative, (6.7) clamped L2 derivative
o = rng.normal(size=dv)
eN = 0.3
Nf = lambda o: o / np.sqrt(o @ o / dv + eN)
s = np.sqrt(o @ o / dv + eN)
J = np.eye(dv) / s - np.outer(o, o) / (dv * s ** 3)
fd = np.array([(Nf(o + 1e-6 * e) - Nf(o - 1e-6 * e)) / 2e-6 for e in np.eye(dv)]).T
check("(6.4) RMS_eps Jacobian", np.abs(J - fd).max() < 1e-8, f"max err {np.abs(J-fd).max():.1e}")
dl = 0.5
nu = lambda x: x / max(np.linalg.norm(x), dl)
for x in [rng.normal(size=dk) * 0.05, rng.normal(size=dk) * 3]:
    u = x / np.linalg.norm(x)
    J = np.eye(dk) / dl if np.linalg.norm(x) < dl else (np.eye(dk) - np.outer(u, u)) / np.linalg.norm(x)
    fd = np.array([(nu(x + 1e-7 * e) - nu(x - 1e-7 * e)) / 2e-7 for e in np.eye(dk)]).T
    check(f"(6.7) clamped L2 Jacobian |x|={np.linalg.norm(x):.2f}", np.abs(J - fd).max() < 1e-6 and np.linalg.norm(J, 2) <= 1 / dl + 1e-12, f"max err {np.abs(J-fd).max():.1e}")

# sphere moments: E U_i1..U_i2m = sum pairings / d(d+2)...(d+2m-2)
d = 3
U = unit(rng.normal(size=(2_000_000, d)))
for idx in [(0, 0, 0, 0), (0, 0, 1, 1), (0, 0, 0, 0, 1, 1), (0, 1, 0, 1, 2, 2)]:
    m = len(idx) // 2
    def pairings(lst):
        if not lst:
            yield []
            return
        f = lst[0]
        for i in range(1, len(lst)):
            for rest in pairings(lst[1:i] + lst[i + 1:]):
                yield [(f, lst[i])] + rest
    num = sum(all(idx[x] == idx[y] for x, y in pr) for pr in pairings(list(range(len(idx)))))
    pred = num / np.prod([d + 2 * j for j in range(m)])
    val = np.prod(U[:, list(idx)], axis=1)
    z = (val.mean() - pred) / (val.std() / np.sqrt(val.size))
    check(f"sphere moment {idx}", abs(z) < 4, f"pred {pred:.5f} MC {val.mean():.5f} z={z:.2f}")

# (6.14)-(6.15) structural bounds over random draws with ||q||,||k||<=1, alpha,beta in [0,1]
worst = {"S": 0, "v": 0, "q": 0, "b": 0, "a": 0, "k": 0}
for _ in range(300):
    q = unit(rng.normal(size=(T, dk))) * rng.uniform(0, 1, (T, 1))
    k = unit(rng.normal(size=(T, dk))) * rng.uniform(0, 1, (T, 1))
    v = rng.normal(size=(T, dv)) * rng.uniform(0.1, 3)
    a, b = rng.uniform(0, 1, T), rng.uniform(0, 1, T)
    Ss, os_ = scan(q, k, v, a, b)
    cs = np.cumsum(np.linalg.norm(v, axis=1))
    worst["S"] = max(worst["S"], max(np.linalg.norm(Ss[t]) / cs[t] for t in range(T)))
    t = T - 1
    h = 1e-6
    for j in range(T):
        def jac(name, dim):
            cols = []
            for e in np.eye(dim):
                args = dict(q=q.copy(), k=k.copy(), v=v.copy(), a=a.copy(), b=b.copy())
                if name in "ab":
                    args[name][j] += h
                else:
                    args[name][j] = args[name][j] + h * e
                op = scan(**args)[1][t]
                args[name][j] -= 2 * h if name in "ab" else 0
                if name not in "ab":
                    args[name][j] = args[name][j] - 2 * h * e
                om = scan(**args)[1][t]
                cols.append((op - om) / (2 * h))
                if name in "ab":
                    break
            return np.array(cols).T
        worst["v"] = max(worst["v"], np.linalg.norm(jac("v", dv), 2))
        worst["k"] = max(worst["k"], np.linalg.norm(jac("k", dk), 2) / (2 * cs[j]))
        worst["b"] = max(worst["b"], np.linalg.norm(jac("b", 1)) / cs[j])
        if j > 0:
            worst["a"] = max(worst["a"], np.linalg.norm(jac("a", 1)) / cs[j - 1])
    Jq = Ss[t]
    worst["q"] = max(worst["q"], np.linalg.norm(Jq, 2) / cs[t])
check("(6.14)-(6.15) structural bounds", max(worst.values()) <= 1 + 1e-6, "max ratio to bound: " + ", ".join(f"{k_}={x:.3f}" for k_, x in worst.items()))
summary()
