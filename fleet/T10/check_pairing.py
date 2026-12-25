"""F200-T10 numpy check: the pairing row for `non-lazy tensor` (see REPORT.md). Run: python fleet/T10/check_pairing.py

y_u = W x_u over B uses, L = mean_u loss_u, ghat_u = dL/dy_u, G = sum_u ghat_u x_u^T, dW = -lr T(G), dy_u = dW x_u.
Pairing identity: <ghat, dy> = <G, dW>, so ||dy|| = lr <G,T(G)> / (rho ||ghat||), rho = cos(-dy, ghat) in (0, 1].
"""
import numpy as np

LR = 1e-3
rng = np.random.default_rng(0)


def sgd(G):
    return G


def sign(G):
    return np.sign(G)


def adam(eps):
    return lambda G: G / (np.abs(G) + eps)


def muon(G):
    u, s, vt = np.linalg.svd(G, full_matrices=False)
    keep = s > 1e-12 * max(s[0], 1e-300)
    return u[:, keep] @ vt[keep]


def step(T, g, x):
    """g: (B, m) per-sample cotangents (ghat = g / B), x: (B, n). Returns lower bound LB, actual ||dy||, rho."""
    ghat = g / len(g)
    G = ghat.T @ x
    dy = -LR * x @ T(G).T
    gain = LR * np.sum(G * T(G))
    actual, gn = np.linalg.norm(dy), np.linalg.norm(ghat)
    assert abs(np.sum(ghat * dy) + gain) <= 1e-9 * gn * actual, "pairing identity"
    lb = gain / gn
    assert lb <= actual * (1 + 1e-9), "lower bound"
    return lb, actual, (lb / actual if actual else float("nan"))


def slope(xs, ys):
    return np.polyfit(np.log(xs), np.log(ys), 1)[0]


def flat(v):
    return np.abs(v).sum() / (np.sqrt(v.size) * np.linalg.norm(v))


def mean(f, reps=8):
    return np.mean([f() for _ in range(reps)], axis=0)


WIDTHS = [64, 128, 256, 512]
print("== 1. single use (B=1), Gaussian g and x: rho (pairing tightness) and tau = actual / budget U ==")
budget = {"sgd": lambda g, x: LR * np.linalg.norm(g) * np.linalg.norm(x) ** 2,
          "sign": lambda g, x: LR * np.sqrt(g.size) * np.sqrt(x.size) * np.linalg.norm(x),
          "adam(eps=rms G)": lambda g, x: LR * np.sqrt(g.size) * np.sqrt(x.size) * np.linalg.norm(x),
          "muon": lambda g, x: LR * np.linalg.norm(x)}
expect = {"sgd": (1, 1), "sign": (np.sqrt(2 / np.pi), np.sqrt(2 / np.pi)), "muon": (1, 1)}
for name in budget:
    rows = []
    for N in WIDTHS:
        def one():
            g, x = rng.normal(size=(1, N)) / np.sqrt(N), rng.normal(size=(1, N))
            T = {"sgd": sgd, "sign": sign, "muon": muon}.get(name) or adam(np.sqrt(np.mean((g.T @ x) ** 2)))
            lb, actual, rho = step(T, g, x)
            return rho, actual / budget[name](g, x)
        rows.append(mean(one))
    rho, tau = np.array(rows).T
    print(f"{name:16s} rho={rho[-1]:.4f} tau={tau[-1]:.4f} slopes in N: rho {slope(WIDTHS, rho):+.3f} tau {slope(WIDTHS, tau):+.3f}")
    assert abs(slope(WIDTHS, rho)) < 0.03 and abs(slope(WIDTHS, tau)) < 0.03, name
    if name in expect:
        assert np.allclose((rho[-1], tau[-1]), expect[name], atol=0.02), name

print("== 2. batch (independent samples, N=256): per-sample rms move relative to the B=1 budget ==")
N, BS = 256, [1, 2, 4, 8, 16, 32]
for name, T, want in [("sgd", sgd, -1.0), ("sign", sign, -0.5), ("muon", muon, 0.0)]:
    taus, rhos = [], []
    for B in BS:
        def one():
            g, x = rng.normal(size=(B, N)) / np.sqrt(N), rng.normal(size=(B, N))
            lb, actual, rho = step(T, g, x)
            return rho, actual / np.sqrt(B) / budget[name](g[:1], x[:1])
        r, t = mean(one)
        rhos.append(r)
        taus.append(t)
    s = slope(BS, taus)
    print(f"{name:5s} tau slope in B {s:+.3f} (derived {want:+.1f}); rho at B=32: {rhos[-1]:.3f}")
    assert abs(s - want) < 0.12, name
B = 32
g = np.tile(rng.normal(size=(1, N)) / np.sqrt(N), (B, 1))
x = np.tile(rng.normal(size=(1, N)), (B, 1)) + 0.1 * rng.normal(size=(B, N))
tau = step(sgd, g, x)[1] / np.sqrt(B) / budget["sgd"](g[:1], x[:1])
print(f"sgd, coherent samples (shared g and x mean), B=32: tau={tau:.3f} (no 1/B dilution)")
assert tau > 0.9

print("== 3. negative controls ==")
# (a) parameter gradient cancels although the output cotangent attains: a gain read by a normaliser.
rs, moves = [], []
for N in WIDTHS:
    z = rng.normal(size=N)
    gamma = 1.3
    y = gamma * z
    c = rng.normal(size=N)                      # downstream cotangent on normalise(y) = sqrt(N) y / ||y||
    r = np.linalg.norm(y)
    g = np.sqrt(N) * (c - y * (c @ y) / r ** 2) / r
    G = g @ z                                   # dL/dgamma
    rs.append(np.sqrt(np.mean(g ** 2)))
    moves.append(abs(LR * G) * np.linalg.norm(z))
    assert abs(G) < 1e-10 * np.linalg.norm(g) * np.linalg.norm(z)
print(f"(a) gain before a normaliser: rms g = {rs[-1]:.3f} (slope {slope(WIDTHS, rs):+.3f}: attained), dL/dgamma = 0, move = {moves[-1]:.1e}")
x1 = rng.normal(size=(1, 64))
g1 = rng.normal(size=(1, 64))
lb, actual, _ = step(sgd, np.vstack([g1, -g1]), np.vstack([x1, x1]))
single = step(sgd, g1, x1)[1]
print(f"(a') two uses, x2 = x1, g2 = -g1: move / one use's move = {actual / single:.1e}")
assert actual < 1e-12 * single

# (b) sparse cotangent (cross-entropy p - onehot over V classes), sign step: pairing loses sqrt(V), tensor still moves.
VS, rhos, taus = [64, 256, 1024, 4096], [], []
for V in VS:
    def one():
        p = np.exp(rng.normal(size=V))
        p /= p.sum()
        g = p.copy()
        g[0] -= 1
        g, x = g[None], rng.normal(size=(1, 128))
        lb, actual, rho = step(sign, g, x)
        return rho, actual / budget["sign"](g, x)
    r, t = mean(one)
    rhos.append(r)
    taus.append(t)
print(f"(b) CE cotangent, sign: rho slope in V {slope(VS, rhos):+.3f} (derived -0.5), tau slope {slope(VS, taus):+.3f} (tensor still moves)")
assert abs(slope(VS, rhos) + 0.5) < 0.05 and abs(slope(VS, taus)) < 0.03

# (c) gradient N^-1 below its predicted scale: lr (and Adam's eps) set from the predicted scale.
for name, want in [("sgd", -1.0), ("adam", -1.0), ("sign", 0.0), ("muon", 0.0)]:
    taus = []
    for N in WIDTHS:
        def one():
            pred = rng.normal(size=(1, N)) / np.sqrt(N)
            x = rng.normal(size=(1, N))
            g = pred / N
            T = {"sgd": sgd, "sign": sign, "muon": muon}.get(name) or adam(np.sqrt(np.mean((pred.T @ x) ** 2)))
            key = "adam(eps=rms G)" if name == "adam" else name
            return step(T, g, x)[1] / budget[key](pred, x)
        taus.append(mean(one))
    s = slope(WIDTHS, taus)
    print(f"(c) small-but-nonzero gradient, {name:5s}: tau slope in N {s:+.3f} (derived {want:+.1f})")
    assert abs(s - want) < 0.04, name

# (d) cut condition for the total change: h = W1 x, y = W2 h, SGD on both.
n = 96
x, t = rng.normal(size=n), rng.normal(size=n)
W1 = rng.normal(size=(n, n)) / np.sqrt(n)
W2 = np.linalg.qr(rng.normal(size=(n, n)))[0]
h = W1 @ x
g = W2 @ h - t


def total(c):
    """Loss 1/2 ||y - t||^2 + <c, h>: c != 0 gives W1 a path to the loss around y."""
    G2, G1 = np.outer(g, h), np.outer(W2.T @ g + c, x)
    own, upstream = -LR * G2 @ h, -LR * W2 @ G1 @ x
    return own, own + upstream, LR * (np.sum(G1 ** 2) + np.sum(G2 ** 2))


own, tot, gains = total(np.zeros(n))
assert np.isclose(-g @ tot, gains)
assert np.linalg.norm(tot) >= gains / np.linalg.norm(g) > 0
print(f"(d) cut holds: <g, dy_total> = -(sum of gains); ||dy_total|| / ||dy_own|| = {np.linalg.norm(tot) / np.linalg.norm(own):.3f} >= pairing bound")
a = (h @ h) / (x @ x)
own, tot, gains = total(-(1 + a) * W2.T @ g)
print(f"(d') cut fails (skip path, both parameters descend, gains {gains:.2e} > 0): ||dy_total|| / ||dy_own|| = {np.linalg.norm(tot) / np.linalg.norm(own):.1e}")
assert gains > 0 and np.linalg.norm(tot) < 1e-10 * np.linalg.norm(own)

# (e) no descent alignment: the bound is vacuous, not false.
g, x = rng.normal(size=(1, 64)), rng.normal(size=(1, 64))
G = g.T @ x
R = rng.normal(size=G.shape)
R -= G * np.sum(R * G) / np.sum(G * G)
dy = -LR * x @ R.T
print(f"(e) update orthogonal to G (stale momentum): <G,T> = {np.sum(G * R):.1e}, bound 0, actual move {np.linalg.norm(dy):.2e}")
assert abs(np.sum(G * R)) < 1e-9 and np.linalg.norm(dy) > 0
print("ALL CHECKS PASSED")
