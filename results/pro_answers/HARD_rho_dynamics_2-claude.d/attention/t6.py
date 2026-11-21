import numpy as np
from math import sqrt, pi, asin
from rec import bounds, rec
u = np.exp(np.linspace(np.log(1e-3), np.log(1e4), 200001)); s = np.sqrt(1 + u * u); a = np.arcsinh(u)
f = u * u * (u * s + a) / (u * s - a)
print("u^2/(1-h(u)) increasing on [1e-3,1e4]:", bool(np.all(np.diff(f) > 0)), " min rel. increment", (np.diff(f) / f[:-1]).min(), " value at 1e-3:", f[0])
# law-E a priori bound on x = cL gamma/sqrt(q0): largest x with x^2 * lower(x, yhat) <= 2 (gamma^2/q0) chat^2, constants at y -> 0 and at yhat
sV, sO, q0 = 1.1, .9, 1.0
for (eV, eO, rb, chat) in ((.3636, .5556, .475, 1.0), (.3636, .5556, .475, 3.0), (.1, .1, .475, 3.0)):
    g = sV * sO; L = 10 ** 6
    xs = np.exp(np.linspace(-3, 12, 4000))
    ok = [x for x in xs if x * x * bounds(L, x * sqrt(q0) / (L * g), rb, sV, sO, eV, eO, q0)[0] <= 2 * g * g * chat ** 2 / q0]
    print(f"e=({eV},{eO}) rb={rb} chat={chat}: proved asymptotic (y->0) bound cL <= {max(ok) / g:.1f}; trivial lower bound cL >= {chat}")
# sign-mean prediction for the large-makeup limit of MLP-containing units (C.4)
s1, s2, e2abs = 1.2, 1.3, 0.7
def pred(sbar, extra_noise=0.0):
    num = e2abs ** 2 * sbar ** 2 * s1 ** 2 / (2 * pi)
    return num / (s1 ** 2 * s2 ** 2 / 2 + extra_noise + num)
rng = np.random.default_rng(0)
def sbar(chi, rc, M=400000):
    S = len(chi); z = rng.standard_normal((M, S)) @ np.linalg.cholesky(rc + (1 - rc) * np.eye(S)).T
    return np.sign(np.maximum(z, 0) @ np.array(chi)).mean()
for chi in ((1, 1), (1, -.3), (1, -1), (1, 1, 1, 1), (1, -.5, 2, 1), (1, -1, 1, -1)):
    sb = sbar(chi, .3)
    print(f"chi={chi}: sbar {sb:+.4f}  predicted rho(c0->inf): MLP-only {pred(sb):.5f}   attention+MLP unit {pred(sb, (1.1 * .9) ** 2):.5f}")
