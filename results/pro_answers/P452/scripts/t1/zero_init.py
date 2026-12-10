"""T1 items 1, 5: zero-init readout gives a level-0 sequential cell.

rho_k = <y, dL/dy> / (rms y * rms(R^T chi)) at theta_{k-1}.  Prediction (t -> 0, any k >= 2):
sign / Adam / Lion: -E|Z^y0| / ||Z^y0|| (= -sqrt(2/pi) = -0.79788 for Gaussian y0); SGD: -1.
(a) B*T = 1, hidden W trained too (n = 3000, V = 5).  (b) V = n^{1/2} growing (n = 40000, V = 200), no hidden W.
"""
import numpy as np
from model import Net, train

d, lab = 3, 0
eta = {"U": 1.0, "W": 1.0, "R": 1.0}
xi = np.array([[1.0, -0.5, 0.8]])
xi = xi / np.linalg.norm(xi)


def rho(c):
    S = float((c["chi"] * c["z"]).sum())
    dyH = c["chi"][0] @ c["R"]
    return S / (np.sqrt((c["y"] ** 2).mean()) * np.sqrt((dyH ** 2).mean()))


def run(n, V, hidden, opt, t, km1, seed=7):
    net = Net(n, d, V, np.random.default_rng(seed), readout="zero", hidden=hidden)
    cs = []
    from model import Opt, lr_of
    o = Opt(opt)
    labels = np.array([lab])
    for m in range(km1 + 1):
        c = net.forward(xi)
        chi, dy, g = net.grads(c, labels)
        c["chi"], c["R"] = chi, net.p["R"].copy()
        cs.append(c)
        if m == km1:
            break
        U = o.direction({k: g[k] for k in net.train})
        for k in net.train:
            net.p[k] = net.p[k] - lr_of(k, t, eta, n, opt) * U[k]
    return cs[-1]


print("(a) n=3000, V=5, hidden trained: rho_k for k = 2, 3, 4")
for opt in ["sign", "adam", "lion", "sgd"]:
    for t in [0.1, 0.01, 0.001]:
        r = [rho(run(3000, 5, True, opt, t, km1)) for km1 in (1, 2, 3)]
        print(f"{opt:5s} t={t:g}: {np.round(r, 4)}")
print("(b) V = n^{1/2}: n=40000, V=200, input layer trained, no hidden W")
for opt in ["sign", "adam", "sgd"]:
    r = [rho(run(40000, 200, False, opt, 0.01, km1)) for km1 in (1, 2)]
    print(f"{opt:5s} t=0.01: {np.round(r, 4)}")
