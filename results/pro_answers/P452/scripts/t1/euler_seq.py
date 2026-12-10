"""T1 item 1: sequential expansion S_{k-1} = <chi0,z0> - (k-1) t D + o(t) + O(t/sqrt n + t^2), B*T = 1, Gaussian readout.

Checks (a) the exact Euler identity <y, dL/dy> = <chi, z>; (b) (S_{k-1} - S_0)/((k-1) t) -> -D_n (finite-n descent
coefficient) for every optimizer; (c) sqrt(n) <chi_0, z_0> has std ||chi_ring|| (exact Gaussian). Seeds fixed.
"""
import numpy as np
from model import Net, train, descent_coeff

V, d, lab = 5, 3, 0
eta = {"U": 1.0, "W": 1.0, "R": 1.0}
xi = np.array([[1.0, -0.5, 0.8]])
xi = xi / np.linalg.norm(xi)
labels = np.array([lab])

print("(a,b) opt, n, k-1, t, euler_err, S0, (S_{k-1}-S0)/((k-1)t), -D_n, rel.err")
for opt in ["sign", "adam", "lion", "sgd"]:
    for n in [1000, 4000]:
        for km1 in [1, 3]:
            for t in [0.1, 0.03, 0.01, 0.001]:
                net = Net(n, d, V, np.random.default_rng(12345))
                cs = train(net, xi, labels, t, km1, opt, eta)
                # D_n from the init gradients (recomputed on a fresh copy of theta_0)
                net0 = Net(n, d, V, np.random.default_rng(12345))
                c0 = net0.forward(xi)
                _, _, g0 = net0.grads(c0, labels)
                Dn = descent_coeff(net0, g0, eta, opt)
                S = [float((c["chi"] * c["z"]).sum()) for c in cs]
                eul = max(abs(float((c["y"] * c["dy"]).sum()) - s) for c, s in zip(cs, S))
                x = (S[-1] - S[0]) / (km1 * t)
                print(f"{opt:5s} {n:5d} {km1} {t:6.3f} {eul:.1e} {S[0]: .5f} {x: .5f} {-Dn: .5f} {abs(x + Dn) / Dn:.3f}")

print("(c) sqrt(n) <chi0, z0> over 400 seeds, n = 2000, no hidden matrix; predicted std", np.sqrt((V - 1) / V))
vals = []
for s in range(400):
    net = Net(2000, d, V, np.random.default_rng(1000 + s), hidden=False)
    c = net.forward(xi)
    chir = np.full(V, 1.0 / V)
    chir[lab] -= 1
    vals.append(np.sqrt(2000) * float(chir @ c["z"][0]))
vals = np.array(vals)
print(f"mean {vals.mean(): .4f}  std {vals.std(): .4f}")
