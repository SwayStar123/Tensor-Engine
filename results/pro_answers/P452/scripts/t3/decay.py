"""T3 item 5: per-position alignment at growing batch P = B*T in the LRM (sign descent, small eta).

In the LRM the first-order change of l_v along one sign step on a batch of P positions is
-eta E|grad l_v| * a_v with a_v = cos(chi_v xi_v, sum_u chi_u xi_u) (n -> infinity, then t -> 0).
Checks: (1) finite-n check of the column identity <sign(sum_u chi_u x_u), x_v>/n -> sqrt(2/pi) <xi_v, m>/|m|;
(2) scaling of mean |a_v| with P for: Gaussian xi in d = 4 with coherent labels (y = sign xi_1), incoherent labels
(y = +-1 independent), one-hot with V >> P^2 (distinct tokens), one-hot with V = 50 (incoherent labels).
"""
import numpy as np

rng = np.random.default_rng(7)

# (1) finite-n check
n, d, P = 400_000, 4, 20
U = rng.standard_normal((n, d))
xi = rng.standard_normal((P, d))
chi = -np.sign(xi[:, 0])
m = chi @ xi
q = np.sign((U @ xi.T) @ chi)
fin = (q @ (U @ xi[:5].T)) / n
lim = np.sqrt(2 / np.pi) * xi[:5] @ m / np.linalg.norm(m)
print("finite-n check (n=4e5): ", np.round(fin, 4), " limit:", np.round(lim, 4))


def mean_abs_a(xis, chis):
    m = chis @ xis
    a = chis * (xis @ m) / (np.linalg.norm(xis, axis=1) * np.linalg.norm(m))
    return np.abs(a).mean()


print(f"{'P':>6} {'coh d=4':>9} {'incoh d=4':>10} {'1hot V>>P^2':>12} {'1hot V=50':>10}   (mean |a_v| over positions, 20 draws)")
for P in [10, 100, 1000, 10000]:
    r = {k: [] for k in range(4)}
    for rep in range(20):
        xi = rng.standard_normal((P, 4))
        r[0].append(mean_abs_a(xi, -np.sign(xi[:, 0])))
        r[1].append(mean_abs_a(xi, rng.choice([-1.0, 1.0], P)))
        # one-hot, all tokens distinct: xi_u = e_u
        lab = rng.choice([-1.0, 1.0], P)
        r[2].append(np.abs(1.0 / np.sqrt(P)))  # a_v = y_v * y_v / |N|, |N| = sqrt(P) exactly
        toks = rng.integers(0, 50, P)
        Nj = np.bincount(toks, weights=-lab, minlength=50)
        a = (-lab) * Nj[toks] / np.linalg.norm(Nj)
        r[3].append(np.abs(a).mean())
    print(f"{P:6d} " + " ".join(f"{np.mean(r[k]):10.4f}" for k in range(4)))
