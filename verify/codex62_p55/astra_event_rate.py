"""Rate of Lemma 3's forward event in astra's Theorem 2 at delta = theta/n (float64 suffices for signs).

Per unconditioned initialisation, counts rows whose preactivation sign is not constant over the five
samples (mu_all, per network) and rows of block 1 of astra's exceptional type (negative on samples 0..3,
z_4 in [delta/4, 2 delta]; mu_exc). For small theta the event probability is ~ mu_exc * exp(-mu_all) (both linear in theta), so
it is bounded below in n iff both rates are n-independent.
"""
import argparse
import numpy as np
from common import block_fwd

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, nargs="+", default=[64, 256, 1024, 4096])
ap.add_argument("--trials", type=int, nargs="+", default=[200, 60, 15, 4])
ap.add_argument("--theta", type=float, default=1.0)
ap.add_argument("--L", type=int, default=64)
args = ap.parse_args()
print(f"# L={args.L} c=1/8 rho=1 delta={args.theta}/n kind=astra")
print("n trials mu_all/theta mu_exc/theta P_max=max_theta theta*a*exp(-theta*b)=a/(b*e) with a=mu_exc/theta, b=mu_all/theta")
for n, T in zip(args.n, args.trials):
    delta = args.theta / n
    v = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    ks = np.arange(5) * delta
    tot = exc = 0
    for t in range(T):
        rng = np.random.default_rng([7, n, t])
        h = np.outer(np.ones(n), np.cos(ks)) + np.outer(v, np.sin(ks))
        for j in range(args.L):
            Wa = rng.standard_normal((n, n)) / np.sqrt(n)
            Wb = rng.standard_normal((n, n)) / np.sqrt(n)
            z = Wa @ h
            tot += np.sum(~(np.all(z > 0, 1) | np.all(z < 0, 1)))
            if j == 1:
                exc += np.sum(np.all(z[:, :4] < 0, 1) & (z[:, 4] >= delta / 4) & (z[:, 4] <= 2 * delta))
            h, _ = block_fwd(h, np.ones(n), Wa, Wb, 1 / 8, 1.0, "astra")
    mu_all, mu_exc = tot / T, exc / T
    print(f"{n} {T} {mu_all/args.theta:.3f} {mu_exc/args.theta:.4f} {(mu_exc/mu_all)/np.e:.2e}", flush=True)
