"""F200-G53: batch response of the shipped LAMB / LARS steps (`tensor_engine.relative`) at fixed state.

Fixed weight W and mean gradient mu; the batch-mean gradient is g_t = mu + sigma xi_t / sqrt(B) (xi iid N(0, I): the
exact law of a mean of B Gaussian per-sample gradients). The shipped transform runs to its stationary state with W
held, then the step u_t (per unit lr) is read: drift = E<u, mu^> / ||W|| (against the same noise at mu = 0, whose
drift is 0 by symmetry: a control variate) and norm = ||u|| / ||W||. Log-log slopes against B are compared with the derivation in REPORT.md:
  noise-dominated  (B ||mu||^2 << c d sigma^2): drift = ||mu|| sqrt(B) / (sigma sqrt(c d)), slope 1/2
  signal-dominated (B ||mu||^2 >> c d sigma^2): drift = 1 (LARS), ||mu||_1 / (sqrt(d) ||mu||_2) (LAMB), slope 0
with c = (1 - beta1) / (1 + beta1), and ||u|| = ||W|| at every B.
Run: python -m fleet.G53.check   (exit 1 on a miss)."""
import math
import sys

import torch

from tensor_engine.relative import LAMB, LARS

D_OUT, D_IN = 32, 32
D = D_OUT * D_IN
SIGMA = 1.0
BETAS = (0.9, 0.999)
C = (1 - BETAS[0]) / (1 + BETAS[0])
EPS = 1e-12
BATCHES = (16, 64, 256, 1024, 4096)
BURN, READ = 3000, 3000       # burn-in covers the second-moment memory 1 / (1 - beta2) = 1000 three times
SEEDS = (0, 1, 2)
# snr = B ||mu||^2 / (c d sigma^2) at the smallest and the largest batch
REGIMES = {"noise": 1e-2 / BATCHES[-1], "signal": 1e6 / BATCHES[0]}
SLOPE = {"noise": 0.5, "signal": 0.0}
TOL = 0.03


def run(optimizer, mu, weight, batch, seed):
    gen = torch.Generator().manual_seed(1000 * seed + batch)
    state, null, mu_hat, w_norm = {}, {}, mu / mu.norm(), weight.norm()
    drift = norm = 0.0
    for t in range(1, BURN + READ + 1):
        noise = SIGMA / math.sqrt(batch) * torch.randn(mu.shape, generator=gen, dtype=mu.dtype)
        u = optimizer.transform.execute(mu + noise, state, t, BETAS, EPS, weight=weight)
        u0 = optimizer.transform.execute(noise, null, t, BETAS, EPS, weight=weight)
        if t > BURN:
            drift += float(((u - u0) * mu_hat).sum() / w_norm) / READ
            norm += float(u.norm() / w_norm) / READ
    return drift, norm


def slope(xs, ys):
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def predicted(name, regime, mu, batch):
    if regime == "noise":
        return float(mu.norm()) * math.sqrt(batch) / (SIGMA * math.sqrt(C * D))
    return 1.0 if name == "lars" else float(mu.abs().sum() / (math.sqrt(D) * mu.norm()))


def main():
    torch.set_default_dtype(torch.float64)
    failed = False
    for name, optimizer in (("lamb", LAMB), ("lars", LARS)):
        for regime, snr_per_batch in REGIMES.items():
            for seed in SEEDS:
                gen = torch.Generator().manual_seed(seed)
                weight = torch.randn(D_OUT, D_IN, generator=gen) / math.sqrt(D_IN)
                mu = torch.randn(D_OUT, D_IN, generator=gen)
                mu *= math.sqrt(snr_per_batch * C * D) * SIGMA / mu.norm()
                rows = [run(optimizer, mu, weight, b, seed) for b in BATCHES]
                drifts, norms = [r[0] for r in rows], [r[1] for r in rows]
                s = slope(BATCHES, drifts)
                ratio = [d / predicted(name, regime, mu, b) for d, b in zip(drifts, BATCHES)]
                ok = (abs(s - SLOPE[regime]) < TOL and all(abs(n - 1) < 1e-9 for n in norms)
                      and all(abs(r - 1) < 0.05 for r in ratio))
                failed |= not ok
                print(f"{name} {regime:6s} seed {seed}: drift slope {s:+.3f} (derived {SLOPE[regime]:+.1f}); "
                      f"drift / derived {min(ratio):.3f}..{max(ratio):.3f}; ||u||/||W|| {min(norms):.6f}.."
                      f"{max(norms):.6f}  {'ok' if ok else 'MISS'}")
    # the crossover: one mu, snr from 1e-2 to 1e2 over the batch range (no slope is derived inside it)
    for name, optimizer in (("lamb", LAMB), ("lars", LARS)):
        gen = torch.Generator().manual_seed(0)
        weight = torch.randn(D_OUT, D_IN, generator=gen) / math.sqrt(D_IN)
        mu = torch.randn(D_OUT, D_IN, generator=gen)
        mu *= math.sqrt(1e-2 / 16 * C * D) * SIGMA / mu.norm()
        batches = (16, 160, 1600, 16000, 160000)
        drifts = [run(optimizer, mu, weight, b, 0)[0] for b in batches]
        local = [math.log(drifts[i + 1] / drifts[i]) / math.log(10) for i in range(4)]
        print(f"{name} crossover snr 1e-2..1e2: local drift slopes " + " ".join(f"{x:+.2f}" for x in local))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
