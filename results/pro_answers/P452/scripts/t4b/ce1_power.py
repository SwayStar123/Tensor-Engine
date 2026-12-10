"""CE1 with psi(x) = x - sin x (psi' = 1 - cos x: double zeros). Prediction: sqrt(n) f2^(1) ~ -c n^{1/4} sign(zeta)|zeta|^{1/2}.
Prints M_n = mean(-sqrt(n) f2^(1) sign(zeta)) and M_n / n^{1/4} (should stabilise; ratio per decade 10^{1/4} = 1.778)."""
import sys
import numpy as np
sys.argv = [sys.argv[0], "cos"]
import ce1_log as ce

rng = np.random.default_rng(7)
for n, reps in [(1000, 300), (10000, 300), (100000, 150), (1000000, 40)]:
    z, o = ce.run(n, reps, rng)
    m = np.mean(-o * np.sign(z))
    se = np.std(-o * np.sign(z)) / np.sqrt(reps)
    print(f"n={n:>8d}: M_n={m:7.3f} (se {se:.3f})  M_n/n^(1/4)={m / n ** 0.25:.4f}")
