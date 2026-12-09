"""Counterexample to Thm 2(ii)'s centring for n-dependent (blown-up) row functions.
b_n = mean(v) (degenerate, zeta_n = sqrt(n) b_n => N(0,1)); continuation rows sign(b_n m_i + b_n^2), m iid N(0,1):
h_n(omega; u) = sign(u m + u^2/sqrt(n)) -> h(omega; u) = sign(u m) (Setup of Thm 2 allows this).
Second-generation scalar b'_n = mean_i sign(b_n m_i + b_n^2): F_{b'}(u) = E sign(u m) = 0 for all u.
Thm 2(ii) as stated: sqrt(n) b'_n => G IF_{b'}(.; zeta) = sign(zeta) * N(0,1), so P(b'_n > 0) -> 1/2.
Actual: sqrt(n) b'_n = sign(zeta) G_n sign(m) + 2 p(0) |zeta| + o_P(1); P(b'_n > 0) -> 1/2 + arctan(2p(0))/pi."""
import numpy as np
rng = np.random.default_rng(3)
c = 2 / np.sqrt(2 * np.pi)
print('predicted P(b\'>0) = %.4f; mean sqrt(n) b\' = c E|Z| = %.4f' % (0.5 + np.arctan(c) / np.pi, c * np.sqrt(2 / np.pi)))
for n, reps in [(10_000, 4000), (100_000, 2000)]:
    out = []
    for _ in range(reps):
        v, mm = rng.standard_normal(n), rng.standard_normal(n)
        b = v.mean()
        out.append(np.sign(b * mm + b * b).mean())
    z = np.sqrt(n) * np.array(out)
    print('n=%6d reps=%d  P(b\'>0)=%.4f (se %.4f)  mean sqrt n b\' = %.4f (se %.4f)' % (
        n, reps, (z > 0).mean(), np.sqrt(0.25 / reps), z.mean(), z.std() / np.sqrt(reps)), flush=True)
