"""Goal 3: boundary-layer (flip-surface) term of T_n = (1/n) sum_i sign(a_i + eps_n b_i).
(i) bounded density: sqrt n-Gaussian, mean 2 p_a(0) E[b|a=0], plus the linear term when eps_n is a CLT scalar.
(ii) a = Z1 Z2 (density K0/pi, log-singular): shift (2/pi) eps (log(2/eps) + 1 - gamma), rate sqrt(n)/log n.
(iii) a = Z^3: shift 2 p(0) eps^{1/3}, rate n^{-1/6}, non-Gaussian when eps is random."""
import numpy as np

rng = np.random.default_rng(3)
p0 = 1 / np.sqrt(2 * np.pi)
g = 0.5772156649


def run(n, reps, gen):
    return np.array([gen(n) for _ in range(reps)])


print('(i) a=Z, b=1+a^2, eps=n^-1/2: theory mean 2p(0)E[b|a=0] = %.4f, var 1' % (2 * p0))
for n in [10**3, 10**4, 10**5]:
    def gen(n):
        a = rng.standard_normal(n)
        return np.sqrt(n) * np.mean(np.sign(a + (1 + a**2) / np.sqrt(n)))
    z = run(n, 2000, gen)
    print('  n=%7d mean %.4f var %.4f' % (n, z.mean(), z.var()))

c = 2 * p0
print('(i\') a=Z, eps = zeta_n = mean(a_j) (CLT scalar of the same rows), b=1: theory mean 0, var 1 + c^2 + 2c E|Z| = %.4f'
      % (1 + c**2 + 2 * c * np.sqrt(2 / np.pi)))
for n in [10**3, 10**4, 10**5]:
    def gen(n):
        a = rng.standard_normal(n)
        return np.sqrt(n) * np.mean(np.sign(a + a.mean()))
    z = run(n, 2000, gen)
    print('  n=%7d mean %.4f var %.4f' % (n, z.mean(), z.var()))

print('(ii) a=Z1 Z2, eps=n^-1/2, b=1: theory sqrt(n)*shift = (2/pi)(0.5 log n + log 2 + 1 - gamma)')
for n in [10**3, 10**4, 10**5, 10**6]:
    def gen(n):
        a = rng.standard_normal(n) * rng.standard_normal(n)
        return np.sqrt(n) * np.mean(np.sign(a + 1 / np.sqrt(n)))
    z = run(n, 400, gen)
    print('  n=%8d mean %.4f (se %.4f) theory %.4f var %.4f' % (
        n, z.mean(), z.std() / 20, (2 / np.pi) * (0.5 * np.log(n) + np.log(2) + 1 - g), z.var()))

print('(ii\') a=Z1 Z2, eps = xi/sqrt n with xi ~ N(0,1) independent: (sqrt n/log n) T_n -> xi/pi; report sd ratio to 1/pi')
for n in [10**3, 10**4, 10**5, 10**6]:
    xs, ts = [], []
    for _ in range(300):
        xi = rng.standard_normal()
        a = rng.standard_normal(n) * rng.standard_normal(n)
        ts.append(np.sqrt(n) / np.log(n) * np.mean(np.sign(a + xi / np.sqrt(n))))
        xs.append(xi)
    xs, ts = np.array(xs), np.array(ts)
    print('  n=%8d corr(T,xi)=%.3f  slope (T on xi)=%.4f  [1/pi=%.4f; slope->1/pi as log n grows]' % (
        n, np.corrcoef(xs, ts)[0, 1], np.polyfit(xs, ts, 1)[0], 1 / np.pi))

print('(iii) a=Z^3, eps=n^-1/2, b=1: n^{1/6} T_n -> 2p(0) = %.4f; sqrt n T_n diverges' % (2 * p0))
for n in [10**3, 10**4, 10**5, 10**6]:
    def gen(n):
        z = rng.standard_normal(n)
        return np.mean(np.sign(z**3 + 1 / np.sqrt(n)))
    t = run(n, 200, gen)
    print('  n=%8d n^(1/6) mean T %.4f   sqrt(n) mean T %.3f' % (n, n**(1 / 6) * t.mean(), np.sqrt(n) * t.mean()))
