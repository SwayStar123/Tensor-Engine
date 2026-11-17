import sys
import numpy as np
sys.path.insert(0, '/home/user/wtv/pro_answers/verify/p121_checks')
from ns import p, dp, ns_matrix, q  # noqa

FAILS = 0


def report(name, ok, info=''):
    global FAILS
    if not ok:
        FAILS += 1
    print(('PASS ' if ok else 'FAIL ') + name + ('  | ' + info if info else ''), flush=True)


def zcheck(name, mc, se, formula, k=4.0):
    z = (mc - formula) / max(se, 1e-300)
    report(name, abs(z) <= k, f'formula={formula:.6g} MC={mc:.6g}+-{se:.2g} z={z:+.2f}')
    return z


def control(name, mc, se, wrong, k=4.0):
    """Negative control: the wrong variant must be rejected (|z|>k)."""
    z = (mc - wrong) / max(se, 1e-300)
    report('CONTROL(fires) ' + name, abs(z) > k, f'wrong={wrong:.6g} MC={mc:.6g}+-{se:.2g} z={z:+.1f}')
    return z


def finish():
    print(f'TOTAL FAIL COUNT = {FAILS}')


def m1_quad(v, n=40001, lo=-60.0, hi=80.0):
    """(48) by trapezoid in x = log t."""
    v = np.asarray(v, float)
    v = v[v > 0]
    x = np.linspace(lo, hi, n)
    t = np.exp(x)
    s = np.log1p(2 * t[:, None] * v[None, :]).sum(1)
    one_minus_P = -np.expm1(-0.5 * s)
    f = one_minus_P * np.exp(-0.5 * x)
    return np.trapezoid(f, x) / (2 * np.sqrt(np.pi))


def chi_mean(k):
    from scipy.special import gammaln
    return np.sqrt(2) * np.exp(gammaln((k + 1) / 2) - gammaln(k / 2))


def sample_G(rng, N, r, c, lam):
    r, c, lam = map(np.asarray, (r, c, lam))
    m, n, K = len(r), len(c), len(lam)
    Z1 = rng.standard_normal((N, m, K)) * np.sqrt(r)[None, :, None] * np.sqrt(lam)[None, None, :]
    Z2 = rng.standard_normal((N, n, K)) * np.sqrt(c)[None, :, None]
    return Z1 @ Z2.transpose(0, 2, 1), Z2


def mean_se(a):
    a = np.asarray(a, float)
    return a.mean(), a.std(ddof=1) / np.sqrt(len(a))
