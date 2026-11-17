"""Shared helpers for the routed-MoE (answer section 12) checks: score chains, Monte Carlo, grid quadrature, reporting."""
import numpy as np
from scipy.special import expit, ndtr
from scipy.integrate import cumulative_simpson

GAMMA = {1: np.sqrt(2 / np.pi), 2: 1.0, 4: 3.0}
STATE = {"fail": 0, "weak": 0, "pass": 0}


def sp(z):
    return np.logaddexp(0.0, z)


H = {
    "softplus": (sp, expit),
    "sigmoid": (expit, lambda z: expit(z) * expit(-z)),
    "sqrtsp": (lambda z: np.sqrt(sp(z)), lambda z: expit(z) / (2 * np.sqrt(sp(z)))),
    "identity": (lambda z: z + 0.0, lambda z: np.ones_like(z, dtype=float)),
}
LD = {"softplus": 1.0, "sigmoid": 1.0, "sqrtsp": 0.5}


def topk_mask(z, k):
    n = z.shape[1]
    thr = np.partition(z, n - k, axis=1)[:, n - k]
    return z >= thr[:, None]


def chunks(M, N, rng, size=400_000):
    done = 0
    while done < M:
        m = min(size, M - done)
        yield m
        done += m


def stat(x):
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def report(name, formula, mc, se, controls=None, tol=4.0, abs_tol=1e-12):
    """PASS if |formula-mc| <= tol*se (or abs_tol when se==0). Each control (label, value) must be > 6 SE off, else WEAK."""
    se = max(se, 2e-6 * abs(mc))  # floor: quadrature accuracy ~1e-6 relative; also covers degenerate (zero-variance) MC
    z = abs(formula - mc) / se if se > 0 else (0.0 if abs(formula - mc) <= abs_tol else np.inf)
    ok = z <= tol
    STATE["pass" if ok else "fail"] += 1
    print(f"{'PASS' if ok else 'FAIL'} {name}: formula={formula:.8g} MC={mc:.8g} +- {se:.2g} (z={z:.2f})")
    for lab, val in (controls or []):
        zc = abs(val - mc) / se if se > 0 else (0.0 if abs(val - mc) <= abs_tol else np.inf)
        good = zc > 6
        STATE["weak" if not good else "pass"] += (not good)
        print(f"     control[{lab}]={val:.8g} -> z={zc:.1f} {'fails as it should' if good else 'WEAK: does not discriminate'}")
    return ok


def check(name, cond, detail=""):
    STATE["pass" if cond else "fail"] += 1
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")


def finish():
    print(f"\nFAIL count = {STATE['fail']}   (controls not discriminating = {STATE['weak']})")


class Grid:
    """Uniform z grid for sigma-Gaussian integrals, tail integrals by cumulative Simpson."""

    def __init__(self, sigma, lo=None, hi=None, n=8001):
        lo = -12 * sigma - 10 if lo is None else lo
        hi = 8 * sigma if hi is None else hi
        self.z = np.linspace(lo, hi, n)
        self.dz = self.z[1] - self.z[0]
        self.phi = np.exp(-self.z ** 2 / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))
        self.Phi = ndtr(self.z / sigma)

    def tail(self, f):
        c = cumulative_simpson(f, dx=self.dz, axis=-1, initial=0)
        return c[..., -1:] - c

    def integ(self, f):
        return np.trapezoid(f, dx=self.dz, axis=-1)
