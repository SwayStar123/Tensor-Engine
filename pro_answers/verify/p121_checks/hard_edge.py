"""Answer §3.4 (eqs. (22)-(23)): inverse singular moments at the hard edge, and PR #297's `spectral_response` (Shampoo /
SOAP's s -> s^p, checkout argv[1]) for p < 0 against executed Monte Carlo, where the expectation is finite, infinite, or
finite with an infinite limiting-density integral (answer: -1/2 < p <= -1/3 at a square shape)."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[1] + "/tests")
from tests.test_equivalents import _law, _sample          # noqa: E402
from tensor_engine.step_constants import spectral_response  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(("PASS" if ok else "FAIL"), name, detail, flush=True)


def hill(v, k=500):
    s = np.sort(v)[::-1]
    return 1.0 / np.mean(np.log(s[:k] / s[k]))


rng = np.random.default_rng(5)
for (m, n, k) in [(10, 12, 4), (4, 10, 12), (12, 4, 10)]:
    dims = sorted([m, n, k])
    d, e, f = dims[0], dims[1], dims[2]
    pred = d / ((e - d - 1) * (f - d - 1))
    reps = 400_000
    g = rng.standard_normal((reps, m, k)) @ rng.standard_normal((reps, k, n))
    s = np.linalg.svd(g, compute_uv=False)[:, :d]
    v = (s ** -2.0).sum(1)
    se = v.std() / np.sqrt(reps)
    check(f"(23) E sum s^-2 = d/((e-d-1)(f-d-1)) at m,n,K={m},{n},{k}", abs(v.mean() - pred) < 4 * se,
          f"MC {v.mean():.5f} ± {se:.5f} vs {pred:.5f}; tail index {hill(v):.2f} (pred {(e - d + 1) / 2:.1f})")
for N in (6, 12):
    reps = 400_000
    g = rng.standard_normal((reps, N, N)) @ rng.standard_normal((reps, N, N))
    s = np.linalg.svd(g, compute_uv=False)
    for a in (2.0, 1.0, 0.8):
        v = (s ** -a).sum(1)
        check(f"(22) m=n=K={N}: tail index of sum s^-{a} is 1/a = {1 / a:.2f} (finite mean iff a < 1)",
              abs(hill(v) - 1 / a) < 0.25 / a, f"Hill {hill(v):.3f}")

# PR #297's Shampoo response for negative powers vs Monte Carlo of the executed map's size^2 = sum s^(2p)
for (m, n, k) in [(32, 32, 32), (16, 48, 8), (48, 48, 24)]:
    law = _law(m, n, k)
    gs = np.array([_sample(law, rng)[0] for _ in range(20000)])
    s = np.linalg.svd(gs, compute_uv=False)[:, :min(m, n, k)]
    for p in (-0.2, -0.4, -1.0):
        eng = spectral_response(law, p)
        v = (s ** (2 * p)).sum(1)
        gain = (s ** (1 + p)).sum(1)
        print(f"m,n,K={m},{n},{k} p={p}: engine size^2={eng.fro ** 2:.5g} gain={eng.gain:.5g} | MC size^2 mean="
              f"{v.mean():.5g} ± {v.std() / np.sqrt(v.size):.3g} (tail index {hill(v):.2f}; infinite mean if <= 1) "
              f"median={np.median(v):.5g} gain={gain.mean():.5g}", flush=True)
print("FAILS:", fails)
