"""STEIN_MEAN: is the engine's Stein ratio <= the Monte Carlo ratio of expectations K E tr((S_D M)^2) / (E tr(S_D M))^2
at shapes tests/test_equivalents.py does not use? Also the mean of per-draw ratios (the old draw's estimator)."""
import math, sys
import numpy as np
from tests.test_equivalents import _law, _sample, _exact_divergence
from tensor_engine.step_constants import muon_spectrum_response
from tensor_engine.use_kernels import dense
from tensor_engine.errors import DerivationError

CASES = [
    dict(rows=16, cols=8, uses=32, batch=4, rho=0.5, across=0.3),
    dict(rows=8, cols=64, uses=16, batch=2, rho=0.5, across=0.3),
    dict(rows=64, cols=8, uses=16, batch=2, rho=0.5, across=0.3),
    dict(rows=64, cols=16, uses=256, batch=16, rho=0.8, across=0.5),
    dict(rows=32, cols=32, uses=32, batch=4, rho=0.9, across=0.9, signals=0.5),
    dict(rows=48, cols=48, uses=48, batch=6, rho=0.5, across=0.3),
    dict(rows=4, cols=32, uses=32, batch=4, rho=0.5, across=0.3),
    dict(rows=32, cols=4, uses=32, batch=4, rho=0.5, across=0.3),
    dict(rows=24, cols=24, uses=8, batch=2, rho=0.95, across=0.9),
    dict(rows=96, cols=32, uses=128, batch=8, rho=0.3, across=0.1, signals=0.3),
]
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 60
for spec in CASES:
    law = _law(**spec)
    try:
        r = muon_spectrum_response(law).shared
    except DerivationError as e:
        print(spec, "REFUSED", e); continue
    gram = dense(law.coherence.signals, law.coherence.batch)
    rng = np.random.default_rng(1)
    num, den, per = [], [], []
    for _ in range(reps):
        g, x = _sample(law, rng)
        sm = _exact_divergence(g, x) @ gram
        num.append(float(np.sum(sm * sm.T))); den.append(float(np.trace(sm)))
        per.append(law.uses * num[-1] / den[-1] ** 2)
    num, den, per = map(np.array, (num, den, per))
    roe = law.uses * num.mean() / den.mean() ** 2
    # delta-method SE of the ratio of expectations
    cov = np.cov(np.vstack([num, den])) / reps
    grad = np.array([law.uses / den.mean() ** 2, -2 * law.uses * num.mean() / den.mean() ** 3])
    se = math.sqrt(grad @ cov @ grad)
    k = spec["uses"]
    print(f"{spec}: engine R={r:.4f}  MC ratio-of-E={roe:.4f}±{se:.4f}  mean per-draw={per.mean():.4f}±{per.std(ddof=1)/math.sqrt(reps):.4f}"
          f"  engine/RoE-1={r/roe-1:+.3%}  bound {'HOLDS' if r <= roe + 3*se else 'VIOLATED'}")
