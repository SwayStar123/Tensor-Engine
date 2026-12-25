"""F200-S19: the gate's arithmetic on synthetic `Check`s (no model, no core): what a wrong exponent needs to fail."""
from __future__ import annotations

import math

import numpy as np

from tensor_engine import validate
from tensor_engine.bounds import LOWER, UPPER, Bound
from tensor_engine.validate import SHIFT, SMALL_SIZES, Check, Finding, gate


def fires(shift: float, sd: float, seeds: int, allowance: float, runs: int = 4000, **fields) -> tuple[float, float]:
    """(share of runs the gate fails, share it lists unresolved) for per-seed slopes N(shift, sd)."""
    rng = np.random.default_rng(0)
    failed = unresolved = 0
    for slopes in rng.normal(shift, sd, (runs, seeds)):
        check = Check("delta", "x", 0.0, float(slopes.mean()), float(slopes.std(ddof=1) / math.sqrt(seeds)), seeds,
                      **fields)
        f, u = gate([check], allowance)
        failed += bool(f)
        unresolved += bool(u)
    return failed / runs, unresolved / runs


# F1: a "powered" check (k se <= allowance) against the rule's smallest alternative (SHIFT) at the default allowance
for sd, seeds in ((0.30, 8), (0.36, 12), (0.45, 16), (0.60, 32)):
    print(f"F1 allowance {SMALL_SIZES} shift {SHIFT} sd {sd} seeds {seeds}: fails, unresolved =",
          fires(SHIFT, sd, seeds, SMALL_SIZES))
print("F1 largest case allowance admitted (<SHIFT): 0.49, sd 0.2, 12 seeds:", fires(SHIFT, 0.2, 12, 0.49))

# F2: an `incomplete` check, and an `unmeasured` one that is underpowered, at the gate
ok = Check("damped", "W", 0.0, 0.0, 0.01, 12, incomplete="its sizing reading is outside its steps")
print("F2 incomplete:", gate([ok], SMALL_SIZES))
noisy = Check("damped", "W", 0.0, 0.0, 0.5, 12, unmeasured="units at roundoff")
print("F2 unmeasured+underpowered:", gate([noisy], SMALL_SIZES))

# F3: one-sided rows: an exponent a full unit off on the open side
for side, error in ((UPPER, -1.0), (LOWER, +1.0)):
    c = Check("delta", "h", 0.0, error, 0.01, 12, bound=Bound(side, "derived bound"))
    print(f"F3 {side} bound, measured {error:+.1f}:", gate([c], SMALL_SIZES))

# F4: a Finding with no failure text, and the Bonferroni split ignoring it
print("F4 Finding passes:", gate([Finding("forward", "h", "RMS [0, 0, 0]")], SMALL_SIZES),
      "n_tests:", validate.n_tests([Finding("forward", "h", "x")]))

# F5: zero spread (se 0): margin 0, powered at any seed count >= 2
exact = Check("delta", "x", 0.0, 0.2, 0.0, 2)
print("F5 se=0, 2 seeds, error 0.2 < allowance:", gate([exact], SMALL_SIZES))

# F6: infinite / NaN standard errors
for se in (math.inf, math.nan):
    try:
        print(f"F6 se={se}:", gate([Check("delta", "x", 0.0, 3.0, se, 12)], SMALL_SIZES))
    except Exception as error:
        print(f"F6 se={se}: raised {type(error).__name__}: {error}")
