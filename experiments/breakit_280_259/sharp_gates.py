"""Break-it #280: gates sharpened beyond the PR's x4 (`_written(True, sharp=s)`): rare all-gates-closed draws carry the
normalised read's 1 / |C| where 8 scramblings may miss them. Derive, then compare against execution (`_misses`)."""
import sys
import numpy as np
from tests import test_first_step_mhc as T

sharp, name, seeds = float(sys.argv[1]), sys.argv[2], int(sys.argv[3])
case = f"written_sharp{sharp:g}"
T.CASES[case] = (lambda: T._written(True, sharp=sharp), T.BASE, {})
try:
    p = T._predict(case, name, 8, 16)
except Exception as e:
    print(f"{case} {name}: REFUSED {type(e).__name__}: {str(e)[:300]}")
    sys.exit()
print(f"{case} {name}: DERIVES, SE {p.quadrature_error}")
measured = T._measured(case, name, 8, 16, seeds)
for k, gains in sorted(measured.items()):
    m, se = gains.mean(), gains.std(ddof=1) / np.sqrt(len(gains))
    pred = p.params[k].gain if k in p.params else 0.0
    print(f"  {k[0]:>8}: pred {pred:.4g} meas {m:.4g} (SE {se / abs(m):.1%}) ratio {pred / m:.3f}")
print("misses:", T._misses(case, name, p, None, 8, 16, seeds))
