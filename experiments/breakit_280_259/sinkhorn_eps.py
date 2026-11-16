"""Break-it #280: the one-iteration Sinkhorn mHC refusal rests on a cotangent residue (an O(eps) real gradient, the
column normalisation's eps) straddling the rounding bound gamma_n at eps = 1e-6. At other eps the residue sits wholly
on one side: does the model then derive, and does the derived step match execution (W_res* especially)?"""
import sys
import numpy as np
from tensor_engine.model_zoo.models import multi_stream
from tests import test_first_step_mhc as T

eps, name = float(sys.argv[1]), sys.argv[2]
iters = int(sys.argv[3]) if len(sys.argv) > 3 else 1
case = f"ms_iters{iters}_eps{eps:g}"
T.CASES[case] = (lambda: multi_stream(blocks=2, iters=iters, eps=eps), T.BASE, {})
try:
    p = T._predict(case, name)
except Exception as e:
    print(f"{case} {name}: REFUSED {type(e).__name__}: {str(e)[:300]}")
    sys.exit()
print(f"{case} {name}: DERIVES, max quadrature SE {max(p.quadrature_error.values()):.4f}")
measured = T._measured(case, name)
total = sum(g.mean() for g in measured.values())
for k, gains in sorted(measured.items()):
    m, se = gains.mean(), gains.std(ddof=1) / np.sqrt(len(gains))
    pred = p.params[k].gain if k in p.params else 0.0
    print(f"  {k[0]:>12}: pred {pred:.4g} meas {m:.4g} (SE {se / abs(m) if m else 0:.1%}, share of total "
          f"{abs(m) / total:.2e})" + (f" ratio {pred / m:.3f}" if m else ""))
print("misses:", T._misses(case, name, p))
