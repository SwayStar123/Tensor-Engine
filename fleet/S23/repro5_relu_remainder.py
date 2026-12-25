"""F5: `series.smooth` Taylor-expands a kinked activation; its second-order term is exactly zero and its floor claims
the omitted part is O(r^-3/2), but the true remainder of relu(a + r^-1/2 b) has RMS r^-3/4 and mean r^-1."""
import math
from fractions import Fraction
import torch
from tensor_engine.tp.series import Series, smooth

torch.manual_seed(0)
n = 4_000_000
a, b = torch.randn(n, dtype=torch.float64), torch.randn(n, dtype=torch.float64)
x = Series.of(a) + Series.of(b, Fraction(-1, 2))
y = smooth(torch.relu, [x], [None])
print("limit series:", y)
rs = (1e2, 1e4, 1e6)
rms, mean = [], []
for r in rs:
    series = sum(t.coef * r ** float(e) for e, t in y.terms.items())
    rem = torch.relu(a + b / math.sqrt(r)) - series
    rms.append(rem.pow(2).mean().sqrt().item())
    mean.append(rem.mean().item())
    print(f"r={r:g}: remainder rms={rms[-1]:.3e} mean={mean[-1]:.3e}")
slope = lambda v: math.log(v[-1] / v[0]) / math.log(rs[-1] / rs[0])
print(f"remainder rms slope {slope(rms):.3f} (limit's floor claims <= {y.floor.order if y.floor else 'exact'}; theory -3/4),"
      f" mean slope {slope(mean):.3f} (theory -1: E[b^2 | a=0] p_a(0) / 2 r = {1 / (2 * math.sqrt(2 * math.pi)):.4f}/r)")
