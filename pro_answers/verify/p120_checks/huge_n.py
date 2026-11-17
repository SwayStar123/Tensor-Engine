"""PR #295 far outside the spec (n >> 10^6): does `_certify` reject, or pass a negative bound? sigma = sqrt(2 ln n)."""
import math
import sys

sys.path.insert(0, "/home/user/pr295")
from tensor_engine import softmax_moments as sm  # noqa: E402

for n in (10**12, 10**15, 10**20, 10**40):
    sigma = math.sqrt(2 * math.log(n))
    try:
        c = sm.sum_p2(n, sigma)
        inner = sm._inner(sigma)
        rel, _ = sm._inner_bound(inner, n, 2)
        print(f"n=1e{round(math.log10(n))}: sum_p2={c.value:.6e} bound={c.bound:.3e} inner rel={rel:.3e} "
              f"(1/sqrt(pi ln n)={1 / math.sqrt(math.pi * math.log(n)):.3e})")
    except Exception as e:
        print(f"n=1e{round(math.log10(n))}: raised {type(e).__name__}: {e}")
