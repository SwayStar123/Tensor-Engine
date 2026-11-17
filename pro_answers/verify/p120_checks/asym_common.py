import sys, math
sys.path.insert(0, '/home/user/pr295')
from tensor_engine.softmax_moments import row_moments, sum_p2, overlap
import numpy as np

def mom(n, C, B, sig, parts, e=0, strict=True):
    """M(n,C,B,sigma;parts,e) via evaluator. B=0 -> no sink. Returns value; asserts bound/value<1e-9."""
    parts = tuple(sorted(parts, reverse=True))
    if sum(parts) + e == 0:
        return 1.0
    sink = None if B == 0 else math.log(B)
    r = row_moments(n, C, float(sig), 4, sink)[(parts, e)]
    if strict and r.bound > 1e-9 * abs(r.value):
        raise RuntimeError(f"not certified: {parts,e} n={n} C={C} B={B} s={sig} {r}")
    return r.value

def momc(n, C, B, sig, parts, e=0):
    parts = tuple(sorted(parts, reverse=True))
    sink = None if B == 0 else math.log(B)
    return row_moments(n, C, float(sig), 4, sink)[(parts, e)]
