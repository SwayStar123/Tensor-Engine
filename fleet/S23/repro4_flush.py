"""F2: `Series.flush` (every non-exact VJP, `Tape._pull`) reads an order at most 1e-10 of the cotangent's leading
entry as rounding of an exact zero and leaves no floor; F4: `compare`'s deviation rows use an absolute 1e-9."""
import torch
from tensor_engine.tp.series import Series
from tensor_engine.tp.tape import _scale

g = Series.of(torch.ones(4, 8, dtype=torch.float64))                # a cotangent of O(1) entries
jac = 5e-11                                                        # e.g. tanh'(12.2), or two 7e-6 constant factors
pulled = g.map(lambda c: jac * c)                                   # the exact VJP: 5e-11, not rounding (no cancellation)
out = pulled.flush(_scale(g)).prune()
print("pulled gradient:", out, "| is_zero:", out.is_zero, "| floor:", out.floor,
      " expected: r^0 term of size 5e-11 (or a floor), never a decided exact zero")
