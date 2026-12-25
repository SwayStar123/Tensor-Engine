"""F3: `program.symmetry` decides a map's homogeneity degree and oddness from one random probe with allclose."""
from fractions import Fraction
import torch
from tensor_engine import torch_ops
from tensor_engine.tp.program import symmetry
from tensor_engine.tp.series import Saturated, Series, smooth

relu6 = lambda x: torch_ops.act(x, "relu6")
for shape in ((4, 1, 8), (4, 8, 16), (4, 8, 1024)):
    print("relu6", shape, "-> (degree, odd) =", symmetry(relu6, shape, torch.float64), " expected (None, False)")
print("1e-13 * x  ->", symmetry(lambda x: 1e-13 * x, (4, 8), torch.float64), " expected (1, True)")
print("x + 1e-13  ->", symmetry(lambda x: x + 1e-13, (4, 8), torch.float64), " expected (None, False)")

x = Series.of(torch.full((4, 1, 8), 2.0, dtype=torch.float64), Fraction(1, 2))       # 2 r^1/2: grows past 6
degree, _ = symmetry(relu6, (4, 1, 8), torch.float64)
y = smooth(relu6, [x], [degree])
print("relu6(2 r^1/2) with the probed degree:", y, " expected: Saturated (the true value is 6)")
try:
    smooth(relu6, [x], [None])
except Saturated as e:
    print("with degree None:", type(e).__name__, e)
