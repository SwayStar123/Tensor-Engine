"""F200-S10 clean check: `closed_forms` moments, abs means and kernels against adaptive quadrature (scipy)."""
import math

import numpy as np
from scipy import integrate

from tensor_engine import activations as A
from tensor_engine.closed_forms import Cos, Exp, Gelu, GeluDerivative, Sin

pdf = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)


def one(f, v, pts=()):
    r = math.sqrt(v)
    return integrate.quad(lambda z: f(r * z) * pdf(z), -12, 12, points=[p / r for p in pts if abs(p / r) < 12] or None, limit=400)[0]


def two(f, v, rho, pts=()):
    r, c = math.sqrt(v), math.sqrt(1 - rho * rho)
    inner = lambda x: f(r * x) * one(lambda w: f(r * (rho * x + c * w / 1.0)), 1.0, [(p / r - rho * x) / c for p in pts])
    return integrate.quad(lambda x: inner(x) * pdf(x), -10, 10, points=[p / r for p in pts if abs(p / r) < 10] or None, limit=200)[0]


scalar = lambda g: (lambda x: float(np.asarray(g(np.asarray(float(x))))))
forms = {"relu": (A.RELU, (0.,)), "relu6": (A.RELU6, (0., 6.)), "hardsigmoid": (A.HARDSIGMOID, (-3., 3.)),
         "hardswish": (A.HARDSWISH, (-3., 3.)), "abs": (A.ABS, (0.,)), "leaky(0.2)": (A._leaky_pieces(0.2), (0.,)),
         "exp": (Exp, ()), "sin": (Sin, ()), "cos": (Cos, ()), "gelu": (Gelu, ()), "gelu'": (GeluDerivative, ()),
         "relu6'": (A.RELU6.derivative(), (0., 6.)), "hardswish'": (A.HARDSWISH.derivative(), (-3., 3.))}
fns = {"exp": math.exp, "sin": math.sin, "cos": math.cos, "gelu": lambda x: x * 0.5 * (1 + math.erf(x / math.sqrt(2))),
       "gelu'": scalar(A._gelu_derivative)}
worst = 0.0
for name, (form, pts) in forms.items():
    f = fns.get(name) or scalar(form)
    for v in (0.25, 1.0, 4.0) if name != "exp" else (0.25, 1.0):
        for p in (1, 2, 4):
            got = form.moment(p, v)
            if got is not None:
                want = one(lambda x: f(x) ** p, v, pts)
                worst = max(worst, err := abs(got - want) / max(abs(want), 1e-12) if abs(want) > 1e-9 else abs(got - want))
                if err > 1e-6:
                    print(f"MISMATCH {name} moment p={p} v={v}: got {got:.9g} expected {want:.9g}")
        got = form.abs_mean(v)
        if got is not None:
            want = one(lambda x: abs(f(x)), v, pts)
            if abs(got - want) > 1e-6 * max(abs(want), 1):
                print(f"MISMATCH {name} abs_mean v={v}: got {got:.9g} expected {want:.9g}")
        for rho in (-0.999, -0.6, 0.0, 0.3, 0.95, 0.999):
            got, want = form.kernel(v, rho), two(f, v, rho, pts)
            worst = max(worst, err := abs(got - want) / max(abs(want), 1e-3))
            if err > 1e-5:
                print(f"MISMATCH {name} kernel v={v} rho={rho}: got {got:.9g} expected {want:.9g}")
print(f"worst relative error {worst:.2e}")
