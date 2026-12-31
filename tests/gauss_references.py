"""Stored 30-digit references of `test_gauss_quad` (`python -m tests.gauss_references --write`)."""
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

import mpmath

from tensor_engine.activations import ACTIVATIONS
from tensor_engine.gauss_quad import Program

GOLDEN = Path(__file__).with_name("golden") / "gauss_references.json"
DIGITS = 35     # a 30-digit mpf (103 bits) survives the round trip through this many decimal digits
MP = {"rat": lambda q: mpmath.mpf(q.numerator) / q.denominator, "pi": mpmath.pi, "sqrt": mpmath.sqrt,
      "exp": mpmath.exp, "tanh": mpmath.tanh, "erf": mpmath.erf, "sin": mpmath.sin,
      "log1p": mpmath.log1p,
      "sign": mpmath.sign, "softplus": lambda v: mpmath.log(1 + mpmath.exp(v))}


def run(instructions, x, ops):
    """The slots of a program at var = x under the scalar operations ``ops`` (floats or mpmath)."""
    slots = []
    for text in instructions:
        op, *args = text.split()
        a = [slots[int(i)] for i in args] if op not in ("r",) else []
        slots.append({"r": lambda: ops["rat"](Fraction(int(args[0]), int(args[1]))), "x": lambda: x,
                      "pi": lambda: ops["pi"], "+": lambda: a[0] + a[1], "-": lambda: a[0] - a[1],
                      "*": lambda: a[0] * a[1], "neg": lambda: -a[0], "sq": lambda: a[0] * a[0],
                      "abs": lambda: abs(a[0]), "sign": lambda: ops["sign"](a[0]),
                      "inv": lambda: 1 / a[0], "sqrt": lambda: ops["sqrt"](a[0]), "exp": lambda: ops["exp"](a[0]),
                      "log1p": lambda: ops["log1p"](a[0]),
                      "tanh": lambda: ops["tanh"](a[0]), "erf": lambda: ops["erf"](a[0]),
                      "sin": lambda: ops["sin"](a[0]), "softplus": lambda: ops["softplus"](a[0])}[op]())
    return slots


def program(fn):
    b = Program()
    return b, ACTIVATIONS[fn].program(b, b.var())


def _sigmoid(x):
    return 1 / (1 + mpmath.exp(-x))


# fn' by hand (mpmath), independent of `Program.derivative`
DERIVATIVES = {"tanh": lambda x: 1 - mpmath.tanh(x) ** 2,
               "silu": lambda x: _sigmoid(x) * (1 + x * (1 - _sigmoid(x)))}

# the (fn, r, rho) of each reference: a program's own function, or its hand-written derivative
PROGRAM, DERIVATIVE = "program", "derivative"
CASES = {PROGRAM: [("tanh", 1.0, 0.9), ("silu", 1.0, -0.7)],
         DERIVATIVE: [("tanh", 1.0, 0.5), ("silu", 1.0, -0.7), ("tanh", 1.0, 0.9), ("tanh", 1.0, 0.99),
                      ("silu", 2.0, 0.9)]}


def corr_reference(f, r, rho):
    """E f(rX) f(rY) / E f(rX)^2 at correlation rho to 30 digits (nested mpmath quadrature), f on mpmath numbers."""
    with mpmath.workdps(30):
        scale, rho = mpmath.mpf(r), mpmath.mpf(rho)
        c = mpmath.sqrt(1 - rho ** 2)
        edges = [-14, -3, 0, 3, 14]
        inner = lambda x: mpmath.quad(lambda w: f(scale * (rho * x + c * w)) * mpmath.exp(-w * w / 2), edges)    # noqa: E731
        cross = mpmath.quad(lambda x: f(scale * x) * mpmath.exp(-x * x / 2) * inner(x), edges) / (2 * mpmath.pi)
        second = mpmath.quad(lambda x: f(scale * x) ** 2 * mpmath.exp(-x * x / 2), edges) / mpmath.sqrt(2 * mpmath.pi)
        return cross / second


def _integrand(source, fn):
    if source == DERIVATIVE:
        return DERIVATIVES[fn]
    b, out = program(fn)
    return lambda x: run(b.instructions, x, MP)[out]


def key(source, fn, r, rho):
    return f"{source} {fn} {r!r} {rho!r}"


def digest(source, fn):
    """Of this module's text (the method, constants and cases) and the program the reference reads."""
    program_text = "\n".join(program(fn)[0].instructions) if source == PROGRAM else ""
    return hashlib.sha256((Path(__file__).read_text(encoding="utf-8") + program_text).encode()).hexdigest()


def compute(source, fn, r, rho) -> str:
    with mpmath.workdps(30):
        return mpmath.nstr(corr_reference(_integrand(source, fn), r, rho), DIGITS)


SAMPLE = key(DERIVATIVE, "tanh", 1.0, 0.99)       # recomputed by the staleness test: the cheapest


def entries() -> dict[str, tuple]:
    """{key: (source, fn, r, rho)} of every reference."""
    return {key(source, *case): (source, *case) for source, cases in CASES.items() for case in cases}


def golden() -> dict:
    return json.loads(GOLDEN.read_text())


def reference(source, fn, r, rho):
    """The stored reference as an mpf (call under `mpmath.workdps(30)`)."""
    return mpmath.mpf(golden()[key(source, fn, r, rho)]["value"])


def write():
    GOLDEN.write_text(json.dumps({k: {"digest": digest(source, fn), "value": compute(source, fn, r, rho)}
                                  for k, (source, fn, r, rho) in entries().items()}, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: python -m tests.gauss_references --write")
    write()
