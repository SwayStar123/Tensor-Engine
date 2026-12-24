"""A scalar function of one variable as a straight-line program of the verified core's quadrature (`gauss_quad.Program`):
the key under which `constants` and `gauss_quad` read the Gaussian moments of any composition of chart leaves, as they
read a registry activation's (`scalar`). Its value and derivative are the program's and its weak derivative's
(`Program.derivative`); a function with no such program has no key."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.special import erf

from .activations import ACTIVATIONS


@dataclass(frozen=True)
class Function:
    """``instructions`` of one variable (``x``, no parameters), the last slot its value; ``label`` names it in reports."""
    instructions: tuple[str, ...]
    label: str
    # what a registry activation declares and a program alone does not certify: read as absent
    floored = False
    term = None
    scale = "other"
    preserves_values = False
    breakpoints = ()
    nonnegative = monotone = strictly_monotone = False
    magnitude = None

    def __str__(self) -> str:
        return self.label

    def program(self, b, x: int) -> int:
        """Replay the instructions into ``b`` with the variable at slot ``x``; the value's slot."""
        slots: list[int] = []
        for line in self.instructions:
            op, *args = line.split()
            if op == "x":
                slots.append(x)
            elif op == "r":
                slots.append(b._push(op, *map(int, args)))
            else:
                slots.append(b._push(op, *(slots[int(a)] for a in args)))
        return slots[-1]

    def numpy(self, z):
        """The program's value at ``z`` (an array too), in floats."""
        return _evaluate(self.instructions, np.asarray(z, dtype=float))

    @cached_property
    def gaussian(self):
        """Its closed-form Gaussian expectations: an exponential polynomial's, else a continuous piecewise polynomial's
        (`closed_forms`); None for any other."""
        from .closed_forms import ExpPolynomial, Piecewise
        return ExpPolynomial.of(self.instructions) or Piecewise.of(self.instructions)

    @cached_property
    def zero_pieces(self) -> tuple[tuple[float, float], ...]:
        """The intervals where it is 0: a piecewise polynomial's zero pieces (`closed_forms.Piecewise.of`), else none
        (a nonzero exponential polynomial or other analytic program vanishes on no interval)."""
        return self._pieces(lambda c: not any(c))

    @cached_property
    def flat(self) -> tuple[tuple[float, float], ...]:
        """The intervals where its derivative is 0 (its constant pieces), as `zero_pieces`."""
        return self._pieces(lambda c: not any(c[1:]))

    def _pieces(self, holds):
        from .closed_forms import Piecewise
        form = self.gaussian
        return tuple((lo, hi) for lo, hi, c in form.pieces if holds(c)) if isinstance(form, Piecewise) else ()

    @cached_property
    def derivative_at_zero(self) -> float:
        from .gauss_quad import Program
        b = Program()
        x = b.var()
        b.derivative(self.program(b, x), x)
        return float(_evaluate(tuple(b.instructions), np.zeros(())))

    @property
    def zero_at_zero(self) -> bool:
        return float(self.numpy(0.0)) == 0.0

    @cached_property
    def odd(self) -> bool:
        """f(-x) = -f(x): an exponential polynomial's (`closed_forms.ExpPolynomial.odd`), else as the core certifies its
        program's parity (`gauss_quad.parities`); False without the core."""
        from . import core
        from .closed_forms import ExpPolynomial
        from .gauss_quad import ODD, parities
        if isinstance(self.gaussian, ExpPolynomial) and self.gaussian.odd:
            return True
        return core.available() and parities(self.instructions, (len(self.instructions) - 1,)) == (ODD,)


_UNARY = {"neg": np.negative, "sq": np.square, "inv": np.reciprocal, "sqrt": lambda a: np.sqrt(np.maximum(a, 0.0)),
          "exp": np.exp, "log1p": np.log1p, "tanh": np.tanh, "erf": erf, "sin": np.sin,
          "softplus": lambda a: np.logaddexp(0.0, a), "abs": np.abs, "sign": np.sign}
_BINARY = {"+": np.add, "-": np.subtract, "*": np.multiply}


def _evaluate(instructions: tuple[str, ...], z: np.ndarray) -> np.ndarray:
    slots = []
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        for line in instructions:
            op, *args = line.split()
            if op == "x":
                slots.append(z)
            elif op == "r":
                slots.append(np.full_like(z, int(args[0]) / int(args[1])))
            elif op == "pi":
                slots.append(np.full_like(z, math.pi))
            elif op in _BINARY:
                slots.append(_BINARY[op](slots[int(args[0])], slots[int(args[1])]))
            else:
                slots.append(_UNARY[op](slots[int(args[0])]))
    return slots[-1]


def scalar(fn):
    """The registry activation ``fn`` (a family member's key too), or ``fn`` itself where it is a `Function`."""
    return fn if isinstance(fn, Function) else ACTIVATIONS[fn]

