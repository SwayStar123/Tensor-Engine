"""First-step laws of scalar functions of one input, read on a centred Gaussian input of RMS r: the moments of phi(x)
and of its torch derivative phi'(x), their zero masses and correlation maps, that `step_constants.pointwise_rule` reads.
A registered activation's come from its closed forms or certified constants (`constants`); a scalar region's (`region`:
scalar constructors over one input, one op's term or a chain of entrywise ops fused, `chain`, `chained`; its step
leaves' derivative 0 as torch's autograd) from the verified core's quadrature of its own program
(`gauss_quad.expectations`) and Mehler enclosure (`gauss_quad.act_corr_bound`), each a certified enclosure's midpoint.
Without the core a region has no law (refused)."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property, lru_cache

import numpy as np

from . import constants, core
from .activations import ACTIVATIONS
from .errors import DerivationError, FirstStepRefused
from .steps import STEPS

# a jump's cell holds both its values, so the core's finest grid encloses a region's moments and maps only to ~1e-4
# absolute (to ~1e-3 relative a small one); the first-step bands are percent
TOLERANCE = 3e-3


@dataclass(frozen=True)
class Registered:
    """A registered activation ``fn`` (`activations.ACTIVATIONS`) at input RMS ``r``."""
    fn: str
    r: float

    @cached_property
    def activation(self):
        return ACTIVATIONS[self.fn]

    def corr(self, derivative: bool = False):
        return constants.act_corr_map(self.fn, self.r, derivative=derivative)

    @property
    def rms(self) -> float:
        return constants.act_rms(self.fn, self.r)

    @property
    def abs(self) -> float:
        return constants.act_abs(self.fn, self.r)

    @property
    def kurt(self) -> float:
        return constants.act_kurtosis(self.fn, self.r)

    @property
    def mean(self) -> float:
        """E phi / RMS phi: 0 for an odd function of a centred Gaussian, exactly."""
        if self.activation.odd:
            return 0.0
        return constants.act_moment(self.fn, 1, self.r) / math.sqrt(constants.act_moment(self.fn, 2, self.r))

    @property
    def slope(self) -> tuple[float, float, float]:
        """RMS, mean absolute value and kurtosis of phi'(x)."""
        return (constants.act_derivative_rms(self.fn, self.r), constants.act_derivative_abs(self.fn, self.r),
                constants.act_derivative_kurtosis(self.fn, self.r))

    @property
    def at_zero(self) -> float:
        return float(self.activation.numpy(np.zeros(())))

    @property
    def slope_vanishes_at_zero(self) -> bool:
        return self.activation.derivative_vanishes(0.0, "float64")

    @property
    def zero_mass(self) -> float:
        """P(phi(x) = 0) off an atom of x: its zero pieces' Gaussian mass."""
        return _gaussian_mass(self.activation.zero_pieces, self.r) if self.r > 0 else 0.0

    @property
    def slope_zero_mass(self) -> float:
        """P(phi'(x) = 0) off an atom of x: its flat pieces' Gaussian mass."""
        return _gaussian_mass(self.activation.flat, self.r) if self.r > 0 else 0.0

    jumps = False       # a registered activation is continuous

    @property
    def homogeneous(self) -> bool:
        return self.activation.scale == "homogeneous"

    @property
    def preserves_values(self) -> bool:
        return self.activation.preserves_values


def _gaussian_mass(pieces, r: float) -> float:
    """N(0, r^2)'s mass on the open intervals ``pieces``."""
    return sum(0.5 * (math.erf(hi / (r * math.sqrt(2))) - math.erf(lo / (r * math.sqrt(2)))) for lo, hi in pieces)


def region(out):
    """The input index of ``out`` where it is a scalar region: an entrywise function of one input (`entrywise`); None
    otherwise. A registered activation of the input is not a region (its constants are `Registered`'s)."""
    from .defn import term
    if (isinstance(out, term.Co) and len(out.args) == 1 and isinstance(out.args[0], term.Input)
            and out.fn.partition("@")[0] in ACTIVATIONS):
        return None
    leaves = entrywise(out)
    return next(iter(leaves)) if leaves is not None and len(leaves) == 1 else None


def entrywise(out) -> set[int] | None:
    """The input indices of ``out`` where it is a `term.Co` DAG of scalar constructors whose leaves are literal
    numbers and inputs read at the output's labels (a function of the inputs' entries at the same place); None
    otherwise."""
    from .defn import term
    from .defn.canonical import number
    if not isinstance(out, term.Co):
        return None
    leaves = set()
    for n in term.walk(out):
        if isinstance(n, term.Co):
            if n.attr is not None:
                return None
        elif isinstance(n, term.Input):
            if n.one_hot or n.labels != out.labels:
                return None
            leaves.add(n.index)
        elif number(n) is None:
            return None
    return leaves


def folded(op, ctx):
    """``op``'s term with each parameter-free constant subterm (the engine's multiplier, literals) its value
    (`linear_step.constant`); None without a term."""
    from .defn import term
    from .defn.linear_step import constant
    from .defn.memo import term_for
    from .primitives import of
    if (defn := term_for(of(op), op)) is None:
        return None

    def fold(n):
        if not any(isinstance(m, (term.Input, term.Param)) for m in term.walk(n)) and (
                value := constant(n, op, ctx)) is not None:
            return term.Const((), value)
        return replace(n, args=tuple(map(fold, n.args))) if isinstance(n, term.Co) else n
    return fold(defn.out)


def chain(graph, op, ctx):
    """(ops in graph order, source) where ``op``'s output is one scalar region of the tensor ``source`` through ops whose
    `folded` terms are `entrywise`; None where there is no one such tensor."""

    def passes(o):
        out = folded(o, ctx)
        return out is not None and entrywise(out) is not None
    if not passes(op):
        return None
    found, leaves, todo = {op}, set(), [op]
    while todo:
        for t in todo.pop().inputs:
            if t.producer is None or not passes(t.producer):
                leaves.add(t)
            elif t.producer not in found:
                found.add(t.producer)
                todo.append(t.producer)
    if len(leaves) != 1:
        return None
    return tuple(o for o in graph.ops if o in found), leaves.pop()


@dataclass(frozen=True)
class Scalar:
    """A scalar region ``out`` as a function of the core's Hermite route (`gauss_quad.Registry`'s three): torch's
    derivative reads each step leaf's argument on a second leaf, held fixed (its derivative 0, as autograd's)."""
    out: object

    def __str__(self) -> str:
        return "a scalar region"

    def program(self, b, leaf, torch: bool) -> tuple[int, int, bool]:
        from .defn import term
        from .defn.canonical import number
        from .defn.regions import _instruction
        x = leaf()
        stepped = any(isinstance(n, term.Co) and n.fn in STEPS for n in term.walk(self.out))
        shadow = leaf() if torch and stepped else x
        built = {}

        def value(n, base):
            if (n, base) not in built:
                if isinstance(n, term.Input):
                    built[n, base] = base
                elif (q := number(n)) is not None:
                    built[n, base] = b.rat(q)
                elif n.fn in STEPS:
                    if not isinstance(n.args[0], term.Input):
                        raise FirstStepRefused(f"the first-step law of a scalar region over a step leaf {n.fn} of a "
                                               "computed value: an atom at its threshold is not read")
                    built[n, base] = _step(b, n.fn, value(n.args[0], shadow))
                else:
                    try:
                        built[n, base] = _instruction(b, n, *(value(a, base) for a in n.args))
                    except DerivationError as error:
                        raise FirstStepRefused(f"the first-step law of a scalar region: {error}") from error
            return built[n, base]
        return x, value(self.out, x), shadow != x

    def centre(self, derivative: bool) -> Fraction:
        return Fraction(0)

    def unit(self, rms) -> Fraction:
        return Fraction(1)


@dataclass(frozen=True)
class Region:
    """The law of scalar region ``out`` (`region`) at input RMS ``r``, as `Registered`'s: moments and P(. = 0) of phi
    and of torch's phi' by the core's quadrature (`gauss_quad.expectations`), correlation maps by its Mehler enclosure
    (`gauss_quad.act_corr_bound`). Refused without the core."""
    out: object
    r: float

    def __post_init__(self):
        if not core.available():
            raise FirstStepRefused(f"the first-step law of a scalar region: {core.UNAVAILABLE.name}")
        if not self.r > 0:
            raise FirstStepRefused("the first-step law of a scalar region at input RMS 0: it reads a Gaussian input")

    def _moments(self, derivative: bool) -> tuple[float, float, float, float, float]:
        return _moments(self.out, self.r, derivative)

    def corr(self, derivative: bool = False):
        """rho -> E g(x) g(y) / E g^2 at inputs of correlation rho, g = phi (``derivative``: torch's phi'): the
        midpoint of the core's Mehler enclosure (`constants.correlation_midpoint`)."""
        from .gauss_quad import act_corr_bound
        cache = {}

        def scalar(rho: float) -> float:
            if rho not in cache:
                what = f"a scalar region's {'slope' if derivative else 'value'} correlation map at rho {rho:g}"
                try:
                    cache[rho] = constants.correlation_midpoint(
                        what, *act_corr_bound(Scalar(self.out), self.r, rho, derivative=derivative), TOLERANCE)
                except DerivationError as error:
                    raise FirstStepRefused(f"the first-step law of a scalar region: {error}") from error
            return cache[rho]

        def mapped(rho):
            values = np.asarray(rho, dtype=float)
            if values.ndim == 0:
                return scalar(float(values))
            return np.array([scalar(float(v)) for v in values.flat]).reshape(values.shape)
        return mapped

    @property
    def rms(self) -> float:
        return math.sqrt(self._moments(False)[0])

    @property
    def abs(self) -> float:
        return self._moments(False)[1]

    @property
    def kurt(self) -> float:
        second, _, fourth, _, _ = self._moments(False)
        return fourth / second ** 2 if second else 0.0

    @property
    def mean(self) -> float:
        second, _, _, mean, _ = self._moments(False)
        return mean / math.sqrt(second) if second else 0.0

    @property
    def slope(self) -> tuple[float, float, float]:
        second, absolute, fourth, _, _ = self._moments(True)
        return math.sqrt(second), absolute, fourth / second ** 2 if second else 0.0

    @property
    def zero_mass(self) -> float:
        return 1.0 - self._moments(False)[4]

    @property
    def slope_zero_mass(self) -> float:
        return 1.0 - self._moments(True)[4]

    @property
    def jumps(self) -> bool:
        """Whether phi may jump: it has step leaves (of the input, `Scalar.program`) and its limits at 0 from either
        side differ (or are not evaluated)."""
        from .defn import term
        if not any(isinstance(n, term.Co) and n.fn in STEPS for n in term.walk(self.out)):
            return False
        sides = [_at_zero(self.out, side) for side in (-1, 1)]
        return None in sides or sides[0] != sides[1]

    @property
    def at_zero(self) -> float:
        raise FirstStepRefused("the first-step law of a scalar region of an input with a point mass: it reads a "
                               "Gaussian input")

    slope_vanishes_at_zero = at_zero
    homogeneous = False
    preserves_values = False


@lru_cache(maxsize=256)
def _moments(out, r: float, derivative: bool) -> tuple[float, float, float, float, float]:
    """(E g^2, E|g|, E g^4, E g, P(g != 0)) of g = phi (``derivative``: torch's phi') at x = r Z, phi region ``out``."""
    from .gauss_quad import Program, expectations
    b = Program()
    z = b.var()
    x, g, _ = Scalar(out).program(b, lambda: b.mul(b.rat(Fraction(r)), z), derivative)
    try:
        if derivative:
            g = b.derivative(g, x)
        if b.instructions[g] == "r 0 1":
            return 0.0, 0.0, 0.0, 0.0, 0.0
        slots = [b.sq(g), b.sqrt(b.sq(g)), b.power(g, 4), g, b.sign(b.sq(g))]
        bounds = expectations(b, slots, max(r, 1.0), lambda e: [0.0, 0.0, 0.0, math.sqrt(e[0][1]), 1.0], TOLERANCE)
        found = tuple(constants.midpoint(constants.checked(f"a scalar region's moment {i}", lo, hi, unit, TOLERANCE))
                      for i, ((lo, hi), unit) in enumerate(zip(bounds, (0, 0, 0, math.sqrt(bounds[0][1]), 1))))
    except DerivationError as error:
        raise FirstStepRefused(f"the first-step law of a scalar region: {error}") from error
    # P(g != 0) certified within the tolerance of 1 (isolated zeros' cells) reads no zero mass
    return (*found[:4], 1.0 if bounds[4][1] >= 1 else found[4])


def chained(ops, source, scale, ctx):
    """The output of ``ops`` (graph order, each entrywise, the last the found op: `chain`) as one term
    over ``source`` (input 0): each op's `folded` term times ``scale(op)``, its inputs the terms of the ops before."""
    from .defn import term
    made = {}
    for op in ops:

        def put(n, op=op):
            if isinstance(n, term.Input):
                t = op.inputs[n.index]
                return replace(n, index=0) if t is source else made[t]
            return replace(n, args=tuple(map(put, n.args))) if isinstance(n, term.Co) else n
        body, k = put(folded(op, ctx)), scale(op)
        made[op.output] = body if k == 1.0 else term.Co(body.labels, "mul", (term.Const((), k), body))
    return made[ops[-1].output]


def _at_zero(n, side: int) -> float | None:
    """A region's limit at input 0 from the ``side`` (-1, +1) of it, its step leaves of the input read there; None where
    a node is not evaluated."""
    from .defn import term
    from .defn.canonical import number
    if isinstance(n, term.Input):
        return 0.0
    if (q := number(n)) is not None:
        return float(q)
    if n.fn in STEPS:
        import torch
        from .activations import resolve
        return float(resolve(STEPS[n.fn].torch)(torch.tensor(float(side), dtype=torch.float64)))
    args = [_at_zero(a, side) for a in n.args]
    if None in args:
        return None
    arithmetic = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b,
                  "neg": lambda a: -a, "sq": lambda a: a * a}
    if n.fn in arithmetic:
        return arithmetic[n.fn](*args)
    if n.fn.partition("@")[0] in ACTIVATIONS and len(args) == 1:
        return float(ACTIVATIONS[n.fn].numpy(np.float64(args[0])))
    return None


def _step(b, fn: str, x: int) -> int:
    """A step leaf's value on the input's atomless law: an indicator (1 +- sign x) / 2 (x = 0 has no mass);
    floor, ceil, round and trunc have no core instruction (refused)."""
    sign = {"positive": 1, "nonnegative": 1, "negative": -1, "nonpositive": -1}.get(fn)
    if sign is None:
        raise FirstStepRefused(f"the first-step law of a scalar region over the step leaf {fn}: the core's programs "
                               "have no instruction for it")
    return b.scaled(Fraction(1, 2), b.add(b.rat(1), b.scaled(sign, b.sign(x))))
