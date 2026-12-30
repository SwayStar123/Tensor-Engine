"""One power of a row mean, not necessarily the quadratic projection.

Products, squares and abs on one coordinate have magnitude |x|^p. On a
nonnegative summand the degree therefore identifies the whole scalar law.
The outer power is fixed by the degree-zero ray, not by counting roots.
"""
from dataclasses import dataclass, replace
from fractions import Fraction

from .. import core, rulelang as r
from ..assumptions import NONZERO_NORM_ROWS, NORM_EPS_NEGLIGIBLE, Stated
from ..param_geometry import is_lookup_input
from ..primitives.base import NONNEGATIVE, POSITIVE, UNIT, rescaled
from . import evidence, term
from .bounds import fixed_scalar
from .canonical import number, rebuild
from .correspondence import _local, labelled, placed
from .memo import dependent, fact, term_for
from .program import Reading, require
from .scalar import scalar


ROW_LAW = Stated(
    "homogeneous row moments",
    "For the admitted absolute moment m = mean |x|^p: at init and in training each row's RMS and "
    "m^(1/p) are comparable to its nonzero input scale s, "
    "with mean |x|^(2p-2) = O(s^(2p-2)); the same Lp/RMS comparison holds for finite changes. "
    "These bounds (including inverse moments) hold jointly with the changes and cotangents weighting rows. "
    "A live cotangent keeps a nonvanishing share outside the span of the divisor gradient; changes read "
    "as attained do not cancel by rescaling. On floored reads m dominates epsilon on the rows used. "
    "RMS prediction alone replaces m by its Gaussian expectation; no unit RMS is implied.")


def transfer(x):
    from .rules import Transfer
    # |D(x+h)-D(x)| <= Lp(h). The VJP is (g - grad D * <x,g>/D)/D,
    # with ||grad D||_2 = O(n^-1/2) on ROW_LAW, not an orthogonal projection.
    value = r.Do(r.Regime(x.value.index, "input", False, divisor=True), r.ONE_)
    change = r.If(r.Absent(x.change), r.NOTHING, r.Saturate(r.Sub(x.change, x.value), r.ONE_))
    return Transfer(value, change, lambda g: x.pull(r.Sub(g, x.value)), (NONZERO_NORM_ROWS, ROW_LAW))


@fact
def parts(out):
    """Propose a cut on a single dense port and its whole labelled feature row."""
    if not isinstance(out, term.Co) or out.fn not in ("div", "mul") or out.attr is not None:
        return None
    x, root = out.args
    if out.fn == "mul" and isinstance(root, term.Input):
        root, x = x, root
    if not isinstance(x, term.Input) or x.one_hot or x.labels != out.labels:
        return None
    while isinstance(root, term.Co) and root.attr is None and root.fn in ("sqrt", "rsqrt", "reciprocal"):
        root, = root.args
    stat, eps = root, None
    if isinstance(root, term.Co) and root.attr is None and root.fn == "add":
        stat, eps = root.args
        if isinstance(eps, term.Red):
            stat, eps = eps, stat
        if number(eps) is None:
            return None
    axes = tuple(l for l in x.labels if l.sort == term.FEATURE)
    if (not isinstance(stat, term.Red) or stat.how != "mean" or stat.groups != 1 or stat.first is not None
            or not axes or stat.over != axes or stat.arg.labels != x.labels or stat.statistic is not None):
        return None
    if all(n is x or isinstance(n, term.Co) and n.attr is None and n.fn in ("abs", "sq", "mul")
           for n in term.walk(stat.arg)):
        return x, stat, root, eps


@dataclass(frozen=True)
class Ratio:
    source: term.Input
    statistic: term.Red
    power: Fraction
    eps: float | None

    def action(self, op):
        i = self.source.index
        return rescaled(op, {i: 0}, stated={} if self.eps is None else {i: (NORM_EPS_NEGLIGIBLE,)})

    def comparison(self, ins):
        if self.eps is not None:
            return ins[self.source.index] * self.power, self.eps, UNIT

    def measure(self, op, xs):
        if self.eps is not None:
            import torch
            from types import SimpleNamespace
            from .run import interpret
            double = SimpleNamespace(dtype=torch.float64)
            m = interpret(term.Defn(self.statistic), op, [x.double() for x in xs], None, double)
            return m, self.eps, 0.

    def predict(self, x):
        """Gaussian mean-field approximation, retaining the positive floor."""
        from .. import constants
        p = int(self.power)
        require(p <= 32 and x.rms > 0, self.statistic, "a nonzero Gaussian row within the moment budget")
        m = constants.act_moment("abs", p, x.rms)
        return x.rms / (m + (self.eps or 0.)) ** (1 / p)


def at(rule, op):
    if core.available() and op.param is None and len(op.inputs) == 1 and (definition := term_for(rule, op)):
        return certified(op, definition.out)


@dependent
def certified(op, out):
    """Read the actual emitted term. A floor factorization alone is not a ray."""
    from .normalise import fixed_entries, statistic
    found = parts(out)
    if found is None or not core.available() or op.param is not None or len(op.inputs) != 1:
        return None
    x, stat, root, eps = found
    source, = op.inputs
    if (x.index != 0 or is_lookup_input(source) or source.physical_layout is None or not placed(source, x)
            or not all(map(labelled, term.walk(out))) or any(l.dim is None for l in stat.over)):
        return None
    over = statistic(stat)
    if not evidence.proves("room", evidence.powers(over.size), fixed_entries(over) or 0, 0, 0):
        return None
    moment = term.Defn(stat)
    if scalar(op, moment).lower not in (NONNEGATIVE, POSITIVE):
        return None
    p, = core.degrees(op, moment).inputs
    if not isinstance(p, Fraction) or p < 1:
        return None
    signal = out
    floor = None
    if eps is not None:
        degree, = core.degrees(op, term.Defn(out)).inputs
        if isinstance(degree, core.FloorDegree):
            if (degree.signal.degree != 0 or degree.dominant.degree != 1
                    or not fixed_scalar(eps.value) or scalar(op, term.Defn(eps)).lower != POSITIVE):
                return None
            floor = float(eps.value)
            # Just the shifted reduction edge; no other occurrence of the literal is changed.
            changed = {root: stat}
            for n in term.walk(out):
                if any(a in changed for a in n.operands):
                    changed[n] = rebuild(n, changed)
            signal = changed[out]
    if core.ray(op, term.Defn(signal), x.index, stat.labels):
        return Ratio(x, stat, p, floor)


def reading(out, original, operand):
    from .rules import summary

    def build(g, name, factor, x):
        from ..primitives import moment_ratio
        require(core.available(), out, core.UNAVAILABLE.name + ": cannot certify a row moment")
        source = operand.source
        port = replace(source, index=0)
        local = _local(original, {source: port}, {(source.index, source.labels, source.one_hot): port})
        require(local is not None, out, "the same input on every edge of the moment")
        return moment_ratio.build(g, x, name, local)

    def domain(op):
        from ..primitives import of
        require(at(of(op), op) is not None, out,
                "a verified degree-zero ratio of a nonnegative moment on a nonsingleton dense feature row")
        return True

    return Reading(out, (operand,), build, summary(transfer, 1), domain=domain)
