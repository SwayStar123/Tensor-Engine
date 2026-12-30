"""One power of a row mean. Degree.Row.read_sound identifies the executed real
map, not a derivative or RMS law. All coefficient readings use ROW_LAW.
"""
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from types import SimpleNamespace

from .. import core, rulelang as r
from ..assumptions import NONZERO_NORM_ROWS, NORM_EPS_NEGLIGIBLE, Stated
from ..param_geometry import is_lookup_input
from ..primitives.base import AT_LEAST, AT_MOST, EXACT, UNIT, floor_bound, rescaled
from . import evidence, term
from .bounds import fixed_scalar
from .canonical import number, rebuild
from .correspondence import _local, labelled, placed
from .memo import dependent, term_for
from .reads import valued
from .program import Reading, require


ROW_LAW = Stated(
    "homogeneous row moments",
    "For m = mean |x|^p: at init and in training each row's RMS and m^(1/p) are comparable to "
    "its nonzero input scale s, with mean |x|^(2p-2) = O(s^(2p-2)); finite changes have comparable Lp "
    "and RMS. These bounds (including inverse moments) hold jointly with the changes and cotangents "
    "weighting rows, on the stated side of the floor. A live cotangent keeps a nonvanishing share "
    "outside the span of the divisor gradient; changes read as attained stay separated from radial "
    "cancellation. All forward and adjoint intermediates stay finite and rounding preserves these "
    "comparisons. RMS prediction alone replaces m by its Gaussian expectation; no unit RMS is implied.")


def transfer(x):
    from .rules import Transfer
    # |D(x+h)-D(x)| <= Lp(h). The VJP is (g - grad D * <x,g>/D)/D,
    # with ||grad D||_2 = O(n^-1/2) on ROW_LAW, not an orthogonal projection.
    bound = r.Flag("floor_bound")
    divisor = r.If(bound, r.ONE_, x.value)
    value = r.Do(r.Regime(x.value.index, "input", False, divisor=True), r.If(bound, x.value, r.ONE_))
    change = r.If(r.Absent(x.change), r.NOTHING, r.Saturate(r.Sub(x.change, divisor), r.ONE_))
    return Transfer(value, change, lambda g: x.pull(r.Sub(g, divisor)), (NONZERO_NORM_ROWS, ROW_LAW))


def _wire(op, out, nodes):
    inputs = [n for n in nodes if isinstance(n, term.Input)]
    if not inputs or not any(isinstance(n, term.Red) and n.how == "mean" for n in nodes):
        return None
    x = inputs[0]
    if (x.labels != out.labels or any(n.one_hot or n.labels != x.labels or n.index != x.index for n in inputs)
            or any(not isinstance(n, (term.Input, term.Red, term.Co)) and number(n) is None for n in nodes)
            or any(isinstance(n, term.Co) and not n.fn.isidentifier() for n in nodes)):
        return None
    axes = tuple(l for l in x.labels if l.sort == term.FEATURE)
    if not axes or x.index != 0:
        return None
    wire, labels = valued(op, term.Defn(out), "degrees")
    positions = {l: j for j, l in enumerate(labels)}
    ids = evidence.sequence(positions[l] for l in axes)
    return x, f"{wire.partition(' ')[2]} {x.index} {ids}"


def cuts(out):
    """Propose every cut in one scan. Recheck the local program after graph binding."""
    if not core.available():
        return {}
    nodes = term.walk(out)
    wire = _wire(SimpleNamespace(inputs=(None,)), out, nodes)
    if not wire:
        return {}
    x, program = wire
    _, *sites = core.ask("degree.cuts " + program).split()
    return {nodes[int(i)]: x for i in sites}


@dataclass(frozen=True)
class Ratio:
    source: term.Input
    statistic: term.Red
    power: int
    eps: Fraction | None

    def action(self, op):
        if self.eps is not None and floor_bound(op):
            return rescaled(op, {})
        i = self.source.index
        return rescaled(op, {i: 0}, stated={} if self.eps is None else {i: (NORM_EPS_NEGLIGIBLE,)})

    def comparison(self, ins, bases):
        """Row.bound_sound transports supplied RMS bounds, retaining the exact threshold ratio."""
        if self.eps is None:
            return None
        i = self.source.index
        scale, base = ins[i] * self.power, bases[i]
        if base is not None and math.isfinite(base.value):
            lo = int(base.side in (AT_LEAST, EXACT))
            hi = int(base.side in (AT_MOST, EXACT))
            reply = core.ask(f"degree.bound {self.power} {core._fraction(self.eps)} "
                             f"{core._fraction(Fraction(base.value))} {lo} {hi}")
            if reply != "_":
                lower, upper, num, den = reply.split()
                sides = {("true", "true"): EXACT, ("true", "false"): AT_LEAST, ("false", "true"): AT_MOST}
                if side := sides.get((lower, upper)):
                    return scale, Fraction(int(num, 0), int(den, 0)), side
        return scale, float(self.eps), UNIT

    def require_room(self, op, d):
        """A copied scalar has no non-radial direction, however wide the broadcast."""
        from ..onset import copies_at_init
        from .normalise import copied_at_executed_depth
        if not self.action(op).degrees:
            return
        x = op.inputs[self.source.index]
        axes = frozenset(i for i, dim in enumerate(x.dims) if dim.extent != 1)
        zero = frozenset(p for p, scales in d.scales.items() if scales.sigma is None)
        require(not copied_at_executed_depth(op, x, d.graph, copies_at_init(d.graph, zero), axes),
                self.statistic, "a non-radial direction, not a row of exact copies")

    def measure(self, op, xs):
        if self.eps is not None:
            import torch
            from .run import interpret
            double = SimpleNamespace(dtype=torch.float64)
            m = interpret(term.Defn(self.statistic), op, [x.double() for x in xs], None, double)
            return m, float(self.eps), 0.

    def predict(self, x):
        """Gaussian mean-field approximation, retaining the positive floor."""
        from .. import constants
        require(x.rms > 0, self.statistic, "a nonzero Gaussian row")
        m = constants.act_moment("abs", self.power)
        floor = float(self.eps or 0.) ** (1 / self.power) / x.rms
        # Work in units of the larger root to avoid raising a large RMS to p.
        root = m ** (1 / self.power)
        hi, lo = max(root, floor), min(root, floor)
        return (1 + (lo / hi) ** self.power) ** (-1 / self.power) / hi


def at(rule, op):
    if core.available() and op.param is None and len(op.inputs) == 1 and (definition := term_for(rule, op)):
        return certified(op, definition.out)


def certified(op, out):
    if core.available() and op.param is None and len(op.inputs) == 1 and isinstance(out, term.Co):
        return _certified(op, out)


@dependent
def _certified(op, out):
    """One labelled slot; all powers representable in every execution precision."""
    from .normalise import fixed_entries, statistic
    nodes = term.walk(out)
    wire = _wire(op, out, nodes)
    if wire is None:
        return None
    x, program = wire
    source, = op.inputs
    if is_lookup_input(source) or source.physical_layout is None or not placed(source, x):
        return None
    for n in nodes:
        if not labelled(n):
            return None
        if isinstance(n, term.Co) and n.fn == "pow":
            q = number(n.args[1])
            if q is None or not fixed_scalar(q) or q.numerator.bit_length() > 8 or q.denominator.bit_count() != 1:
                return None
        if isinstance(n, term.Const) and (number(n) is None or number(n) != float(n.value)):
            return None
    reply = core.ask("degree.row " + program)
    if reply == "_":
        return None
    site, p, num, den = (int(s, 0) for s in reply.split())
    stat, eps = nodes[site], Fraction(num, den)
    if (p > 32 or not isinstance(stat, term.Red) or stat.statistic is not None or stat.first is not None
            or any(l.dim is None for l in stat.over) or eps and not fixed_scalar(eps)):
        return None
    over = statistic(stat)
    if not evidence.proves("room", evidence.powers(over.size), fixed_entries(over) or 0, 0, 0):
        return None
    # The verified profile has a single statistic and at most one additive floor.
    signal = {}
    for n in nodes:
        if isinstance(n, term.Co) and n.fn == "add":
            signal[n] = stat
        elif any(a in signal for a in n.operands):
            signal[n] = rebuild(n, signal)
    if core.ray(op, term.Defn(signal.get(out, out)), x.index, stat.labels):
        return Ratio(x, stat, p, eps or None)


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
                "a verified degree-zero ratio of an absolute moment on a nonsingleton dense feature row")
        return True

    return Reading(out, (operand,), build, summary(transfer, 1), domain=domain)
