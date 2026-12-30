"""One power of a row mean. Degree.Row.read_sound identifies the executed real
map, not a derivative or RMS law. All coefficient readings use HOMOGENEOUS_ROW_MOMENTS.
"""
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from types import SimpleNamespace

from .. import core, rulelang as r
from ..assumptions import HOMOGENEOUS_ROW_MOMENTS, NONZERO_NORM_ROWS, NORM_EPS_NEGLIGIBLE
from ..graph import Reduction
from ..param_geometry import is_lookup_input
from ..primitives.base import AT_LEAST, AT_MOST, EXACT, UNIT, floor_bound, rescaled
from . import evidence, term
from .bounds import fixed_scalar
from .canonical import number, rebuild
from .correspondence import _local, labelled, placed
from .memo import dependent, term_for
from .reads import valued
from .program import Reading, require


def transfer(x):
    from .rules import Transfer
    # |D(x+h)-D(x)| <= Lp(h). The VJP is (g - grad D * <x,g>/D)/D,
    # with ||grad D||_2 = O(n^-1/2) on HOMOGENEOUS_ROW_MOMENTS, not an orthogonal projection.
    bound = r.Flag("floor_bound")
    divisor = r.If(bound, r.ONE_, x.value)
    law = NONZERO_NORM_ROWS, HOMOGENEOUS_ROW_MOMENTS
    value = r.Do(r.Regime(x.value.index, "input", False, divisor=True),
                 r.Under(law, r.If(bound, x.value, r.ONE_), attained=True))
    change = r.If(r.Absent(x.change), r.NOTHING, r.Saturate(r.Sub(x.change, divisor), r.ONE_))
    return Transfer(value, r.Under(law, change, attained=False),
                    lambda g: x.pull(r.Under(law, r.Sub(g, divisor), attained=True)), law)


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
    if not axes:
        return None
    # The theorem has one local slot. Rebase the source, preserving every
    # node address (in particular the returned reduction site).
    if op is None:
        op = SimpleNamespace(inputs=(None,))
        local = {}
        for n in nodes:
            local[n] = replace(n, index=0) if isinstance(n, term.Input) else rebuild(n, local)
        out = local[out]
    elif x.index not in range(len(op.inputs)):
        return None
    wire, labels = valued(op, term.Defn(out), "degrees")
    positions = {l: j for j, l in enumerate(labels)}
    ids = evidence.sequence(positions[l] for l in axes)
    return x, f"{wire.partition(' ')[2]} 0 {ids}"


def cuts(out):
    """Propose every cut in one scan. Recheck the local program after graph binding."""
    if not core.available():
        return {}
    nodes = term.walk(out)
    wire = _wire(None, out, nodes)
    if not wire:
        return {}
    x, program = wire
    _, *sites = core.ask("degree.cuts " + program).split()
    found = {nodes[int(i)]: x for i in sites}
    if len(found) > 1:
        # A local rule would re-embed the whole shared prefix in each kernel.
        owners = {node: node for node in found}
        for node in reversed(nodes):
            if node in owners:
                for a in node.operands:
                    if not isinstance(a, (term.Input, term.Const)):
                        if owners.setdefault(a, owners[node]) is not owners[node]:
                            return {}  # keep ordinary composition, never duplicate a shared statistic
    return found


def _directions(d, readers):
    """The angular premise is local to fresh, mixing adjoints. Transport
    it back through scaled isometries, never through an arbitrary reduction."""
    from ..onset import copies_at_init
    from ..primitives import of
    from . import transport, writes

    def preserves(o):
        rule = of(o)
        if o.param is not None or len(o.inputs) != 1:
            return False
        view = transport.image(term_for(rule, o))
        if view and view.unchanged and view.transpose:
            return True
        scale = rule.scalar_multiplier(o)
        return scale is not None and fixed_scalar(scale[1])

    # The downstream seed can still depend on the draw: nonalignment is
    # stated, not inferred from freshness. Every path has to reach such a read.
    losses = set(d.graph.loss_inputs)
    active, supported = set(), set()
    for o in reversed(d.graph.ops):
        uses = readers.get(o.output, ())
        if uses and o.output not in losses and all(u in active for u in uses):
            supported.add(o.output)
        if o.output in supported and preserves(o) or of(o).applies_matrix(o) and writes.fresh(o):
            active.add(o)
    zero = frozenset(p for p, scales in d.scales.items() if scales.sigma is None)
    return copies_at_init(d.graph, zero).states, supported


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
        if self.eps is None:
            return None
        i = self.source.index
        evidence = threshold(self.power, self.eps, bases[i])
        return (ins[i] * self.power, *(evidence or (float(self.eps), UNIT)))

    def require_room(self, op, d, readers):
        """One ambient direction is not enough. Never assume a read-back
        of the normalising statistic gives a transverse cotangent."""
        from .. import rule_memo
        if not self.action(op).degrees:
            return
        x = op.inputs[self.source.index]
        axes = frozenset(i for i, dim in enumerate(x.dims) if dim.extent != 1)

        states, supported = rule_memo.once(("row directions", id(d)), d, lambda: _directions(d, readers))
        require(not any(axes <= copies[x.name] for _, copies in states),
                self.statistic, "a non-radial direction, not a row of exact copies")
        require(op.output in supported, self.statistic, "a transverse cotangent law outside fresh mixing adjoints")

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


def threshold(power, eps, base):
    """Transport a declared RMS bound to the exact moment threshold (Row.bound_sound)."""
    from .. import certified as rounding
    if not core.available() or base is None or not math.isfinite(base.value) or not math.isfinite(eps):
        return None
    if base.square is None:
        return _threshold(power, Fraction(eps), Fraction(base.value), base.side)
    # Apply Jensen in units of the declared RMS. Never square a rounded radical.
    if base.square > 0:
        scale = rounding.exact_product([(base.square, Fraction(power, 2))])
        if scale is not None:
            return _threshold(power, Fraction(eps) / scale, Fraction(1), base.side)
        # For an irrational scale only use outward evidence, never equality.
        if base.side in (AT_MOST, EXACT):
            high = rounding.bound([(base.square, Fraction(1, 2))], up=True)
            if math.isfinite(high):
                return _threshold(power, Fraction(eps), Fraction(high), AT_MOST)
    return None


@lru_cache(maxsize=4096)
def _threshold(power, eps, value, side):
    lo = int(side in (AT_LEAST, EXACT))
    hi = int(side in (AT_MOST, EXACT))
    reply = core.ask(f"degree.bound {power} {core._fraction(eps)} {core._fraction(value)} {lo} {hi}")
    if reply != "_":
        lower, upper, num, den = reply.split()
        sides = {("true", "true"): EXACT, ("true", "false"): AT_LEAST, ("false", "true"): AT_MOST}
        if bound := sides.get((lower, upper)):
            return Fraction(int(num, 0), int(den, 0)), bound


def at(rule, op):
    if core.available() and op.param is None and len(op.inputs) == 1 and (definition := term_for(rule, op)):
        return certified(op, definition.out)


def certified(op, out):
    from .normalise import parts
    if (core.available() and op.param is None and len(op.inputs) == 1 and isinstance(out, term.Co)
            and not parts(out)):
        return _profile(op, out)


@dependent
def _profile(op, out):
    """One labelled slot; all powers representable in every execution precision."""
    from .normalise import fixed_entries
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
    if (p > 32 or not isinstance(stat, term.Red) or stat.first is not None
            or any(l.dim is None for l in stat.over) or eps and not fixed_scalar(eps)):
        return None
    over = Reduction(tuple(l.dim for l in stat.over))
    if stat.statistic is not None and (stat.statistic != over or x.labels[-len(stat.over):] != stat.over):
        return None
    if not evidence.proves("room", evidence.powers(over.size), fixed_entries(over) or 0, 0, 0):
        return None
    sizes = [l.dim.base_size for l in stat.over]
    if None not in sizes and not evidence.proves("room", evidence.sequence(()), math.prod(sizes), 0, 0):
        return None
    # Row.read_sound proves the exact statistic and quotient. Its
    # eps-free proxy is used only under NORM_EPS_NEGLIGIBLE.
    signal = term.co("mul", x, term.co("pow", stat, term.Const((), Fraction(-1, p)))) if eps else out
    if core.ray(op, term.Defn(signal), x.index, stat.labels):
        return Ratio(x, stat, p, eps or None)


def equivalent(op, actual, local):
    """After port and label correspondence: the same proved real map on every row."""
    if op.param is None and len(op.inputs) == 1 and core.available():
        left = _profile(op, actual)
        right = _profile(op, local) if left else None
        return right is not None and (left.power, left.eps) == (right.power, right.eps)
    return False


def reading(out, original, operand):
    from . import normalise
    from .rules import summary

    source = operand.source
    port = replace(source, index=0)
    local = _local(original, {source: port}, {(source.index, source.labels, source.one_hot): port})
    require(local is not None, out, "the same input on every edge of the moment")
    # Propose the stronger projection whenever the certified moment is quadratic.
    # Correspondence checks both full profiles, including layout, before binding.
    wire = _wire(None, local, term.walk(local))
    require(wire is not None, local, "a complete local row")
    reply = core.ask("degree.row " + wire[1])
    if reply != "_":
        _, p, num, den = (int(s, 0) for s in reply.split())
        if p == 2:
            eps = Fraction(num, den)
            require(not eps or fixed_scalar(eps) and float(eps) == eps, out, "an exactly representable floor")
            return Reading(out, (operand,), lambda g, name, factor, x: g.norm(x, name, gain=False, eps=float(eps)),
                           summary(normalise.normalise, 1))

    def build(g, name, factor, x):
        from ..primitives import moment_ratio
        return moment_ratio.build(g, x, name, local)

    def domain(op):
        from ..primitives import of
        require(at(of(op), op) is not None, out,
                "a verified degree-zero ratio of an absolute moment on a nonsingleton dense feature row")
        return True

    return Reading(out, (operand,), build, summary(transfer, 1), domain=domain)
