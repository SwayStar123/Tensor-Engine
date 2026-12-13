"""Structural properties of a term and its linearisation."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .. import provenance
from ..activations import ACTIVATIONS
from ..exponents import ONE, mono_max
from ..primitives import base
from ..graph import exact_count
from . import contractions, diff
from .memo import dependent, fact
from .term import (ENTRIES, FEATURE, KEY, Co, Const, Ein, Fac, Fold, Input, Mod, Move, Param, Rec, Red, Sel, Slot, Stop, walk)


def _is(t, *fns):
    return isinstance(t, Co) and t.fn in fns


def function(out):
    if isinstance(out, Co) and len(out.args) == 1 and out.fn.partition("@")[0] in ACTIVATIONS:
        return ACTIVATIONS[out.fn]
    return None


def activation(out):
    fn = function(out)
    return fn if fn is not None and isinstance(out.args[0], Input) else None


def shift(out):
    """Input plus one learned entry: direct, cropped or selected by a coordinate table."""
    from .term import Aff, Pred
    match out:
        case Co(fn="add", args=(Input() as x, b)) if x.labels == out.labels:
            match b:
                case Param() | Move(ix=Aff(tap=None, fill=0), args=(Param(),)):
                    return x, b, True
                case Ein(args=(Pred(pred=("=", row, ("table", index, _, _))), Param() as w)) if (
                        w.labels[0] == row and row not in b.labels):
                    return x, b, all(i >= 0 for line in index for i in line)
    return None


def interpolation(out):
    """The same left endpoint enters the residual and the difference."""
    match out:
        case Co(fn="add", args=(x, Co(fn="mul", args=(Param() as w, Co(fn="sub", args=(y, old)))))) if old is x:
            return x, y, w
    return None


@fact
def scalar(out):
    if act := activation(out):
        return act.breakpoints
    for t in walk(out):
        if t.labels != out.labels or not (isinstance(t, (Input, Stop)) or _is(t, "mul", "add", "sub", "neg", "sq")):
            return None
    return ()


def jet(op, out, xs):
    from ..jets import Jet
    if act := activation(out):
        return xs[out.args[0].index].composed(act.taylor)
    values = {}
    for t in walk(out):
        if isinstance(t, Input):
            values[t] = xs[t.index]
        elif isinstance(t, Stop):
            values[t] = values[t.arg].detached()
        elif isinstance(t, Const) and not t.labels and isinstance(t.value, (int, float)):
            values[t] = Jet.constant(t.value)
        elif isinstance(t, Fac) and op.attrs.get("factor") == ONE:
            values[t] = Jet.constant(op.attrs.get("base_factor", 1.))
        elif _is(t, "add", "sub", "mul", "sq", "neg"):
            x, *rest = (values[a] for a in t.args)
            if t.fn in ("mul", "sq"):
                values[t] = x * (rest[0] if rest else x)
            elif t.fn == "neg":
                values[t] = x.scaled(-1)
            else:
                values[t] = x + (rest[0] if t.fn == "add" else rest[0].scaled(-1))
        else:
            return None
    return values[out]


def _degree(out, env):
    """0 independent, 1 homogeneous linear, 2 unknown. For a scan prove a state invariant from the zero start."""
    for t in walk(out, bodies=False):
        if t in env:
            continue
        ds = [env[a] for a in t.operands]
        d = 2 if any(ds) else 0
        if isinstance(t, Ein) or _is(t, "mul"):
            d = min(2, sum(ds))
        elif _is(t, "add", "sub", "identity", "neg") or isinstance(t, Move) and not getattr(t.ix, "fill", 0):
            if len(set(ds)) == 1:
                d = ds[0]
        elif _is(t, "where") and not ds[0]:
            degrees = {degree for x, degree in zip(t.args[1:], ds[1:])
                       if not (isinstance(x, Const) and not x.labels and x.value == 0)}
            if len(degrees) == 1:
                d, = degrees
        elif _is(t, "div") and ds[1] == 0:
            d = ds[0]
        elif isinstance(t, Red) and t.how in ("mean", "sum") or isinstance(t, (Fold, Stop)):
            d = ds[0]
        elif isinstance(t, Rec):
            slots = dict(zip(t.at, ds))
            for state in (0, 1):
                body = {**slots, t.state: state}
                if _degree(t.next, body) == state:
                    d = _degree(t.out, body)
                    break
        env[t] = d
    return env[out]


@dependent
def linear_inputs(op, out):
    leaves = {t: t.index if isinstance(t, Input) else base.PARAM for t in walk(out) if isinstance(t, (Input, Param))}
    return tuple(i for i in sorted(set(leaves.values()), key=lambda i: (i == base.PARAM, i))
                 if not (i == base.PARAM and op.value_mapped)
                 and _degree(out, {t: int(j == i) for t, j in leaves.items()}) == 1)


@fact
def _inputs(out):
    return sorted({x.index for x in walk(out) if isinstance(x, Input)})


def _value_ports(out, single=None):
    """Finite changes, not executed pullbacks: Stop passes a change, and Fold also reads its incoming stream."""
    ports = {}
    for t in walk(out, bodies=False):
        if isinstance(t, Input):
            value = {t.index}
        elif isinstance(t, Param):
            value = {base.PARAM}
        elif isinstance(t, Fold):
            value = ports[t.step] | ports[t.stream]
        elif (weights := contractions.normalized(t)) and weights[2] is None and (
                _singleton(weights[1]) or weights[1] == single):
            value = set()
        else:
            value = set().union(*(ports[x] for x in t.operands))
        ports[t] = value
    return ports


def _singleton(lab):
    return exact_count(lab.dim if lab.dim is not None else lab.extent) == 1


def flat_ports(out, op, graph, values):
    """Port cuts from an activation's constant pieces or a normalization with only one entry."""
    if act := activation(out):
        i = out.args[0].index
        c = values[i]
        return (i,) if c is not None and all(act.derivative_vanishes(x, d) for x, d in c.points()) else ()
    axis = contractions.mixture_axis(out)
    if axis is None:
        return ()
    if not _singleton(axis):
        from ..primitives import of
        from ..primitives.stream import stream_updates
        from .term import Bc
        # A stream with no updates consists of the singleton axis inserted at its start.
        for node in walk(out):
            if not isinstance(node, Input) or axis not in node.labels:
                continue
            x = op.inputs[node.index]
            if x.producer is None or of(x.producer).stream_role != "start":
                return ()
            start = base.term_for(of(x.producer), x.producer).out
            if (not isinstance(start, Fold) or not isinstance(start.step, Move)
                    or not isinstance(start.step.ix, Bc) or start.step.ix.extent != 1
                    or start.labels.index(start.step.ix.axis) != node.labels.index(axis)
                    or stream_updates(x, graph)):
                return ()
            break
        else:
            return ()
    slots = set(range(len(values))) | ({base.PARAM} if op.param is not None else set())
    return slots - _value_ports(out, axis)[out]


def gradient_order(out, i):
    return 1 if (base.PARAM if i is None else i) in _value_ports(out)[out] else None


def sums_operands(out):
    """Additive paths from distinct inputs, allowing coefficients independent of both operands."""
    additive = {}
    for t in walk(out, bodies=False):
        if isinstance(t, Input):
            ports = {t.index}
        elif isinstance(t, (Param, Fac, Const)):
            ports = set()
        elif _is(t, "add", "sub", "mul"):
            a, b = (additive[x] for x in t.args)
            ports = None if a is None or b is None or t.fn == "mul" and a and b else a | b
        else:
            ports = None
        additive[t] = ports
    return bool(additive[out] and len(additive[out]) == 2)


def _jump(t):
    return (isinstance(t, Sel) and (t.finite or not t.every)
            or isinstance(t, Red) and t.how == "max" and t.first is not None)


def kinked(out):
    return any(_jump(t) or _is(t, "clamp") for t in walk(out))


def dead_entries(out):
    act = activation(out)
    return bool(act and act.flat) or any(_jump(t) for t in walk(out))


def multiplicative_inputs(out, carried):
    """The differential on a value port reads the other factors of a product, including detached gates."""
    ports = _value_ports(out)
    pairs = {}
    for t in ports:
        if isinstance(t, Rec):
            for i in carried:
                for j in sorted(ports[t] - {i}):
                    pairs[i, j] = None
            continue
        if _is(t, "where") and any(isinstance(n, Sel) for n in walk(t.args[0])):
            for i in ports[t.args[1]]:
                for j in ports[t.args[0]] - {i}:
                    pairs[i, j] = None
        if not (isinstance(t, Ein) or _is(t, "mul")):
            continue
        for a in t.args:
            if len(ports[a]) != 1 or base.PARAM in ports[a] or contractions.normalized(a):
                continue
            i, = ports[a]
            for b in t.args:
                if b is a or i in ports[b]:
                    continue
                weights = contractions.normalized(b)
                if i not in carried and not weights:
                    continue
                for j in sorted(ports[b], key=lambda j: (j == base.PARAM, j)):
                    if j != base.PARAM or weights:
                        pairs[i, j] = None
    return tuple(pairs)


@fact
def multiplied(out):
    """An entrywise parameter gate on the varying branch, excluding the stream it updates."""
    ports = _value_ports(out)
    stream = ports[out.stream] if isinstance(out, Fold) else set()
    result = set()
    for t in ports:
        if _is(t, "mul"):
            for a, b in (t.args, t.args[::-1]):
                if ports[b] == {base.PARAM}:
                    result.update(ports[a] - {base.PARAM} - stream)
    return tuple(sorted(result))


@fact
def _parameter_contraction(out):
    return next((t for t in walk(out) if isinstance(t, Ein) and _inputs(t)
                 and any(isinstance(a, Param) for a in walk(t))), None)


@fact
def matrix(out):
    """A diagonal filter can contract a tap without writing a new axis."""
    from .matrix import contracts
    from .member import sides
    mat = _parameter_contraction(out)
    if mat and len(mat.args) == 2 and isinstance(mat.args[1], Param):
        if contracts(mat) or sides(mat):
            return mat
    return None


def query(out):
    """A stored vector contracted against the same features in every entry of a stack."""
    mat = _parameter_contraction(out)
    if mat and any(l.sort == ENTRIES for l in mat.labels) and set(roles(out)) == {"in"}:
        return mat
    return None


@fact
def outer_product(defn):
    """Each factor of a per-use adjoint product holds a disjoint side of the stored matrix."""
    grad = diff.adjoint(defn).get(None)
    if not isinstance(grad, Ein) or len(grad.args) != 2:
        return False
    a, b = (set(t.labels).intersection(grad.labels) for t in grad.args)
    return bool(grad.labels and a.isdisjoint(b) and a | b == set(grad.labels))


@fact
def roles(out):
    mat = _parameter_contraction(out)
    w = next(t for t in walk(out) if isinstance(t, Param))
    if mat is None:
        ports = _value_ports(out)
        added = any(_is(t, "add") and any(ports[a] == {base.PARAM} for a in t.args) for t in ports)
        # A logit shift indexes separate maps on the kept axes; a pure shift only writes.
        normalized = any(contractions.normalized(t) for t in ports)
        return tuple("out" if added and (not normalized or l.sort == ENTRIES) else "diag" for l in w.labels)
    return contraction_roles(mat, w)


def contraction_roles(mat, w):
    """Use the immediate operand labels; a producer can have its own, unrelated parameter."""
    read = {l for a in mat.args if w not in walk(a) for l in a.labels}
    return tuple("in" if l not in mat.labels else "diag" if l in read or slot and slot[0] == "group_dims"
                 else "out" for l, slot in zip(w.labels, w.slots))


def support(op, out):
    if matrix(out):
        known = {"transpose", "factor", "free_axes", "positions", "positions_prefix", "positions_stated",
                 "builder_positions", *base.REFRESHED}
        if len(op.inputs) != 1 or base.per_entry_support(op, known) is None:
            return None
        if any(isinstance(t, Input) and t.one_hot for t in walk(out)):
            return None if transposed(out) else "columns"
        return "full"
    nodes = walk(out)
    if op.param is None or any(isinstance(t, Move) and any(isinstance(x, Param) for x in walk(t)) for t in nodes):
        return None
    known = set()
    for t in nodes:
        if isinstance(t, Fold):
            known.update(("factor", "imposed_scale_inputs", "free_axes", "stream", "depth", "normalized"))
        if isinstance(t, Red) and _is(t.arg, "sq"):
            known.update(("eps", "norm_kind", "over", "clamp", "default_eps", "constant_gain"))
        if contractions.normalized(t):
            known.update(("keys", "queries", "mask"))
        if _is(t, "add"):
            known.add("param_slice")
    return base.per_entry_support(op, known)


@fact
def transposed(out):
    w = next(t for t in walk(out) if isinstance(t, Param))
    return any(slot and slot[0] == "out_dims" and role == "in" for role, slot in zip(roles(out), w.slots))


@fact
def projection(out):
    """Identify the radial subtraction: a value divided by the root of its own reduced square."""
    while _is(out, "mul") and isinstance(out.args[1], (Param, Const)):
        out = out.args[0]
    if not _is(out, "mul", "div"):
        return None
    x, divisor = out.args
    if out.fn == "div" and _is(divisor, "clamp"):
        divisor = divisor.args[0]
    if not (_is(divisor, "sqrt", "sqrt0") if out.fn == "div" else _is(divisor, "rsqrt")):
        return None
    square = divisor.args[0]
    if _is(square, "add") and isinstance(square.args[1], Const):
        square = square.args[0]
    if isinstance(square, Red) and _is(square.arg, "sq") and square.arg.args[0] is x:
        return square
    return None


def own_gains(op, out):
    if activation(out):
        return base.own_first("taken at its slope at 0, an approximation (the slope's mean is not derived)")
    if stat := projection(out):
        exact = (stat.groups == 1 and all(l.sort == FEATURE for l in stat.over)
                 and provenance.grows([l.dim for l in stat.over]) and op.attrs["over"].axes is None)
        return base.OwnGains(lambda xs, y, a: (a.mul(a.div(y, xs[0]), a.sign(a.param(op)) if op.param else a.one),),
                             None if exact else "its statistic does not concentrate (not one over a growing count of "
                                                "its trailing features)")
    return None


def _parameter_part(t, g, p):
    """The varying part of a sum of cotangents. A direct path g contributes nothing to dJ."""
    if isinstance(t, Param):
        return p.sigma
    if isinstance(t, Slot):
        return g
    if isinstance(t, Const) and t.value in (-1, 1):
        return ONE
    if isinstance(t, Ein) and not contractions.summed(t):
        values = [_parameter_part(x, g, p) for x in t.args]
        if all(v is not None for v in values):
            return sum(values, ONE)
    return None


def _affine(primitive, op, defn, xs, grads, g, p, factor, a, sym):
    from .. import copies
    adjoints = diff.adjoint(defn)
    varying = list(grads)
    for i, adj in adjoints.items():
        if i is not None and _is(adj, "add") and p is not None:
            terms = [_parameter_part(x, g, p) for x in adj.args if any(isinstance(v, Param) for v in walk(x))]
            if terms and all(v is not None for v in terms):
                varying[i] = mono_max(terms)
    parts = copies.centered(primitive, op, xs, grads, p, factor, a, sym, varying)
    for i, adj in adjoints.items():
        if i is None:
            continue
        # A reduction broadcasts the same cotangent over every removed copy.
        if isinstance(adj, diff.Transpose) and isinstance(adj.source, Red) and adj.source.groups == 1:
            reduced = {l.dim.name for l in adj.source.over if l.sort == FEATURE and l.dim is not None}
            for axis in (sym.axes[i] - sym.out_axes) & reduced:
                parts[i][axis] = None
        # A shift alone preserves constants. Coordinate-dependent coefficients in a rotation need not.
        if not any(isinstance(x, diff.Differential) for x in walk(adj)):
            continue
        for t in walk(adj):
            if isinstance(t, diff.Transpose) and isinstance(t.source, Move):
                ix = t.source.ix
                if isinstance(ix, Mod) and ix.shift and ix.axis.dim and ix.axis.dim.name in sym.axes[i]:
                    parts[i][ix.axis.dim.name] = grads[i]
    return parts


@dataclass(frozen=True)
class Coefficient:
    value: int
    weight: int
    over: frozenset[str]
    targets: frozenset[str]
    stream: bool
    gradient: diff.Differential

    def role(self, index, repeated):
        if not repeated:
            return "weights" if index == self.weight else "values"
        if self.stream:
            return "mixing" if index == self.weight else "stream"
        return "write" if index == self.weight else "branch"


def coefficients(primitive, op, defn):
    """Orient the two factors by which carries the value. Read the coefficient gradient's count from its VJP."""
    if "COEFFICIENT_GRADIENT" not in primitive.claims:
        return
    out = defn.out
    adjoints = diff.adjoint(defn)
    for v, w in primitive.multiplicative_inputs(op):
        adj = adjoints.get(w)
        if not isinstance(adj, diff.Differential) or not isinstance(adj.like, Input):
            continue
        product = adj.source
        if not (isinstance(product, Ein) or _is(product, "mul")):
            continue
        for value in product.args:
            if isinstance(value, Input) and value.index == v:
                over = frozenset(l.dim.name for l in value.labels if l not in product.labels and l.dim)
                targets = frozenset(l.dim.name for l in product.labels if l not in value.labels and l.dim)
                yield Coefficient(v, w, over, targets, isinstance(out, Fold) and value is out.stream, adj)


def _coefficients(edges, primitive, op, xs, grads, g, p, factor, a, sym):
    from .. import copies, rules
    from ..claims import COEFFICIENT_GRADIENT
    cen = copies.centered(primitive, op, xs, grads, p, factor, a, sym)
    streams = {axis for edge in edges if edge.stream for axis in edge.over}
    for edge in edges:
        v, w = edge.value, edge.weight
        count = sum((l.terms for l in contractions.summed(edge.gradient)), ONE)
        common = rules.gradient_common(count, a)
        scale = factor if any(isinstance(t, Fac) for t in walk(edge.gradient)) else ONE
        axes = sym.axes[w] & streams & sym.out_axes if streams else sym.axes[w]
        for axis in axes:
            grad, dev = (g, sym.devs[v].get(axis)) if axis in edge.over else (sym.centered.get(axis), xs[v])
            cen[w][axis] = None if grad is None or dev is None else mono_max(
                COEFFICIENT_GRADIENT.exponent(grad=grad, count=count, mean=dev + common, noise=dev, factor=scale))
        if edge.stream:
            for axis in edge.over & sym.out_axes:
                cen[v][axis] = grads[v]
            continue
        if edge.over and not edge.targets and edge.over <= sym.axes[v] and base.SCALE in sym.invariance:
            found = [cen[w][axis] for axis in edge.over if cen[w].get(axis) is not None]
            grads[w] = mono_max(found) if found else None
        for axis in edge.over & sym.axes[v]:
            dev = sym.devs[w].get(axis)
            part = sym.centered.get(axis) if axis in edge.targets else None
            terms = ([] if dev is None else [grads[v] + dev - xs[w]]) + (
                [] if part is None else [rules.backward(op, xs, part, p, factor, a)[v]])
            cen[v][axis] = mono_max(terms) if terms else None
    return cen


def centered(primitive, op, defn, xs, grads, g, p, factor, a, sym):
    """J dg + dJ[dx] g. Relative changes of a smooth slope are first order, kink crossings cost a square root."""
    if primitive.affine(op):
        return _affine(primitive, op, defn, xs, grads, g, p, factor, a, sym)
    if edges := tuple(coefficients(primitive, op, defn)):
        return _coefficients(edges, primitive, op, xs, grads, g, p, factor, a, sym)
    out = defn.out
    act, radial = activation(out), projection(out)
    weights = contractions.normalized(out)
    pair = len(xs) == 2 and primitive.linear_inputs(op) == (0, 1)
    if not (act or radial or pair or weights and weights[1].sort == KEY):
        return [dict.fromkeys(axes, grad) for axes, grad in zip(sym.axes, grads)]
    adjoints = diff.adjoint(defn)

    def variation(i, axis):
        adj = adjoints.get(i)
        if adj is None:
            return
        for j in _inputs(adj):
            dev = sym.devs[j].get(axis)
            if dev is None:
                continue
            relative = dev - xs[j]
            if act:
                yield g + relative * (Fraction(1, 2) if act.breakpoints else 1)
            else:
                share = ONE
                if radial and base.floor_bound(op):
                    from .normalise import ROOT
                    from ..rulelang import semantics
                    share = semantics.quantity(ROOT, op, xs) * 2
                yield grads[i] + relative + share
        if sym.param_relative.get(axis) is not None and any(isinstance(t, Param) for t in walk(adj)):
            yield grads[i] + sym.param_relative[axis]
    from .. import copies
    return copies.jacobian(op, xs, grads, p, factor, a, sym, variation)
