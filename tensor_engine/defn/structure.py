"""Structural properties of a term and its linearisation."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from numbers import Integral

import numpy as np

from .. import provenance
from .._scalar import real_literal
from ..activations import ACTIVATIONS
from ..errors import DerivationError
from ..exponents import ONE
from ..graph import total_size
from ..primitives import base
from . import diff
from .memo import dependent, fact, table, term_for
from .contractions import fold_sum, mixture_axis
from .term import (BATCH, ENTRIES, FEATURE, Aff, Bc, Buf, Co, Const, Draw, Drop, Ein, Fac, Fold, Gat, Input, Label, Move,
                   Param, Pred, Radix, Rec, Red, Sel, Stop, Term, walk)


def _is(t, *fns):
    return isinstance(t, Co) and t.fn in fns


def added_input(out):
    """The fixed leaf and the input to which it is added, in either order."""
    if _is(out, "add") and len(out.args) == 2:
        for fixed, x in (out.args, out.args[::-1]):
            if isinstance(fixed, (Const, Buf)) and isinstance(x, Input):
                return fixed, x
    return None


def added(out):
    """The fixed leaf added to an input, if any."""
    return pair[0] if (pair := added_input(out)) else None


def projected_affine(tensor):
    """The state in W rms(state) + b, allowing fixed row scales and additive shifts."""
    from .. import core
    from ..primitives import of
    from . import bounds, slots
    if not core.available():
        return None
    sources, path = table(projected_affine), []
    while tensor not in sources and (op := tensor.producer) is not None and op.output is tensor:
        owner = of(op)
        ports = owner.rule_set.backward if owner.rule_set else None
        if isinstance(ports, tuple) and len(ports) != len(op.inputs):
            raise DerivationError(f"{tensor.name}: declared rule expects {len(ports)} input operands")
        if not (d := term_for(owner, op)):
            break
        out = d.out
        if (scaled := bounds.spine(out)) and not scaled[-1]:
            i, *_ = scaled
        elif _is(out, "add", "sub"):
            i = next((x.index for x, b in (out.args, out.args[::-1]) if isinstance(x, Input)
                      and (isinstance(b, (Param, Const, Buf)) or slots.read(op, out).adds)), None)
            if i is None:
                break
        else:
            sources[tensor] = _projected_state(op, out)
            break
        path.append(tensor)
        tensor = op.inputs[i]
    sources.update(dict.fromkeys(path, sources.get(tensor)))
    return sources.get(tensor)


def _projected_state(op, out):
    from ..primitives import of
    from . import laws, scalar, term
    if not (matrix := laws.matrix(op, out)) or not matrix.whole(op):
        return None
    use = parameter(out)
    x = use.source
    if not isinstance(x, Input) or use.labels("in") != tuple(l for l in x.labels if l.sort == FEATURE):
        return None
    vector = op.inputs[x.index]
    norm = vector.producer
    if (norm is None or norm.output is not vector or not norm.inputs or vector.dims != matrix.fan
            or not (d := term_for(of(norm), norm))):
        return None
    r = laws.radial(d.out)
    if (not r or r.centred or r.gains or r.clamp or r.summed or r.square.groups != 1
            or r.square.over != tuple(l for l in r.source.labels if l.sort == FEATURE)):
        return None
    # projected_cost needs a nonnegative epsilon for the unit-ball bound.
    eps = r.floor.value
    if callable(eps) and eps is not scalar.machine_epsilon:
        return None
    if eps is not scalar.machine_epsilon:
        eps = real_literal(eps, f"{vector.name} RMS epsilon")
    if scalar.scalar(norm, term.Defn(Const((), eps))).lower is None:
        raise DerivationError(f"{vector.name}: an RMS projection needs finite nonnegative epsilon")
    state = norm.inputs[r.source.index]
    return state if r.dims == state.dims == vector.dims else None


def activation(out):
    if isinstance(out, Co) and len(out.args) == 1 and isinstance(out.args[0], Input):
        if out.fn.partition("@")[0] in ACTIVATIONS:
            return ACTIVATIONS[out.fn]
    return None


@fact
def draw_signal(out):
    """The one full-layout input factor of a product with draws. Stops and identities preserve the
    forward value. Count occurrences at a product, even for two edges to the same subterm."""
    signals = {}
    drawn = False
    for node in walk(out):
        if isinstance(node, Draw):
            drawn = True
            signals[node] = None
        elif isinstance(node, Input):
            signals[node] = node
        elif isinstance(node, Stop):
            signals[node] = signals[node.arg]
        elif _is(node, "mul"):
            inputs = [signals[x] for x in node.args if signals[x] is not None]
            if len(inputs) > 1:
                return None
            signals[node] = next(iter(inputs), None)
        elif isinstance(node, Co) and len(node.args) == 1 and (act := ACTIVATIONS.get(node.fn)) and act.preserves_values:
            arg, = node.args
            signals[node] = signals[arg]
        else:
            return None
    signal = signals[out]
    return signal if drawn and signal is not None and signal.labels == out.labels else None


@dataclass(frozen=True)
class ParameterUse:
    """The stored slots of a coefficient, labelled by the coordinates of this application."""
    weight: Param
    roles: tuple[str, ...]
    source: Term | None = None
    mixture: Label | None = None
    crop: Move | None = None

    def labels(self, role):
        return tuple(l for l, r in zip(self.weight.labels, self.roles) if r == role)

    @property
    def carried_members(self):
        return tuple(l for l in self.labels("diag") if l in self.source.labels)

    @property
    def matrix(self):
        # A complete stored input side with no output labels writes one scalar.
        return "in" in self.roles and any(s and s[0] == "in_dims" for s in self.weight.slots)

    @property
    def fans(self):
        return tuple(tuple(l.dim for l in self.labels(r)) for r in ("in", "out"))

    @property
    def propagation_fans(self):
        reads, writes = self.fans
        return ONE if self.lookup else total_size(reads), total_size(writes) + self.broadcast

    @property
    def lookup(self):
        # A window over one-hot ids still selects columns, as the rule's `FAN_IN` reads it.
        x = self.source
        while isinstance(x, Move) and len(x.args) == 1:
            x = x.args[0]
        return isinstance(x, Input) and x.one_hot

    @property
    def broadcast(self):
        """Rows a broadcast stack's inactive members add to the executed fan-out."""
        return sum((l.terms for l in self.labels("diag") if l not in self.source.labels), ONE)

    @property
    def transposed(self):
        return self.matrix and any(slot and slot[0] == "out_dims" and role == "in"
                                   for role, slot in zip(self.roles, self.weight.slots))


@fact
def parameter(out):
    """Only contraction against values consumes a fan. Contracting a selector still writes a table image."""
    nodes = walk(out)
    leaves = [t for t in nodes if isinstance(t, Param)]
    if len(leaves) != 1:
        raise NotImplementedError("a parameter use reads exactly one parameter leaf")
    w, = leaves
    views = {w}
    crop = None
    for t in nodes:
        if isinstance(t, Move) and len(t.args) == 1 and t.args[0] in views:
            views.add(t)
            if isinstance(t.ix, Aff) and t.ix.tap is None:
                crop = t
        if isinstance(t, Ein) and len(t.args) == 2 and any(a in views for a in t.args):
            others = [a for a in t.args if a not in views]
            if len(others) != 1:
                raise NotImplementedError("a parameter contracted with itself has no input side")
            x, = others
            if isinstance(x, Pred):
                views.add(t)
                continue
            roles = tuple("diag" if slot and slot[0] == "group_dims" else
                          "in" if l not in t.labels else "diag" if l in x.labels else "out"
                          for l, slot in zip(w.labels, w.slots, strict=True))
            return ParameterUse(w, roles, x, mixture_axis(out), crop)
        if _is(t, "add", "sub") and any(a in views for a in t.args):
            # A shift of the output writes all axes. Inside a mixture its logits are
            # independent by channel; only the entry axis indexes the weights being mixed.
            if t is out:
                return ParameterUse(w, ("out",) * len(w.labels), crop=crop)
            if mixture_axis(out) is not None:
                return ParameterUse(w, tuple("out" if l.sort == ENTRIES else "diag" for l in w.labels))
    return ParameterUse(w, ("diag",) * len(w.labels), crop=crop)


def use(op):
    from ..primitives import of
    return parameter(term_for(of(op), op).out)


@dependent
def support(op, defn) -> str | None:
    """Send the adjoint's label boxes to the verified core. The full-box premise excludes
    unrecognised attributes, storage read other than through a layout view, crops, windows and routed members."""
    from .. import core
    if not core.available() or op.param is None:
        return None
    p = parameter(defn.out)
    w = p.weight
    if (w.differential is not None or p.crop is not None or op.param.group_dims
            or len(w.labels) != len(op.param.shape) or any(slot is None for slot in w.slots)):
        return None
    view = op.attrs.get("parameter_map")
    if view is not None and not view.relabels(op.param.shape):
        return None
    # a layout view maps the gradient's entries one to one: the stored parameter's support is the read's
    known = {"uses", "use_batch", "parameter_detached", "absorbed", "parameter_map", "parameter_shape",
             "raw_parameter_view", "execution_transpose"}
    if p.matrix:
        if (not isinstance(p.source, Input) or len(op.inputs) != 1
                or any(l.dim != getattr(op.param, side)[i] for l, (side, i) in zip(w.labels, w.slots))):
            return None
        known.update(("transpose", "factor", "free_axes", "positions", "positions_prefix", "positions_stated",
                      "builder_positions", *base.REFRESHED))
    elif any(isinstance(t, (Ein, Sel, Rec)) or isinstance(t, Move) and w in walk(t) for t in walk(defn.out)):
        return None
    elif isinstance(defn.out, Fold):
        known.update(("factor", "imposed_scale_inputs", "free_axes", "stream", "depth", "normalized"))
    elif projection(defn.out):
        known.update(("eps", "norm_kind", "over", "clamp", "default_eps", "constant_gain"))
    elif _is(defn.out, "div"):
        known.update(("keys", "queries", "mask"))
    elif _is(defn.out, "add") and w in defn.out.args and op.attrs.get("param_slice") is None:
        known.add("param_slice")
    if not set(op.attrs) <= known:
        return None
    grad = diff.adjoint(defn).get(None)
    if not isinstance(grad, Ein) or len(grad.args) != 2 or grad.labels != w.labels:
        return None
    labels = {}

    def axes(ls):
        return " ".join(map(str, (len(ls), *(labels.setdefault(l, len(labels)) for l in ls))))

    g, x = grad.args
    if p.matrix:
        rows, cols = (tuple(l for l, slot in zip(w.labels, w.slots) if slot[0] == side)
                      for side in ("out_dims", "in_dims"))
        request = f"product {axes(rows)} {axes(cols)} {axes(g.labels)} {axes(x.labels)} {int(p.lookup)}"
    else:
        request = f"entry {axes(w.labels)} {axes(g.labels + x.labels)}"
    return {"full": "full", "columns": "columns", "_": None}[core.ask("param.support " + request)]


def keeps_span(op):
    """One shared affine feature map. The caller checks that no parameter varies on the prefix."""
    from ..primitives import of
    p = of(op)
    if op.param is None or len(op.inputs) != 1:
        return False
    out = term_for(p, op).out
    if not _is(out, "mul", "add", "sub") or not isinstance(out.args[0], Input) or out.args[0].labels != out.labels:
        return False
    coefficient = out.args[1]
    while isinstance(coefficient, Move) and isinstance(coefficient.ix, Aff) and coefficient.ix.tap is None:
        coefficient, = coefficient.args
    return isinstance(coefficient, Param) and p.affine(op)


@fact
def projection(out):
    """Identify the radial subtraction: a value divided by the root of its own reduced square (`core`), times any
    trailing Param or Const factors."""
    while _is(out, "mul") and isinstance(out.args[1], (Param, Const)):
        out = out.args[0]
    found = core(out)
    return None if found is None else found[1]


@fact
def core(t):
    """A value times its inverse root statistic, or divided by a clamped root."""
    if not _is(t, "mul", "div"):
        return None
    u, root = t.args
    eps = 0.
    if t.fn == "div":
        if not _is(root, "clamp") or not _is(root.args[0], "sqrt", "sqrt0"):
            return None
        root, eps = root.args[0], root.attr
    elif not _is(root, "rsqrt"):
        return None
    s = root.args[0]
    if _statistic(s, u):
        return u, s, eps, True
    if t.fn == "mul" and _is(s, "add"):
        square, added = s.args
        if isinstance(added, Const) and _statistic(square, u):
            return u, square, added, False
    return None


def _statistic(s, u) -> bool:
    return isinstance(s, Red) and _is(s.arg, "sq") and s.arg.args[0] is u


TABLE = "a fixed table's entries scale it (read at exponent 0: a buffer growing with width is not covered)"
SHARED_DRAW = "a draw shared over its features scales it by a random factor"
RANDOM_FACTOR = "times another input, a random factor"
PATHS = "its gain on an input adds several paths, which may cancel"
NORMALISED_FOLD = "it normalises its stream's sum, read at the stream's scale"


@dataclass(frozen=True)
class _Linear:
    """A term as a sum over input index of path gains (each ``(xs, y, a) -> gain``) times that input, plus terms no
    input reaches; ``why``: what leaves the gains an exponent reading only (`base.OwnGains.inexact`)."""
    paths: dict
    why: frozenset = frozenset()

    def times(self, gain, why=()):
        return _Linear({i: tuple(lambda xs, y, a, f=f: a.mul(f(xs, y, a), gain(xs, y, a)) for f in fs)
                        for i, fs in self.paths.items()}, self.why | frozenset(why))

    def plus(self, other):
        paths = dict(self.paths)
        for i, fs in other.paths.items():
            paths[i] = paths.get(i, ()) + fs
        return _Linear(paths, self.why | other.why)


def _factor(op, t):
    """An input-free factor's gain at init and what leaves it inexact; None: not read."""
    if isinstance(t, Fac):
        return (lambda xs, y, a: a.factor(op)), ()
    if isinstance(t, Param):
        return (lambda xs, y, a: a.param(op)), ()
    if isinstance(t, Const) and not callable(t.value) and np.ndim(t.value) == 0:
        return (lambda xs, y, a: a.number(t.value)), ()
    if isinstance(t, Stop):
        return _factor(op, t.arg)
    if _is(t, "mul", "div") and len(t.args) == 2 and (parts := [_factor(op, x) for x in t.args]) and None not in parts:
        (f, why_f), (g, why_g) = parts
        combine = (lambda a: a.mul) if t.fn == "mul" else (lambda a: a.div)
        return (lambda xs, y, a: combine(a)(f(xs, y, a), g(xs, y, a))), (*why_f, *why_g)
    if all(isinstance(x, (Const, Buf, Co)) for x in walk(t)):
        return (lambda xs, y, a: a.one), (TABLE,)
    return None


def _linear(op, t):
    """``t`` as a `_Linear` in the op's inputs at init, None where it is not linear in them (or not read)."""
    if isinstance(t, Input):
        return _Linear({t.index: (lambda xs, y, a: a.one,)})
    if isinstance(t, (Param, Fac, Const, Buf, Draw)) or not any(isinstance(x, Input) for x in walk(t)):
        return _Linear({})
    if isinstance(t, Stop):
        return _linear(op, t.arg)
    if isinstance(t, Fold):
        return _fold(op, t)
    if isinstance(t, Move):
        parts = [_linear(op, x) for x in t.args]
        if None in parts:
            return None
        kept = isinstance(t.ix, (Bc, Drop)) and t.ix.axis.sort != FEATURE
        return reduce(_Linear.plus, parts, _Linear({}, frozenset(() if kept else (base.MOVES_COORDINATES,))))
    if _is(t, "add", "sub", "neg", "identity"):
        parts = [_linear(op, x) for x in t.args]
        if None in parts:
            return None
        if t.fn in ("sub", "neg"):
            parts[-1] = parts[-1].times(lambda xs, y, a: a.number(-1))
        return reduce(_Linear.plus, parts)
    if _is(t, "mul", "div") or isinstance(t, Ein) and set(t.labels) == {lab for x in t.args for lab in x.labels}:
        return _product(op, t)
    return None


def _broadcast_source(t):
    """``t`` under broadcasts and dropped singletons, which keep its entries' scale."""
    while isinstance(t, Move) and isinstance(t.ix, (Bc, Drop)):
        t, = t.args
    return t


def _product(op, t):
    """A product (or quotient by an input-free divisor): each input-reached factor times the others' values. A factor
    broadcast over a feature of the product moves its coordinates."""
    parts = [_linear(op, x) for x in t.args]
    if None in parts:
        return None
    reached = [k for k, part in enumerate(parts) if part.paths]
    if _is(t, "div") and (1 in reached or any(isinstance(x, Param) for x in walk(t.args[1]))
                          or isinstance(t.args[1], Const) and not callable(t.args[1].value)
                          and not np.all(t.args[1].value)):
        return None             # (a divisor of unknown or zero value)
    out = _Linear({})
    for k in reached:
        term = parts[k]
        if any(lab.sort == FEATURE and lab not in t.args[k].labels for lab in t.labels):
            term = term.times(lambda xs, y, a: a.one, (base.MOVES_COORDINATES,))
        for j, x in enumerate(t.args):
            if j == k:
                continue
            if j in reached:
                if not isinstance(source := _broadcast_source(x), Input):
                    return None
                term = term.times(lambda xs, y, a, j=source.index: xs[j], (RANDOM_FACTOR,))
            elif isinstance(x, Draw):
                if _is(t, "div"):
                    return None     # E[1/m] is not 1/E[m]
                features = {lab for lab in t.args[k].labels if lab.sort == FEATURE}
                covers = (features <= set(x.labels)
                          and any(lab.dim is not None and provenance.grows([lab.dim]) for lab in features))
                term = term.times(lambda xs, y, a, m=x.law.mean: a.number(m), () if covers else (SHARED_DRAW,))
            elif (value := _factor(op, x)) is None:
                return None
            else:
                gain, why = value
                term = term.times((lambda xs, y, a, g=gain: a.div(a.one, g(xs, y, a))) if _is(t, "div") else gain, why)
        out = out.plus(term)
    return out


def _fold(op, t):
    """One step on a stream; a step adding writes to the stream carries them over the blocks whose writes the stream
    read at a typical layer holds (`base.OwnGains`' ``a.blocks``). A normalised step divides by its sum's RMS, read at
    the stream's scale (the state it updates)."""
    step, why = t.step, ()
    if projection(step):
        if (found := core(step)) is None or not isinstance(t.stream, Input):
            return None
        step, why = found[0], (NORMALISED_FOLD,)
    lin = _linear(op, step)
    if lin is None:
        return None
    if why:
        lin = lin.times(lambda xs, y, a, s=t.stream.index: a.div(y, xs[s]), why)
    if not fold_sum(t):
        return lin
    stream = t.stream.index if isinstance(t.stream, Input) else None
    return _Linear({i: fs if i == stream else tuple(lambda xs, y, a, f=f: a.mul(f(xs, y, a), a.blocks(op)) for f in fs)
                    for i, fs in lin.paths.items()}, lin.why)


def _repeated_draw(out):
    """Whether a draw is read more than once (its mean then does not give the product's: E[m^k] is not E[m]^k)."""
    uses = [a for t in walk(out) for a in t.operands if isinstance(a, Draw)]
    return len(uses) != len(set(uses))


def own_gains(op, out):
    if activation(out):
        return base.own_first("taken at its slope at 0, an approximation (the slope's mean is not derived)")
    if stat := projection(out):
        exact = (stat.groups == 1 and all(l.sort == FEATURE for l in stat.over)
                 and provenance.grows([l.dim for l in stat.over]) and op.attrs["over"].axes is None)
        return base.OwnGains(lambda xs, y, a: (a.mul(a.div(y, xs[0]), a.sign(a.param(op)) if op.param else a.one),),
                             None if exact else "its statistic does not concentrate (not one over a growing count of "
                                                "its trailing features)")
    lin = None if _repeated_draw(out) else _linear(op, out)
    if lin is None:
        return None
    why = lin.why | ({PATHS} if any(len(fs) > 1 for fs in lin.paths.values()) else set())

    def gains(xs, y, a):
        found = []
        for i in range(len(op.inputs)):
            terms = tuple(g for f in lin.paths.get(i, ()) if (g := f(xs, y, a)) is not None)
            found.append(terms[0] if len(terms) == 1 else terms or None)
        return tuple(found)
    return base.OwnGains(gains, "; ".join(sorted(why)) or None)


@fact
def _adjoints(defn):
    return diff.adjoint(defn)


def _bilinear(out):
    if _is(out, "mul") and isinstance(out.args[1], Fac):
        out = out.args[0]
    return (isinstance(out, Ein) or _is(out, "mul")) and all(
        isinstance(_broadcast_source(t), Input) for t in out.args)


def centered(op, defn, xs, grads, g, p, factor, a, sym):
    """J dg + dJ[dx] g. Read the slice support of the *adjoint*, never of the forward value."""
    from .. import copies, core
    from . import copy, keys, scalar
    # A matrix can introduce the copy axis even when no operand carries it.
    if op.param is not None and (not core.available() or defn is None or scalar.affine(op, defn)[1]):
        copies.check_weight(op, sym)
    whole = [dict.fromkeys(axes, grad) for axes, grad in zip(sym.axes, grads)]
    if not grads:       # no pullback: still one empty centred result per input
        return [{} for _ in sym.axes]
    if not any(sym.axes) or defn is None or not core.available():
        return whole
    out = defn.out
    act, radial = activation(out), projection(out)
    if not (scalar.affine(op, defn)[0] or act or radial or _bilinear(out) or keys.keys(op, defn).kind == "weights"):
        return whole
    adjoints = _adjoints(defn)

    def variation(i, axis):
        adj = adjoints.get(i)
        labels = () if adj is None else tuple(l for l in adj.labels if l.dim and l.dim.name == axis)
        sources = frozenset().union(*copy.support(op, adj, labels))
        if not labels or copy.UNKNOWN in sources:
            yield grads[i]
            return
        for source in sorted(sources):
            if source == copy.COTANGENT:
                continue        # passed by jacobian
            if source == copy.WEIGHT:
                if axis not in sym.param_relative:
                    yield grads[i]    # indexed through a view of differently named storage
                elif (relative := sym.param_relative[axis]) is not None:
                    yield grads[copy.anchor(adjoints, i)] + relative
                continue
            j = source - copy.INPUT
            if axis not in sym.devs[j]:
                yield grads[i]    # reindexed from outside this flow
                continue
            dev = sym.devs[j][axis]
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
    return copies.jacobian(op, xs, grads, p, factor, a, sym, variation)


def plain_sum(out):
    """A sum of inputs over the output's own labels, each broadcast only over batch axes, and nothing else (an input
    broadcast over positions is not carried at the output's positions)."""
    def source(t):
        while isinstance(t, Move) and isinstance(t.ix, (Bc, Drop)) and t.ix.axis.sort == BATCH:
            t, = t.args
        return t
    return _is(out, "add") and all(isinstance(source(a), Input) and a.labels == out.labels for a in out.args)


def _position_move(ix):
    """The position map a move applies, by kind: `radix` (digits), `drop` (a singleton axis), `crop` (zero fill), `pad`
    (reflect, replicate or wrap, which read an input entry again), `range` (an integer or a slice pick) or `table` (a
    pick list); None for any other."""
    if isinstance(ix, Radix):
        return "radix"
    if isinstance(ix, Drop):
        return "drop"
    if isinstance(ix, Aff) and ix.tap is None and ix.stride == ix.kernel == 1:
        return "crop" if ix.mode == "zeros" else "pad"
    if isinstance(ix, Gat):
        return "range" if isinstance(ix.ids, (Integral, slice)) else "table"
    return None


def position_moves(out):
    """The kinds of position map (`_position_move`) ``out``'s moves apply when ``out`` only moves one input's entries
    (digits, crops, picks, dropped singletons), else None; a pick table may name an entry twice (`repeats_positions`)."""
    kinds = []
    for t in walk(out):
        if isinstance(t, Move) and (kind := _position_move(t.ix)) is not None:
            kinds.append(kind)
        elif not isinstance(t, Input):
            return None
    return tuple(kinds)


def selects(out):
    """``out`` only moves one input's entries (`position_moves`)."""
    return position_moves(out) is not None


def repeats_positions(out):
    """Whether a fixed table of ``out`` may name a position twice: a repeat, or negative and nonnegative indices (which
    may coincide; the extent is not read)."""
    def repeats(ids):
        if isinstance(ids, (Integral, slice)):
            return False
        table = np.asarray(ids)
        return len(np.unique(table)) < table.size or bool((table < 0).any() and (table >= 0).any())
    return any(isinstance(t, Move) and isinstance(t.ix, Gat) and repeats(t.ix.ids) for t in walk(out))


def op_position_moves(op):
    """`position_moves` of the op's own term, None where it has none or reads more than one input."""
    from ..primitives import of
    from .memo import term_for
    defn = term_for(of(op), op)
    return None if defn is None or len(op.inputs) != 1 else position_moves(defn.out)


def op_repeats_positions(op):
    """`repeats_positions` of the op's own term."""
    from ..primitives import of
    from .memo import term_for
    return repeats_positions(term_for(of(op), op).out)
