"""A term's capture law (`capture.Law`): one walk over the definition, each node by the rule of its instruction.

Leaves: an input carries its established law; a parameter, multiplier, constant, buffer or predicate is fixed (a
frame at its scale); a draw is fresh noise. A sum joins its leading summands (`capture.join`; at an unknown scale
only equal frame or diffuse laws). A product with fixed factors keeps the law (an i.i.d. W at init), with an
inverted mask averages it, of data factors follows the power-counting product rule. A contraction of one data
operand with a parameter over features keeps its law, over positions averages it; a data-weighted sum (an `Ein` or
`Rec` linear in the one operand carrying the output's features) keeps a diffuse law when its weights are even in the
graph inputs the values are odd in (`provenance.data_parity`), else averages the values' law under
`JOINT_CAPTURE_INDEPENDENCE`. A radial normalisation (`structure.projection`) renormalises; a feature reduction keeps
a frame or a diffuse law, a position reduction averages. An activation keeps a frame, keeps a diffuse law when odd and
gives a mean when homogeneous with a centred mean (`claims.ACT_HOMOGENEOUS_MEAN`) or Gaussian-mean at a Theta(1)
input; any other function of a mean or diffuse law, and a move that picks positions or a subset of features from a
mean, is unknown. The operands whose laws the result used are its uses."""
from __future__ import annotations

from dataclasses import dataclass

from ..activations import ACTIVATIONS
from ..assumptions import JOINT_CAPTURE_INDEPENDENCE, JointLaw
from ..capture import Law, averaged, factor_scale, join, leading_indices, renormalized
from ..exponents import ONE, Mono
from ..graph import Dim
from . import structure, term
from .mask import Inverted

DATA, FIXED, ZERO, NOISE = "data", "fixed", "zero", "noise"
U = Law.UNKNOWN


@dataclass(frozen=True)
class Value:
    law: Law
    uses: frozenset[int] = frozenset()
    stated: tuple = ()
    scale: Mono | None = None
    source: str = DATA


UNKNOWN = Value(U)


def _data(law: Law, *parts: Value, stated=()) -> Value:
    if law is U:
        return UNKNOWN
    return Value(law, frozenset().union(*(p.uses for p in parts)),
                 tuple(dict.fromkeys((*(s for p in parts for s in p.stated), *stated))))


def law(op, defn, laws, scales) -> Value:
    """The output's capture law from its operands' (``scales``: `capture.input_laws`' trained scales)."""
    v = _Walk(op, laws, scales).value(defn.out)
    return v if v.source == DATA else Value(Law.FRAME) if v.source == FIXED else UNKNOWN


class _Walk:
    def __init__(self, op, laws, scales):
        self.op, self.laws, self.scales, self.memo = op, laws, scales, {}
        assumptions = getattr(scales, "assumptions", None)
        self.joint = assumptions is not None and assumptions.capture_joint_law is JointLaw.INDEPENDENT

    def value(self, t) -> Value:
        if id(t) not in self.memo:
            self.memo[id(t)] = self._value(t)
        return self.memo[id(t)]

    def _value(self, t) -> Value:
        match t:
            case term.Input(index=i):
                return Value(self.laws[i], frozenset({i}), (), self.scales.get(self.op.inputs[i].name))
            case term.Param():
                params = getattr(self.scales, "params", None) or {}
                return Value(Law.FRAME, scale=params.get(self.op.param.name), source=FIXED)
            case term.Fac():
                try:
                    scale = factor_scale(self.scales, self.op)
                except ValueError:
                    scale = None
                return Value(Law.FRAME, scale=scale, source=FIXED)
            case term.Const(value=c):
                if isinstance(c, (int, float)) and c == 0:
                    return Value(Law.FRAME, source=ZERO)
                return Value(Law.FRAME, scale=ONE if isinstance(c, (int, float)) else None, source=FIXED)
            case term.Buf() | term.Pred():
                return Value(Law.FRAME, source=FIXED)
            case term.Draw():
                return Value(U, source=NOISE)
            case term.Stop(arg=a) | term.Fold(step=a):
                return self.value(a)
            case term.Sel(arg=a):
                v = self.value(a)
                return v if v.source in (FIXED, ZERO) else _data(Law.FRAME, v) if v.law is Law.FRAME else UNKNOWN
            case term.Move():
                return self._move(t)
            case term.Co():
                return self._co(t)
            case term.Red():
                return self._red(t, self.value(t.arg))
            case term.Ein():
                return self._ein(t)
            case term.Rec():
                return self._weighted(t, t.args)
        return UNKNOWN

    # ----- moves ----------------------------------------------------------------------------------------------------
    def _move(self, t) -> Value:
        vs = [self.value(a) for a in t.args]
        if len(vs) > 1:
            return self._equal(vs)
        v, = vs
        if v.source != DATA:
            return v
        ix = t.ix
        axis = getattr(ix, "axis", None)
        if isinstance(ix, (term.Bc, term.Radix, term.Drop)):
            return v
        on_features = axis is not None and axis.sort == term.FEATURE
        if isinstance(ix, term.Aff) and ix.tap is not None and not on_features:
            # a window of positions read as taps: a fixed window of a frame is a frame, a growing one is a context
            fixed = _fixed(ix.kernel)
            return v if v.law is not Law.FRAME or fixed else _data(averaged(v.law), v)
        if not on_features:
            return UNKNOWN          # a pick or shift of positions: the law at the picked positions is not derived
        if isinstance(ix, term.Mod):
            return v                # a permutation of a feature axis
        return v if v.law is not Law.MEAN else UNKNOWN      # a subset of features need not keep the mean

    # ----- coordinatewise -------------------------------------------------------------------------------------------
    def _co(self, t) -> Value:
        if t.fn in ("add", "sub"):
            return self._sum([self.value(a) for a in t.args])
        if t.fn in ("mul", "div") and (square := structure.projection(t)) is not None \
                and t.args[0] is square.arg.args[0]:
            v = self.value(t.args[0])
            return v if v.source != DATA else _data(renormalized(v.law), v)
        vs = [self.value(a) for a in t.args]
        if t.fn == "mul":
            return self._product(t.args, vs)
        if t.fn == "div":
            if vs[1].source == FIXED:
                return vs[0]
            return self._product(t.args, vs) if vs[1].source != DATA or vs[1].law is Law.FRAME else UNKNOWN
        if t.fn in ("neg", "identity"):
            return vs[0]
        if any(v.source == NOISE for v in vs):
            return UNKNOWN
        data = [v for v in vs if v.source == DATA]
        if not data:
            return Value(Law.FRAME, source=FIXED)
        if all(v.law is Law.FRAME for v in data):
            return _data(Law.FRAME, *data)       # any function of a frame is a frame
        name = t.fn.partition("@")[0]
        if len(vs) == 1 and name in ACTIVATIONS:
            return self._activation(ACTIVATIONS[name], vs[0])
        return UNKNOWN

    def _activation(self, a, v: Value) -> Value:
        if v.law is not Law.DIFFUSE:
            return UNKNOWN          # a mean is not kept by every phi (sign maps mu, -3 mu to a centred law)
        if a.odd:
            return v
        if a.scale == "homogeneous":
            centred_mean = a.numpy(1.0) + a.numpy(-1.0) != 0      # claims.ACT_HOMOGENEOUS_MEAN
            return _data(Law.MEAN if centred_mean else Law.DIFFUSE, v)
        if v.scale != ONE:
            return UNKNOWN
        return _data(Law.MEAN, v) if a.gaussian_mean_nonzero else UNKNOWN

    def _sum(self, vs: list[Value]) -> Value:
        vs = [v for v in vs if v.source != ZERO]
        if not vs:
            return Value(Law.FRAME, source=ZERO)
        if any(v.source == NOISE for v in vs):
            return UNKNOWN
        if all(v.source == FIXED for v in vs):
            return Value(Law.FRAME, scale=_max([v.scale for v in vs]), source=FIXED)
        scales = [v.scale for v in vs]
        if None in scales:
            return self._equal(vs)
        leading = [vs[i] for i in leading_indices(scales)]
        result = _data(join(*(v.law for v in leading)), *leading)
        return Value(result.law, result.uses, result.stated, _max([v.scale for v in leading]))

    @staticmethod
    def _equal(vs: list[Value]) -> Value:
        """Summands of unordered size: only a frame or diffuse law every one shares is kept, whichever leads."""
        laws = {v.law for v in vs}
        if any(v.source in (NOISE, ZERO) for v in vs) or len(laws) != 1 or laws <= {Law.MEAN, U}:
            return UNKNOWN
        return _data(laws.pop(), *vs)

    def _product(self, args, vs: list[Value]) -> Value:
        if any(v.source == ZERO for v in vs):
            return Value(Law.FRAME, source=ZERO)
        noise = [a for a, v in zip(args, vs) if v.source == NOISE]
        if any(not isinstance(a.law, Inverted) for a in noise):
            return UNKNOWN
        data = [(a, v) for a, v in zip(args, vs) if v.source == DATA]
        fixed = [v for v in vs if v.source == FIXED]
        if not data:
            return UNKNOWN if noise else Value(Law.FRAME, scale=_total([v.scale for v in fixed]), source=FIXED)
        if len(data) == 1:
            v = data[0][1]
            scale = _total([v.scale, *(f.scale for f in fixed)])
            if noise:       # an independent unit-mean mask: a frame's finite support is not kept
                return _data(averaged(v.law), v)
            return Value(v.law, v.uses, v.stated, scale)
        if noise:
            return UNKNOWN
        return self._data_product([a for a, _ in data], [v for _, v in data])

    def _data_product(self, args, vs: list[Value]) -> Value:
        """Shared factors by power counting (`scalar.powers`); distinct ones under the joint premise."""
        laws = [v.law for v in vs]
        if U in laws:
            return UNKNOWN
        if Law.DIFFUSE not in laws:
            return _data(Law.FRAME if all(law is Law.FRAME for law in laws) else Law.MEAN, *vs)
        tensors = [self._tensor(a) for a in args]
        if None in tensors:
            return UNKNOWN
        from .scalar import powers
        counts = powers(tensors)
        if counts is None:
            return UNKNOWN
        if counts[0]:
            return _data(Law.MEAN, *vs) if counts[1] else UNKNOWN
        return _data(Law.DIFFUSE, *vs, stated=(JOINT_CAPTURE_INDEPENDENCE,)) if self.joint else UNKNOWN

    def _tensor(self, t):
        """The op input a factor reads in place (through a stop or a broadcast), else None."""
        while isinstance(t, term.Stop) or isinstance(t, term.Move) and isinstance(t.ix, term.Bc):
            t = t.arg if isinstance(t, term.Stop) else t.args[0]
        return self.op.inputs[t.index] if isinstance(t, term.Input) else None

    # ----- sums -----------------------------------------------------------------------------------------------------
    @staticmethod
    def _red(t, v: Value) -> Value:
        if v.source != DATA:
            return v if v.source != NOISE else UNKNOWN
        if t.how not in ("sum", "mean"):
            return v if v.law is Law.FRAME else UNKNOWN
        if any(lab.sort != term.FEATURE for lab in t.over):
            return _data(averaged(v.law), v)
        return v if v.law is not Law.MEAN else UNKNOWN      # the features' mean can cancel

    def _ein(self, t) -> Value:
        vs = [self.value(a) for a in t.args]
        summed = {lab for a in t.args for lab in a.labels} - set(t.labels)
        if not summed:
            return self._product(t.args, vs)
        if any(v.source == ZERO for v in vs):
            return Value(Law.FRAME, source=ZERO)
        data = [v for v in vs if v.source == DATA]
        if any(v.source == NOISE for v in vs):
            return UNKNOWN
        if not data:
            return Value(Law.FRAME, source=FIXED)
        if len(data) > 1:
            return self._weighted(t, t.args)
        v, = data
        if any(lab.sort != term.FEATURE for lab in summed):
            return _data(averaged(v.law), v)        # a fixed mixing of positions
        if any(isinstance(leaf, term.Param) for a, w in zip(t.args, vs) if w.source == FIXED for leaf in term.walk(a)):
            return Value(v.law, v.uses, v.stated)   # an i.i.d. W at init carries x's frame or mean
        return self._red(term.Red(t.labels, "sum", tuple(summed), t.args[vs.index(v)]), v)

    def _weighted(self, t, args) -> Value:
        """The one operand carrying the output's features, entering linearly, averaged over data-dependent weights."""
        features = [lab for lab in t.labels if lab.sort == term.FEATURE]
        carriers = [a for a in args if all(lab in a.labels for lab in features)]
        if len(carriers) != 1:
            return UNKNOWN
        v = self.value(carriers[0])
        weights = [self.value(a) for a in args if a is not carriers[0]]
        if v.source != DATA or any(w.source in (NOISE, ZERO) for w in weights) \
                or not _inputs(carriers[0]) <= set(structure.linear_inputs(t)):
            return UNKNOWN
        data = [w for w in weights if w.source == DATA]
        if not data:
            return _data(averaged(v.law), v)
        others = [a for a in args if a is not carriers[0]]
        if v.law is Law.DIFFUSE and self._flips(_inputs(carriers[0]), set().union(*map(_inputs, others))):
            return v
        if not self.joint:
            return UNKNOWN
        return _data(averaged(v.law), v, stated=(JOINT_CAPTURE_INDEPENDENCE,))

    def _flips(self, values, weights) -> bool:
        """Whether negating every graph input negates the values and keeps the weights (`provenance.data_parity`), so
        the weighted sum of a jointly symmetric diffuse law stays symmetric."""
        from ..errors import DerivationError
        from ..provenance import init_provenance
        graph = getattr(self.scales, "graph", None)
        if graph is None:
            return False
        try:
            p = init_provenance(graph)
        except (DerivationError, NotImplementedError):     # no parity: the joint premise decides
            return False

        def parity(i):
            return [v for s, v in p.data_parity.get(self.op.inputs[i].name, {}).items() if s in p.inputs]
        odd = [parity(i) for i in values]
        return (all(par and set(par) == {-1} and len(par) % 2 for par in odd)
                and not any(parity(i) for i in weights))


def _inputs(t) -> set[int]:
    return {x.index for x in term.walk(t) if isinstance(x, term.Input)}


def _fixed(kernel) -> bool:
    """A window whose extent does not grow."""
    if isinstance(kernel, tuple):
        return all(map(_fixed, kernel))
    return isinstance(kernel, int) or isinstance(kernel, Dim) and not kernel.size.axes


def _max(scales):
    if None in scales or not scales:
        return None
    out = scales[0]
    for s in scales[1:]:
        out = out.max(s)
    return out


def _total(scales):
    return None if None in scales else sum(scales[1:], scales[0]) if scales else ONE
