"""An op's output capture law (`capture.Law`) and the operands it rests on, folded over its term."""
from __future__ import annotations

from dataclasses import fields

from ..activations import ACTIVATIONS
from ..assumptions import JointLaw
from ..capture import Law, averaged, factor_scale, join, leading_indices, shifted
from ..exponents import ONE
from . import contractions, premises, rules, scalar, term
from .bounds import centred_mean
from .memo import fact, term_for

FIXED = "fixed"         # an input-free value, the same at every position
VARYING = "varying"     # an input-free value that reads coordinates (`Pred` over a position or key)
_PLACES = (term.POSITION, term.KEY)
_KEPT = (term.FEATURE, term.ENTRIES)     # axes a feature or depth-entry move permutes, repeats or reshapes


def capture(primitive, op, laws, scales) -> tuple[Law, tuple[int, ...]]:
    """(law, operands it rests on); UNKNOWN where the term does not determine it, or where it would use
    `JOINT_CAPTURE_INDEPENDENCE` (`premises.joint_guard`) that ``scales.assumptions`` does not grant."""
    defn, every = term_for(primitive, op), tuple(range(len(laws)))
    if defn is None or (premises.joint_guard(defn.out, primitive) is rules.JointCapture.KNOWN
                        and scales.assumptions.capture_joint_law is JointLaw.UNKNOWN):
        return Law.UNKNOWN, every
    law, inputs = _Fold(op, laws, scales, defn.out).law(defn.out)
    # an input-free value, possibly exactly zero: no shared mean it adds is known
    return (Law.UNKNOWN, every) if law in (FIXED, VARYING) else (law, tuple(sorted(inputs)))


class _Fold:
    def __init__(self, op, laws, scales, out, averaging=False):
        self.op, self.laws, self.scales, self.out = op, laws, scales, out
        self.data, self.grown, self.varying = _leaves(out)
        self.averaging = averaging      # inside a sum over positions: moving them keeps the law
        self.seen = {}

    def law(self, t):
        if id(t) not in self.seen:
            self.seen[id(t)] = self._law(t)
        return self.seen[id(t)]

    def _law(self, t):
        if id(t) not in self.data:
            return (VARYING if id(t) in self.varying else FIXED), set()
        match t:
            case term.Input(index=i):
                return self.laws[i], {i}
            case term.Stop(arg=x):
                return self.law(x)
            case term.Fold(step=step, stream=stream) if not any(n is stream for n in term.walk(step)):
                law, inputs = self._sum(t)      # a step replacing the carried start still rests on its premises
                return law, inputs | self.law(stream)[1]
            case term.Co(fn="add" | "sub") | term.Fold():
                return self._sum(t)
            case term.Co(fn="mul") if any(_blank(a) for a in t.args):
                return FIXED, set()             # exactly zero
            case term.Co(fn="mul"):
                return self._sum(t) if _scaled(t, self) else self._product(t)
            case term.Co(fn="where", args=(condition, *branches)):
                return self._where(condition, branches)
            case term.Co(args=(x,)) if t.fn in ACTIVATIONS:
                return self._activation(t, x)
            case term.Ein() | term.Red(how="sum" | "mean"):
                return self._contraction(t)
            case term.Move(ix=term.Cat(out=out, axes=axes)) if all(a.sort in _KEPT for a in (out, *axes)):
                return self._join([(a, ((),)) for a in t.args], self._energy)
            case term.Move(args=(x,)) if self._kept(t.ix):
                law, inputs = self.law(x)
                return (shifted(law) if isinstance(t.ix, term.Aff) and not _blank(t.ix.fill) else law), inputs
        return Law.UNKNOWN, set()

    def scale(self, t):
        """``t``'s trained scale exponent, None where the term does not give it."""
        if id(t) not in self.grown:
            return ONE
        match t:
            case term.Input(index=i):
                return self.scales[self.op.inputs[i].name]
            case term.Fac():
                return factor_scale(self.scales, self.op)
            case term.Const(scale=s):
                return s
            case term.Param():
                params = getattr(self.scales, "params", None)
                return None if params is None or self.op.param is None else params.get(self.op.param.name)
            case term.Co(fn="mul") | term.Ein():
                parts = [self.scale(a) for a in t.operands]
                return None if None in parts else sum(parts, ONE)
            case term.Stop(arg=x) | term.Move(args=(x,)) | term.Red(how="mean", arg=x):
                return self.scale(x)
        return None

    def _sum(self, t):
        """A sum of atoms (equal up to `Stop` and structure), each times fixed coefficients."""
        atoms = {}
        for atom, coefficients in _summands(t, self):
            atoms.setdefault(_shapes(self.out)[id(atom)], (atom, []))[1].append(coefficients)
        return self._join(list(atoms.values()), self._leading_way)

    def _leading_way(self, atom, ways):
        """The exponent of an atom reached several ways, None where none strictly leads (they can cancel)."""
        exponents = [self._weighted(atom, way) for way in ways]
        first = leading_indices(exponents) if None not in exponents else ()
        return exponents[first[0]] if len(first) == 1 else None

    def _join(self, parts, exponent):
        """Parts (term, ways): an added fixed value shifts, the leading parts by ``exponent`` join; a leading part
        reached several ways needs a strictly leading way."""
        found = [(self.law(a), a, ways) for a, ways in parts]
        fixed = [law for (law, _), _, _ in found if law in (FIXED, VARYING)]
        data = [(law, inputs, a, ways) for (law, inputs), a, ways in found if law not in (FIXED, VARYING)]
        if VARYING in fixed:
            return Law.UNKNOWN, set()
        if not data:
            return FIXED, set()
        if len(data) > 1:
            exponents = [exponent(a, ways) for _, _, a, ways in data]
            if None in exponents:
                return Law.UNKNOWN, set()
            data = [data[i] for i in leading_indices(exponents)]
        if any(len(ways) > 1 and exponent(a, ways) is None for _, _, a, ways in data):
            return Law.UNKNOWN, set()
        law = join(*(law for law, _, _, _ in data))
        return shifted(law) if fixed else law, set().union(*(inputs for _, inputs, _, _ in data))

    def _where(self, condition, branches):
        """The branches' join by energy, a fixed branch filling a value (not `_blank`) shifting; a data condition only
        through a selection of inputs the branches do not read, a coordinate one as a coordinate factor."""
        read = {n.index for b in branches for n in term.walk(b) if isinstance(n, term.Input)}
        if id(condition) in self.data and not (isinstance(_unmoved(condition), term.Sel) and read.isdisjoint(
                n.index for n in term.walk(condition) if isinstance(n, term.Input))):
            return Law.UNKNOWN, set()
        law, inputs = self._join([(b, ((),)) for b in branches if not _blank(b)], self._energy)
        if law is FIXED or id(condition) in self.varying and law is not Law.DIFFUSE:
            return Law.UNKNOWN, set()
        return law, inputs

    def _kept(self, ix) -> bool:
        """Whether a move keeps its operand's law: it repeats entries along any axis, permutes, pads or reshapes
        feature or depth-entry axes, or moves positions inside a sum over them."""
        match ix:
            case term.Mod(shift=0, extent=None | ("broadcast", *_)) | term.Bc() | term.Drop():
                return True
            case term.Radix(axes=axes, outs=outs):
                moved = (*axes, *outs)
            case term.Mod(axis=a, out=out, extent=None):
                moved = (a, out)
            case term.Aff(axis=a, window=w, tap=None, lo=int(lo), hi=int(hi), stride=1, dilation=1, kernel=1) if (
                    lo >= 0 and hi >= 0):        # a pad
                moved = (a, w)
            case term.Gat(axis=a) | term.Aff(axis=a) | term.Mod(axis=a):
                return self.averaging and a.sort in _PLACES and a is not term.UNPLACED
            case _:
                return False
        return all(a.sort in _KEPT for a in moved) or self.averaging and all(
            a.sort in _PLACES and a is not term.UNPLACED for a in moved)

    def _energy(self, part, _):
        """A joined part's energy share: size times squared scale."""
        scale = self.scale(part)
        return None if scale is None else _size(part) + scale * 2

    def _weighted(self, atom, way):
        scales = [self.scale(c) for c in (atom, *way)]
        return None if None in scales else sum(scales, ONE)

    def _product(self, t):
        """Fixed factors keep the law; one reading coordinates keeps only a diffuse one; a fresh draw averages; several
        data factors take `product`."""
        factors = [(a, self.law(a)) for a in _factors(t)]
        data = [(a, found) for a, found in factors if found[0] not in (FIXED, VARYING) and not isinstance(a, term.Draw)]
        inputs = set().union(*(i for _, (_, i) in data))
        if not data:
            return Law.UNKNOWN, set()
        if len(data) == 1:
            law = data[0][1][0]
        else:
            leaves = [a for a, _ in data]
            counts = (scalar.powers([self.op.inputs[a.index] for a in leaves])
                      if all(isinstance(a, term.Input) for a in leaves) else None)
            law = product([found[0] for _, found in data], counts, self.scales)
        if any(isinstance(a, term.Draw) for a, _ in factors):
            law = averaged(law)
        if any(found[0] is VARYING for _, found in factors):
            law = law if law is Law.DIFFUSE else Law.UNKNOWN
        return law, inputs

    def _activation(self, t, x):
        """On a diffuse law an odd phi keeps it centred, a homogeneous one gives the mean `centred_mean` derives at any
        input scale, any other phi its nonzero Gaussian mean share at a Theta(1) input."""
        law, inputs = self.law(x)
        if law is not Law.DIFFUSE:
            return law, inputs
        a = ACTIVATIONS[t.fn]
        if a.odd:
            return Law.DIFFUSE, inputs
        if a.scale == "homogeneous":
            return (Law.MEAN if centred_mean(t) else Law.DIFFUSE), inputs
        if self.scale(x) != ONE:
            return Law.UNKNOWN, inputs
        return (Law.MEAN if a.gaussian_mean_nonzero else Law.UNKNOWN), inputs

    def _contraction(self, t):
        """Values summed against fixed or data weights: their law, averaged when the sum reads several positions of
        them (a key or position label, a window's tap), when they are keyed, or when the weights select (`Sel`)."""
        product = isinstance(t, term.Red) and isinstance(t.arg, term.Co) and t.arg.fn == "mul"
        operands = t.arg.args if product else t.operands
        over = set(contractions.summed(t))
        data = [a for a in operands if self.law(a)[0] not in (FIXED, VARYING)]
        if not data:
            return FIXED, set()
        if any(self.law(a)[0] is VARYING for a in operands):
            return Law.UNKNOWN, set()
        weights = [a for a in data if _normalised(a, over)]
        values = [a for a in data if a not in weights and _features(t) <= _features(a)] if len(data) > 1 else data
        if len(values) > 1:     # no output feature tells them apart: the values carry every output label
            values = [a for a in values if set(t.labels) <= set(a.labels)]
        if len(values) != 1:
            return Law.UNKNOWN, set()
        value, = values
        places = any(lab.sort in _PLACES for lab in over) or bool(_windows(value) & over)
        if places and any(id(a) in self.varying for a in operands):    # a sum over a coordinate-dependent range
            return Law.UNKNOWN, set()
        selects = any(isinstance(n, term.Sel) for a in data if a is not value for n in term.walk(a))
        keyed = any(lab.sort == term.KEY for lab in value.labels)       # values read at other positions
        law, inputs = (_Fold(self.op, self.laws, self.scales, self.out, True) if places else self).law(value)
        if places or selects or keyed:
            return averaged(law), inputs
        # a fixed projection of the features is not derived (it can annihilate a mean); a drawn parameter's passes
        fixed = len(data) == 1 and not any(isinstance(n, term.Param) for a in operands for n in term.walk(a))
        return (Law.UNKNOWN if fixed and over else law), inputs


def product(laws, counts, scales) -> Law:
    """A product of data factors (``counts``: `scalar.powers` of their leaves, None if not derived). Of powers of
    shared factors only even ones derive a law (>= 0 with a Theta(1) mean share; x^3 of a symmetric x is centred, of a
    skewed one not); distinct diffuse factors need `JOINT_CAPTURE_INDEPENDENCE`."""
    if Law.UNKNOWN in laws:
        return Law.UNKNOWN
    if Law.DIFFUSE not in laws:
        return Law.FRAME if all(law is Law.FRAME for law in laws) else Law.MEAN
    if counts is None:
        return Law.UNKNOWN
    if counts[0]:
        return Law.MEAN if counts[1] else Law.UNKNOWN
    return Law.DIFFUSE if scales.assumptions.capture_joint_law is JointLaw.INDEPENDENT else Law.UNKNOWN


def _summands(t, fold):
    """``t`` as a sum of (atom, fixed coefficient factors)."""
    match t:
        case term.Co(fn="add" | "sub"):
            return [s for a in t.args for s in _summands(a, fold)]
        case term.Fold(step=step):
            return _summands(step, fold)
        case term.Stop(arg=x):
            return _summands(x, fold)
        case term.Co(fn="mul") if _scaled(t, fold):
            fixed = [a for a in t.args if fold.law(a)[0] is FIXED]
            x, = (a for a in t.args if fold.law(a)[0] is not FIXED)
            return [(atom, (*coefficients, *fixed)) for atom, coefficients in _summands(x, fold)]
    return [(t, ())]


def _scaled(t, fold) -> bool:
    """A product of one data factor and fixed ones."""
    rest = [a for a in t.args if fold.law(a)[0] is not FIXED]
    return len(rest) == 1 and fold.law(rest[0])[0] is not VARYING and not isinstance(rest[0], term.Draw)


def _factors(t):
    return [f for a in t.args for f in (_factors(a) if isinstance(a, term.Co) and a.fn == "mul" else (a,))]


@fact
def _leaves(out):
    """The nodes of ``out`` reading data (an input or a draw), reading a leaf of unit scale not known (also a parameter,
    the multiplier, a buffer, a constant of stated growth), and reading coordinates (a `Pred` over a position or key); a
    `Const`'s shape template is not read."""
    found = data, grown, varying = set(), set(), set()
    for n in term.walk(out):
        below = () if isinstance(n, term.Const) else term.children(n)
        own = (isinstance(n, (term.Input, term.Draw)),
               isinstance(n, (term.Input, term.Draw, term.Param, term.Fac, term.Buf))
               or isinstance(n, term.Const) and n.scale is not None,
               isinstance(n, term.Pred) and any(lab.sort in _PLACES for lab in n.labels))
        for ids, leaf in zip(found, own):
            if leaf or any(id(c) in ids for c in below):
                ids.add(id(n))
    return data, grown, varying


def _unmoved(t):
    while isinstance(t, term.Move) and len(t.args) == 1:
        t = t.args[0]
    return t


def _blank(fill) -> bool:
    """A fill adding no value to the population: exactly zero."""
    value = fill.value if isinstance(fill, term.Const) else fill
    return isinstance(value, int | float) and value == 0


@fact
def _shapes(out) -> dict[int, tuple]:
    """A key per node of ``out``, equal for nodes computing the same value: an input by its index, `Stop` as its
    operand, any other node by its fields and its operands' keys (a draw only as itself)."""
    keys = {}

    def key(v):
        if isinstance(v, term.Term):
            return keys.get(id(v), id(v))
        return tuple(map(key, v)) if isinstance(v, tuple) else repr(v)
    for n in term.walk(out):
        match n:
            case term.Input(index=i):
                keys[id(n)] = ("input", i)
            case term.Stop(arg=x):
                keys[id(n)] = keys[id(x)]
            case term.Draw():
                keys[id(n)] = id(n)
            case _:
                keys[id(n)] = (type(n).__name__, *(key(getattr(n, f.name)) for f in fields(n)))
    return keys


def _features(t) -> set:
    return {lab for lab in t.labels if lab.sort == term.FEATURE}


def _size(t):
    return sum((lab.terms for lab in t.labels if lab.sort == term.FEATURE and lab.dim is not None), ONE)


@fact
def _windows(t) -> set:
    """Labels of ``t`` indexing positions of its inputs: a window's taps over a position, and parts joined from them."""
    found = set()
    for n in term.walk(t):
        match n:
            case term.Move(ix=term.Aff(axis=a, tap=tap)) if a.sort in _PLACES and tap is not None:
                found.add(tap)
            case term.Move(ix=term.Cat(out=out, axes=axes)) if found & set(axes):
                found.add(out)
    return found


def _normalised(t, over) -> bool:
    """Weights divided by their own sum over the summed labels."""
    match t:
        case term.Co(fn="div", args=(numerator, term.Red(how="sum", arg=x, over=summed))):
            return x is numerator and set(summed) == over
    return False
