"""An op's output capture law (`capture.Law`) and the operands it rests on, folded over its term."""
from __future__ import annotations

from ..activations import ACTIVATIONS
from ..assumptions import JointLaw
from ..capture import Law, averaged, factor_scale, join, leading_indices, renormalized, shifted
from ..exponents import ONE, mono_max
from . import contractions, premises, rules, scalar, term
from .bounds import centred_mean
from .memo import fact, term_for

FIXED = "fixed"         # an input-free value, the same at every position
VARYING = "varying"     # an input-free value that reads coordinates (`Pred` over a position or key)
_PLACES = (term.POSITION, term.KEY)


def capture(primitive, op, laws, scales) -> tuple[Law, tuple[int, ...]]:
    """(law, operands it rests on); UNKNOWN where the term does not determine it, or where it would use
    `JOINT_CAPTURE_INDEPENDENCE` (`premises.joint_guard`) that ``scales.assumptions`` does not grant."""
    defn = term_for(primitive, op)
    if defn is None:
        return Law.UNKNOWN, tuple(range(len(laws)))
    if (premises.joint_guard(defn.out, primitive) is rules.JointCapture.KNOWN
            and scales.assumptions.capture_joint_law is JointLaw.UNKNOWN):
        return Law.UNKNOWN, tuple(range(len(laws)))
    law, inputs = _Fold(op, laws, scales, defn.out).law(defn.out)
    if law in (FIXED, VARYING):     # an input-free value, possibly exactly zero: no shared mean it adds is known
        return Law.UNKNOWN, tuple(range(len(laws)))
    return law, tuple(sorted(inputs))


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
            case term.Co(fn="mul"):
                return self._sum(t) if _scaled(t, self) else self._product(t)
            case term.Co(fn="where", args=(_, *branches)):       # the condition only selects
                found = [self.law(b) for b in branches if self.law(b)[0] not in (FIXED, VARYING)]
                return join(*(law for law, _ in found)), set().union(*(i for _, i in found))
            case term.Co(args=(x,)) if t.fn in ACTIVATIONS:
                return self._activation(t, x)
            case term.Ein() | term.Red(how="sum" | "mean"):
                return self._contraction(t)
            case term.Move(ix=term.Cat()):
                return self._cat(t)
            case term.Move(args=(x,)):
                return (Law.UNKNOWN, set()) if _elsewhere(t.ix) and not self.averaging else self.law(x)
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
        """A sum of atoms, each times fixed coefficients: an added fixed value shifts, the leading atoms join."""
        atoms = {}
        for atom, coefficients in _summands(t, self):
            key = ("input", atom.index) if isinstance(atom, term.Input) else id(atom)
            atoms.setdefault(key, (atom, []))[1].append(coefficients)
        found = [(self.law(atom), atom, ways) for atom, ways in atoms.values()]
        fixed = [law for (law, _), _, _ in found if law in (FIXED, VARYING)]
        data = [(law, inputs, atom, ways) for (law, inputs), atom, ways in found if law not in (FIXED, VARYING)]
        if VARYING in fixed:
            return Law.UNKNOWN, set()
        if not data:
            return FIXED, set()
        if len(data) > 1:
            exponents = [self._weighted(atom, ways) for _, _, atom, ways in data]
            if None in exponents:
                return Law.UNKNOWN, set()
            data = [data[i] for i in leading_indices(exponents)]
        law = join(*(law for law, _, _, _ in data))
        return shifted(law) if fixed else law, set().union(*(inputs for _, inputs, _, _ in data))

    def _weighted(self, atom, ways):
        scale = self.scale(atom)
        coefficients = [sum((self.scale(c) for c in way), ONE) if None not in map(self.scale, way) else None
                        for way in ways]
        return None if scale is None or None in coefficients else scale + mono_max(coefficients)

    def _product(self, t):
        """Fixed factors keep the law; one reading coordinates keeps only a diffuse one; a fresh draw averages; an
        even per-position factor of the other factors renormalises; several data factors take `product`."""
        factors = [(a, self.law(a)) for a in _factors(t)]
        data = [(a, found) for a, found in factors if found[0] not in (FIXED, VARYING) and not isinstance(a, term.Draw)]
        inputs = set().union(*(i for _, (_, i) in data))
        even = _even(t)
        rescales = [a for a, (_, i) in data if not _features(a) and id(a) in even
                    and i <= set().union(*(j for b, (_, j) in data if b is not a))]
        data = [(a, found) for a, found in data if a not in rescales]
        if not data:
            return Law.UNKNOWN, set()
        if len(data) == 1:
            law = data[0][1][0]
        else:
            leaves = [a for a, _ in data]
            counts = (scalar.powers([self.op.inputs[a.index] for a in leaves])
                      if all(isinstance(a, term.Input) for a in leaves) else None)
            law = product([found[0] for _, found in data], counts, self.scales)
        if rescales:
            law = renormalized(law)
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

    def _cat(self, t):
        """Parts joined by their energy share: size times squared scale."""
        found = [self.law(a) for a in t.args]
        exponents = [None if (s := self.scale(a)) is None else _size(a) + s * 2 for a in t.args]
        if len(found) > 1:
            if None in exponents:
                return Law.UNKNOWN, set()
            found = [found[i] for i in leading_indices(exponents)]
        return join(*(law for law, _ in found)), set().union(*(inputs for _, inputs in found))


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
    """The nodes of ``out`` reading data (an input or a draw), reading a grown leaf (also a parameter or the
    multiplier), and reading coordinates (a `Pred` over a position or key); a `Const`'s shape template is not read."""
    found = data, grown, varying = set(), set(), set()
    kinds = ((term.Input, term.Draw), (term.Input, term.Draw, term.Param, term.Fac), ())
    for n in term.walk(out):
        below = () if isinstance(n, term.Const) else term.children(n)
        coordinates = isinstance(n, term.Pred) and any(lab.sort in _PLACES for lab in n.labels)
        for ids, leaf, own in zip(found, kinds, (False, False, coordinates)):
            if own or isinstance(n, leaf) or any(id(c) in ids for c in below):
                ids.add(id(n))
    return data, grown, varying


def _features(t) -> set:
    return {lab for lab in t.labels if lab.sort == term.FEATURE}


def _size(t):
    return sum((lab.terms for lab in t.labels if lab.sort == term.FEATURE and lab.dim is not None), ONE)


@fact
def _even(t) -> set[int]:
    """The nodes of ``t`` even in every input they read: each path to an input passes a square or an absolute value."""
    found = set()
    for n in term.walk(t):
        if isinstance(n, term.Co) and n.fn in ("sq", "abs") or not isinstance(n, term.Input) and all(
                id(c) in found for c in term.children(n)):
            found.add(id(n))
    return found


def _elsewhere(ix) -> bool:
    """Whether a move reads other positions: a pick, a window or a roll along a position or key."""
    match ix:
        case term.Gat(axis=a) | term.Aff(axis=a):
            return a.sort in _PLACES
        case term.Mod(axis=a, shift=shift):
            return a.sort in _PLACES and shift != 0
    return False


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
