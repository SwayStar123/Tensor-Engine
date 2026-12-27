"""Scales of a training step as exponents of the size: upper bounds at every step, lower bounds at init.

A tensor is its init part plus its change by each parameter. A term's upper exponent bounds its root-mean-square entry
(a tropical polynomial: the maximum of affine forms). The init part's lower exponent bounds its mean absolute entry;
where the two meet the scale is proved and the entries are flat (a constant fraction of them has that size).

Lower bounds hold with probability tending to one; for a Gaussian quantity of fixed size, in the sense that it is
not small with probability tending to one. Only the first kind holds for every direction of a signal at once, so
a tensor that depends on a signal gets no bound of the second kind.
"""
from dataclasses import dataclass
from fractions import Fraction as Q

from lp import Form, eliminate, reduce, var

if not __debug__:
    raise ImportError("this package's checks are assertions: run without -O")

DERIVATIVE = {"abs": "odd", "odd": "abs", "pos": "pos"}
MAPS = {                             # a map read at order one: its kind, and the premise its slope's floor needs
    "tanh": ("odd", "light"), "sigmoid": ("pos", "light"),          # where no bound on each entry is known
    "softsign": ("odd", "delocalised"), "isru": ("odd", "delocalised"),     # x / (1 + |x|), x / sqrt(1 + x^2)
    "exp": ("pos", None),                                           # bounded only where every entry is
}
ALL = object()                      # in place of a term's name: every term of the other factor at once
MANY = 2                            # monomials the finder keeps in a term before naming their maximum
DEEP = 2                            # rewritings by linearity nested at most this far: a bound on the search (each
                                    # is exact, so a deeper search only finds more bounds)
SIGNAL = object()                   # in place of a draw: a loss signal of any direction
PREMISES = {
    "data": "inputs and targets have bounded entries of order one",
    "delocalised": "no entry of the named tensors is larger than their root mean square by a power of the size",
    "light": "every entry of the named tensors is small against the logarithm of the size",
    "overlap": "two factors with one sign are large on a common constant fraction of entries",
    "distinct": "along the named fixed-size axes the data has several slices, and no combination of them is small",
    "signal": "the loss signal at the named fixed-size cut is at its largest scale, in any direction",
    "steady": "the named positive tensors stay within constant factors of their init size, entry by entry",
    "uniform": "along a scan's axis a slice's bounds hold at every slice at once, the upper ones given the earlier",
    "bounded": "along the named scans no change of the stream is above a constant times the bound on its init part",
}


class Undecided(ValueError):
    """A rule's condition cannot be decided from the exponents at hand."""


def closes(names, forms):
    """Rows (each <= 0) under which a scan's hypothesis holds at every slice: each term is at least every form of its
    closure, and each form's rising slopes in the hypothesis sum to at most one (discrete Groenwall: a gain of one
    per sum of all slices keeps a constant factor). A slope below zero is a floor the step states on the stream's
    init part ("steady"), which the hypothesis then holds from both sides; no bound falls in a change."""
    rows = []
    for o, p in forms.items():
        for f in p:
            slopes = {term: f.t.get(name, 0) for term, name in names.items()}
            assert all(slope >= 0 for term, slope in slopes.items() if term is not None), f"{names[o]}: a falling bound"
            if sum(max(slope, 0) for slope in slopes.values()) > 1:
                raise Undecided(f"closure of {names[o]}: slopes {list(slopes.values())} in the hypothesis")
            rows.append(f - var(names[o]))
    return rows


def join(*polys):
    """Maximum of polynomials (tuples of forms; None is absent): their forms, minus any a constant below another."""
    forms = list({f.key(): f for p in polys if p for f in p}.values())
    return tuple(f for f in forms if not any(not (g - f).t and (g - f).c > 0 for g in forms)) or None


def plus(p, q, c=0):
    return None if p is None or q is None else join(tuple(f + g + c for f in p for g in q))


def scale(p, k):
    return None if p is None else join(tuple(f * k for f in p))


def single(p):
    if p is None or len(p) != 1:
        raise Undecided(f"not one monomial: {p}")
    return p[0]


def top(*forms):
    """The largest of the forms that are there, when they can be compared."""
    forms = [f for f in forms if f is not None]
    best = max(forms, key=lambda f: f.c, default=None)
    return best if best is not None and all(not (best - f).t for f in forms) else None


class Sys:
    """Equations among exponents, kept solved: the balances inside an optimizer."""

    def __init__(self):
        self.piv = {}

    def red(self, f):
        return reduce(f, self.piv)

    def tie(self, f, g, why):
        d = self.red(f - g)
        if d.t:
            self.piv = eliminate(self.piv, d)
        elif d.c:
            raise Undecided(f"{why}: {f} and {g} cannot balance")


@dataclass(eq=False)
class V:
    """A tensor's scale: per term (None: the init part; a name: the change by that parameter) an upper polynomial."""

    axes: tuple
    up: dict
    lo: Form | None = None          # lower exponent of the init part's mean absolute entry
    cap: Form | None = None         # exponent of an entrywise upper bound at every step
    floor: Form | None = None       # exponent of an entrywise lower bound at every step (a positive tensor)
    tag: frozenset | None = None    # tensors whose signs multiply to the init part's sign pattern
    base: "V | None" = None         # the init part is a pointwise function of this tensor, times factors free of it
    src: frozenset = frozenset()    # sources (draw, side, free, exact): given all free of the draw and the images in
                                    # ``deps``, the init part holds a Gaussian part from that use of the draw, no
                                    # smaller than ``lo``; along ``free`` its slices are independent and alike, less
                                    # the directions of those images' vectors. exact: the init part is that part alone
    deps: frozenset = frozenset()   # (draw, side, vectors): the init part knows the draw through its image over
                                    # ``side`` along the slices of that tensor; side None: the raw draw
    rests: frozenset = frozenset()  # the rules and premises ``lo`` rests on
    leaf: str | None = None
    hp: str | None = None
    spread: dict | None = None      # fixed-size axis -> grounds: no combination of the init part's slices is smaller
    varies: dict | None = None      # fixed-size axis -> grounds: along it the init part is Gaussian, and no
                                    # constant matches it
    made: tuple | None = None       # (A, B, summed): the product it is
    parts: tuple | None = None      # (A, B): the sum it is
    const: frozenset = frozenset()  # the axes along which the tensor is constant
    marks: frozenset = frozenset()  # where ``lo`` holds, as (core, the axes it lives on): the positive side of a
                                    # sign pattern, a tensor's own unknown zone or, past a sum over some of their
                                    # axes, the slices that hold a constant fraction of entries in all the marks
                                    # of ``core`` at once (as small a fraction as wanted; of a fixed number of
                                    # entries, any). Of the entries its base is large on, a constant fraction lie
                                    # in every mark: on all but a vanishing share of those the init part is that
                                    # large
    centred: frozenset = frozenset()    # slices: each term of the init part is linear in one, its coefficient free
                                    # of that one
    near: tuple | None = None       # (A, r): the init part is A's plus at most n^r in root mean square
    tops: frozenset = frozenset()   # the rules the init part's upper bound rests on beyond counting
    run: "V | None" = None          # the stream of the run of a scan's step it was made in: no other step reads it
    noise: frozenset = frozenset()  # (draws, free): in each slice along the other axes, the init part's inner
                                    # product over ``free`` with any vector free of those draws is at most a level
                                    # times the vector's norm; the levels' RMS is at most the upper bound

    def __post_init__(self):
        self.tag = frozenset({self}) if self.tag is None else self.tag
        self.base, self.rests = self.base or self, self.rests if self.lo is not None else frozenset()
        self.spread, self.varies = self.spread or {}, self.varies or {}
        self.marks = frozenset((frozenset({self, ZONE}), frozenset(self.axes)) if mark == OWN else mark
                               for mark in self.marks)


NEGATIVE = frozenset({V((), {})})   # the sign pattern of a negative constant
START = ("lo", "tag", "rests", "src", "base", "marks", "spread", "varies")     # what describes an init part
ZONE = V((), {})                    # with a tensor, the core of that tensor's own unknown zone
OWN = (frozenset({ZONE}), frozenset())      # that mark before its tensor is made


def flat(X):
    """The init part's two exponents meet."""
    p = X.up.get(None)
    return X.lo is not None and p is not None and len(p) == 1 and p[0].key() == X.lo.key()


def plain(X):
    """A factor that rescales every entry alike: a scalar, or a tensor whose entrywise bounds meet."""
    return not X.axes or (X.cap is not None and X.floor is not None and X.cap.key() == X.floor.key())


def still(X):
    """The same in every entry: a scalar, or constant along all its axes."""
    return all(ax in X.const for ax in X.axes)


def based(tensors, *quiet):
    """What a product or sum of ``tensors`` is still a pointwise function of: their one base, else that of the ones
    not quiet (by the first test that leaves one base)."""
    for test in (lambda X: False, *quiet):
        bases = {X.base for X in tensors if not test(X)}
        if len(bases) == 1:
            return bases.pop()
    return None


def where(marks):
    """The marks of a tensor that is large wherever each of ``marks`` says: the ones whose entries hold all the
    others', else a zone of its own."""
    marks = set(marks)
    widest = [m for m in marks if all(m <= other for other in marks)]
    return widest[0] if widest else frozenset({OWN})


def inside(some, others):
    """Whether the entries in all the marks ``some`` lie in every mark of ``others``, all but as small a share of
    them as wanted: each is one of ``some``, or the slices that hold a constant fraction of entries in marks that
    all are (the smaller the fraction, the fewer entries outside)."""
    return all(mark in some or mark[0] <= some for mark in others)


def under(q, p, c=0):
    """Whether polynomial q plus c is at most polynomial p whatever the unknowns (None: absent, below everything)."""
    return q is None or (p is not None and all(any(not (f - g).t and (f - g).c >= c for f in p) for g in q))


def whole(draw):
    """The draw a slice is part of (a slice is (draw, axis); the slices at other positions (draw, axis, "others"))."""
    return draw[0] if isinstance(draw, tuple) else draw


def related(leaf, draw):
    """Whether knowing ``leaf`` may be knowing ``draw``: the same, or parts of one draw other than a slice and the
    slices at the other positions of its axis."""
    apart = isinstance(leaf, tuple) and isinstance(draw, tuple) and leaf[:2] == draw[:2]
    return leaf == draw or (whole(leaf) == whole(draw) and not apart)


def raw(deps):
    """What knows those draws through any images: each whole draw, raw."""
    return frozenset((whole(leaf), None, None) for leaf, *_ in deps)


def free_of(Y, draw):
    return not any(related(leaf, draw) for leaf, *_ in Y.deps)


def led(*tensors):
    """Whether a tensor depends on a signal: then only bounds that hold for every direction at once apply."""
    return any(leaf is SIGNAL for X in tensors for leaf, *_ in X.deps)


def plainest(grounds, lo=0):
    """Among grounds of bounds, the ones to report, as a key: the largest bound, the fewest premises, a fixed order."""
    return min((-lo, len(PREMISES.keys() & set(g)), sorted(g)) for g in grounds)


def merge(*maps):
    """Union of maps from an axis to grounds."""
    return {ax: frozenset().union(*(m[ax] for m in maps if ax in m)) for one in maps for ax in one}


class Env:
    """One evaluator for three uses: unknown exponents (the finder), an optimizer's balances, and proofs at a point."""

    def __init__(self, dims, at=None, proving=False):
        self.dims, self.at, self.proving, self.sys = {a: Q(d) for a, d in dims.items()}, at or {}, proving, None
        self.tape, self.params, self.sites, self.uses, self.balances, self.premises = [], {}, [], [], [], set()
        self.recording, self.wholes, self.unknowns, self.floors, self.draws = False, {}, [], {}, {}
        self.depth, self.first = 0, False                           # rewritings by linearity under way; whether
                                                                    # an optimizer reads the first step
        self.scans, self.slices, self.inside = [], {}, None         # closures; slice draw -> its parameter; the
                                                                    # axis of the scan whose step runs
        self.run, self.drawn = None, set()                          # that run's stream; the slices it drew
        self.straight, self.where = None, None                      # in a scan's closure: a form at degree one;
                                                                    # the state the closure is checked at

    def val(self, name):
        if self.proving and name not in self.at:
            raise Undecided(f"no exponent given for {name}")
        return Form(self.at[name]) if name in self.at else var(name)

    def size(self, axes):
        return sum((self.dims[ax] for ax in axes), Q(0))

    def param(self, name, axes, init=True, trained=True):
        """A Gaussian draw (``init=False``: zero; ``init="one"``: a positive constant, a gain) and, if trained, its
        accumulated change."""
        f, draw, one = self.val(f"init:{name}") if init else None, init is True, init == "one"
        up = ({None: (f,)} if init else {}) | ({name: (self.val(f"d:{name}"),)} if trained else {})
        p = V(tuple(axes), up, f, leaf=name, src=frozenset({(name, None, tuple(axes), True)} if draw else ()),
              deps=frozenset({(name, None, None)} if draw else ()), rests=frozenset({"init", *["steady"] * one}),
              tag=frozenset() if one else None, noise=frozenset({(frozenset({name}), frozenset(axes))} if draw else ()),
              const=frozenset(axes) if one else frozenset())
        if one:                                                     # entrywise at its init size while it is steady
            p.floor = self._steady(p, name) if trained else f
            p.cap = None if trained and not self.at else p.floor     # the finder sees the change through the gain
        if trained:
            self.params[name] = p
        if draw:
            self.draws[name] = frozenset(axes)
        self.unknowns += [f"{kind}:{name}" for kind, on in (("init", init), ("d", trained)) if on]
        return p

    def data(self, axes=(), distinct=()):
        """Bounded inputs; along ``distinct`` (fixed-size axes) their slices are stated to be linearly independent."""
        if distinct and not [ax for ax in axes if ax not in distinct]:  # fixed-size vectors can be independent too
            raise ValueError(f"slices along {distinct} are scalars: two of them are always dependent")
        return V(tuple(axes), {None: (Form(0),)}, Form(0), cap=Form(0), rests=frozenset({"data"}),
                 spread={ax: frozenset({"distinct"}) for ax in distinct})

    def one(self, axes=(), tag=frozenset(), size=0):
        """A constant of the given exponent and sign."""
        f = Form(size)
        return V(tuple(axes), {None: (f,)}, f, cap=f, floor=f, tag=tag, const=frozenset(axes))

    def hp(self, name):
        """A hyperparameter: an unknown of the forward pass, or solved for inside an optimizer."""
        f = self.val(name)
        if self.recording and name not in self.unknowns:
            self.unknowns.append(name)
        return V((), {None: (f,)}, f, cap=f, floor=f, tag=frozenset(), hp=name)

    def join(self, *polys, why=""):
        """Maximum; inside an optimizer (``sys`` set) an undecided maximum balances all its terms at once."""
        p = join(*polys)
        if self.sys is None or p is None:
            return p
        p = join(tuple(self.sys.red(f) for f in p))
        for f in p[1:]:                                             # all or nothing: no choice of which pair first
            self.sys.tie(p[0], f, why)
        return (self.sys.red(p[0]),)

    def _few(self, draw, side, Y):
        """Whether Y's init part knows the draw at most through images over its axes outside ``side``, each of fewer
        vectors than the draw has directions there: given them, the draw is the part they fix plus an independent
        copy, so what meets it over ``side`` keeps a Gaussian part."""
        rest = self.draws[draw] - side
        return all(leaf == draw and met == rest and self.size(set(vectors.axes) - self.draws[draw]) < self.size(rest)
                   for leaf, met, vectors in Y.deps if related(leaf, draw))

    def _pooled(self, known, Y, side):
        """What a contraction with Y over ``side`` rests on when the Gaussian part is orthogonal to the ``known``
        images' vectors there. None unless they are one vector, a pooling of Y's slices along a spread axis with
        positive weights: all but one combination of the slices is then left, and no constant along the axis matches
        it (the lost combination is the weights')."""
        (met, a), *more = known or [(None, None)]
        made = a.made if a is not None and not more and met == side == set(a.axes) else None
        along = made[2][0] if made and len(made[2]) == 1 else None
        for weights, family in (made[:2], made[1::-1]) if along in Y.spread else ():
            if family is Y and not weights.tag and weights.axes == (along,):
                return Y.spread[along] | {"pooled"}
        return None if known else frozenset()

    def _count(self, A, B, summed, oa, ob):
        """Exponent the sum over ``summed`` adds to (a term of A) x (a term of B), and whether that holds only on
        average over the growing axes the factors share entry by entry (Cauchy-Schwarz; or slices of unequal level)."""
        best, average = self.size(summed), True
        for X, Y, ox, oy in ((A, B, oa, ob), (B, A, ob, oa)):
            met = [ax for ax in X.axes if ax in Y.axes and ax not in summed]
            for draws, free in X.noise if ox is None else ():       # the init part is noise from these draws
                side, rest = [ax for ax in summed if ax in free], free - set(summed)
                fresh = oy is None and all(free_of(Y, draw) for draw in draws)   # an operand independent of them
                if side and (fresh or (X.leaf and not any(ax in Y.axes for ax in rest))):   # or the operator norm
                    thin = Q(0) if fresh else max(Q(0), (self.size(side) - self.size(rest)) / 2)
                    c = self.size(side) / 2 + thin + self.size(summed) - self.size(side)
                    best, average = min((best, average), (c, not free.issuperset(met)))
        return best, average

    def _image(self, A, B, summed):
        """(sources, grounds, rows left) where (init part of A) x (init part of B) is an image of Gaussian draws."""
        found = []
        for X, Y in ((A, B), (B, A)):
            for draw, used, free, exact in X.src:
                side = frozenset(ax for ax in summed if ax in free)
                rest = tuple(ax for ax in free if ax not in side and ax not in Y.axes)    # rows Y scales: not alike
                if not side or len(side) < len(summed):
                    continue
                known = [(met, a) for leaf, met, a in X.deps if leaf == draw and met and met & side]
                pooled = self._pooled(known, Y, side) if free_of(Y, draw) else None
                if pooled is not None:                              # an operand independent of the draw; sizes that
                    paired = not plain(Y) and any(ax in Y.axes for ax in X.axes if ax not in free)  # meet entry by
                    grounds = {"fresh" if exact else "conditioned", *["overlap"] * paired, *pooled}  # entry must
                    found.append(((draw, (used or frozenset()) | side, rest, exact), grounds,       # overlap
                                  self.size(rest) > 0))
                elif X.leaf and self._few(draw, side, Y):           # it met the draw from the other side
                    found.append(((draw, side, rest, False), {"conditioned"}, self.size(rest) > 0))
        clean = [image for image in found if "overlap" not in image[1]] or found      # one that needs no premise,
        clean = [image for image in clean if image[2]] or clean                       # with rows left if any has
        how = min((sorted(grounds) for _, grounds, _ in clean), default=(),           # the same one in any order
                  key=lambda grounds: (len(PREMISES.keys() & grounds), "fresh" not in grounds, grounds))
        return found and (frozenset(source for source, _, _ in found), set(how), any(rows for _, _, rows in clean))

    def _mixed(self, A, B, summed):
        """The operands whose slices along the one summed fixed-size axis are spread and combined by the other, which
        shares no other axis with them: no such combination is smaller."""
        along = summed[0] if len(summed) == 1 and not self.size(summed) else None
        return [X for X, Y in ((A, B), (B, A)) if along in X.spread
                and not any(ax in Y.axes for ax in X.axes if ax != along)]

    def _lower(self, A, B, summed):
        """Lower exponent of (init part of A) x (init part of B), what it rests on and the sources it keeps, where a
        rule gives one."""
        if A.lo is None or B.lo is None:
            return {}
        both, rests, meet = A.lo + B.lo, A.rests | B.rests, any(ax in B.axes for ax in A.axes)
        if meet and not (inside(A.marks, B.marks) or inside(B.marks, A.marks)):
            return {}                                               # the factors may be large on different entries
        image = self._image(A, B, summed)
        if image and (image[2] or not led(A, B)):                   # a Gaussian image keeps its operands' spread
            keeps = merge(*({ax: g for ax, g in X.spread.items() if ax not in summed} for X in (A, B)))
            kind = "spread" if image[2] else "varies"               # rows left: every combination; none: Gaussian
            return {"lo": both + self.size(summed) / 2, "rests": rests | image[1], kind: keeps, "src": image[0]}
        over = self._mixed(A, B, summed)
        # a Gaussian part keeps its size under a factor that rescales every entry alike, or mixes its vectors with
        # spread slices, and that is free of the draw or knows it through few images of its rows
        keep = frozenset((draw, used, free, exact and free_of(Y, draw))
                         for X, Y in ((A, B), (B, A)) for draw, used, free, exact in X.src
                         if (plain(Y) if not summed else Y in over and summed[0] not in self.draws[draw])
                         and (free_of(Y, draw) or self._few(draw, used or frozenset(), Y)))
        if over:                                                    # no combination along one spread axis is smaller
            return {"lo": both, "rests": rests.union({"spread"}, *(X.spread[summed[0]] for X in over)), "src": keep}
        if any(ax in summed for t in A.tag ^ B.tag for ax in t.axes):
            return {}                                               # summands of both signs can cancel
        if not meet or plain(A) or plain(B) or A is B:
            how = set()                                             # no entry meets another, or a square: Jensen
        elif A.base is B.base and flat(A.base):
            how = {"pointwise"}                                     # functions of one flat tensor
        elif not led(A, B) and any(free_of(Y, draw) and all(ax in free for ax in X.axes if ax in Y.axes)
                                   and (exact or flat(Y))
                                   for X, Y in ((A, B), (B, A)) for draw, _, free, exact in X.src):
            how = {"independent"}                                   # a Gaussian part independent of the other factor
        else:                                                       # and alike wherever the two meet; the few
            how = {"overlap"}                                       # directions it lacks hold little of a flat factor
        pairs = [(X, Y) for X, Y in ((A, B), (B, A)) if not summed and plain(Y)]
        return {"lo": both + self.size(summed), "rests": rests | how | ({"same sign"} if summed else set()),
                "src": keep, "spread": merge(*({ax: g for ax, g in X.spread.items()
                                                if ax not in Y.axes or all(a in X.spread for a in Y.axes)}
                                               for X, Y in pairs)),
                "varies": merge(*(X.varies for X, Y in pairs if not Y.axes))}

    def _atoms(self, X):
        """The terms of X's init part, through every sum X is written as."""
        if None not in X.up:
            return []
        return [atom for part in X.parts for atom in self._atoms(part)] if X.parts else [X]

    def _sums(self, X, why):
        """Each way X is a sum of several terms: as it is written, or as a product one of whose factors is."""
        terms = self._atoms(X)
        if len(terms) > 1:
            yield terms
        for P, Z in (X.made[:2], X.made[1::-1]) if X.made else ():
            terms = self._atoms(P)
            if len(terms) > 1:
                yield [self.mul(T, Z, X.made[2], why) for T in terms]

    def _ways(self, X, Y, summed, why):
        """The product of X and Y summed over ``summed`` as sums of terms, by linearity in X."""
        for terms in self._sums(X, why):
            yield [self.mul(T, Y, summed, why) for T in terms]      # (U + V) Y = U Y + V Y
        for P, Q in (X.made[:2], X.made[1::-1]) if X.made and summed else ():
            inside = [ax for ax in summed if ax not in P.axes]      # (P Q) Y = P (Q Y), where Y meets Q alone along
            if inside and not any(ax in Y.axes or ax in summed for ax in X.made[2]):    # some axis, and no axis
                outside = (*X.made[2], *(ax for ax in summed if ax in P.axes))          # summed in P Q is named again
                yield [self.mul(P, self.mul(Q, Y, inside, why), outside, why)]

    def _linear(self, sums, why, p=None):
        """Where no rule bounds a tensor from below as it is written: the largest lower exponent, with its grounds,
        among the sums of terms ``sums`` writes it as by linearity (where it holds: a zone of the tensor's own), and
        the smallest upper bound among them and ``p``. The premises a sum names stay only if it is used."""
        if self.depth == DEEP:
            return {}, p
        recording, before, ways = self.recording, set(self.premises), []
        self.depth, self.recording = self.depth + 1, False
        for terms in sums():                                        # a sum's products are made as it comes: the
            terms = [Z for Z in terms if None in Z.up]              # premises named since the last one are its own
            if terms:
                low, size = self._added(terms, why), single(self.join(*(Z.up[None] for Z in terms))).c
                ways.append((plainest([low["rests"]], low["lo"].c) if "lo" in low else None, size,
                             self.premises - before))
            self.premises = set(before)
        self.depth, self.recording = self.depth - 1, recording
        best = min((key for key, _, _ in ways if key), default=None)
        tight = min((size for _, size, _ in ways if p is not None and size < single(p).c), default=None)
        self.premises.update(*(named for key, size, named in ways if size == tight or key and key == best))
        grounds = frozenset({"linear", *best[2]}) if best else None
        low = {"lo": Form(-best[0]), "rests": grounds, "marks": frozenset({OWN})} if best else {}
        return low, p if tight is None else (Form(tight),)

    def _added(self, terms, why):
        """What describes the init part of a sum of ``terms``, in no order: the sign pattern all of them have, if
        there is one, and where a rule bounds it below, its lower exponent, grounds and the sources kept.

        A term stands against the others where each of them is smaller ("dominant": its slices along a fixed-size
        axis are then as spread, and vary as much, as they did) or has its sign pattern ("same sign"). Its
        Gaussian part stands where each of them is smaller, independent of that part ("independent"), or
        bounded at its size while its rows grow ("tail": its excess over any such bound is as large). A term that
        varies along a fixed-size axis stands where each of them is smaller or constant along it ("varies"). A
        Gaussian part stays a source where every other term is independent of it and its rule is one of those
        reported. The sum is large wherever the term that stands is; past a bound ("tail") or along a fixed-size
        axis ("varies"), on entries of its own."""
        found, low = [], {"tag": terms[0].tag} if len({X.tag for X in terms}) == 1 else {}
        few = lambda source, others: all(self._few(source[0], source[1] or frozenset(), Y) for Y in others)
        for i, X in enumerate(terms):
            if X.lo is None:
                continue
            rest = terms[:i] + terms[i + 1:]
            left = [Y for Y in rest if any(f.c >= X.lo.c for f in Y.up[None])]          # those that are not smaller
            small = [Y for Y in rest if Y not in left]
            rests = X.rests.union(["dominant"] * bool(small), *(Y.tops for Y in small))
            if all(Y.tag == X.tag for Y in left):
                sources = [s for s in X.src if few(s, rest)]
                along = {key: {ax: g | rests for ax, g in getattr(X, key).items()} for key in ("spread", "varies")}
                found.append((X.lo, rests.union(["same sign"] * bool(left)), sources, X.marks, {} if left else along))
            elif not led(*terms):
                for s in X.src:
                    bounded = [Y for Y in left if not few(s, [Y])]
                    capped = all(Y.cap is not None and Y.cap.c <= X.lo.c for Y in bounded)
                    if capped and (self.size(s[2]) or not bounded):
                        how = ["independent"] * (len(bounded) < len(left)) + ["tail"] * bool(bounded)
                        found.append((X.lo, rests.union(how), [s] * few(s, rest), {OWN} if bounded else X.marks, {}))
                wavy = [g for ax, g in merge(X.varies, X.spread).items()
                        if all(ax not in Y.axes or ax in Y.const for Y in left)]
                if wavy:
                    found.append((X.lo, rests.union({"varies"}, *wavy), [], {OWN}, {}))
        if found:                                                   # the largest bound on its plainest grounds, with
            size = max(lo.c for lo, *_ in found)                    # what the rules on those grounds keep
            grounds = plainest(rests for lo, rests, *_ in found if lo.c == size)[2]
            best = [rule for rule in found if rule[0].c == size and sorted(rule[1]) == grounds]
            kept = frozenset((draw, side, free, False) for rule in best for draw, side, free, _ in rule[2])
            return low | best[0][4] | {"lo": best[0][0], "rests": frozenset(grounds), "src": kept,
                                       "marks": where(frozenset(rule[3]) for rule in best)}
        if len(terms) > 1:
            low |= self._linear(lambda: (terms[:i] + pieces + terms[i + 1:] for i, X in enumerate(terms)
                                         for pieces in self._sums(X, why)), why)[0]
        return low

    def _record(self, out, inputs, why, back):
        if out.lo is not None and out.lo.c > single(out.up[None]).c:
            raise AssertionError(f"{why}: a lower bound above the upper bound")
        if any(X.run not in (None, self.run) for X in inputs):      # its slices and "others" are that run's
            raise Undecided(f"{why}: a tensor made in a scan's step, read outside that run of the step")
        out.run = self.run
        if self.straight:
            out.up = {o: join(tuple(self.straight(o, f) for f in p)) for o, p in out.up.items()}
        for o, p in out.up.items() if self.recording and not self.at else ():
            if len(p) > MANY:                                       # the finder names a long maximum: an exact tie
                out.up[o] = (self.wholes.setdefault(V(out.axes, {o: p}), var(f"whole:{len(self.wholes)}")),)
        self.tape.append((out, inputs, back))
        if self.recording and any(o is not None for o in out.up):
            self.sites.append((why, out, False))
        return out

    def whole(self, X):
        """Every term of X at once: one unknown, tied to the largest term, where the exponents leave that open."""
        p = join(*X.up.values())
        if p and len(p) > 1 and self.recording and not X.leaf:
            p = (self.wholes.setdefault(X, var(f"whole:{len(self.wholes)}")),)
        return p

    def mul(self, A, B, summed=(), why="mul"):
        """Product of two tensors, summed over ``summed``: a change of one factor meets the whole of the other."""
        if len(set(summed)) < len(summed):
            raise ValueError(f"{why}: an axis is summed twice in {summed}")
        axes = tuple(dict.fromkeys(ax for ax in A.axes + B.axes if ax not in summed))
        shared, up = any(self.dims[ax] and ax in B.axes for ax in axes if ax in A.axes), {}     # a growing axis
        pairs = [(A, None, A.up.get(None), B, None, B.up.get(None))]
        for X, Y in ((A, B), (B, A)):
            rest = list(Y.up.items()) if Y.leaf else [(ALL, self.whole(Y))]
            pairs += [(X, o, p, Y, oy, q) for o, p in X.up.items() if o is not None for oy, q in rest]
        for X, o, p, Y, oy, q in pairs:
            if p is None or q is None:                              # a factor with no such term: the product is zero
                continue
            c, average = self._count(X, Y, summed, o, oy)
            caps = [plus(r, (Z.cap,), c) for r, Z in ((p, Y), (q, X)) if Z.cap is not None]
            if shared and average and not caps:
                self.premises.add(("delocalised", why))
            term = join(*caps) if shared and average and caps else plus(p, q, c)
            if term is not None:
                up[o] = self.join(up.get(o), term, why=why)
        low = self._lower(A, B, summed) if self.proving and None in up else {}
        if low:                                                     # as large where both factors are; of the marks
            gone = frozenset(m for m in A.marks | B.marks if m[1] & set(summed))    # that live on a summed axis, the
            left = frozenset().union(*(m[1] for m in gone)) - set(summed)           # slices rich in all of them
            low["marks"] = (A.marks | B.marks) - gone | ({(gone, left)} if left else set())
        elif self.proving and None in up:                           # no rule bounds it below as it is written
            low, up[None] = self._linear(lambda: (terms for X, Y in ((A, B), (B, A))
                                                  for terms in self._ways(X, Y, summed, why)), why, up[None])
        signs = A.tag ^ B.tag
        apart = [Y for X, Y in ((A, B), (B, A)) if any(free_of(Y, draw) for draw, *_ in X.src)]
        images = {(X.leaf, frozenset(ax for ax in summed if ax in X.axes), Y)   # a draw met from one side: an image
                  for X, Y in ((A, B), (B, A))
                  if X.leaf and any(ax in X.axes for ax in summed) and (X.leaf, None, None) not in Y.deps}
        deps = (A.deps | B.deps) - {(leaf, None, None) for leaf, *_ in images} | images
        noise = set()
        for X, Y in ((A, B), (B, A)):
            for draws, free in X.noise:
                clear, left = all(free_of(Y, draw) for draw in draws), free - set(summed)
                if not Y.axes or not summed and (clear or not free & set(Y.axes)):
                    noise.add((draws, left))                        # a scalar; or, nothing summed, a factor free of
                                                                    # the draws or a scalar in every slice
                elif clear:                                         # (capped, or delocalised as the count above states)
                    noise.add((draws, left - set(Y.axes)))          # summed with one: the rows it does not share
                    if free.issuperset(summed):                     # and, noise along all it is summed over, that
                        noise |= {(draws | more, other - set(X.axes))       # one's own noise on the axes it does
                                  for more, other in Y.noise}               # not share
        out = V(axes, up, **low, deps=deps, noise=frozenset(entry for entry in noise if entry[1]),
                made=(A, B, tuple(summed)), centred=frozenset().union(*(
                    X.centred for X, Y in ((A, B), (B, A)) if all(free_of(Y, d) for d in X.centred))),
                const=frozenset(ax for ax in axes if all(ax in X.const or ax not in X.axes for X in (A, B))),
                cap=None if A.cap is None or B.cap is None else A.cap + B.cap + self.size(summed),
                floor=None if A.floor is None or B.floor is None else A.floor + B.floor + self.size(summed),
                tag=None if any(ax in summed for t in signs for ax in t.axes) else signs,
                base=None if summed else based((A, B), plain, still) or (apart[0].base if len(apart) == 1 else None))
        if self.recording and any(X.leaf in self.params or X.leaf in self.slices for X in (A, B)):
            self.uses.append(out)
        rest = lambda g, X, Y: [ax for ax in dict.fromkeys(g.axes + X.axes) if ax not in Y.axes]
        return self._record(out, (A, B), why, lambda g: [(A, self.mul(g, B, rest(g, B, A), why)),
                                                         (B, self.mul(g, A, rest(g, A, B), why))])

    def add(self, A, B, why="add"):
        """A sum (the operand with fewer axes is repeated along the rest); nothing is balanced outside an optimizer."""
        big = A if len(A.axes) >= len(B.axes) else B
        if not {*A.axes, *B.axes} <= set(big.axes):
            raise ValueError(f"{why}: axes {A.axes} and {B.axes} do not fit")
        up = {o: self.join(A.up.get(o), B.up.get(o), why=why) for o in dict.fromkeys((*A.up, *B.up))}
        terms = [X for part in (A, B) for X in self._atoms(part)]   # all its terms, however it is bracketed
        start = {"base": based(terms, still)}                       # what describes the init part
        sole = [X for X, Y in ((A, B), (B, A)) if None not in Y.up and len(X.axes) == len(big.axes)]
        if len(sole) == 1:                                          # nothing is added to the init part
            start = {key: getattr(sole[0], key) for key in START}
        elif self.proving:
            start |= self._added(terms, why)
        if A.hp or B.hp:
            key = ",".join(sorted(filter(None, (A.hp, B.hp))))
            self.balances.append((key, A.up.get(None), B.up.get(None)))
        kinds = [X.centred for X in (A, B) if None in X.up]
        noise = {(da | db, fa & fb) for da, fa in A.noise for db, fb in B.noise}     # both operands are noise
        for X, Y in ((A, B), (B, A)):                               # or the other has no init part; on the way back,
            q = Y.up.get(None)                                      # where exponents are known: or its norm is below
            noise |= {(draws, free) for draws, free in X.noise if q is None or not self.recording
                      and under(q, X.up.get(None), self.size(free) / 2)}
        out = V(big.axes, up, **start, deps=A.deps | B.deps, noise=frozenset(entry for entry in noise if entry[1]),
                parts=(A, B),
                centred=frozenset().union(*kinds) if all(kinds) else frozenset(),
                cap=None if A.cap is None or B.cap is None else top(A.cap, B.cap),
                floor=None if A.tag or B.tag else top(A.floor, B.floor))
        lack = lambda X: [ax for ax in big.axes if ax not in X.axes]
        return self._record(out, (A, B), why, lambda g: [(X, self.sum(g, lack(X), why) if lack(X) else g)
                                                         for X in (A, B)])

    def _steady(self, X, why):
        """X's init exponent as an entrywise floor and cap at every step, under the premise "steady"; checked at
        init: X is positive, flat, the same along every growing axis (so nowhere masked or near zero), and no change
        term is larger."""
        p = X.up[None]
        uneven = any(self.dims[ax] and ax not in X.const for ax in X.axes)
        if self.proving and (X.tag or uneven or not flat(X) or any(single(q).c > p[0].c for q in X.up.values())):
            raise Undecided(f"{why}: not steady")
        self.premises.add(("steady", why))
        if self.at or not self.recording:                           # a point, or a scan's closure: the init part
            return single(self._largest(p))
        if X not in self.floors:                                    # the finder: the init part's largest term, and
            self.floors[X] = var(f"whole:{len(self.wholes)}")       # no term above it
            for part in ({None: p}, X.up):
                self.wholes[V(X.axes, dict(part))] = self.floors[X]
        return self.floors[X]

    def _largest(self, p):
        """In a scan's closure at a state, the forms of p that are largest there: a smaller one is a weaker floor
        and, as a cap, below the hypothesis by a power of the size (no constant of the induction feels it)."""
        if not self.where or len(p) < 2:
            return p
        best = max(f.at(self.where) for f in p)
        return tuple(f for f in p if f.at(self.where) == best)

    def hom(self, X, k, kind="abs", why="hom"):
        """Pointwise |x|^k ("abs"), sign(x)|x|^k ("odd") or max(x, 0)^k ("pos"). Where the init part is Gaussian
        alone and its rows, independent and growing, are all its axes but one, slices spread along that one stay
        spread under a map that is not constant: a row is a Gaussian vector with no small combination, which takes
        every value, so no combination of the map of its entries vanishes, and the rows average it ("full
        support")."""
        k, floor, cap, rests = Q(k), X.floor, X.cap, X.rests
        if k < 0 and floor is None:                                 # a positive tensor without an every-step floor
            floor = cap = self._steady(X, why)
            rests = rests | {"steady"}
        if k > 1 and X.axes and X.cap is None:
            self.premises.add(("delocalised", why))
        up = {None: (Form(0),)} if k == 0 and kind == "abs" else {}  # |x|^0 is one, also where x is zero
        for o, c in X.up.items():
            if o is None:
                up[o] = (floor * k,) if k < 0 else scale(c, k)
            elif k >= 1:                                            # |a^k - b^k| <= k max(|a|, |b|)^(k-1) |a - b|
                up[o] = c if k == 1 else plus(scale(self.whole(X), k - 1), c)
            elif floor is not None:                                 # the same with the floor in place of the max
                up[o] = plus(c, (floor * (k - 1),))
            else:                                                   # Hoelder continuity: ||a|^k - |b|^k| <= |a - b|^k
                up[o] = scale(c, k)
        lo, marks = None, frozenset() if k == 0 and kind == "abs" else X.marks
        if kind == "pos" and X.tag:                                 # zero where the sign pattern is negative
            marks |= {(X.tag, frozenset(ax for t in X.tag for ax in t.axes))}
        halves = not X.tag or any(self.size(free) for _, _, free, _ in X.src)   # positive, or a Gaussian part on
        if self.proving and X.lo is not None and (kind != "pos" or halves):    # growing rows (part positive if flat)
            if k < 0:                                               # Jensen: the mean of x^k is at least (mean x)^k
                lo = single(X.up[None]) * k
            elif (k >= 1 and kind != "pos") or flat(X):             # Jensen again, or a constant fraction of entries
                lo = X.lo * k
        elif self.proving and X.near and k == 1:                    # 1-Lipschitz: within n^r of the image of what X
            mark = self._state()                                    # is near, so as large where that image is larger
            image = self.hom(X.near[0], k, kind, why)
            self._state(mark)
            if image.lo is not None and image.lo.c > X.near[1]:
                lo, rests = image.lo, image.rests | X.rests
        ends = (floor, cap) if k < 0 else (cap, floor)
        rows = lambda ax: any(exact and self.size(free) and {*X.axes} - {*free} == {ax} for _, _, free, exact in X.src)
        spread = {ax: grounds | {"full support"} for ax, grounds in X.spread.items()
                  if (k > 0 or kind != "abs") and rows(ax)}
        out = V(X.axes, up, lo, tag=X.tag if kind == "odd" else frozenset(), base=X.base, deps=X.deps, rests=rests,
                marks=marks, spread=spread, cap=Form(0) if k == 0 else ends[0] and ends[0] * k,
                floor=None if kind != "abs" else Form(0) if k == 0 else ends[1] and ends[1] * k)
        def back(g):
            slope = self.hom(X, k - 1, DERIVATIVE[kind], why)
            return [(X, self.mul(g, self.mul(slope, self.one(tag=NEGATIVE)) if k < 0 else slope, why=why))]
        return self._record(out, (X,), why, back)

    def own(self, X, why):
        """Declare that X is read at order one: a site of the forward pass, a balance inside an optimizer."""
        if self.recording:
            self.sites.append((why, X, True))
        else:
            self.balances.append((why, X.up.get(None), (Form(0),)))
            if self.sys is not None:
                self.sys.tie(single(X.up[None]), Form(0), why)
        return X

    def trans(self, X, name, why=None):
        """A named map read at order one (``MAPS``), bounded and Lipschitz: odd and increasing, or positive. The
        exponential is one only where each entry of its input is bounded."""
        return self._bounded(self.own(X, why or name), *MAPS[name], why or name)

    def _bounded(self, X, kind, needs, why):
        odd = kind == "odd"
        up, lo = dict(X.up) if odd else {**X.up, None: (Form(0),)}, None
        small = not self.proving or single(join(*X.up.values())).c <= 0     # X is at most of order one
        loose = self.proving and self.size(X.axes) and (X.cap is None or X.cap.c > 0)   # no bound on each entry
        if self.proving and needs is None and (loose or not small):
            raise Undecided(f"{why}: the exponential of entries that are not bounded")
        if self.proving:                                            # bounded: no term is larger than order one
            up = {o: (Form(min(single(p).c, 0)),) for o, p in up.items()}
        if self.proving and odd and flat(X):
            lo = Form(min(X.lo.c, 0))                               # a constant fraction of entries is that large
        elif self.proving and small and not odd:
            lo = Form(0)
        if small and not odd and loose:
            self.premises.add((needs, why))                         # a floor needs every entry at most of order one
        out = V(X.axes, up, lo, cap=Form(0), floor=Form(0) if small and not odd else None, base=X.base, deps=X.deps,
                tag=X.tag if odd else frozenset(), marks=X.marks if odd else frozenset(), rests=X.rests)
        return self._record(out, (X,), why,
                            lambda g: [(X, self.mul(g, self._bounded(X, "pos", needs, why), why=why))])

    def sum(self, X, axes, why="sum"):
        return self.mul(X, self.one(axes), axes, why)

    def rename(self, X, old, new, why="rename"):
        """X with its axis ``old`` called ``new``, of its size: the same entries, in a zone and, along it, signs
        their own."""
        if old not in X.axes or new in X.axes or self.dims[old] != self.dims[new]:
            raise ValueError(f"{why}: {old} to {new} on axes {X.axes}: not an axis of X to another of its size")
        name = lambda ax: new if ax == old else ax
        out = V(tuple(map(name, X.axes)), dict(X.up), X.lo, X.cap, X.floor, rests=X.rests, deps=X.deps,
                spread={name(ax): g for ax, g in X.spread.items()}, varies={name(ax): g for ax, g in X.varies.items()},
                tag=None if any(old in t.axes for t in X.tag) else X.tag, marks=frozenset({OWN} if X.marks else ()),
                noise=frozenset((draws, frozenset(map(name, free))) for draws, free in X.noise),
                const=frozenset(map(name, X.const)), centred=X.centred)
        return self._record(out, (X,), why, lambda g: [(X, self.rename(g, new, old, why))])

    def slice(self, P, axis):
        """A parameter's slice at the position a scan's step runs at along ``axis``: a draw of its own, (P, axis),
        which the hypothesis of the scan (built from the slices at other positions, (P, axis, "others")) is free of.
        Nothing the step reads from outside may know P: ``scan`` refuses that."""
        if axis != self.inside or axis not in P.axes:
            raise ValueError(f"a slice along {axis} of axes {P.axes}, in a step along {self.inside}")
        if not isinstance(P.leaf, str):                             # a computed tensor may know every slice
            raise Undecided(f"a slice along {axis} of a tensor that is no parameter: slice what it is made of")
        draw, axes = (P.leaf, axis), tuple(ax for ax in P.axes if ax != axis)
        self.slices[draw], gauss = P, bool(P.src)
        self.drawn.add(draw)
        if gauss:
            self.draws[draw] = frozenset(axes)
        return V(axes, dict(P.up), P.lo, P.cap, P.floor, None if gauss else P.tag, rests=P.rests, leaf=draw,
                 src=frozenset({(draw, None, axes, True)} if gauss else ()), deps=frozenset({(draw, None, None)}),
                 noise=frozenset({(frozenset({draw}), frozenset(axes))} if gauss else ()),
                 centred=frozenset({draw} if gauss else ()),
                 const=P.const - {axis}, run=self.run)

    def _state(self, mark=None):
        """The recorded state, to go back to (``mark``) before a step runs again."""
        if mark is None:
            return (len(self.tape), len(self.sites), len(self.uses), len(self.balances), len(self.unknowns),
                    set(self.premises), dict(self.wholes), dict(self.floors))
        for items, n in zip((self.tape, self.sites, self.uses, self.balances, self.unknowns), mark):
            del items[n:]
        self.premises, self.wholes, self.floors = set(mark[5]), dict(mark[6]), dict(mark[7])

    def _step(self, step, S, axis):
        """One run of a scan's step on the stream S: what it adds, made in that run (``drawn``: its slices)."""
        self.inside, self.run, S.run, self.drawn = axis, S, S, set()
        try:
            D = step(self, S)
        finally:
            self.inside, self.run = None, None
        if {*D.axes} != {*S.axes}:
            raise ValueError(f"a step along {axis} maps axes {S.axes} to {D.axes}")
        if D.run is not S:
            raise Undecided(f"a step along {axis} returns a tensor that run of the step did not make")
        return D

    def _known(self, deps, keep, own):
        """What a sum over the other slices knows, of what one slice knows (``deps``): the images in ``keep`` as they
        are, every other draw raw, a slice of ``own`` as the slices at other positions."""
        return frozenset(e if e in keep else ((*e[0], "others") if e[0] in own else e[0], None, None) for e in deps)

    def _layers(self, D, x0, axis, why):
        """The sum of D's slices along ``axis``: the triangle inequality, and for an init part centred given the
        earlier slices (each of its terms linear in a slice the step drew, the coefficient free of it) second
        moments that add (a martingale)."""
        self.premises.add(("uniform", why))
        own, centred, k = self.drawn, bool(D.centred), self.size((axis,))
        up = {o: plus(p, (Form(0),), k / 2 if o is None and centred else k) for o, p in D.up.items()}
        return V(x0.axes, up, deps=self._known(D.deps, self._through(D, x0, own), own),
                 tops=frozenset({"martingale"} if centred else ()))

    def _through(self, D, x0, own):
        """What the stream after a slice knows that slice and x0's draws through: x0's images and D's of the slice."""
        return x0.deps | {e for e in D.deps if e[0] in own}

    def scan(self, x0, step, axis, why="scan"):
        """x0 plus the sum along ``axis`` of D = step(E, S), S being x0 plus the earlier slices of D (a causal scan).
        S is an induction hypothesis, an unknown per term (``closes`` states when it holds); the reverse pass is the
        least cotangent its own reverse pass reproduces. The step is a function of S, of the slices it draws and of
        tensors made outside every step that know none of the parameters it slices."""
        if self.inside:
            raise Undecided(f"{why}: a scan inside the step of a scan along {self.inside}")
        i, mark, deps, names, low = len(self.scans), self._state(), x0.deps, {}, {}
        if x0.lo is not None:                                       # before the first slice the stream is x0
            low = {"lo": x0.lo, "rests": x0.rests, "marks": x0.marks, "near": (x0, float("-inf")), "spread": x0.spread}
        for _ in range(len(self.draws) + 5):                        # the least terms and draws a step reproduces
            self._state(mark)
            names |= {o: f"s{i}:{o or 'init'}" for o in x0.up if o not in names}
            hyp = {o: (self.val(name),) for o, name in names.items()}
            if self.proving and any(single(p).c > single(hyp[o]).c for o, p in x0.up.items()):
                raise Undecided(f"{why}: the hypothesis is below the stream's start")
            S = self._record(V(x0.axes, hyp, deps=deps, **low), (), f"{why}: the stream", lambda g: [])
            start, D = len(self.tape), self._step(step, S, axis)
            steps = self.tape[start:]
            inputs = {D, *(X for _, ins, _ in steps for X in ins)} - {out for out, _, _ in steps} - {S}
            if any(whole(leaf) == whole(draw) for X in (x0, *inputs) if X.run is None for leaf, *_ in X.deps
                   for draw in self.drawn):                         # its "others" would not be this scan's
                raise Undecided(f"{why}: the stream's start or an input of the step knows a parameter the step slices")
            more = deps | self._known(D.deps, x0.deps, self.drawn)
            total, fit = self._layers(D, x0, axis, why), {}         # at every slice x0 plus at most this
            part, how = total.up.get(None), total.tops | {"dominant"}
            if part is None:                                        # nothing is added to the init part
                fit = {key: getattr(x0, key) for key in START}
            elif self.proving and x0.lo is not None and single(part).c < x0.lo.c:     # every combination of slices too
                fit = {"lo": x0.lo, "rests": x0.rests | how, "marks": x0.marks, "near": (x0, single(part).c),
                       "spread": {ax: grounds | how for ax, grounds in x0.spread.items()}}
            if set(D.up) <= set(names) and more == deps and fit == low:
                break
            names, deps, low = names | {o: f"s{i}:{o or 'init'}" for o in D.up if o not in names}, more, fit
        else:
            raise Undecided(f"{why}: the step's terms and draws do not settle")
        self.unknowns += [name for name in names.values() if name not in self.unknowns]
        least = self._closure(step, x0, axis, names, deps, why)
        if self.at:                                                 # at a point the closure itself is checked
            open_ = [row for row in closes(names, least) if self.proving and row.at(self.at) > 0]
            if open_:
                raise Undecided(f"{why}: the hypothesis does not close: {open_[0]} is above zero")
        self.scans.append((names, least))
        own, k = frozenset(self.drawn), self.size((axis,))
        summed = lambda X, deps: V(X.axes, {o: plus(p, (Form(0),), k) for o, p in X.up.items()}, deps=deps)
        seen = {e for e in D.deps if e[0] in own}                   # how the stream after a slice knows that slice

        def pull(R):
            """The step's reverse pass on R: through its own records alone, inside its run."""
            self.run = S
            try:
                return self.back(D, R, steps)
            finally:
                self.run = None

        def drift():
            """How near the identity the scan's tangent map at init is, on any vector: for a step centred given the
            earlier slices its gain on a vector that knows every draw, counted half (a matrix martingale), if a
            number at most one. The premises that gain rests on stay stated."""
            some = V(D.axes, {None: (Form(0),)}, deps=frozenset((draw, None, None) for draw in self.draws))
            mark = self._state()
            gain = bool(D.centred) and pull(some).get(S)
            stated = self.premises
            self._state(mark)
            self.premises |= stated
            gain = gain and plus(gain.up.get(None), (Form(0),), k / 2)
            return gain if gain and under(gain, (Form(0),)) else None

        def back(g):
            """The cotangent R of the stream after a slice is g plus the sum of the later steps' pull-backs of R, its
            init part g's times ``drift``. That part paired with a vector is g paired with the later steps' map of
            the vector less the vector: free of g's draws where the stream is, so the part is noise of them as g
            is, its level the sum of g's over g's other axes (of fixed size) times ``drift``. The later steps know
            that slice through the stream alone: through the images the slice's own step has of it."""
            R, by = g, None in g.up and drift()
            for _ in range(len(self.params) + 3):
                cot = pull(R)
                if S not in cot:
                    break
                sent = summed(cot[S], self._known(cot[S].deps, self._through(D, x0, own), own) | seen)
                if by and under(plus(g.up[None], by), sent.up.get(None)):
                    sent.up[None], sent.tops = plus(g.up[None], by), frozenset({"martingale"})
                    sent.noise = frozenset((draws, free) for draws, free in g.noise if not self.size(
                        set(g.axes) - free) and all(free_of(S, draw) for draw in draws))
                new = self.add(g, sent, f"reverse {why}")
                if R is not g and {o: [f.key() for f in p] for o, p in new.up.items()} == \
                        {o: [f.key() for f in p] for o, p in R.up.items()}:
                    break
                R = new
            else:
                raise Undecided(f"{why}: the reverse pass does not close (a gain above one along the scan)")
            out = [(x0, sent)] if S in cot else []                  # x0 is the stream before the first slice
            for X in inputs & cot.keys():
                P = self.slices.get(X.leaf)
                out.append((P, self._spread(cot[X], P.axes)) if P else (X, summed(cot[X], raw(cot[X].deps))))
            return out

        parents = {self.slices.get(X.leaf, X) for X in inputs}      # what the sum of slices is made from
        layers = self._record(self._layers(D, x0, axis, why), (x0, *parents), f"layers {why}", back)
        return self.add(x0, layers, why)

    def _closure(self, step, x0, axis, names, deps, why):
        """Per term of a scan's hypothesis, the forms of x0 plus the sum of the step's slices on a stream of the
        hypothesis's own unknowns: upper rules only, the rest at the exponents known.

        At a point the stream has every term. A form of higher degree in the changes (a product of two changes of
        the stream) is read, as it is made, under the premise "bounded": every such factor beyond the first of the
        form's own term at the bound on the init part, so that no form is above degree one.

        The finder's stream is the init term alone: what is left is each slice's own change to first order, which
        no change of the stream carries, so no term of the hypothesis is held at itself."""
        E = Env(self.dims, {v: x for v, x in self.at.items() if v not in names.values()})

        def straight(o, f):
            slopes = {name: f.t.get(name, 0) for term, name in names.items() if term is not None}
            if None in (o, x0.up.get(None)) or sum(slopes.values()) <= 1:
                return f
            self.premises.add(("bounded", why))
            keep = min(slopes.get(names.get(o), 0), 1)              # a term the stream does not carry keeps none
            flat = f - sum((var(name) * a for name, a in slopes.items()), Form(0))
            return flat + (var(names[o]) * keep if keep else Form(0)) + var(names[None]) * (sum(slopes.values()) - keep)

        if self.at:
            E.straight, E.where = straight, self.at
        else:                                                       # the finder names long maxima, as ever
            E.recording, E.wholes = True, dict(self.wholes)
        S = V(x0.axes, {o: (var(name),) for o, name in names.items() if self.at or o is None}, deps=deps)
        layers = E._layers(E._step(step, S, axis), x0, axis, "closure")
        self.wholes.update(E.wholes)
        return {o: join(x0.up.get(o), layers.up.get(o)) for o in names}

    def _spread(self, X, axes):
        """A slice's cotangent as the whole parameter's: every slice has its bounds; a zone and signs of its own."""
        return V(tuple(axes), dict(X.up), X.lo, X.cap, X.floor, rests=X.rests, deps=raw(X.deps),
                 marks=frozenset({OWN} if X.marks else ()))

    def forward(self, model):
        self.recording = True
        loss = model(self)
        self.recording, self.forward_tape = False, self.tape[:]
        return loss

    def back(self, top, seed, tape=None):
        """Every tensor's cotangent below ``top``, from the cotangent ``seed`` there, through the records of ``tape``
        (the forward pass's unless given)."""
        sent, cot = {top: [seed]}, {}
        for out, _, back in reversed(self.forward_tape if tape is None else tape):
            if out in sent:
                cot[out] = self.gather(sent.pop(out))
                for inp, g in back(cot[out]):
                    sent.setdefault(inp, []).append(g)
        return cot | {X: self.gather(parts) for X, parts in sent.items()}

    def gather(self, parts):
        """The sum of what a tensor's uses send back, the largest init part first: its noise then stands against
        every smaller part, whatever the order of the uses (the sum's bounds and sources know no order)."""
        size = lambda g: max((f.c for f in g.up.get(None) or ()), default=float("-inf"))
        total, *rest = sorted(parts, key=size, reverse=True)
        for g in rest:
            total = self.add(total, g, "grad")
        return total

    def grad(self, loss):
        """Every parameter's cotangent by name (every tensor's is kept in ``cot``)."""
        self.cot = self.back(loss, self.one())
        lost = [name for name, p in self.params.items() if p not in self.cot]
        if lost:
            raise Undecided(f"no path to the loss from {lost}")
        return {name: self.cot[p] for name, p in self.params.items()}

    def total(self, X):
        """The whole tensor (init part and every change) as one term: what an optimizer is handed at any step. At
        the first step that is the init part."""
        if self.first:
            return self.init(X) if None in X.up else V(X.axes, {})
        return V(X.axes, {None: self.join(*X.up.values())}, cap=X.cap, floor=X.floor, deps=X.deps, run=X.run)

    def init(self, X):
        """The tensor's init part alone: the first step's value."""
        return V(X.axes, {None: X.up[None]}, X.lo, X.cap, X.floor, X.tag, X.base, X.src, X.deps, X.rests, marks=X.marks,
                 noise=X.noise, made=X.made, parts=X.parts, centred=X.centred, run=X.run)

    def cut(self, p, Y, loss):
        """Whether every forward path from p to the loss passes through Y."""
        parents, seen, stack = {out: ins for out, ins, _ in self.forward_tape}, set(), [loss]
        while stack:
            t = stack.pop()
            if t is not Y and t not in seen:
                seen.add(t)
                stack.extend(parents.get(t, ()))
        return p not in seen
