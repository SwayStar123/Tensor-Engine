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

DERIVATIVE = {"abs": "odd", "odd": "abs", "pos": "pos"}
ALL = object()                      # in place of a term's name: every term of the other factor at once
MANY = 2                            # monomials the finder keeps in a term before naming their maximum
DEEP = 2                            # rewritings by linearity nested at most this far
SIGNAL = object()                   # in place of a draw: a loss signal of any direction
PREMISES = {
    "data": "inputs and targets have bounded entries of order one",
    "delocalised": "no entry of the named tensors is larger than their root mean square by a power of the size",
    "overlap": "two factors with one sign are large on a common constant fraction of entries",
    "distinct": "along the named fixed-size axes the data has several slices, and no combination of them is small",
    "signal": "the loss signal at the named fixed-size cut is at its largest scale, in any direction",
    "steady": "the named positive tensors stay within constant factors of their init size, entry by entry",
}


class Undecided(ValueError):
    """A rule's condition cannot be decided from the exponents at hand."""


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
    half: frozenset = frozenset()   # marks: the init part is nonzero only on the positive side of each sign
                                    # pattern, and inside each zone (a tensor's own unknown support)
    noise: frozenset = frozenset()  # (draws, free): in each slice along the other axes, the init part's inner
                                    # product over ``free`` with any vector free of those draws is at most a level
                                    # times the vector's norm; the levels' RMS is at most the upper bound

    def __post_init__(self):
        self.tag = frozenset({self}) if self.tag is None else self.tag
        self.base, self.rests = self.base or self, self.rests if self.lo is not None else frozenset()
        self.spread, self.varies = self.spread or {}, self.varies or {}


NEGATIVE = frozenset({V((), {})})   # the sign pattern of a negative constant
ZONE = V((), {})                    # with a tensor, the mark of that tensor's own unknown support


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


def based(A, B, *quiet):
    """What a product or sum is still a pointwise function of: the common base, else the base of its one operand
    that is not quiet (by the first test that singles one out)."""
    if A.base is B.base:
        return A.base
    for test in quiet:
        loud = [X for X in (A, B) if not test(X)]
        if len(loud) == 1:
            return loud[0].base
    return None


def under(q, p, c=0):
    """Whether polynomial q plus c is at most polynomial p whatever the unknowns (None: absent, below everything)."""
    return q is None or (p is not None and all(any(not (f - g).t and (f - g).c >= c for f in p) for g in q))


def free_of(Y, draw):
    return not any(leaf == draw for leaf, *_ in Y.deps)


def led(*tensors):
    """Whether a tensor depends on a signal: then only bounds that hold for every direction at once apply."""
    return any(leaf is SIGNAL for X in tensors for leaf, *_ in X.deps)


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
        return all(met == rest and self.size(set(vectors.axes) - self.draws[draw]) < self.size(rest)
                   for leaf, met, vectors in Y.deps if leaf == draw)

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

    def _lower(self, A, B, summed, image):
        """Lower exponent of (init part of A) x (init part of B) and what it rests on, where a rule gives one."""
        if A.lo is None or B.lo is None:
            return {}
        both, rests, meet = A.lo + B.lo, A.rests | B.rests, any(ax in B.axes for ax in A.axes)
        if meet and not (A.half <= B.half or B.half <= A.half):
            return {}                                               # the factors may be nonzero on different entries
        if image and (image[2] or not led(A, B)):                   # a Gaussian image keeps its operands' spread
            keeps = merge(*({ax: g for ax, g in X.spread.items() if ax not in summed} for X in (A, B)))
            kind = "spread" if image[2] else "varies"               # rows left: every combination; none: Gaussian
            return {"lo": both + self.size(summed) / 2, "rests": rests | image[1], kind: keeps}
        over = self._mixed(A, B, summed)
        if over:                                                    # no combination along one spread axis is smaller
            return {"lo": both, "rests": rests.union({"spread"}, *(X.spread[summed[0]] for X in over))}
        if any(ax in summed for t in A.tag ^ B.tag for ax in t.axes):
            return {}                                               # summands of both signs can cancel
        if not meet or plain(A) or plain(B):
            how = set()                                             # no entry meets another: mean sizes multiply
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
                "spread": merge(*({ax: g for ax, g in X.spread.items()
                                   if ax not in Y.axes or all(a in X.spread for a in Y.axes)} for X, Y in pairs)),
                "varies": merge(*(X.varies for X, Y in pairs if not Y.axes))}

    def _sums(self, X, why):
        """Each way X is a sum of two tensors: written as one, or as a product with one."""
        if X.parts:
            yield X.parts
        for P, Z in (X.made[:2], X.made[1::-1]) if X.made else ():
            if P.parts:
                yield [self.mul(T, Z, X.made[2], why) for T in P.parts]

    def _ways(self, X, Y, why, summed):
        """The product of X and Y summed over ``summed`` (None: their sum), written other ways by linearity in X."""
        for U, V in self._sums(X, why):
            if summed is not None:
                yield self.add(self.mul(U, Y, summed, why), self.mul(V, Y, summed, why), why)   # (U + V) Y = U Y + V Y
            for P, Q in ((U, V), (V, U)) if summed is None else ():
                if set(P.axes) <= set(Y.axes) or set(Y.axes) <= set(P.axes):
                    yield self.add(self.add(Y, P, why), Q, why)     # (P + Q) + Y = (Y + P) + Q
        for P, Q in (X.made[:2], X.made[1::-1]) if X.made and summed else ():
            inside = [ax for ax in summed if ax not in P.axes]      # (P Q) Y = P (Q Y), where Y meets Q alone along
            if inside and not any(ax in Y.axes for ax in X.made[2]):    # some axis and names none summed in P Q
                outside = (*X.made[2], *(ax for ax in summed if ax in P.axes))
                yield self.mul(P, self.mul(Q, Y, inside, why), outside, why)

    def _linear(self, A, B, why, p, summed=None):
        """Where no rule bounds a product (``summed`` None: a sum) from below as it is written, the same tensor
        written other ways by linearity: (the largest lower exponent among them with its grounds, the smallest
        upper bound among them and ``p``). The premises the attempts named stay only if one of them is used."""
        if self.depth == DEEP or A.lo is None or B.lo is None:
            return {}, p
        held = self.recording, set(self.premises), len(self.balances)
        self.depth, self.recording = self.depth + 1, False
        ways = [Z for X, Y in ((A, B), (B, A)) for Z in self._ways(X, Y, why, summed) if None in Z.up]
        self.depth, self.recording = self.depth - 1, held[0]
        del self.balances[held[2]:]
        found = [Z for Z in ways if Z.lo is not None]
        least = min((p, *(Z.up[None] for Z in ways)), key=lambda q: single(q).c)   # p itself unless one is smaller
        if not found:
            if least is p:
                self.premises.intersection_update(held[1])
            return {}, least
        top = max(Z.lo.c for Z in found)
        rests = min(sorted(Z.rests) for Z in found if Z.lo.c == top)
        return {"lo": Form(top), "rests": frozenset({"linear", *rests})}, least

    def _record(self, out, inputs, why, back):
        if out.lo is not None and out.lo.c > single(out.up[None]).c:
            raise AssertionError(f"{why}: a lower bound above the upper bound")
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
        axes = tuple(dict.fromkeys(ax for ax in A.axes + B.axes if ax not in summed))
        shared, up = any(ax in B.axes for ax in axes if ax in A.axes), {}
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
        image = self._image(A, B, summed) if None in up else None
        low = self._lower(A, B, summed, image) if self.proving and None in up else {}
        mixed = self._mixed(A, B, summed)
        # a Gaussian part keeps its size under a factor that rescales every entry alike, or mixes its vectors with
        # spread slices, and that is free of the draw or knows it through few images of its rows
        keep = frozenset((draw, used, free, exact and free_of(Y, draw))
                         for X, Y in ((A, B), (B, A)) for draw, used, free, exact in X.src
                         if (plain(Y) if not summed else Y in mixed and summed[0] not in self.draws[draw])
                         and (free_of(Y, draw) or self._few(draw, used or frozenset(), Y)))
        src = image[0] if image else keep
        if self.proving and None in up and not (low or src):        # nothing is known of it as written
            low, up[None] = self._linear(A, B, why, up[None], summed)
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
                if not Y.axes or (clear and not summed):
                    noise.add((draws, left))                        # a scalar, or a factor free of the draws
                elif clear:                                         # (capped, or delocalised as the count above states)
                    noise.add((draws, left - set(Y.axes)))          # summed with one: the rows it does not share,
                    carried = set(X.axes) | set(summed)             # and its own noise, on the axes the product keeps
                    noise |= {(draws | more, other - carried) for more, other in Y.noise}
        gone = {t for t in A.half | B.half if any(ax in summed for X in t for ax in X.axes)}
        out = V(axes, up, **low, deps=deps, src=src, half=(A.half | B.half) - gone,
                noise=frozenset(entry for entry in noise if entry[1]), made=(A, B, tuple(summed)),
                const=frozenset(ax for ax in axes if all(ax in X.const or ax not in X.axes for X in (A, B))),
                cap=None if A.cap is None or B.cap is None else A.cap + B.cap + self.size(summed),
                floor=None if A.floor is None or B.floor is None else A.floor + B.floor + self.size(summed),
                tag=None if any(ax in summed for t in signs for ax in t.axes) else signs,
                base=None if summed else based(A, B, plain, still) or (apart[0].base if len(apart) == 1 else None))
        if any(ax not in summed for t in gone for X in t for ax in X.axes):
            out.half |= {frozenset({out, ZONE})}                    # zero where a whole summed slice is masked
        if self.recording and any(X.leaf in self.params for X in (A, B)):
            self.uses.append(out)
        rest = lambda g, X, Y: [ax for ax in dict.fromkeys(g.axes + X.axes) if ax not in Y.axes]
        return self._record(out, (A, B), why, lambda g: [(A, self.mul(g, B, rest(g, B, A), why)),
                                                         (B, self.mul(g, A, rest(g, A, B), why))])

    def add(self, A, B, why="add"):
        """A sum (the operand with fewer axes is repeated along the rest); nothing is balanced outside an optimizer."""
        big = A if len(A.axes) >= len(B.axes) else B
        if not {*A.axes, *B.axes} <= set(big.axes):
            raise ValueError(f"{why}: axes {A.axes} and {B.axes} do not fit")
        up = {o: self.join(A.up.get(o), B.up.get(o), why=why) for o in {*A.up, *B.up}}
        start = {"base": based(A, B, still), "half": A.half & B.half}   # what describes the init part
        sole = [X for X, Y in ((A, B), (B, A)) if None not in Y.up and len(X.axes) == len(big.axes)]
        nested = len(sole) == 1 or A.half <= B.half or B.half <= A.half
        if len(sole) == 1:                                          # nothing is added to the init part
            start = {key: getattr(sole[0], key) for key in ("lo", "tag", "rests", "src", "base", "half", "spread",
                                                            "varies")}
        elif self.proving and A.tag == B.tag:                       # one sign pattern: nothing cancels
            X = max((X for X in (A, B) if X.lo is not None), key=lambda X: (X.lo.c, sorted(X.rests)), default=None)
            start |= {"tag": A.tag} | ({"lo": X.lo, "rests": X.rests | {"same sign"}} if X else {})
        elif self.proving:
            found = []
            for X, Y in ((A, B), (B, A)):
                wavy = [g for ax, g in merge(X.varies, X.spread).items() if ax not in Y.axes or ax in Y.const]
                part = frozenset((draw, side, free, False) for draw, side, free, _ in X.src      # Gaussian parts Y
                                 if self._few(draw, side or frozenset(), Y))                    # cannot cancel
                if X.lo is not None and all(f.c < X.lo.c for f in Y.up.get(None) or ()):
                    found.append((X.lo, X.tag, X.rests | {"dominant"}, part))             # the other cannot cancel it
                elif X.lo is None or led(A, B):
                    continue
                elif part:
                    found.append((X.lo, None, X.rests | {"independent"}, part))           # E|a + g| >= E|g|
                elif Y.cap is not None and Y.cap.c <= X.lo.c and any(self.size(free) for _, _, free, _ in X.src):
                    found.append((X.lo, None, X.rests | {"tail"}, frozenset()))   # a Gaussian part on growing rows:
                                                                    # its excess over any bound of its size is as large
                elif wavy:
                    found.append((X.lo, None, X.rests.union({"varies"}, *wavy), frozenset()))   # nor can a constant
            best = [rule for rule in found if rule[0].c == max(other[0].c for other in found)]
            if best:                                                # every largest part's sources: no operand is first
                lo, tag, rests = min(best, key=lambda rule: sorted(rule[2]))[:3]
                start |= {"lo": lo, "tag": tag, "rests": rests, "src": frozenset().union(*(rule[3] for rule in best))}
            elif None in up:
                low, up[None] = self._linear(A, B, why, up[None])
                start |= low
        if A.hp or B.hp:
            key = ",".join(sorted(filter(None, (A.hp, B.hp))))
            self.balances.append((key, A.up.get(None), B.up.get(None)))
        noise = {(da | db, fa & fb) for da, fa in A.noise for db, fb in B.noise}     # both operands are noise
        for X, Y in ((A, B), (B, A)):                               # or the other has no init part; on the way back,
            q = Y.up.get(None)                                      # where exponents are known: or its norm is below
            noise |= {(draws, free) for draws, free in X.noise if q is None or not self.recording
                      and under(q, X.up.get(None), self.size(free) / 2)}
        out = V(big.axes, up, **start, deps=A.deps | B.deps, noise=frozenset(entry for entry in noise if entry[1]),
                parts=(A, B),
                cap=None if A.cap is None or B.cap is None else top(A.cap, B.cap),
                floor=None if A.tag or B.tag else top(A.floor, B.floor))
        if not nested:
            out.half |= {frozenset({out, ZONE})}                    # nonzero where either operand is: its own zone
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
        if self.at:
            return single(p)
        if X not in self.floors:                                    # the finder: the init part's largest term, and
            self.floors[X] = var(f"whole:{len(self.wholes)}")       # no term above it
            for part in ({None: p}, X.up):
                self.wholes[V(X.axes, dict(part))] = self.floors[X]
        return self.floors[X]

    def hom(self, X, k, kind="abs", why="hom"):
        """Pointwise |x|^k ("abs"), sign(x)|x|^k ("odd") or max(x, 0)^k ("pos")."""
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
        lo, half = None, frozenset() if k == 0 and kind == "abs" else X.half
        if kind == "pos" and X.tag:
            half |= {X.tag}                                         # zero where the sign pattern is negative
        halves = not X.tag or any(self.size(free) for _, _, free, _ in X.src)   # positive, or a Gaussian part on
        if self.proving and X.lo is not None and (kind != "pos" or halves):    # growing rows (part positive if flat)
            if k < 0:                                               # Jensen: the mean of x^k is at least (mean x)^k
                lo = single(X.up[None]) * k
            elif (k >= 1 and kind != "pos") or flat(X):             # Jensen again, or a constant fraction of entries
                lo = X.lo * k
        ends = (floor, cap) if k < 0 else (cap, floor)
        out = V(X.axes, up, lo, tag=X.tag if kind == "odd" else frozenset(), base=X.base, deps=X.deps, rests=rests,
                half=half, cap=Form(0) if k == 0 else ends[0] and ends[0] * k,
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

    def trans(self, X, kind="odd", why="trans"):
        """A bounded Lipschitz map read at order one: odd and increasing ("odd": tanh) or positive ("pos": sigmoid)."""
        return self._bounded(self.own(X, why), kind, why)

    def _bounded(self, X, kind, why):
        odd = kind == "odd"
        up, lo = dict(X.up) if odd else {**X.up, None: (Form(0),)}, None
        small = not self.proving or single(join(*X.up.values())).c <= 0     # X is at most of order one
        if self.proving:                                            # bounded: no term is larger than order one
            up = {o: (Form(min(single(p).c, 0)),) for o, p in up.items()}
        if self.proving and odd and flat(X):
            lo = Form(min(X.lo.c, 0))                               # a constant fraction of entries is that large
        elif self.proving and small and not odd:
            lo = Form(0)
        if self.proving and small and not odd and self.size(X.axes) and (X.cap is None or X.cap.c > 0):
            self.premises.add(("delocalised", why))                 # a floor needs every entry at most of order one
        out = V(X.axes, up, lo, cap=Form(0), floor=Form(0) if small and not odd else None, base=X.base, deps=X.deps,
                tag=X.tag if odd else frozenset(), half=X.half if odd else frozenset(), rests=X.rests)
        return self._record(out, (X,), why, lambda g: [(X, self.mul(g, self._bounded(X, "pos", why), why=why))])

    def sum(self, X, axes, why="sum"):
        return self.mul(X, self.one(axes), axes, why)

    def forward(self, model):
        self.recording = True
        loss = model(self)
        self.recording, self.forward_tape = False, self.tape[:]
        return loss

    def back(self, top, seed):
        """Every tensor's cotangent below ``top``, from the cotangent ``seed`` there."""
        sent, cot = {top: [seed]}, {}
        for out, _, back in reversed(self.forward_tape):
            if out in sent:
                cot[out] = self.gather(sent.pop(out))
                for inp, g in back(cot[out]):
                    sent.setdefault(inp, []).append(g)
        return cot | {X: self.gather(parts) for X, parts in sent.items()}

    def gather(self, parts):
        """The sum of what a tensor's uses send back, the largest init part first: a small part is then added to
        all it is small against, whatever the order of the uses."""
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
        return V(X.axes, {None: self.join(*X.up.values())}, cap=X.cap, floor=X.floor, deps=X.deps)

    def init(self, X):
        """The tensor's init part alone: the first step's value."""
        return V(X.axes, {None: X.up[None]}, X.lo, X.cap, X.floor, X.tag, X.base, X.src, X.deps, X.rests, half=X.half,
                 noise=X.noise, made=X.made, parts=X.parts)

    def cut(self, p, Y, loss):
        """Whether every forward path from p to the loss passes through Y."""
        parents, seen, stack = {out: ins for out, ins, _ in self.forward_tape}, set(), [loss]
        while stack:
            t = stack.pop()
            if t is not Y and t not in seen:
                seen.add(t)
                stack.extend(parents.get(t, ()))
        return p not in seen
