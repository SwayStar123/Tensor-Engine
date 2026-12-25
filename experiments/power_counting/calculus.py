"""Scales of a training step as exponents of the size: upper bounds at every step, lower bounds at init.

A tensor is its init part plus its change by each parameter. A term's upper exponent bounds its root-mean-square entry
(a tropical polynomial: the maximum of affine forms). The init part's lower exponent bounds its mean absolute entry;
where the two meet the scale is proved and the entries are flat (a constant fraction of them has that size).
"""
from dataclasses import dataclass
from fractions import Fraction as Q

from lp import Form, var

DERIVATIVE = {"abs": "odd", "odd": "abs", "pos": "pos"}
ALL = object()                      # in place of a term's name: every term of the other factor at once
PREMISES = {
    "data": "inputs and targets have bounded entries of order one",
    "delocalised": "no entry of the named tensors is larger than their root mean square by a power of the size",
    "overlap": "two factors with one sign are large on a common constant fraction of entries",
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
        out = Form(f.c)
        for v, a in f.t.items():
            out = out + (self.piv[v] * a if v in self.piv else Form(0, {v: a}))
        return out

    def tie(self, f, g, why):
        d = self.red(f - g)
        if not d.t:
            if d.c:
                raise Undecided(f"{why}: {f} and {g} cannot balance")
            return
        v, a = sorted(d.t.items())[-1]
        solved = var(v) - d * (1 / a)
        self.piv = {p: e + (solved - var(v)) * e.t.get(v, 0) for p, e in self.piv.items()}
        self.piv[v] = solved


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
    src: tuple | None = None        # (draw, side): the init part holds a Gaussian part fresh from that use of the draw
    deps: frozenset = frozenset()   # the (draw, side) uses the init part depends on; side None is the raw draw
    rests: frozenset = frozenset()  # the rules and premises ``lo`` rests on
    leaf: str | None = None
    hp: str | None = None

    def __post_init__(self):
        self.tag = frozenset({self}) if self.tag is None else self.tag
        self.base, self.rests = self.base or self, self.rests if self.lo is not None else frozenset()


def flat(X):
    """The init part's two exponents meet."""
    p = X.up.get(None)
    return X.lo is not None and p is not None and len(p) == 1 and p[0].key() == X.lo.key()


def plain(X):
    """A factor that rescales every entry alike: a scalar, or a tensor whose entrywise bounds meet."""
    return not X.axes or (X.cap is not None and X.floor is not None and X.cap.key() == X.floor.key())


def free_of(Y, draw):
    return not any(leaf == draw for leaf, _ in Y.deps)


class Env:
    """One evaluator for three uses: unknown exponents (the finder), an optimizer's balances, and proofs at a point."""

    def __init__(self, dims, at=None, proving=False):
        self.dims, self.at, self.proving, self.sys = {a: Q(d) for a, d in dims.items()}, at or {}, proving, None
        self.tape, self.params, self.sites, self.first, self.balances, self.premises = [], {}, [], {}, [], set()
        self.recording, self.wholes = False, {}

    def val(self, name):
        if self.proving and name not in self.at:
            raise Undecided(f"no exponent given for {name}")
        return Form(self.at[name]) if name in self.at else var(name)

    def size(self, axes):
        return sum((self.dims[ax] for ax in axes), Q(0))

    def param(self, name, axes):
        """A Gaussian draw and its accumulated change."""
        f = self.val(f"init:{name}")
        p = V(tuple(axes), {None: (f,), name: (self.val(f"d:{name}"),)}, f, leaf=name, src=(name, None),
              deps=frozenset({(name, None)}), rests=frozenset({"init"}))
        self.params[name] = p
        return p

    def data(self, axes=()):
        return V(tuple(axes), {None: (Form(0),)}, Form(0), cap=Form(0), rests=frozenset({"data"}))

    def one(self, axes=()):
        return V(tuple(axes), {None: (Form(0),)}, Form(0), cap=Form(0), floor=Form(0), tag=frozenset())

    def hp(self, name):
        f = self.val(name)
        return V((), {None: (f,)}, f, cap=f, floor=f, tag=frozenset(), hp=name)

    def join(self, *polys, why=""):
        """Maximum; inside an optimizer (``sys`` set) an undecided maximum is a balance of its terms."""
        p = join(*polys)
        if self.sys is None or p is None:
            return p
        p = join(tuple(self.sys.red(f) for f in p))
        while len(p) > 1:
            self.sys.tie(p[0], p[1], why)
            p = join(tuple(self.sys.red(f) for f in p))
        return p

    def _count(self, A, B, summed, oa, ob):
        """Exponent the sum over ``summed`` adds to (a term of A) x (a term of B), and the bound that gives it."""
        best, rule = self.size(summed), "cauchy-schwarz"
        for X, Y, ox, oy in ((A, B, oa, ob), (B, A, ob, oa)):
            side = [ax for ax in summed if ax in X.axes]
            if X.leaf and ox is None and side:                      # the init part of a Gaussian draw, as a matrix
                rest = [ax for ax in X.axes if ax not in summed]
                fresh = oy is None and free_of(Y, X.leaf)           # an independent operand: second moments add
                if fresh or not any(ax in Y.axes for ax in rest):   # any operand off its rows: the operator norm
                    thin = Q(0) if fresh else max(Q(0), (self.size(side) - self.size(rest)) / 2)
                    c = self.size(side) / 2 + thin + self.size(summed) - self.size(side)
                    if c <= best:
                        best, rule = c, "fresh" if fresh else "gordon"
        return best, rule

    def _lower(self, A, B, summed):
        """Lower exponent, grounds and Gaussian part of (init part of A) x (init part of B), where a rule gives one."""
        if A.lo is None or B.lo is None:
            return None
        both, rests = A.lo + B.lo, A.rests | B.rests
        for X, Y in ((A, B), (B, A)):
            side = frozenset(ax for ax in summed if ax in X.axes)
            if X.leaf and side and len(side) == len(summed):        # a Gaussian draw applied to an operand
                uses = [s for leaf, s in Y.deps if leaf == X.leaf]
                other = all(s is not None and not s & side for s in uses) and self.size(X.axes) > self.size(side)
                if not uses or other:                               # independent, or met only from the other side
                    return both + self.size(side) / 2, rests | {"conditioned" if uses else "fresh"}, (X.leaf, side)
        if any(ax in summed for t in A.tag ^ B.tag for ax in t.axes):
            return None                                             # summands of both signs can cancel
        apart = next((X for X, Y in ((A, B), (B, A)) if X.src and free_of(Y, X.src[0])), None)
        if not any(ax in B.axes for ax in A.axes) or plain(A) or plain(B):
            how = set()                                             # no entry meets another: mean sizes multiply
        elif A.base is B.base and flat(A.base):
            how = {"pointwise"}                                     # functions of one flat tensor
        else:
            how = {"independent" if apart else "overlap"}           # a Gaussian part independent of the other factor
        keep = next((X.src for X, Y in ((A, B), (B, A)) if not summed and plain(Y)), None)
        return both + self.size(summed), rests | how | ({"same sign"} if summed else set()), keep

    def _record(self, out, inputs, why, back):
        if out.lo is not None and out.lo.c > single(out.up[None]).c:
            raise AssertionError(f"{why}: a lower bound above the upper bound")
        self.tape.append((out, inputs, back))
        if self.recording and any(o is not None for o in out.up):
            self.sites.append((why, out, False))
        return out

    def whole(self, X):
        """Every term of X at once: one unknown, tied to the largest term, where the exponents leave that open."""
        p = join(*X.up.values())
        if len(p) > 1 and self.recording and not X.leaf:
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
            c, rule = self._count(X, Y, summed, o, oy)
            caps = [plus(r, (Z.cap,), c) for r, Z in ((p, Y), (q, X)) if Z.cap is not None]
            if shared and rule == "cauchy-schwarz" and not caps:
                self.premises.add(("delocalised", why))
            term = join(*caps) if shared and rule == "cauchy-schwarz" and caps else plus(p, q, c)
            if term is not None:
                up[o] = self.join(up.get(o), term, why=why)
        low = self._lower(A, B, summed) if self.proving and None in up else None
        signs = A.tag ^ B.tag
        apart = [Y for X, Y in ((A, B), (B, A)) if X.src and free_of(Y, X.src[0])]   # free of a Gaussian part
        deps = frozenset().union(*(
            (X.deps - {(X.leaf, None)}) | {(X.leaf, frozenset(ax for ax in summed if ax in X.axes))}
            if X.leaf and any(ax in X.axes for ax in summed) and (X.leaf, None) not in Y.deps else X.deps
            for X, Y in ((A, B), (B, A))))
        out = V(axes, up, low and low[0], deps=deps, rests=low[1] if low else frozenset(), src=low and low[2],
                cap=None if summed or A.cap is None or B.cap is None else A.cap + B.cap,
                floor=None if summed or A.floor is None or B.floor is None else A.floor + B.floor,
                tag=None if any(ax in summed for t in signs for ax in t.axes) else signs,
                base=None if summed else A.base if plain(B) else B.base if plain(A) or A.base is B.base else
                apart[0].base if len(apart) == 1 else None)
        for X in (A, B):
            if X.leaf in self.params and self.recording:
                self.first.setdefault(X.leaf, out)
        rest = lambda g, X, Y: [ax for ax in dict.fromkeys(g.axes + X.axes) if ax not in Y.axes]
        return self._record(out, (A, B), why, lambda g: [(A, self.mul(g, B, rest(g, B, A), why)),
                                                         (B, self.mul(g, A, rest(g, A, B), why))])

    def add(self, A, B, why="add"):
        """A sum (the operand with fewer axes is repeated along the rest); nothing is balanced outside an optimizer."""
        big = A if len(A.axes) >= len(B.axes) else B
        if not {*A.axes, *B.axes} <= set(big.axes):
            raise ValueError(f"{why}: axes {A.axes} and {B.axes} do not fit")
        up = {o: self.join(A.up.get(o), B.up.get(o), why=why) for o in {*A.up, *B.up}}
        lo, tag, rests, src = None, None, frozenset(), None
        if self.proving and A.tag == B.tag:                         # one sign pattern: nothing cancels
            X = max((X for X in (A, B) if X.lo is not None), key=lambda X: X.lo.c, default=None)
            lo, tag, rests = X and X.lo, A.tag, (X.rests | {"same sign"}) if X else rests
        elif self.proving:
            for X, Y in ((A, B), (B, A)):
                if X.lo is not None and all(f.c < X.lo.c for f in Y.up.get(None) or ()):
                    lo, tag, rests, src = X.lo, X.tag, X.rests | {"dominant"}, X.src   # the other cannot cancel it
                elif lo is None and X.lo is not None and X.src and free_of(Y, X.src[0]):
                    lo, rests = top(X.lo, Y.lo), X.rests | Y.rests | {"independent"}   # E|a + g| >= E|g| and |a|
                    src = X.src if lo is X.lo else None
        if A.hp or B.hp:
            self.balances.append((A.hp or B.hp, A.up.get(None), B.up.get(None)))
        out = V(big.axes, up, lo, tag=tag, rests=rests, src=src, deps=A.deps | B.deps,
                cap=None if A.cap is None or B.cap is None else top(A.cap, B.cap),
                floor=None if A.tag or B.tag else top(A.floor, B.floor),
                base=A.base if plain(B) else B.base if plain(A) or A.base is B.base else None)
        lack = lambda X: [ax for ax in big.axes if ax not in X.axes]
        return self._record(out, (A, B), why, lambda g: [(X, self.sum(g, lack(X), why) if lack(X) else g)
                                                         for X in (A, B)])

    def hom(self, X, k, kind="abs", why="hom"):
        """Pointwise |x|^k ("abs"), sign(x)|x|^k ("odd") or max(x, 0)^k ("pos")."""
        k = Q(k)
        if k < 0 and X.floor is None:
            raise Undecided(f"{why}: a negative power needs an entrywise floor")
        if k > 1 and X.axes and X.cap is None:
            self.premises.add(("delocalised", why))
        up = {}
        for o, c in X.up.items():
            if o is None:
                up[o] = (X.floor * k,) if k < 0 else scale(c, k)
            elif k >= 1:                                            # |a^k - b^k| <= k max(|a|, |b|)^(k-1) |a - b|
                up[o] = c if k == 1 else plus(scale(self.whole(X), k - 1), c)
            elif X.floor is not None:                               # the same with the floor in place of the max
                up[o] = plus(c, (X.floor * (k - 1),))
            else:                                                   # Hoelder continuity: ||a|^k - |b|^k| <= |a - b|^k
                up[o] = scale(c, k)
        lo = None
        if self.proving and X.lo is not None and (kind != "pos" or X.src or not X.tag):
            if k < 0:                                               # Jensen: the mean of x^k is at least (mean x)^k
                lo = single(X.up[None]) * k
            elif (k >= 1 and kind != "pos") or flat(X):             # Jensen again, or a constant fraction of entries
                lo = X.lo * k
        ends = (X.floor, X.cap) if k < 0 else (X.cap, X.floor)
        out = V(X.axes, up, lo, tag=X.tag if kind == "odd" else frozenset(), base=X.base, deps=X.deps, rests=X.rests,
                cap=Form(0) if k == 0 else ends[0] and ends[0] * k,
                floor=None if kind != "abs" else Form(0) if k == 0 else ends[1] and ends[1] * k)
        return self._record(out, (X,), why,
                            lambda g: [(X, self.mul(g, self.hom(X, k - 1, DERIVATIVE[kind], why), why=why))])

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
        if self.proving and single(join(*X.up.values())).c <= 0:    # most entries of X are at most of order one
            lo = Form(0) if not odd else X.lo if flat(X) else None
        out = V(X.axes, up, lo, cap=Form(0), tag=X.tag if odd else frozenset(), base=X.base, deps=X.deps,
                rests=X.rests)
        return self._record(out, (X,), why, lambda g: [(X, self.mul(g, self._bounded(X, "pos", why), why=why))])

    def sum(self, X, axes, why="sum"):
        return self.mul(X, self.one(axes), axes, why)

    def forward(self, model):
        self.recording = True
        loss = model(self)
        self.recording, self.forward_tape = False, self.tape[:]
        return loss

    def grad(self, loss):
        """Every parameter's cotangent by name (every tensor's is kept in ``cot``)."""
        self.cot = {loss: self.one()}
        for out, _, back in reversed(self.tape[:]):
            if out in self.cot:
                for inp, g in back(self.cot[out]):
                    self.cot[inp] = self.add(self.cot[inp], g, "grad") if inp in self.cot else g
        lost = [name for name, p in self.params.items() if p not in self.cot]
        if lost:
            raise Undecided(f"no path to the loss from {lost}")
        return {name: self.cot[p] for name, p in self.params.items()}

    def total(self, X):
        """The whole tensor (init part and every change) as one term: what an optimizer is handed at any step."""
        return V(X.axes, {None: self.join(*X.up.values())}, cap=X.cap, floor=X.floor, deps=X.deps)

    def init(self, X):
        """The tensor's init part alone: the first step's value."""
        return V(X.axes, {None: X.up[None]}, X.lo, X.cap, X.floor, X.tag, X.base, X.src, X.deps, X.rests)

    def cut(self, p, Y, loss):
        """Whether every forward path from p to the loss passes through Y."""
        parents, seen, stack = {out: ins for out, ins, _ in self.forward_tape}, set(), [loss]
        while stack:
            t = stack.pop()
            if t is not Y and t not in seen:
                seen.add(t)
                stack.extend(parents.get(t, ()))
        return p not in seen
