"""Scales of a training step as tropical polynomials: three upper bounds, four lower bounds, one evaluator."""
from dataclasses import dataclass
from fractions import Fraction as Q

from lp import Form, var

DERIVATIVE = {"abs": "odd", "odd": "abs", "pos": "pos"}


class Undecided(ValueError):
    """A rule needs a lower bound or an equality the exponents at hand do not give."""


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


class Sys:
    """Equations among exponents, kept solved: the balances inside an optimizer."""

    def __init__(self):
        self.piv, self.ties = {}, []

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
        self.ties.append((why, f, g))


@dataclass(eq=False)
class V:
    """A tensor's scale: an upper exponent for its init part (key None) and for its change by each parameter."""

    axes: tuple
    up: dict
    kap: dict                       # axis -> exponent of the support size along it
    lo: Form | None = None          # lower exponent of the init part, where one is proved
    tag: frozenset | None = None    # tensors whose signs multiply to the init part's sign pattern
    rests: frozenset = frozenset()  # the lower-bound rules ``lo`` rests on
    leaf: str | None = None
    deps: frozenset = frozenset()
    hp: str | None = None

    def __post_init__(self):
        if self.tag is None:
            self.tag = frozenset({self})


class Env:
    """One evaluator for three uses: unknown exponents (the finder), an optimizer's balances, and proofs at a point."""

    def __init__(self, dims, at=None, proving=False):
        self.dims, self.at, self.proving, self.sys = {a: Q(d) for a, d in dims.items()}, at or {}, proving, None
        self.tape, self.params, self.sites, self.first, self.used, self.sums, self.fixed = [], {}, [], {}, {}, [], []
        self.recording = False

    def val(self, name):
        return Form(self.at[name]) if name in self.at else var(name)

    def tensor(self, axes, form, **kw):
        return V(tuple(axes), {None: (form,)}, {a: self.dims[a] for a in axes}, lo=form, **kw)

    def param(self, name, axes):
        p = self.tensor(axes, self.val(f"init:{name}"), leaf=name, deps=frozenset({name}), rests=frozenset({"init"}))
        p.up[name] = (self.val(f"d:{name}"),)
        self.params[name] = p
        return p

    def data(self, axes=()):
        return self.tensor(axes, Form(0), rests=frozenset({"data"}))

    def one(self, axes=()):
        return self.tensor(axes, Form(0), tag=frozenset())

    def hp(self, name):
        return self.tensor((), self.val(name), tag=frozenset(), hp=name)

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

    def _guess(self, up):
        """Outside a proof a single upper monomial is read as attained (the finder's optimism, never the checker's)."""
        p = up.get(None)
        return (p[0] if p and len(p) == 1 else None), None, frozenset()

    def _need(self, lo, why):
        if lo is None:
            raise Undecided(f"{why}: no lower bound")
        return lo

    def _k(self, X, ax):
        return X.kap.get(ax, self.dims[ax])

    def _count(self, A, B, summed, oa, ob):
        """Exponent the sum over ``summed`` adds to (a term of A) x (a term of B), and the bound that gives it."""
        best, rule = sum((min(self._k(A, ax), self._k(B, ax)) for ax in summed), Q(0)), "hoelder"
        for X, Y, ox, oy in ((A, B, oa, ob), (B, A, ob, oa)):
            if X.leaf and ox is None and summed:                    # the init part of a raw Gaussian tensor
                J = [ax for ax in summed if ax in X.axes]
                fresh = oy is None and X.leaf not in Y.deps
                free = sum((self.dims[ax] for ax in X.axes if ax not in summed), Q(0))
                thin = Q(0) if fresh else max(Q(0), (sum((self.dims[ax] for ax in J), Q(0)) - free) / 2)
                c = sum((self._k(Y, ax) for ax in J), Q(0)) / 2 + thin
                c += sum((self._k(Y, ax) for ax in summed if ax not in X.axes), Q(0))
                if c <= best:
                    best, rule = c, "fresh" if fresh else "gordon"
        return best, rule

    def _lower(self, A, B, summed, c, rule):
        """Lower exponent, sign pattern and grounds of (init part of A) x (init part of B)."""
        signs, rests = A.tag ^ B.tag, A.rests | B.rests
        both = A.lo + B.lo if A.lo is not None and B.lo is not None else None
        if not summed:
            return both, signs, rests | {"product"}
        if not any(ax in summed for t in signs for ax in t.axes):   # every summand has one sign: Hoelder is attained
            hold = sum((min(self._k(A, ax), self._k(B, ax)) for ax in summed), Q(0))
            return (None if both is None else both + hold), signs, rests | {"same sign"}
        if rule == "fresh":                                         # second-moment identity of an independent draw
            return (None if both is None else both + c), None, rests | {"fresh"}
        for X, Y in ((A, B), (B, A)):
            side = frozenset(ax for ax in summed if ax in X.axes)
            free = sum((self.dims[ax] for ax in X.axes if ax not in summed), Q(0))
            if X.leaf and side not in self.used.get(X.leaf, ()) and free > 0 and both is not None:
                rest = sum((self._k(Y, ax) for ax in summed if ax not in X.axes), Q(0))   # fresh off its other uses
                return both + sum((self._k(Y, ax) for ax in side), Q(0)) / 2 + rest, None, rests | {"conditioned"}
        return None, None, frozenset()

    def _record(self, out, inputs, why, back):
        self.tape.append((out, inputs, back))
        if self.recording and len(out.up) > 1:
            self.sites.append((why, out, False))
        return out

    def mul(self, A, B, summed=(), why="mul"):
        """Product of two tensors, summed over ``summed``."""
        axes = tuple(dict.fromkeys(ax for ax in A.axes + B.axes if ax not in summed))
        up = {}
        for oa, pa in A.up.items():
            for ob, pb in B.up.items():
                c, rule = self._count(A, B, summed, oa, ob)
                for o in ({oa, ob} - {None}) or {None}:
                    up[o] = self.join(up.get(o), plus(pa, pb, c), why=why)
                if oa is None and ob is None:
                    low = self._lower(A, B, summed, c, rule) if self.proving else self._guess(up)
        out = V(axes, up, {ax: min(X.kap[ax] for X in (A, B) if ax in X.axes) for ax in axes},
                *(low if None in up else (None, None, frozenset())), deps=A.deps | B.deps)
        for X in (A, B):
            if X.leaf and summed:
                self.used.setdefault(X.leaf, set()).add(frozenset(ax for ax in summed if ax in X.axes))
            if X.leaf in self.params and self.recording:
                self.first.setdefault(X.leaf, out)
        rest = lambda g, X, Y: [ax for ax in dict.fromkeys(g.axes + X.axes) if ax not in Y.axes]
        return self._record(out, (A, B), why,
                            lambda g: [(A, self.mul(g, B, rest(g, B, A))), (B, self.mul(g, A, rest(g, A, B)))])

    def add(self, A, B, why="add"):
        """A sum keeps both terms' monomials; nothing is balanced here outside an optimizer."""
        axes = A.axes or B.axes
        up = {o: self.join(A.up.get(o), B.up.get(o), why=why) for o in {*A.up, *B.up}}
        low = self._guess(up)
        if self.proving and A.tag == B.tag:                         # one sign pattern: nothing cancels
            los = [X.lo for X in (A, B) if X.lo is not None]
            low = max(los, key=lambda f: f.c, default=None), A.tag, A.rests | B.rests | {"same sign"}
        elif self.proving:
            low = None, None, frozenset()
            for X, Y in ((A, B), (B, A)):
                if X.lo is not None and all(f.c < X.lo.c for f in Y.up.get(None) or ()):
                    low = X.lo, X.tag, X.rests | {"dominant"}       # strictly larger: the other cannot cancel it
        if A.hp or B.hp:
            self.sums.append((why, A, B))
        out = V(axes, up, {ax: max(X.kap.get(ax, Q(0)) for X in (A, B)) for ax in axes}, *low, deps=A.deps | B.deps)
        return self._record(out, (A, B), why, lambda g: [(A, g), (B, g)])

    def hom(self, X, k, kind="abs", why="hom"):
        """Pointwise |x|^k ("abs"), sign(x)|x|^k ("odd") or max(x, 0)^k ("pos")."""
        k, b = Q(k), X.up.get(None)
        low = lambda: self._need(X.lo, why)
        up = {} if b is None else {None: scale(b, k) if k >= 0 else (low() * k,)}
        for o, c in X.up.items():
            if o is not None and (b is None or k >= 1):
                up[o] = self.join(plus(scale(b, k - 1), c), scale(c, k), why=why)
            elif o is not None:                                     # k < 1: the base's lower bound sets the slope
                up[o] = join(tuple((f - low()) * Q(1, 2) if k == 0 else f + low() * (k - 1) for f in c))
        lo = Form(0) if k == 0 else None if X.lo is None else X.lo * k if k > 0 else single(b) * k
        out = V(X.axes, up, dict(X.kap) if k > 0 else {a: self.dims[a] for a in X.axes}, lo,
                X.tag if kind == "odd" else frozenset(), X.rests, deps=X.deps)
        return self._record(out, (X,), why, lambda g: [(X, self.mul(g, self.hom(X, k - 1, DERIVATIVE[kind], why)))])

    def own(self, X, why):
        """Declare that X is read at a scale of its own (order one): every term is at most that."""
        if self.recording:
            self.sites.append((why, X, True))
        return X

    def trans(self, X, kind="odd", why="trans"):
        """A bounded pointwise map with scale one: odd through zero ("odd": tanh) or positive ("pos": sigmoid)."""
        self.own(X, why)
        odd = kind == "odd"
        up = {o: p if odd or o is not None else (Form(0),) for o, p in X.up.items()}
        out = V(X.axes, up, {a: self.dims[a] for a in X.axes}, X.lo if odd else Form(0),
                X.tag if odd else frozenset(), X.rests, deps=X.deps)
        return self._record(out, (X,), why, lambda g: [(X, self.mul(g, self.trans(X, "pos", why)))])

    def sum(self, X, axes):
        return self.mul(X, self.one(axes), axes, "sum")

    def forward(self, model):
        self.recording = True
        loss = model(self)
        self.recording, self.forward_tape = False, self.tape[:]
        return loss

    def grad(self, loss, wrt):
        self.cot = {loss: self.one()}
        for out, _, back in reversed(self.tape[:]):
            if out in self.cot:
                for inp, g in back(self.cot[out]):
                    self.cot[inp] = self.add(self.cot[inp], g, "grad") if inp in self.cot else g
        return [self.cot[p] for p in wrt]

    def total(self, X):
        """The whole tensor (init part and every change) as one term: what an optimizer is handed."""
        up = {None: self.join(*X.up.values())}
        return V(X.axes, up, dict(X.kap), *(self._guess(up) if not self.proving else (None, None, frozenset())),
                 deps=X.deps)

    def init(self, X):
        """The tensor's init part alone: the first step's value."""
        return V(X.axes, {None: X.up[None]}, dict(X.kap), X.lo, X.tag, X.rests, deps=X.deps)

    def fix(self, name, X):
        """A carried optimizer state: its scale is its update rule's fixed point."""
        if self.sys is not None:
            self.sys.tie(var(name), single(X.up[None]), f"state {name}")
        self.fixed.append((name, X))

    def cut(self, p, Y, loss):
        """Whether every forward path from p to the loss passes through Y."""
        parents, seen, stack = {out: ins for out, ins, _ in self.forward_tape}, set(), [loss]
        while stack:
            t = stack.pop()
            if t is not Y and t not in seen:
                seen.add(t)
                stack.extend(parents.get(t, ()))
        return p not in seen
