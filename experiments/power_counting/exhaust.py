"""Bounds on small products and contractions of masked tensors, measured: python exhaust.py [family,factors ...].

A family (FAMILIES) is a few tensors with sign patterns and zones of their own. Run through the calculus and, the
same program, on real tensors (needs numpy): every product of up to ``factors`` of them and of their sums over one
axis, in every order, nested to the left or two by two; every contraction of two of them over one axis, as one
product and as the sum of a product, alone and on either side of each of the others; and, where the family says so,
the products with a sum of two among the factors.

The exponent fitted to a tensor's mean absolute entry lies between its lower and its upper exponent, to within
``MARGIN`` (a root mean square is at least the mean absolute entry); a tensor that is identically zero has no lower
exponent, and one that cannot be fitted fails (exit status 1). Every bound is judged at ``SIZES``: sums and
contractions are computed whole, a product is read on a sample of its entries.

Not seen: a root mean square carried by a vanishing share of entries (these tensors are dense), a term whose
constant keeps it small at these sizes, a bound the calculus does not find. A proof's lower bounds rest on where a
tensor is large (calculus.V.marks): this checks that logic, and the count of a contraction, against the tensors
themselves. Nothing measured here is read by the calculus."""
import itertools
import sys
from fractions import Fraction as Q

import numpy as np

from calculus import NEGATIVE, Env, Undecided, single
from measure import Real, T, fit

SIZES, DRAWS, EACH, MARGIN = (256, 512, 1024), 64, 4, 0.3   # draws at the largest size
DIMS = dict.fromkeys("ntdm", 1)


def flip(E, z):
    return E.hom(E.mul(z, E.one(tag=NEGATIVE)), 1, "pos")


def masks(E, names):
    """Over (n, t): the positive and negative parts of Gaussian matrices' images of the data."""
    out = {}
    for name in names:
        z = E.mul(E.param(name, ("n", "d"), trained=False), E.data(("t", "d")), ("d",))
        out |= {name: E.hom(z, 1, "pos"), "-" + name: flip(E, z)}
    return out


def images(E):
    """Over (n, d): images of columns masked by relu(q) and by relu(-q), their sum (large on a zone of its own), a
    sum of two masked alike, and the positive and negative parts of those."""
    M, N, q = (E.param(name, tuple(axes), trained=False) for name, axes in (("M", "nm"), ("N", "nm"), ("q", "d")))
    on, off = E.hom(q, 1, "pos"), flip(E, q)
    image = lambda P, mask: E.mul(P, E.mul(E.data(("m", "d")), mask), ("m",))
    whole = {"a": image(M, on), "e": E.add(image(M, on), image(N, off)), "s": E.add(image(M, on), image(N, on))}
    out = {"on": on, "off": off, "e": whole["e"]}
    for name, X in whole.items():
        out |= {name + "+": E.hom(X, 1, "pos"), name + "-": flip(E, X)}
    return out


FAMILIES = {                            # the tensors, the parameters drawn, whether sums of two are factors too
    "masks": (lambda E: masks(E, "W"), "W", True), "masks2": (lambda E: masks(E, "WV"), "WV", True),
    "images": (images, "MNq", False),
}
DEFAULT = ("masks,4", "masks2,3", "images,3")


def build(E, expr, memo):
    """A tensor's name, ("sum", a, axis), ("dot", a, b, axis), ("add", a, b) or ("mul", a, b) in the interface ``E``;
    ``memo`` keeps the sums over an axis and the contractions."""
    if expr in memo:
        return memo[expr]
    kind, first, *rest = expr
    A = build(E, first, memo)
    if kind == "sum":
        memo[expr] = E.sum(A, tuple(rest))
    elif kind == "dot":
        memo[expr] = E.mul(A, build(E, rest[0], memo), tuple(rest[1:]))
    else:
        return (E.add if kind == "add" else E.mul)(A, build(E, rest[0], memo))
    return memo[expr]


def products(plain, dots, twos, count):
    """Left-nested products of up to ``count`` plain terms and a product of two products of two; each contraction,
    alone and on either side of each term; each sum of two plain terms, alone, in each place of a product with up
    to two plain terms, and times each such sum."""
    for k in range(2, count + 1):
        for first, *rest in itertools.product(plain, repeat=k):
            for factor in rest:
                first = ("mul", first, factor)
            yield first
    for a, b, c, d in itertools.product(plain, repeat=4) if count >= 4 else ():
        yield ("mul", ("mul", a, b), ("mul", c, d))
    for dot in dots:
        yield dot
        for term in plain + dots:
            yield from (("mul", dot, term), ("mul", term, dot))
    for s in twos:
        yield s
        for a in plain:
            yield from (("mul", s, a), ("mul", a, s))
            for b in plain:
                yield from (("mul", ("mul", s, a), b), ("mul", ("mul", a, s), b), ("mul", ("mul", a, b), s))
    for s, r in itertools.product(twos, repeat=2):
        yield ("mul", s, r)


def measured(atoms, state, kept, exprs):
    """Per expression and size, the mean absolute entry over a sample: ``kept``, the sums and contractions, are
    computed whole in each draw and read at ``EACH * n`` random entries (as many, over the draws, at every size); a
    product is taken on those."""
    mean = np.zeros((len(exprs), len(SIZES)))
    for i, n in enumerate(SIZES):
        read = {}
        for seed in range(DRAWS * SIZES[-1] // n):
            R = Real(DIMS, state, n, seed, seed, {})
            memo = atoms(R)
            for term in kept:
                build(R, term, memo)
                R.tape.clear()
            at = dict(zip(DIMS, R.rng.integers(n, size=(len(DIMS), EACH * n))))
            for expr, X in memo.items():
                read.setdefault(expr, []).append(X.x[tuple(at[ax] for ax in X.axes)])
        line = {expr: T(("n",), np.concatenate(parts)) for expr, parts in read.items()}
        R = Real(DIMS, state, DRAWS * SIZES[-1] * EACH, 0, 0, {})   # its one axis: the sample
        for j, expr in enumerate(exprs):
            mean[j, i] = np.abs(build(R, expr, line).x).mean()
            R.tape.clear()
    return mean


def false(lo, up, mean):
    """The exponent fitted to the mean absolute entry, and whether it contradicts the lower and the upper bound: a
    tensor that is zero has no lower bound, and one that cannot be fitted and is not zero has neither."""
    slope = fit(SIZES, mean)
    if slope is None:
        return slope, lo is not None, bool(mean.any())
    return slope, lo is not None and slope < lo - MARGIN, slope > up + MARGIN


def show(expr):
    if isinstance(expr, str):
        return expr
    if expr[0] in ("sum", "dot"):
        return f"sum_{expr[-1]}({' * '.join(map(show, expr[1:-1]))})"
    return f"({show(expr[1])} {'+' if expr[0] == 'add' else '*'} {show(expr[2])})"


def exhaust(name, factors):
    """Print each false bound of a family's products; whether there is none."""
    atoms, params, added = FAMILIES[name]
    state = {f"init:{p}": Q(-1, 2) for p in params}
    E = Env(DIMS, state, proving=True)
    memo = atoms(E)
    names = list(memo)
    axes = lambda e: set(build(E, e, memo).axes)
    sums = [("sum", a, ax) for a in names if len(axes(a)) > 1 for ax in memo[a].axes]
    over = [(a, b, ax) for a, b in itertools.combinations_with_replacement(names, 2) for ax in memo[a].axes
            if ax in axes(b) and len(axes(a) | axes(b)) > 1]
    dots = [("dot", *pair) for pair in over] + [("sum", ("mul", a, b), ax) for a, b, ax in over]
    twos = [("add", a, b) for a, b in itertools.combinations(names + sums, 2)
            if added and (axes(a) >= axes(b) or axes(b) >= axes(a))]
    bounds, refused = {}, 0
    for expr in dict.fromkeys(products(names + sums, dots, twos, factors)):
        try:
            X = build(E, expr, memo)
            bounds[expr] = (None if X.lo is None else X.lo.c, single(X.up[None]).c)
        except Undecided:
            refused += 1
    wrong = 0
    for (expr, (lo, up)), mean in zip(bounds.items(), measured(atoms, state, sums + dots, list(bounds))):
        slope, *bad = false(lo, up, mean)
        if any(bad):
            wrong += 1
            print(f"   FALSE lower {lo} upper {up}, fitted {'none' if slope is None else f'{slope:.2f}'}: {show(expr)}")
    lower = sum(lo is not None for lo, _ in bounds.values())
    print(f"{name}, {factors} factors: {len(bounds)} tensors, {lower} with a lower bound, {refused} refused; "
          f"{wrong} false", flush=True)
    return not wrong


if __name__ == "__main__":
    specs = [spec.split(",") for spec in sys.argv[1:] or DEFAULT]
    sys.exit(not all([exhaust(name, int(factors)) for name, factors in specs]))
