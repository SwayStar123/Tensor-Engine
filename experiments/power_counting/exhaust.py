"""Bounds on every small product of masked tensors, measured: python exhaust.py [family,factors ...] (needs numpy).

A family (FAMILIES) is a few tensors with sign patterns and zones of their own, and their sums over one axis. Every
product of up to ``factors`` of them in every order, nested to the left or two by two, and, where the family says
so, with sums of two among the factors, runs through the calculus and, the same program, on real tensors: a tensor
that is identically zero has no lower exponent, a lower exponent does not exceed the exponent fitted to the mean
absolute entry, nor the one fitted to the root mean square the upper exponent, by more than ``MARGIN``. A bound that
fails is measured again at larger sizes before it is reported (exit status 1). A proof's lower bounds rest on where
a tensor is large (calculus.V.marks): this checks that logic against the tensors themselves, on small products
only. Nothing measured here is read by the calculus."""
import itertools
import sys
from fractions import Fraction as Q

import numpy as np

from calculus import NEGATIVE, Env, Undecided, single
from measure import Real, fit

SIZES, AGAIN, MARGIN = ((64, 128, 256), 4), ((256, 512, 1024), 16), 0.3     # sizes, and draws at the largest of them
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
    """A tensor's name, ("sum", e, axis), ("add", a, b) or ("mul", a, b) in the interface ``E``."""
    if expr in memo:
        return memo[expr]
    if expr[0] == "sum":
        memo[expr] = E.sum(build(E, expr[1], memo), (expr[2],))
        return memo[expr]
    a, b = build(E, expr[1], memo), build(E, expr[2], memo)
    return E.add(a, b) if expr[0] == "add" else E.mul(a, b)


def products(terms, sums, count):
    """Left-nested products of up to ``count`` terms, a product of two products of two, and each sum of two terms:
    alone, in each place of a product with up to two terms, and times each sum."""
    for k in range(2, count + 1):
        for first, *rest in itertools.product(terms, repeat=k):
            for factor in rest:
                first = ("mul", first, factor)
            yield first
    for a, b, c, d in itertools.product(terms, repeat=4) if count >= 4 else ():
        yield ("mul", ("mul", a, b), ("mul", c, d))
    for s in sums:
        yield s
        for a in terms:
            yield from (("mul", s, a), ("mul", a, s))
            for b in terms:
                yield from (("mul", ("mul", s, a), b), ("mul", ("mul", a, s), b), ("mul", ("mul", a, b), s))
    for s, r in itertools.product(sums, repeat=2):
        yield ("mul", s, r)


def fitted(atoms, state, exprs, sizes, draws):
    """Per expression, the exponents fitted to its mean absolute entry and to its root mean square over entries and
    draws (None where it is zero at a size): ``draws`` of them at the largest size, as many entries at each."""
    total = np.zeros((2, len(exprs), len(sizes)))
    for i, n in enumerate(sizes) if exprs else ():
        count = draws * sizes[-1] // n
        for seed in range(count):
            R = Real(DIMS, state, n, seed, seed, {})
            memo = atoms(R)
            for j, expr in enumerate(exprs):
                x = build(R, expr, memo).x
                total[:, j, i] += np.abs(x).mean() / count, np.square(x).mean() / count
                R.tape.clear()
    assert np.all(np.isfinite(total)), "a measured size is not finite"
    return [(fit(sizes, mean), fit(sizes, np.sqrt(square))) for mean, square in zip(*total)]


def false(bounds, fits):
    """Which of (lower, upper) the fitted exponents contradict."""
    (lo, up), (mean, rms) = bounds, fits
    return lo is not None and (mean is None or mean < lo - MARGIN), rms is not None and rms > up + MARGIN


def show(expr):
    if isinstance(expr, str):
        return expr
    if expr[0] == "sum":
        return f"sum_{expr[2]}({show(expr[1])})"
    return f"({show(expr[1])} {'+' if expr[0] == 'add' else '*'} {show(expr[2])})"


def exhaust(name, factors):
    """Print each false bound of a family's products; whether there is none."""
    atoms, params, added = FAMILIES[name]
    state = {f"init:{p}": Q(-1, 2) for p in params}
    E = Env(DIMS, state, proving=True)
    memo = atoms(E)
    terms = list(memo) + [("sum", a, ax) for a, X in memo.items() if len(X.axes) > 1 for ax in X.axes]
    nested = lambda a, b: set(build(E, a, memo).axes) >= set(build(E, b, memo).axes)
    sums = [("add", a, b) for a, b in itertools.combinations(terms, 2) if added and (nested(a, b) or nested(b, a))]
    bounds, refused = {}, 0
    for expr in dict.fromkeys(products(terms, sums, factors)):
        try:
            X = build(E, expr, memo)
            bounds[expr] = (None if X.lo is None else X.lo.c, single(X.up[None]).c)
        except Undecided:
            refused += 1
    exprs = list(bounds)
    doubt = [e for e, fits in zip(exprs, fitted(atoms, state, exprs, *SIZES)) if any(false(bounds[e], fits))]
    wrong = [(e, fits) for e, fits in zip(doubt, fitted(atoms, state, doubt, *AGAIN)) if any(false(bounds[e], fits))]
    number = lambda x: "zero" if x is None else f"{x:.2f}"
    for expr, (mean, rms) in wrong:
        print(f"   FALSE lower {bounds[expr][0]} upper {bounds[expr][1]}, measured {number(mean)} and {number(rms)}: "
              f"{show(expr)}")
    lower = sum(lo is not None for lo, _ in bounds.values())
    print(f"{name}, {factors} factors: {len(exprs)} tensors, {lower} with a lower bound, {refused} refused; "
          f"{len(doubt)} measured again, {len(wrong)} false", flush=True)
    return not wrong


if __name__ == "__main__":
    specs = [spec.split(",") for spec in sys.argv[1:] or DEFAULT]
    sys.exit(not all([exhaust(name, int(factors)) for name, factors in specs]))
