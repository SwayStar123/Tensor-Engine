"""Brute-force oracle: the modelled engine outcome at every point of a rational grid of the box (corners, midpoints,
nominal), by an independent exact solve per point; dependence sets and inclusion-minimal supports from it."""
import itertools
from fractions import Fraction as F
import param


def grid_values(box, steps=2):
    """Per group: lo, hi, the points between at `steps` equal subdivisions, and the nominal 0."""
    return {g: sorted({lo + (hi - lo) * F(j, steps) for j in range(steps + 1)} | {F(0)})
            for g, (lo, hi) in box.bounds.items()}


def grid(prob, box, steps=2, cache=None):
    """{theta tuple (in box.names order): (mode, values)}."""
    vals = grid_values(box, steps)
    out = {} if cache is None else cache
    for pt in itertools.product(*(vals[g] for g in box.names)):
        if pt not in out:
            out[pt] = prob.engine(prob.rhs(box.shift(dict(zip(box.names, pt)))))
    return out


def moved(table, box, fields, nominal):
    """Per field: the difference sets (groups off nominal) of the grid points where the field or the mode moved."""
    bad = {f: set() for f in fields}
    for pt, (mode, vals) in table.items():
        diff = frozenset(g for g, t in zip(box.names, pt) if t)
        for f, form in fields.items():
            if mode != nominal[0] or param.field_value(form, vals) != param.field_value(form, nominal[1]):
                bad[f].add(diff)
    return bad


def invariant(bad, O):
    """Fields with no moved grid point inside the box of O (other groups nominal)."""
    O = frozenset(O)
    return {f for f, diffs in bad.items() if not any(d <= O for d in diffs)}


def minimal_supports(certified, names):
    """`certified(O)` -> set of fields. Per field: the inclusion-minimal R with the field certified on O = names - R."""
    subsets = [frozenset(c) for k in range(len(names) + 1) for c in itertools.combinations(names, k)]
    cert = {O: certified(O) for O in subsets}
    out = {}
    for f in set().union(*cert.values()) | set():
        ok = [frozenset(names) - O for O in subsets if f in cert[O]]
        out[f] = sorted((sorted(R) for R in ok if not any(S < R for S in ok)), key=lambda r: (len(r), r))
    return out, cert
