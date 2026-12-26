"""All the finder's search is trusted for, checked: a proof that a form stays at or below a value over a union of
faces (``gaps``), a point of the union (``inside``), a ray along which a form has no maximum there (``climbs``).

The set of (rows, groups, face): every row is <= 0, each group has an alternative at zero, the face's equations hold."""
from lp import Form, eliminate, reduce


class Unproved(Exception):
    """A proof with a step that does not check, or an answer its proof does not show."""


def need(ok):
    if not ok:
        raise Unproved


def inside(point, rows, groups):
    """Whether a point is in the set."""
    return all(r.at(point) <= 0 for r in rows.values()) and all(any(a.at(point) == 0 for a in alts.values())
                                                                 for alts in groups.values())


def climbs(f, point, ray, rows, groups):
    """Whether f has no maximum over the set: from a point of it along ``ray`` f grows, no row does, and each group
    keeps an alternative at zero."""
    slope = lambda g: sum(a * ray.get(v, 0) for v, a in g.t.items())
    stays = lambda alts: any(a.at(point) == 0 and not slope(a) for a in alts.values())
    return slope(f) > 0 and all(r.at(point) <= 0 and slope(r) <= 0 for r in rows.values()) and all(
        map(stays, groups.values()))


def ceiling(f, weights, rows, face):
    """The constant the weighted rows keep f at or below on a face: f is that constant plus them there, and a row is
    weighted below zero only if it is zero there. Infinite if they are not such."""
    if not weights.keys() <= rows.keys():
        return float("inf")
    parts = [(reduce(rows[key], face), a) for key, a in weights.items()]
    rest = reduce(f, face) - sum((r * a for r, a in parts), Form(0))
    return rest.c if not rest.t and all(a >= 0 or r.key() == (0, ()) for r, a in parts) else float("inf")


def gaps(f, v, proof, rows, groups, face):
    """What ``proof`` leaves open: f <= v on the set of (rows, groups, face) if it is on the set of each
    (groups, face) returned; ``Unproved`` if a step does not check.

    ("open",) shows nothing. ("bound", weights): their ``ceiling`` is at most v. ("drop", g, i, j, weights, rest):
    alternative i of group g stays at or below alternative j, a row, so that one is zero wherever it is, and
    ``rest`` is a proof without it. ("split", g, branches): an alternative of group g is zero. It is not one that
    is a constant other than zero on the face, nor one its branch ("cut", weights) keeps below zero; the branch of
    each other is a proof where it is zero, the group gone."""
    kind, *body = proof
    if kind == "open":
        return [(groups, face)]
    if kind == "bound":
        need(ceiling(f, body[0], rows, face) <= v)
        return []
    g = body[0]
    need(g in groups)
    alts = groups[g]
    if kind == "drop":
        i, j, weights, rest = body[1:]
        need(i != j and i in alts and j in alts)
        row = rows.get(alts[j].key())                               # rows are looked up by their own key
        need(row is not None and row.key() == alts[j].key() and ceiling(alts[i] - alts[j], weights, rows, face) <= 0)
        return gaps(f, v, rest, rows, {**groups, g: {k: a for k, a in alts.items() if k != i}}, face)
    todo, others = [], {k: x for k, x in groups.items() if k != g}
    for i, a in alts.items():
        d = reduce(a, face)
        if d.t or not d.c:
            need(i in body[1])
            if body[1][i][0] == "cut":
                need(ceiling(a, body[1][i][1], rows, face) < 0)
            else:
                todo += gaps(f, v, body[1][i], rows, others, eliminate(face, d) if d.t else face)
    return todo
