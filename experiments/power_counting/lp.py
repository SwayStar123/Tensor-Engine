"""Exact linear programs over affine forms (rational simplex, Bland's rule): the finder's tool, never the checker's."""
from fractions import Fraction as Q


class Form:
    """Affine form over exponent unknowns: c + sum t[v] * v."""

    def __init__(self, c=0, t=None):
        self.c, self.t = Q(c), {v: Q(a) for v, a in (t or {}).items() if a}

    def __add__(self, o):
        o = o if isinstance(o, Form) else Form(o)
        return Form(self.c + o.c, {v: self.t.get(v, 0) + o.t.get(v, 0) for v in {*self.t, *o.t}})

    def __mul__(self, k):
        return Form(self.c * Q(k), {v: a * Q(k) for v, a in self.t.items()})

    def __sub__(self, o):
        return self + (o if isinstance(o, Form) else Form(o)) * -1

    def key(self):
        return self.c, tuple(sorted(self.t.items()))

    def at(self, point):
        return self.c + sum(a * point[v] for v, a in self.t.items())

    def __repr__(self):
        return " ".join([str(self.c)] * bool(self.c or not self.t) + [f"{a:+}*{v}" for v, a in sorted(self.t.items())])


def var(name):
    return Form(0, {name: 1})


def reduce(f, solved):
    """``f`` with every solved variable replaced."""
    if solved.keys().isdisjoint(f.t):
        return f
    c, t = f.c, {}
    for v, a in f.t.items():
        e = solved.get(v)
        if e is None:
            t[v] = t.get(v, 0) + a
        else:
            c += a * e.c
            for u, b in e.t.items():
                t[u] = t.get(u, 0) + a * b
    return Form(c, t)


def eliminate(solved, d):
    """``solved`` extended by d == 0, for a reduced form d with a variable in it."""
    v, a = max(d.t.items())
    new = {v: (d - var(v) * a) * (-1 / a)}
    return {**{u: reduce(e, new) for u, e in solved.items()}, **new}


def _pivot(rows, basis, nonb, r, s):
    """Solve row r for nonbasic column s and substitute it everywhere."""
    row = rows[r]
    a = row[s + 1]
    new = [-x / a for x in row]
    new[s + 1] = 1 / a
    for i, other in enumerate(rows):
        if i != r and other[s + 1]:
            k = other[s + 1]
            rows[i] = [x + k * y for x, y in zip(other, new)]
            rows[i][s + 1] = k * new[s + 1]
    rows[r] = new
    basis[r], nonb[s] = nonb[s], basis[r]


def _simplex(rows, basis, nonb, obj):
    """Maximise objective row ``obj`` over the dictionary; False when unbounded."""
    m = len(basis)
    while True:
        enter = [s for s in range(len(nonb)) if rows[obj][s + 1] > 0]
        if not enter:
            return True
        s = min(enter, key=lambda j: nonb[j])
        leave = [(rows[r][0] / -rows[r][s + 1], basis[r], r) for r in range(m) if rows[r][s + 1] < 0]
        if not leave:
            return False
        _pivot(rows, basis, nonb, min(leave)[2], s)


def maximize(objective, rows):
    """max objective s.t. every row <= 0: (value, point), None if infeasible, "unbounded"."""
    names = sorted({v for f in (objective, *rows) for v in f.t})
    cons = list({f.key(): f for f in rows if f.t or f.c > 0}.values())
    n, m = 2 * len(names), len(cons)
    line = lambda f, sign: [sign * f.c] + [sign * s * f.t.get(v, 0) for v in names for s in (1, -1)]
    table = [line(f, -1) for f in cons] + [line(objective, 1)]        # slack_i = -c - a.x ; objective = c + a.x
    basis, nonb = list(range(n, n + m)), list(range(n))
    if m and min(row[0] for row in table[:m]) < 0:                     # phase one: an artificial column
        for row in table[:m]:
            row.append(Q(1))
        table[m].append(Q(0))
        table.append([Q(0)] * (n + 1) + [Q(-1)])
        nonb.append(n + m)
        _pivot(table, basis, nonb, min(range(m), key=lambda r: table[r][0]), n)
        _simplex(table, basis, nonb, m + 1)
        if table[m + 1][0] < 0:
            return None
        if n + m in basis:
            r = basis.index(n + m)
            _pivot(table, basis, nonb, r, next(s for s in range(n + 1) if table[r][s + 1]))
        s = nonb.index(n + m)
        table = [row[:s + 1] + row[s + 2:] for row in table[:m + 1]]
        del nonb[s]
    if not _simplex(table, basis, nonb, m):
        return "unbounded"
    value = dict(zip(basis, (row[0] for row in table[:m])))
    return table[m][0], {v: value.get(2 * i, Q(0)) - value.get(2 * i + 1, Q(0)) for i, v in enumerate(names)}
