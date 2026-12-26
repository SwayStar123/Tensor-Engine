"""Affine forms, and exact linear programs over them (rational simplex, Bland's rule): the programs are the finder's
tool, never a checker's."""
import copy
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


class Program:
    """{x : every row <= 0}, the rows given by name, as a simplex dictionary at one of its vertices, kept from one
    objective to the next; ``empty``: if there is no such x, weights of the rows that add them up to one.

    A basic variable's row holds its nonzero entries by nonbasic variable (0: the constant). An unknown is the
    difference of two columns; a row's slack is minus the row. A variable held at zero (``held``) stays nonbasic."""

    def __init__(self, rows):
        names = sorted({v for f in rows.values() for v in f.t})
        self.column, self.rows, self.goal, self.held = {v: 2 * i + 1 for i, v in enumerate(names)}, {}, {}, set()
        cons = {f.key(): (name, f) for name, f in rows.items() if f.t or f.c > 0}
        self.slack = {key: 2 * len(names) + 1 + i for i, key in enumerate(cons)}
        self.names = {self.slack[key]: name for key, (name, _) in cons.items()}
        self.rows = {self.slack[key]: self._line(f * -1) for key, (_, f) in cons.items()}
        low, self.empty = min(self.rows, key=lambda r: (self.rows[r].get(0, 0), r), default=0), None
        if low and self.rows[low].get(0, 0) < 0:                    # phase one: an artificial column
            extra = 2 * len(names) + 1 + len(cons)
            for row in self.rows.values():
                row[extra] = Q(1)
            self.goal = {extra: Q(-1)}
            self._pivot(low, extra)
            self._simplex()
            if self.goal.get(0):
                self.empty = {name: a / -self.goal[0] for name, a in self.dual().items()}
            self._hold(extra)
            for row in self.rows.values():
                row.pop(extra, 0)

    def copy(self):
        new = copy.copy(self)
        new.rows, new.goal, new.held = {r: dict(row) for r, row in self.rows.items()}, dict(self.goal), set(self.held)
        return new

    def _line(self, f):
        """f over the nonbasic variables."""
        line = {0: f.c}
        for v, a in f.t.items():
            for j, x in ((self.column[v], a), (self.column[v] + 1, -a)):
                for k, y in self.rows.get(j, {j: 1}).items():
                    line[k] = line.get(k, 0) + x * y
        return {k: y for k, y in line.items() if y}

    def _pivot(self, r, s):
        """Solve basic r's row for nonbasic s and substitute it everywhere."""
        row = self.rows.pop(r)
        a = row.pop(s)
        new = {j: -x / a for j, x in row.items()}
        new[r] = 1 / a
        for other in (*self.rows.values(), self.goal):
            k = other.pop(s, 0)
            for j, y in new.items() if k else ():
                x = k * y + other[j] if j in other else k * y
                if x:
                    other[j] = x
                else:
                    del other[j]
        self.rows[s] = new

    def _simplex(self):
        """Maximise the goal row from this vertex: None, or a nonbasic variable that raises it without limit."""
        while True:
            enter = [j for j, x in self.goal.items() if j and x > 0 and j not in self.held]
            if not enter:
                return None
            s = min(enter)
            leave = [(row.get(0, 0) / -row[s], r) for r, row in self.rows.items() if row.get(s, 0) < 0]
            if not leave:
                return s
            self._pivot(min(leave)[1], s)

    def _hold(self, j):
        """Stay where variable j, zero at this vertex, is zero."""
        others = [k for k in self.rows.get(j, ()) if k and k not in self.held]
        if others:                                                  # basic at zero: a pivot that moves nothing
            self._pivot(j, min(others))
        if j not in self.rows:                                      # else zero wherever the held ones are
            self.held.add(j)

    def maximize(self, f):
        """The maximum of f, the dictionary left at a vertex where it is reached; or "unbounded", ``ray`` then a
        direction of the unknowns along which f grows, no row does and what is held stays zero."""
        self.ray = {v: a for v, a in f.t.items() if v not in self.column}      # unknowns no row holds
        if self.ray:
            return "unbounded"
        self.goal = self._line(f)
        s = self._simplex()
        if s is None:
            return self.goal.get(0, Q(0))
        move = lambda j: (j == s) + self.rows.get(j, {}).get(s, 0)
        self.ray = {v: move(j) - move(j + 1) for v, j in self.column.items()}
        return "unbounded"

    def reason(self):
        """The variables held at zero that the last maximum rests on: freeing any other would not raise it."""
        return {j for j, x in self.goal.items() if x > 0 and j in self.held}

    def dual(self):
        """The rows' weights in the last maximum: the objective is that maximum plus the weighted rows, identically,
        and only a row held at zero is weighted below zero."""
        return {self.names[j]: -x for j, x in self.goal.items() if j in self.names}

    def keep(self):
        """Stay where the last objective is at its maximum: a face."""
        self.held |= {j for j, x in self.goal.items() if j and x < 0}

    def fix(self, f):
        """Stay where the row f is zero, as it is at this vertex (a face): its slack, held at zero unless it is zero
        wherever the held ones are."""
        self._hold(self.slack[f.key()])
        return self.slack[f.key()]

    def point(self):
        value = lambda j: self.rows[j].get(0, Q(0)) if j in self.rows else Q(0)
        return {v: value(j) - value(j + 1) for v, j in self.column.items()}
