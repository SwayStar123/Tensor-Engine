"""Exact rational lexicographic LP kernel (own code, no engine import).

Rows are `form . x <= b` over free variables (form: {var: Fraction}); a basis is n rows (real or artificial unit rows
`x_v = beta`) with the inverse kept sparse. `primal` and `dual` are the active-set simplex over the ordered field of
lexicographic objective vectors (Bland's rule). A basis is lex-dual feasible when every real basis row's objective
vector Z_i = (Binv[t_k][i])_k is lex >= 0 and every artificial one's is 0: then, for ANY right-hand side,
every feasible x has (x_t)_t <=lex (Binv b_J)_t (lex weak duality), with equality at Binv b_J when that is feasible.
"""
from fractions import Fraction as F

INF = float("inf")
COUNT = {"lp": 0, "pivots": 0}


class Basis:
    __slots__ = ("n", "J", "binv", "art")

    def __init__(self, n):
        self.n = n
        self.J = [("art", v) for v in range(n)]      # row id per position
        self.binv = [{v: F(1)} for v in range(n)]    # binv[v][i]: x_v per unit of beta_i
        self.art = {v: F(0) for v in range(n)}       # artificial rhs by position

    def copy(self):
        c = Basis.__new__(Basis)
        c.n, c.J, c.binv, c.art = self.n, list(self.J), [dict(r) for r in self.binv], dict(self.art)
        return c

    def beta(self, b):
        return [self.art[i] if type(j) is tuple and j[0] == "art" else b[j] for i, j in enumerate(self.J)]

    def point(self, b):
        beta = self.beta(b)
        return [sum((c * beta[i] for i, c in row.items()), F(0)) for row in self.binv]

    def col(self, i):
        return {v: row[i] for v, row in enumerate(self.binv) if i in row}

    def roww(self, form):
        """form . Binv as {position: value}."""
        w = {}
        for v, c in form.items():
            for i, e in self.binv[v].items():
                t = w.get(i, 0) + c * e
                if t:
                    w[i] = t
                else:
                    w.pop(i, None)
        return w

    def pivot(self, i, rid, w):
        wi = w[i]
        for row in self.binv:
            c = row.get(i)
            if c:
                f = c / wi
                for j, wj in w.items():
                    if j != i:
                        t = row.get(j, 0) - f * wj
                        if t:
                            row[j] = t
                        else:
                            row.pop(j, None)
                row[i] = f
        self.J[i] = rid
        self.art.pop(i, None)
        COUNT["pivots"] += 1

    def z(self, i, order):
        return [self.binv[t].get(i, 0) for t in order]

    def is_art(self, i):
        j = self.J[i]
        return type(j) is tuple and j[0] == "art"


def lexsign(vec):
    for c in vec:
        if c:
            return 1 if c > 0 else -1
    return 0


def lexcmp(a, b):
    for x, y in zip(a, b):
        if x != y:
            return -1 if x < y else 1
    return 0


def dot(form, x):
    return sum((c * x[v] for v, c in form.items()), F(0))


def rid_key(r):
    return (0, r) if type(r) is int else (1,) + tuple(r)


def dual(basis, A, b, ids, order):
    """Dual simplex from a lex-dual-feasible basis. Returns ('optimal', x) or ('infeasible', farkas {rid: y})."""
    COUNT["lp"] += 1
    ids = sorted(ids, key=rid_key)
    while True:
        x = basis.point(b)
        inb = set(j for j in basis.J if not (type(j) is tuple and j[0] == "art"))
        r = next((r for r in ids if r not in inb and dot(A[r], x) > b[r]), None)
        if r is None:
            return "optimal", x
        w = basis.roww(A[r])
        arts = [i for i in w if basis.is_art(i)]
        if arts:
            i = min(arts)
        else:
            best, i = None, None
            for p, wp in w.items():
                if wp > 0:
                    ratio = [c / wp for c in basis.z(p, order)]
                    c = -1 if best is None else lexcmp(ratio, best)
                    if c < 0 or (c == 0 and rid_key(basis.J[p]) < rid_key(basis.J[i])):
                        best, i = ratio, p
            if i is None:
                y = {r: F(1)}
                for p, wp in w.items():
                    y[basis.J[p]] = y.get(basis.J[p], 0) - wp
                return "infeasible", y
        basis.pivot(i, r, w)


def primal(basis, A, b, ids, order):
    """Primal simplex from a feasible basis. Returns ('optimal', x) or ('unbounded', stage index)."""
    COUNT["lp"] += 1
    ids = sorted(ids, key=rid_key)
    while True:
        x = basis.point(b)
        leave, sgn = None, 0
        for i in range(basis.n):
            s = lexsign(basis.z(i, order))
            if basis.is_art(i):
                if s:
                    leave, sgn = i, s
                    break
            elif s < 0 and (leave is None or rid_key(basis.J[i]) < rid_key(basis.J[leave])):
                leave, sgn = i, -1
        if leave is None:
            return "optimal", x
        col = basis.col(leave)
        d = {v: (c if sgn > 0 else -c) for v, c in col.items()}
        inb = set(basis.J)
        best, enter = None, None
        for r in ids:
            if r in inb:
                continue
            ad = sum((c * d[v] for v, c in A[r].items() if v in d), F(0))
            if ad > 0:
                step = (b[r] - dot(A[r], x)) / ad
                if best is None or step < best:
                    best, enter = step, r
        if enter is None:
            gain = basis.z(leave, order)
            return "unbounded", next(k for k, c in enumerate(gain) if c)
        basis.pivot(leave, enter, basis.roww(A[enter]))


def cold(n, A, b, ids, order):
    """Lex max from scratch. Returns (status, values, x, basis); values carry INF from the first unbounded stage."""
    basis = Basis(n)
    st, x = dual(basis, A, b, ids, [])
    if st == "infeasible":
        return "infeasible", None, x, None
    k = len(order)
    while True:
        st, x = primal(basis, A, b, ids, order[:k])
        if st == "optimal":
            break
        k = x
    return "optimal", [x[t] for t in order[:k]] + [INF] * (len(order) - k), x, basis


def lex_dual_feasible(basis, order):
    return all((lexsign(basis.z(i, order)) == 0) if basis.is_art(i) else (lexsign(basis.z(i, order)) >= 0)
               for i in range(basis.n))


class Problem:
    """Common rows (the first `stab` are stability rows, the rest single-alternative desiderata), disjunctions of
    alternative rows, and the order (variable indices, pins already substituted)."""

    def __init__(self, n, rows, disj, order, stab=None, names=None, whys=None):
        self.n, self.order, self.names, self.whys = n, list(order), names, whys
        self.m = len(rows)
        self.stab = self.m if stab is None else stab
        self.A, self.b0 = {}, {}
        for r, (form, bound) in enumerate(rows):
            self.A[r], self.b0[r] = dict(form), F(bound)
        self.disj = []
        for d, alts in enumerate(disj):
            ids = []
            for k, (form, bound) in enumerate(alts):
                rid = ("d", d, k)
                self.A[rid], self.b0[rid] = dict(form), F(bound)
                ids.append(rid)
            self.disj.append(ids)
        self.common = list(range(self.m))
        self._root = {}

    def rhs(self, shift=None):
        if not shift:
            return self.b0
        b = dict(self.b0)
        for r, s in shift.items():
            b[r] += s
        return b

    def root_basis(self, ids_key, ids):
        """A lex-dual-feasible basis of the rows `ids` (nominal cold solve, cached): valid for every rhs."""
        if ids_key not in self._root:
            st, vals, x, basis = cold(self.n, self.A, self.b0, ids, self.order)
            self._root[ids_key] = basis if st == "optimal" and INF not in vals else None
        return self._root[ids_key]

    def holds(self, rid, x, b):
        return dot(self.A[rid], x) <= b[rid]

    def node(self, b, ids, warm):
        """Solve one node: (status, values, x, basis)."""
        if warm is not None:
            basis = warm.copy()
            st, x = dual(basis, self.A, b, ids, self.order)
            if st == "infeasible":
                return "infeasible", None, x, None
            return "optimal", [x[t] for t in self.order], x, basis
        return cold(self.n, self.A, b, ids, self.order)

    def union(self, b, base=None, record=None):
        """Exact lex max over the union (branch and bound, first unmet disjunction).
        Returns None (infeasible) or dict(vals, x, chosen, basis). `record` collects the visited nodes."""
        base = self.common if base is None else base
        key = "common" if base is self.common else tuple(base)
        root = self.root_basis(key, base)
        best = [None]

        def go(chosen, warm, bound):
            if best[0] is not None and bound is not None and lexcmp(bound, best[0]["vals"]) <= 0:
                return
            ids = list(base) + [self.disj[d][k] for d, k in chosen]
            st, vals, x, basis = self.node(b, ids, warm)
            if record is not None:
                record.append((tuple(chosen), st))
            if st == "infeasible":
                return
            if best[0] is not None and lexcmp(vals, best[0]["vals"]) <= 0:
                return
            done = {d for d, _ in chosen}
            # an unbounded stage is decided on true leaves only: the ray may leave the alternatives the point meets
            unmet = next((d for d in range(len(self.disj)) if d not in done
                          and (INF in vals or not any(self.holds(r, x, b) for r in self.disj[d]))), None)
            if unmet is None:
                best[0] = dict(vals=vals, x=x, chosen=tuple(chosen), basis=basis)
                return
            for k in range(len(self.disj[unmet])):
                go(chosen + [(unmet, k)], basis if INF not in vals else None, vals)

        go([], root, None)
        return best[0]

    def engine(self, b):
        """The modelled engine outcome: ('union', values) or, when the desiderata are infeasible or a stage is
        unbounded over the union, ('fallback', lex max over the stability rows alone)."""
        if self.root_basis("common", self.common) is None:
            st, vals, _, _ = cold(self.n, self.A, b, self.common, self.order)
            if st == "optimal" and INF in vals:
                return "rejected", None     # executed on the engine: an unbounded relaxation raises `Unbounded`
        res = self.union(b)
        if res is not None and INF not in res["vals"]:
            return "union", tuple(res["vals"])
        stab = list(range(self.stab))
        st, vals, x, basis = self.node(b, stab, self.root_basis(("stab",), stab))
        return ("fallback", tuple(vals)) if st == "optimal" else ("infeasible", None)
