"""RHS boxes, polyhedral cells in parameter space, the exact cell certificate and the narrowing tests.

A box gives each group (a set of row ids of one `nlp.Problem`) an interval of a common shift theta_g added to its
rows' right-hand sides; nominal is theta = 0. A test maps (problem, box, O) to the set of fields it certifies invariant
when the groups in O range over their intervals and every other group stays nominal.
"""
import random
from fractions import Fraction as F
import nlp
from nlp import INF, COUNT, lexcmp, dot

COUNT.update(theta_lp=0, cells=0)


class Box:
    def __init__(self, groups, bounds):
        self.groups = {g: list(rows) for g, rows in groups.items()}
        self.bounds = {g: (F(lo), F(hi)) for g, (lo, hi) in bounds.items()}
        self.names = list(self.groups)

    def sub(self, O):
        return Box({g: self.groups[g] for g in self.names if g in O}, {g: self.bounds[g] for g in self.names if g in O})

    def shift(self, theta):
        s = {}
        for g, t in theta.items():
            if t:
                for r in self.groups[g]:
                    s[r] = s.get(r, 0) + t
        return s

    def corner(self, which):
        return {g: self.bounds[g][which] for g in self.names}

    def member(self):
        m = {}
        for g, rows in self.groups.items():
            for r in rows:
                m.setdefault(r, []).append(g)
        return m


def aff_eval(aff, theta):
    return aff[0] + sum(c * theta[g] for g, c in aff[1].items())


def aff_sub(a, b):
    co = dict(a[1])
    for g, c in b[1].items():
        co[g] = co.get(g, 0) - c
    return a[0] - b[0], {g: c for g, c in co.items() if c}


class Cell:
    """{theta in the box : coef . theta <= rhs for each cut, coef . theta = rhs for each equality}."""

    def __init__(self, box, cuts=(), eqs=()):
        self.box, self.cuts, self.eqs = box, list(cuts), list(eqs)

    def cut(self, aff, sign):
        """Add aff <= 0 (sign=+1) or aff >= 0 (sign=-1)."""
        return Cell(self.box, self.cuts + [({g: sign * c for g, c in aff[1].items()}, -sign * aff[0])], self.eqs)

    def face(self, aff):
        """Add aff = 0."""
        return Cell(self.box, self.cuts, self.eqs + [(dict(aff[1]), -aff[0])])

    def key(self):
        f = lambda items: tuple(sorted((tuple(sorted(co.items())), rhs) for co, rhs in items))
        return f(self.cuts), f(self.eqs)

    def _rows(self, slack=None):
        names = self.box.names
        idx = {g: i for i, g in enumerate(names)}
        s = {} if slack is None else {slack: F(1)}
        rows = []
        for g in names:
            lo, hi = self.box.bounds[g]
            rows.append(({idx[g]: F(1), **s}, hi))
            rows.append(({idx[g]: F(-1), **s}, -lo))
        for co, rhs in self.cuts:
            rows.append(({**{idx[g]: c for g, c in co.items()}, **s}, rhs))
        for co, rhs in self.eqs:
            rows.append(({idx[g]: c for g, c in co.items()}, rhs))
            rows.append(({idx[g]: -c for g, c in co.items()}, -rhs))
        return idx, rows

    def _lp(self, rows, n, target):
        COUNT["theta_lp"] += 1
        lp0 = COUNT["lp"], COUNT["pivots"]
        st, vals, x, _ = nlp.cold(n, dict(enumerate(r[0] for r in rows)), dict(enumerate(r[1] for r in rows)),
                                  list(range(len(rows))), [target])
        COUNT["lp"], COUNT["pivots"] = lp0
        return (None, None) if st == "infeasible" else (vals[0], x)

    def max(self, aff, point=False):
        """Exact maximum of an affine function over the cell (-INF if the cell is empty)."""
        ub = aff[0] + sum(c * self.box.bounds[g][1 if c > 0 else 0] for g, c in aff[1].items())
        if not point and (not (self.cuts or self.eqs) or not aff[1]):
            return ub
        idx, rows = self._rows()
        k = len(idx)
        rows.append(({k: F(1), **{idx[g]: -c for g, c in aff[1].items()}}, aff[0]))
        val, x = self._lp(rows, k + 1, k)
        if point:
            return None if val is None else {g: x[idx[g]] for g in idx}
        return -INF if val is None else val

    def min(self, aff):
        m = self.max((-aff[0], {g: -c for g, c in aff[1].items()}))
        return INF if m == -INF else -m

    def center(self, seed=0):
        """A generic point of the relative interior, or None if the cell is empty (`dim` gives its dimension)."""
        names = self.box.names
        if not names:
            self._dim = 0
            return {}
        k = len(names)
        rng = random.Random(seed * 7919 + 13)
        if not self.eqs:
            idx, rows = self._rows(slack=k)
            val, x = self._lp(rows + [({k: F(1)}, F(1))], k + 1, k)
            if val is None:
                self._dim = -1
                return None
            if val > 0:        # full-dimensional: max-slack centre plus a small jitter
                self._dim = k
                norm = max([F(1)] + [sum(abs(a) for a in co.values()) for co, _ in self.cuts])
                scale = val / (2 * norm)
                return {g: x[idx[g]] + scale * F(rng.randint(-997, 997), 1009) for g in names}
        # lower-dimensional: inequalities tight on the whole cell are implicit equalities; mix the points of largest
        # slack of the others with random vertices (inside the affine hull, positive slack on every other inequality)
        ineqs = [({g: F(1)}, self.box.bounds[g][1]) for g in names] + [({g: F(-1)}, -self.box.bounds[g][0]) for g in names]
        ineqs += self.cuts
        pts, normals = [], [co for co, _ in self.eqs]
        for co, rhs in ineqs:
            v = self.max((F(0), {g: -c for g, c in co.items()}), point=True)
            if v is None:
                self._dim = -1
                return None
            if sum(c * v[g] for g, c in co.items()) < rhs:
                pts.append(v)
            else:
                normals.append(co)
        from nlp import Basis
        rank, basis = 0, []
        for co in normals:      # exact rank by elimination
            vec = [F(co.get(g, 0)) for g in names]
            for piv, row in basis:
                if vec[piv]:
                    f = vec[piv] / row[piv]
                    vec = [a - f * c for a, c in zip(vec, row)]
            piv = next((i for i, a in enumerate(vec) if a), None)
            if piv is not None:
                basis.append((piv, vec))
        self._dim = k - len(basis)
        if not pts:
            return self.max((F(0), {}), point=True)
        wts = [F(rng.randint(500, 997)) for _ in pts]
        for _ in range(k + 1):
            pts.append(self.max((F(0), {g: F(rng.randint(-997, 997)) for g in names}), point=True))
            wts.append(F(rng.randint(1, 499)))
        total = sum(wts)
        return {g: sum(w * q[g] for w, q in zip(wts, pts)) / total for g in names}

    def dim(self):
        if not hasattr(self, "_dim"):
            self.center()
        return self._dim

    def contains(self, theta):
        val = lambda co: sum(c * theta[g] for g, c in co.items())
        return (all(self.box.bounds[g][0] <= theta[g] <= self.box.bounds[g][1] for g in self.box.names)
                and all(val(co) <= rhs for co, rhs in self.cuts) and all(val(co) == rhs for co, rhs in self.eqs))


class Split(Exception):
    def __init__(self, aff, why):
        self.aff, self.why = aff, why


class Uncertified(Exception):
    pass


class Affine:
    """x(theta) = Binv b_J(theta) of a basis: stage values and row slacks as affine functions of theta."""

    def __init__(self, prob, box, basis):
        self.prob, self.box = prob, box
        self.x0 = basis.point(prob.b0)
        pos = {j: i for i, j in enumerate(basis.J)}
        self.X = {}
        for g, rows in box.groups.items():
            col = {}
            for r in rows:
                if r in pos:
                    for v, c in basis.col(pos[r]).items():
                        col[v] = col.get(v, 0) + c
            self.X[g] = col
        self.member = box.member()

    def val(self, v):
        return self.x0[v], {g: X[v] for g, X in self.X.items() if X.get(v)}

    def row(self, rid):
        """form_r . x(theta) - b_r(theta)."""
        form = self.prob.A[rid]
        co = {}
        for g, X in self.X.items():
            c = sum((a * X[v] for v, a in form.items() if v in X), F(0)) - (1 if g in self.member.get(rid, ()) else 0)
            if c:
                co[g] = c
        return dot(form, self.x0) - self.prob.b0[rid], co


def lex_le(cell, u, w, k=0):
    """Whether u(theta) <=lex w(theta) on the cell: True; ('split', h) when a stage of u exceeds w's somewhere after
    equal earlier ones; ('face', h) when it holds wherever h < 0 but fails on the face h = 0 of the cell."""
    for j in range(k, len(u)):
        h = aff_sub(u[j], w[j])
        if not h[1] and h[0] == 0:
            continue
        M = cell.max(h)
        if M < 0:
            return True
        if M > 0:
            return "split", h
        if cell.min(h) == 0:
            continue
        return True if lex_le(cell.face(h), u, w, j + 1) is True else ("face", h)
    return True


def certify_cell(prob, box, cell, seed=0):
    """One exact certificate on a closed cell: {'mode': 'union', 'vals': affine stage values} (the union lex max at
    every theta of the cell), {'mode': 'fallback', ...} (no point of the union on the cell's interior side of its
    Farkas faces; values of the stability rows alone), or raises Split / Uncertified.

    Attainment: x(theta) of the winning node's basis at a generic interior point satisfies the node's rows on the cell
    (per-row exact maximum) and one alternative of every other disjunction on the whole cell.
    Bound: a branch-and-bound tree whose every node is pruned by lex weak duality of its own lex-dual-feasible basis
    (u_N(theta) <=lex w(theta) on the cell, decided exactly) or by a Farkas combination negative on the cell."""
    COUNT["cells"] += 1
    theta = cell.center(seed)
    b = prob.rhs(box.shift(theta))
    res = prob.union(b)
    if res is not None and INF in res["vals"]:
        raise Uncertified("unbounded stage")
    w = None
    if res is not None:
        ids = prob.common + [prob.disj[d][k] for d, k in res["chosen"]]
        P = Affine(prob, box, res["basis"])
        inb = set(res["basis"].J)
        for r in ids:
            if r not in inb:
                g = P.row(r)
                if cell.max(g) > 0:
                    raise Split(g, f"witness row {r}")
        done = {d for d, _ in res["chosen"]}
        for d in range(len(prob.disj)):
            if d in done:
                continue
            arms = sorted(prob.disj[d], key=lambda r: not prob.holds(r, res["x"], b))
            funs = [P.row(r) for r in arms]
            if not any(cell.max(g) <= 0 for g in funs):
                raise Split(funs[0], f"witness disjunction {d}")
        w = [P.val(t) for t in prob.order]
    member = box.member()

    def bound(chosen, warm):
        ids = prob.common + [prob.disj[d][k] for d, k in chosen]
        st, vals, x, basis = prob.node(b, ids, warm)
        if st == "infeasible":
            y = x
            comb = {}
            for r, c in y.items():
                assert c >= 0
                for v, a in prob.A[r].items():
                    comb[v] = comb.get(v, 0) + c * a
            assert not any(comb.values())
            f = (sum(c * prob.b0[r] for r, c in y.items()), {})
            for r, c in y.items():
                for g in member.get(r, ()):
                    f[1][g] = f[1].get(g, 0) + c
            M = cell.max(f)
            if M > 0:
                raise Split(f, "Farkas")
            if M == 0:
                faces.append(f)        # empty where f < 0; the face f = 0 is certified on its own
            return
        verdict = None
        if w is not None:
            PN = Affine(prob, box, basis)
            verdict = lex_le(cell, [PN.val(t) for t in prob.order], w)
            if verdict is True:
                return
            if verdict[0] == "face":
                faces.append(verdict[1])
                return
        done = {d for d, _ in chosen}
        unmet = next((d for d in range(len(prob.disj)) if d not in done
                      and not any(prob.holds(r, x, b) for r in prob.disj[d])), None)
        if unmet is None:
            raise Split(verdict[1], "bound")
        for k in range(len(prob.disj[unmet])):
            bound(chosen + [(unmet, k)], basis)

    faces = []
    bound([], prob.root_basis("common", prob.common))
    if w is not None:
        return dict(mode="union", vals=w, theta=theta, chosen=res["chosen"], faces=faces)
    stab = list(range(prob.stab))
    st, vals, x, basis = prob.node(b, stab, prob.root_basis(("stab",), stab))
    if st == "infeasible":
        raise Uncertified("stability rows infeasible")
    P = Affine(prob, box, basis)
    inb = set(basis.J)
    for r in stab:
        if r not in inb:
            g = P.row(r)
            if cell.max(g) > 0:
                raise Split(g, f"fallback witness row {r}")
    return dict(mode="fallback", vals=[P.val(t) for t in prob.order], theta=theta, faces=faces)


def decompose(prob, box, budget=200):
    """Split the box along the functions the cell certificate fails on. Returns (cells, open): certified
    (cell, certificate) pairs, each valid on its closed cell less the faces it names (certified as cells of their own),
    and the cells left uncertified (budget, degenerate centre, or unbounded)."""
    queue, done, opened, spent, seen = [(Cell(box), 0)], [], [], 0, set()
    while queue:
        cell, tries = queue.pop()
        if tries == 0:
            if cell.key() in seen:
                continue
            seen.add(cell.key())
        if cell.dim() < 0:
            continue
        if spent >= budget:
            opened.append(cell)
            continue
        spent += 1
        try:
            cert = certify_cell(prob, box, cell, seed=tries)
            done.append((cell, cert))
            queue.extend((cell.face(h), 0) for h in cert["faces"])
        except Uncertified:
            opened.append(cell)
        except Split as s:
            # a piece of lower dimension lies in the other piece: only pieces of the cell's own dimension are kept
            parts = [c for c in (cell.cut(s.aff, 1), cell.cut(s.aff, -1)) if c.dim() == cell.dim()]
            if len(parts) == 2:
                queue.extend((c, 0) for c in parts)
            elif tries < 3:
                queue.append((cell, tries + 1))
            else:
                opened.append(cell)
    return done, opened


# ----- fields ----------------------------------------------------------------------------------------

def lp_fields(prob):
    return {prob.names[t]: {k: F(1)} for k, t in enumerate(prob.order)}


def unit_fields(prob):
    """The unit-gauge Adam lr exponent mu[W] - sigma[W] of every parameter with both in the order (P305 verdict 14)."""
    pos = {prob.names[t]: k for k, t in enumerate(prob.order)}
    return {f"unit_lr[{n[3:-1]}]": {pos[n]: F(1), pos["sigma" + n[2:]]: F(-1)}
            for n in pos if n.startswith("mu[") and "sigma" + n[2:] in pos}


def field_value(form, vals):
    return sum(c * vals[k] for k, c in form.items())


def field_aff(form, vals):
    const, co = F(0), {}
    for k, c in form.items():
        const += c * vals[k][0]
        for g, e in vals[k][1].items():
            co[g] = co.get(g, 0) + c * e
    return const, {g: e for g, e in co.items() if e}


# ----- the tests: (prob, box, O, fields, nominal) -> set of certified-invariant field names ------------------

def test_corner(prob, box, O, fields, nominal, guard=True):
    """P166's corner test: equal lex prefixes at the tightest and loosest corners; with the fallback guard it refuses
    unless the desiderata are feasible at the tightest corner (then they are on the whole nested box)."""
    sub = box.sub(O)
    lo, hi = (prob.engine(prob.rhs(sub.shift(sub.corner(i)))) for i in (0, 1))
    if guard and (lo[0] != "union" or hi[0] != "union"):
        return set()
    if lo[1] is None or hi[1] is None:
        return set()
    k = next((j for j in range(len(prob.order)) if lo[1][j] != hi[1][j]), len(prob.order))
    return {f for f, form in fields.items() if max(form) < k and field_value(form, lo[1]) == field_value(form, nominal)}


def cells_fields(done, opened, fields, nominal):
    if opened:
        return set()
    out = set()
    for f, form in fields.items():
        nom = field_value(form, nominal)
        if all(c["mode"] == "union" and cell.max(a) == nom and cell.min(a) == nom
               for cell, c in done for a in [field_aff(form, c["vals"])]):
            out.add(f)
    return out


def test_basis(prob, box, O, fields, nominal):
    """I1 (one cell): the cell certificate on the whole box of O, no splitting."""
    return cells_fields(*decompose(prob, box.sub(O), budget=1), fields, nominal)


def test_split(prob, box, O, fields, nominal, budget=200, stats=None):
    """I4: the cell certificate with budgeted splitting; exact when no cell is left open."""
    done, opened = decompose(prob, box.sub(O), budget=budget)
    if stats is not None:
        stats.append((len(done), len(opened)))
    return cells_fields(done, opened, fields, nominal)


def truncated(prob, k):
    key = ("trunc", k)
    if key not in prob._root:
        q = nlp.Problem.__new__(nlp.Problem)
        q.__dict__.update(prob.__dict__)
        q.order, q._root = prob.order[:k], {}
        prob._root[key] = q
    return prob._root[key]


def test_prefix_split(prob, box, O, fields, nominal, budget=200, stats=None):
    """(e) I4 per needed prefix: a field reading stages < k needs only the lex solution of the first k stages."""
    out = set()
    for k in sorted({max(form) + 1 for form in fields.values()}):
        mine = {f: form for f, form in fields.items() if max(form) + 1 == k and f not in out}
        done, opened = decompose(truncated(prob, k), box.sub(O), budget=budget)
        if stats is not None:
            stats.append((k, len(done), len(opened)))
        out |= cells_fields(done, opened, mine, nominal)
    return out


def _support(proof, base):
    """Common rows used by any leaf / empty dual of a stored proof (indices below `base`)."""
    kind = proof[0]
    if kind in ("leaf", "empty"):
        return {r for r in proof[1] if r < base}
    return set().union(*(_support(c, base) for c in proof[2]))


def stored_prefix(prob, box, O, lex):
    """Stages whose stored union bound (`Uniqueness.lex`, earlier stages fixed) stays valid on the box of O: no row of
    its duals lies in a group of O that can be weakened (its multipliers are >= 0, the earlier values nominal)."""
    weak = {r for g in O for r in box.groups[g] if box.bounds[g][1] > 0}
    k = 0
    for bnd in lex:
        if _support(bnd["proof"], prob.m) & weak:
            break
        k += 1
    return k


def test_cert_const(prob, box, O, fields, nominal, lex, point):
    """I2 on the captured certificate, zero LP solves: stored bounds re-evaluated on the box, the engine's own point as
    the (constant) witness, which must stay in the union on the whole box."""
    sub = box.sub(O)
    b = prob.rhs(sub.shift(sub.corner(0)))
    if not (all(prob.holds(r, point, b) for r in prob.common)
            and all(any(prob.holds(r, point, b) for r in arms) for arms in prob.disj)):
        return set()
    k = stored_prefix(prob, box, O, lex)
    return {f for f, form in fields.items() if max(form) < k}


def test_cert_corner(prob, box, O, fields, nominal, lex, point):
    """I2 with P166 item 2's witness: stored bounds re-evaluated, one union solve at the tightest corner."""
    sub = box.sub(O)
    lo = prob.engine(prob.rhs(sub.shift(sub.corner(0))))
    if lo[0] != "union":
        return set()
    k = min(stored_prefix(prob, box, O, lex),
            next((j for j in range(len(prob.order)) if lo[1][j] != nominal[j]), len(prob.order)))
    return {f for f, form in fields.items() if max(form) < k}


def control_dual_only(prob, box, O, fields, nominal, lex, point):
    """NEGATIVE CONTROL, deliberately unsound: a field is invariant when no group of O meets the stored dual support of
    the stages it reads (no witness, no earlier stages, both directions)."""
    rows = {r for g in O for r in box.groups[g]}
    return {f for f, form in fields.items() if not any(_support(lex[k]["proof"], prob.m) & rows for k in form)}


def components(prob):
    """Variable -> component id of the graph joining variables that share a row, an alternative, or a disjunction."""
    parent = list(range(prob.n))

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    def join(vs):
        vs = list(vs)
        for v in vs[1:]:
            parent[find(v)] = find(vs[0])

    for r in prob.common:
        join(prob.A[r])
    for arms in prob.disj:
        join([v for r in arms for v in prob.A[r]])
    return [find(v) for v in range(prob.n)]


def test_component(prob, box, O, fields, nominal):
    """(f) Separability: the union is a product over the components, so a stage of a component no row of O touches
    keeps its value while the engine stays on the union (guard: union outcome at both corners of the nested box)."""
    sub = box.sub(O)
    if any(prob.engine(prob.rhs(sub.shift(sub.corner(i))))[0] != "union" for i in (0, 1)):
        return set()
    comp = components(prob)
    tainted = {comp[v] for g in O for r in box.groups[g] for v in prob.A[r]}
    return {f for f, form in fields.items() if not any(comp[prob.order[k]] in tainted for k in form)}


def control_endpoint_field(prob, box, O, fields, nominal):
    """NEGATIVE CONTROL, unsound: a field is invariant when it has its nominal value at both corners."""
    sub = box.sub(O)
    ends = [prob.engine(prob.rhs(sub.shift(sub.corner(i))))[1] for i in (0, 1)]
    return {f for f, form in fields.items()
            if all(e is not None and field_value(form, e) == field_value(form, nominal) for e in ends)}


def control_single_toggle(prob, box, O, fields, nominal):
    """NEGATIVE CONTROL, unsound: a field is invariant when moving each group of O alone to either end keeps it."""
    out = set(fields)
    for g in O:
        one = box.sub([g])
        for i in (0, 1):
            e = prob.engine(prob.rhs(one.shift(one.corner(i))))[1]
            out &= {f for f, form in fields.items() if e is not None and field_value(form, e) == field_value(form, nominal)}
    return out
