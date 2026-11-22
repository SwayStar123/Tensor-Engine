"""Affine-witness (AW) and lifted (L) tests: float LP proposals, exact rational verification. Scratch only.

Parameters zeta: free groups ("g", name) and unresolved stage values ("w", j). Omega = {zeta : C zeta <= c}.
"""
from fractions import Fraction as Fr
import numpy as np
from scipy.optimize import linprog
from scipy import sparse
import lexlp
lp = lexlp.lp

def rat(x, den=96):
    return Fr(float(x)).limit_denominator(den)

class Model:
    def __init__(self):
        self.lb, self.ub, self.ub_rows, self.eq_rows = [], [], [], []
    def var(self, lo=None, hi=None):
        self.lb.append(lo)
        self.ub.append(hi)
        return len(self.lb) - 1
    def le(self, expr, const):      # sum expr[col]*x <= const
        self.ub_rows.append((expr, const))
    def eq(self, expr, const):
        self.eq_rows.append((expr, const))
    def solve(self, cost=None):
        n = len(self.lb)
        def mat(rows):
            data, ri, ci, rhs = [], [], [], []
            for k, (expr, const) in enumerate(rows):
                for col, c in expr.items():
                    if c:
                        data.append(float(c)); ri.append(k); ci.append(col)
                rhs.append(float(const))
            return sparse.csr_matrix((data, (ri, ci)), shape=(len(rows), n)), np.array(rhs)
        Aub, bub = mat(self.ub_rows)
        Aeq, beq = mat(self.eq_rows)
        c = np.zeros(n)
        for col, v in (cost or {}).items():
            c[col] = float(v)
        res = linprog(c, A_ub=Aub if len(bub) else None, b_ub=bub if len(bub) else None,
                      A_eq=Aeq if len(beq) else None, b_eq=beq if len(beq) else None,
                      bounds=list(zip(self.lb, self.ub)), method="highs-ds")
        return res.x if res.status == 0 else None

def add(a, b, s=1):
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + s * v
    return out

class Omega:
    """Polytope of parameters: keys (ordered), constraints list of (form over keys, bound)."""
    def __init__(self, box):
        self.keys = [("g", g) for g in box]
        self.cons = []
        for g, (lo, hi) in box.items():
            self.cons.append(({("g", g): Fr(1)}, hi))
            self.cons.append(({("g", g): Fr(-1)}, -lo))
    def copy(self):
        o = Omega({})
        o.keys, o.cons = list(self.keys), list(self.cons)
        return o
    def exact_max(self, form, const=Fr(0)):
        """A rigorous exact upper bound (the LP optimum, certified by an exact dual) of const + form.zeta over Omega."""
        if not any(form.get(k) for k in self.keys):
            return const
        idx = {k: i for i, k in enumerate(self.keys)}
        rows = [({idx[k]: c for k, c in f.items() if c}, b) for f, b in self.cons]
        res = lp.Polyhedron(rows, len(self.keys)).maximize({idx[k]: float(c) for k, c in form.items() if c})
        if res.status != "optimal":
            return None         # unbounded (or empty)
        dual = lp.exact_dual(rows, (), {idx[k]: c for k, c in form.items() if c}, res.dual[:len(rows)])
        return const + sum((y * rows[r][1] for r, y in dual.items()), Fr(0))

def robust_le(m, om, coef, const_expr, const_num):
    """forall zeta in Omega: sum_z coef[z](dec) zeta_z + const_expr(dec) + const_num <= 0, by LP duality."""
    pis = [m.var(0, None) for _ in om.cons]
    for z in om.keys:
        expr = {p: f.get(z, 0) for p, (f, _) in zip(pis, om.cons) if f.get(z, 0)}
        expr = add(expr, coef.get(z, {}), -1)
        m.eq(expr, -0.0 if True else 0)
    expr = {p: b for p, (_, b) in zip(pis, om.cons) if b}
    m.le(add(expr, const_expr), -const_num)

def affine_witness(rows, n, shifts, om, prefix, arms=(), stage=None, want_dual=False, lower_obj=None):
    """Find x(zeta) = x0 + X zeta feasible for rows (+arms) on Omega with x_t(zeta) = prefix[t] (affine form over zeta:
    (const, {key: coef})). If `stage`=(t, earlier) also find lambda>=0, eta with sum lambda a + sum eta e_j = e_t and
    lambda.b(theta) + sum_j eta_j prefix_j(zeta) <= x_t(zeta) on Omega (the stage is resolved).
    Returns exact (x0, X[, lam, eta]) or None. Verification is exact (`verify_witness`)."""
    m = Model()
    x0 = [m.var() for _ in range(n)]
    X = {z: [m.var() for _ in range(n)] for z in om.keys}
    allrows = [(f, b, {g: s[r] for g, s in shifts.items() if r in s}) for r, (f, b) in enumerate(rows)]
    allrows += [(f, b, {}) for f, b in arms]
    for f, b, sh in allrows:
        coef = {}
        for z in om.keys:
            e = {X[z][i]: c for i, c in f.items()}
            if z[0] == "g" and z[1] in sh:
                e[-1] = 0    # placeholder
                coef[z] = (e, -sh[z[1]])
            else:
                coef[z] = (e, 0)
        # robust: need constants in coef: handle by moving the numeric part into the equality rhs
        pis = [m.var(0, None) for _ in om.cons]
        for z in om.keys:
            e, cnum = coef[z]
            expr = {p: fz.get(z, 0) for p, (fz, _) in zip(pis, om.cons) if fz.get(z, 0)}
            for col, c in e.items():
                if col != -1:
                    expr[col] = expr.get(col, 0) - c
            m.eq(expr, cnum)
        expr = {p: bb for p, (_, bb) in zip(pis, om.cons) if bb}
        for i, c in f.items():
            expr[x0[i]] = expr.get(x0[i], 0) + c
        m.le(expr, b)
    for t, (c0, cf) in prefix.items():
        m.eq({x0[t]: 1}, c0)
        for z in om.keys:
            m.eq({X[z][t]: 1}, cf.get(z, 0))
    lam = eta = None
    if stage is not None:
        t, earlier = stage
        lam = [m.var(0, None) for _ in rows]
        eta = {j: m.var() for j in earlier}
        for i in range(n):
            expr = {lam[r]: f[i] for r, (f, _) in enumerate(rows) if i in f}
            if i in eta:
                expr[eta[i]] = 1
            m.eq(expr, 1 if i == t else 0)
        # attain: lam.b0 + sum_g lam.B_g theta_g + sum_j eta_j prefix_j(zeta) - x_t(zeta) <= 0 on Omega
        pis = [m.var(0, None) for _ in om.cons]
        for z in om.keys:
            expr = {p: fz.get(z, 0) for p, (fz, _) in zip(pis, om.cons) if fz.get(z, 0)}
            if z[0] == "g":
                for r, c in shifts[z[1]].items():
                    expr[lam[r]] = expr.get(lam[r], 0) - c
            for j in earlier:
                c = prefix[j][1].get(z, 0)
                if c:
                    expr[eta[j]] = expr.get(eta[j], 0) - c
            expr[X[z][t]] = expr.get(X[z][t], 0) + 1
            m.eq(expr, 0)
        expr = {p: bb for p, (_, bb) in zip(pis, om.cons) if bb}
        for r, (_, b) in enumerate(rows):
            if b:
                expr[lam[r]] = expr.get(lam[r], 0) + b
        for j in earlier:
            if prefix[j][0]:
                expr[eta[j]] = expr.get(eta[j], 0) + prefix[j][0]
        expr[x0[t]] = expr.get(x0[t], 0) - 1
        m.le(expr, 0)
    cost = None
    if lower_obj is not None:           # maximise x_t at the point `at` of Omega (a lower-envelope heuristic)
        t, at = lower_obj
        cost = {x0[t]: -1}
        for z in om.keys:
            cost[X[z][t]] = -float(at.get(z, 0))
    sol = m.solve(cost)
    if sol is None:
        return None
    x0v = [rat(sol[i]) for i in x0]
    Xv = {z: [rat(sol[i]) for i in X[z]] for z in om.keys}
    out = [x0v, Xv]
    if stage is not None:
        out += [{r: rat(sol[lam[r]]) for r in range(len(rows)) if sol[lam[r]] > 1e-9}, {j: rat(sol[eta[j]]) for j in eta}]
    return out

def verify_witness(rows, n, shifts, om, prefix, arms, x0, X, stage=None, lam=None, eta=None):
    """Exact check of everything `affine_witness` claims. Returns a list of problems (empty = certified)."""
    bad = []
    allrows = [(f, b, {g: s[r] for g, s in shifts.items() if r in s}) for r, (f, b) in enumerate(rows)]
    allrows += [(f, b, {}) for f, b in arms]
    for k, (f, b, sh) in enumerate(allrows):
        form = {z: sum((c * X[z][i] for i, c in f.items()), Fr(0)) - (sh.get(z[1], 0) if z[0] == "g" else 0)
                for z in om.keys}
        worst = om.exact_max(form, sum((c * x0[i] for i, c in f.items()), Fr(0)) - b)
        if worst is None or worst > 0:
            bad.append(("row", k, worst))
    for t, (c0, cf) in prefix.items():
        if x0[t] != c0 or any(X[z][t] != cf.get(z, 0) for z in om.keys):
            bad.append(("prefix", t))
    if stage is not None:
        t, earlier = stage
        if any(y < 0 for y in lam.values()):
            bad.append("negative dual")
        comb = lp.combination(rows, lam)
        for j in earlier:
            comb[j] = comb.get(j, Fr(0)) + eta[j]
        comb[t] = comb.get(t, Fr(0)) - 1
        if any(comb.values()):
            bad.append(("dual infeasible", {i: c for i, c in comb.items() if c}))
        form = {}
        for z in om.keys:
            c = -X[z][t]
            if z[0] == "g":
                c += sum((y * shifts[z[1]].get(r, 0) for r, y in lam.items()), Fr(0))
            c += sum((eta[j] * prefix[j][1].get(z, 0) for j in earlier), Fr(0))
            form[z] = c
        const = sum((y * rows[r][1] for r, y in lam.items()), Fr(0)) + sum((eta[j] * prefix[j][0] for j in earlier), Fr(0)) - x0[t]
        worst = om.exact_max(form, const)
        if worst is None or worst > 0:
            bad.append(("attain", worst))
    return bad
