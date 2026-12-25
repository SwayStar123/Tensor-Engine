"""F200-T21: joint maximal init of a crossed fan as a parametric LP over the axis rates. Exact rationals only.

    PYTHONPATH=. python fleet/T21/check_crossed_fan_init.py

An LP in exponents, max c.x s.t. A x <= B w, has the rates w >= 0 on its right-hand side only. Its value
V(w) = min over dual vertices y of y.Bw is concave and positively homogeneous, so V(w) >= sum_k w_k V(e_k), the
per-axis product. Checked here: (1) strong duality, exactly; (2) the product is feasible and never above the joint
optimum; (3) it is exact on a ray iff one dual vertex is optimal on every axis the ray grows on; (4) for one spectral
use the gap is min(sum_k w_k g_k^+, sum_k w_k g_k^-) / 2 with g = fan_out / fan_in, non-zero iff g changes sign on the
ray (`solve._crosses`); (5) two uses can cross jointly though neither does alone; (6) a joint init with the other
rules left at their products is infeasible exactly where the gap is positive. Negative controls: an uncrossed fan, a
planted "product is exact" claim on a crossed one, and a non-convex row, where (2) fails.
"""
import itertools
import sys
from fractions import Fraction as F


def solve_square(rows, rhs):
    """The solution of a square rational system, or None if singular."""
    n = len(rows)
    m = [list(map(F, row)) + [F(b)] for row, b in zip(rows, rhs)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if m[r][col] != 0), None)
        if pivot is None:
            return None
        m[col], m[pivot] = m[pivot], m[col]
        m[col] = [x / m[col][col] for x in m[col]]
        for r in range(n):
            if r != col and m[r][col] != 0:
                m[r] = [x - m[r][col] * y for x, y in zip(m[r], m[col])]
    return [row[n] for row in m]


def dot(u, v):
    return sum((F(a) * F(b) for a, b in zip(u, v)), F(0))


def dual_vertices(A, c):
    """Basic feasible y >= 0 with A^T y = c, as {row: weight} dicts."""
    n, found = len(c), []
    for basis in itertools.combinations(range(len(A)), n):
        y = solve_square([[A[j][i] for j in basis] for i in range(n)], c)
        if y is not None and all(v >= 0 for v in y):
            vertex = {j: v for j, v in zip(basis, y) if v != 0}
            if vertex not in found:
                found.append(vertex)
    return found


def primal_value(A, b, c):
    """max c.x s.t. A x <= b by vertex enumeration (the LP is bounded with a vertex in every instance here)."""
    best = None
    for basis in itertools.combinations(range(len(A)), len(c)):
        x = solve_square([A[j] for j in basis], [b[j] for j in basis])
        if x is not None and all(dot(A[j], x) <= b[j] for j in range(len(A))):
            best = dot(c, x) if best is None else max(best, dot(c, x))
    return best


class Parametric:
    """max c.x s.t. A x <= B w: row j's bound is the linear form B[j] in the rates w."""

    def __init__(self, A, B, c):
        self.A, self.B, self.c = A, B, c
        self.duals = dual_vertices(A, c)
        assert self.duals, "unbounded"
        self.axes = len(B[0])

    def rhs(self, w):
        return [dot(row, w) for row in self.B]

    def price(self, y, w):
        return sum((v * dot(self.B[j], w) for j, v in y.items()), F(0))

    def value(self, w):
        return min(self.price(y, w) for y in self.duals)

    def unit(self, k):
        return [F(int(i == k)) for i in range(self.axes)]

    def product(self, w):
        return sum((w[k] * self.value(self.unit(k)) for k in range(self.axes)), F(0))

    def gap(self, w):
        return self.value(w) - self.product(w)

    def common_dual(self, support):
        """Whether one dual vertex is optimal on every axis in ``support``."""
        return any(all(self.price(y, self.unit(k)) == self.value(self.unit(k)) for k in support) for y in self.duals)


def rays(k, top=3):
    return [w for w in itertools.product(range(top + 1), repeat=k) if any(w)]


def use_rows(fan_in, fan_out, factor=None):
    """The stable bounds of one spectral use's stored init (`solve._crossed_init_held`): -fan_in/2 and
    fan_out/2 - fan_in, less its multiplier."""
    factor = factor or [0] * len(fan_in)
    return [[-F(a) / 2 - F(f) for a, f in zip(fan_in, factor)],
            [F(b) / 2 - F(a) - F(f) for a, b, f in zip(fan_in, fan_out, factor)]]


def init_lp(*uses):
    rows = [row for use in uses for row in use_rows(*use)]
    return Parametric([[1]] * len(rows), rows, [1])


def lcg(seed):
    state = seed
    while True:
        state = (state * 6364136223846793005 + 1442695040888963407) % 2 ** 64
        yield state >> 33


def random_lp(draw, n_vars, n_axes):
    """Rows with weights in {0, 1, 2} on the variables, the unit rows among them (so every instance is bounded)."""
    A = [[int(i == j) for i in range(n_vars)] for j in range(n_vars)]
    A += [[next(draw) % 3 for _ in range(n_vars)] for _ in range(2 + next(draw) % 3)]
    A = [row for row in A if any(row)]
    B = [[F(next(draw) % 9 - 4, 2) for _ in range(n_axes)] for _ in A]
    return Parametric(A, B, [1] * n_vars)


CHECKS = []


def check(name, ok, detail=""):
    CHECKS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}{': ' + detail if detail else ''}")


def theorem_holds(lp):
    """(1)-(3) on every sampled ray; the first failure's name, or None."""
    for w in rays(lp.axes):
        w = list(map(F, w))
        support = [k for k in range(lp.axes) if w[k]]
        if primal_value(lp.A, lp.rhs(w), lp.c) != lp.value(w):
            return "strong duality"
        if lp.gap(w) < 0:
            return "product above the joint optimum"
        if (lp.gap(w) == 0) != lp.common_dual(support):
            return "exactness criterion"
    return None


def main():
    # axes (outer, inner): the hourglass's merge reads out the outer width into the inner one
    merge, split = init_lp(([1, 0], [0, 1])), init_lp(([0, 1], [1, 0]))
    check("hourglass merge / split: theorem on every sampled ray", not theorem_holds(merge) and not theorem_holds(split))
    check("merge: joint init min(inner^1/2 outer^-1, outer^-1/2), product outer^-1",
          all(merge.value(w) == min(F(w[1]) / 2 - w[0], -F(w[0]) / 2) and merge.product(w) == -w[0] for w in rays(2)))
    check("merge: gap min(inner, outer)^1/2 off the axes, zero on them",
          all(merge.gap(w) == F(min(w), 2) for w in rays(2)), f"at (1, 1): {merge.gap([1, 1])}")

    # width x heads / width x experts shapes: (fan_in, fan_out) exponents over (width, second axis)
    shapes = {"in width, out width*heads (uncrossed)": ([1, 0], [1, 1]),
              "in width*heads, out width (uncrossed)": ([1, 1], [1, 0]),
              "in heads, out width (crossed)": ([0, 1], [1, 0]),
              "in width*experts, out experts^2 (crossed)": ([1, 1], [0, 2]),
              "in width^2, out width*heads^3 (crossed)": ([2, 0], [1, 3])}
    formula = True
    for label, (fan_in, fan_out) in shapes.items():
        lp, g = init_lp((fan_in, fan_out)), [F(b - a) for a, b in zip(fan_in, fan_out)]
        for w in rays(2):
            plus = sum((w[k] * max(g[k], 0) for k in range(2)), F(0))
            minus = sum((w[k] * max(-g[k], 0) for k in range(2)), F(0))
            crosses = any(g[k] > 0 and w[k] for k in range(2)) and any(g[k] < 0 and w[k] for k in range(2))
            formula &= lp.gap(w) == min(plus, minus) / 2 and (lp.gap(w) > 0) == crosses
        formula &= theorem_holds(lp) is None
        crossed = "(crossed)" in label
        formula &= (lp.gap([1, 1]) > 0) == crossed
        print(f"      {label}: gap at (1, 1) = {lp.gap([1, 1])}")
    check("one use: gap = min(sum w g+, sum w g-) / 2, positive iff fan_out / fan_in changes sign on the ray", formula)

    # two uses of one init, neither crossed alone: a use binding on each axis
    pair = init_lp(([0, 1], [1, 1], [0, 0]), ([1, 0], [0, 0], [0, 0]))
    alone = all(init_lp(use).gap(w) == 0 for use in (([0, 1], [1, 1]), ([1, 0], [0, 0])) for w in rays(2))
    check("two uses, neither crossed alone, cross jointly", alone and pair.gap([1, 1]) > 0 and not theorem_holds(pair),
          f"gap at (1, 1) = {pair.gap([1, 1])}")

    # random coupled LPs, one to three variables, two or three axes
    draw, failures, exact, inexact = lcg(21), [], 0, 0
    for _ in range(600):
        lp = random_lp(draw, 1 + next(draw) % 3, 2 + next(draw) % 2)
        if (why := theorem_holds(lp)):
            failures.append(why)
        interior = [F(1)] * lp.axes
        exact += lp.gap(interior) == 0
        inexact += lp.gap(interior) > 0
    check("600 random coupled LPs: duality, product <= joint, exact iff a common dual vertex",
          not failures and exact > 50 and inexact > 50, f"{exact} exact, {inexact} with a gap on the diagonal")

    # a later rule solved at the init: lr with mu + sigma <= -fan_in (rows: sigma's two, then the lr row)
    mixed = True
    for w in rays(2):
        joint, product = merge.value(w), merge.product(w)
        mu_product = sum((w[k] * (-merge.value(merge.unit(k)) - [1, 0][k]) for k in range(2)), F(0))
        feasible = mu_product + joint <= -F(w[0])
        mixed &= feasible == (merge.gap(w) == 0) and mu_product + product <= -F(w[0])
    check("a joint init with the lr left at its per-axis product is infeasible exactly where the gap is positive", mixed)

    # negative controls
    plain = init_lp(([1, 0], [1, 1]))
    check("control: an uncrossed fan has no gap on any ray", all(plain.gap(w) == 0 for w in rays(2)))
    planted = all(merge.gap(w) == 0 for w in rays(2))
    check("control: the planted claim 'the product is exact for merge' is rejected", not planted)
    rows = use_rows([1, 0], [0, 1])
    nonconvex = any(max(dot(rows[0], w), dot(rows[1], w))
                    < sum((w[k] * max(rows[0][k], rows[1][k]) for k in range(2)), F(0)) for w in rays(2))
    check("control: under a non-convex row (sigma <= max of the pieces) the product exceeds the bound", nonconvex)

    engine()
    failed = [name for name, ok in CHECKS if not ok]
    print(f"{len(CHECKS) - len(failed)} passed, {len(failed)} failed")
    return 1 if failed else 0


def engine():
    """The shipped code agrees: `solve._crossed_fans` flags exactly the uses with a gap, and the derivation golden's
    floated inits are the LP's joint optimum."""
    try:
        from tensor_engine import solve
        from tensor_engine.model_zoo.models import hourglass
    except ImportError as error:
        print(f"SKIP  engine comparison: {error}")
        return
    graph, axes = hourglass(), ("outer", "inner")
    crossed, agree, seen = solve._crossed_fans(graph), True, 0
    golden = open("tests/golden/derivation/hourglass.txt").read()
    for op in graph.ops:
        if op.param is None or solve.use_norm(op).kind != "spectral":
            continue
        fan_in, fan_out = solve._built_fans(op)
        lp = init_lp(([fan_in.get(a) for a in axes], [fan_out.get(a) for a in axes]))
        gap = lp.gap([1, 1]) > 0
        seen += gap
        agree &= gap == (op.param.name in crossed and solve._crosses(crossed[op.param.name], axes))
    check("engine: `_crossed_fans` / `_crosses` flag exactly the hourglass uses whose LP has a gap", agree and seen == 2,
          f"crossed = {sorted(crossed)}")
    check("engine: the golden's floated inits are the LP's joint optimum",
          "param merge: sigma=min(inner^(1/2) outer^-1, outer^(-1/2))" in golden
          and "param split: sigma=min(inner^-1 outer^(1/2), inner^(-1/2))" in golden)


if __name__ == "__main__":
    sys.exit(main())
