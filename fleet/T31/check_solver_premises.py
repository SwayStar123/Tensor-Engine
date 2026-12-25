"""F200-T31: exact-rational decisions for the solver-internal premises (stdlib only, `fractions.Fraction`).

  box corner      `assumptions.BOX_CORNER_PEAK`  (`solve._corners`, `solve._boxed`, `onset._falls_reads`)
  fixed point     `assumptions.previous_solve_fixed_point`  (`solve._check_previous_solve`, `frozen_reads.greatest`)
  slice maximal   `assumptions.PER_AXIS_PRODUCT_KEPT` / `MAXIMALITY_UNCHECKED`  (`solve._held_stated`)

Every verdict carries an LP optimum with its dual, re-checked by `verify` (primal feasible, y >= 0, y A = c,
y b = c x). Each premise has a case it discharges and a negative control it must refute. Models are the rules' exponent
forms on one ray (min / max / sum of affine forms); the engine's own instances are not read here (see REPORT.md).
"""
from __future__ import annotations

import itertools
import sys
from fractions import Fraction as F


def solve_square(rows, rhs):
    """The solution of a square rational system, None where singular."""
    n = len(rows)
    m = [list(map(F, row)) + [F(b)] for row, b in zip(rows, rhs)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if m[r][col] != 0), None)
        if pivot is None:
            return None
        m[col], m[pivot] = m[pivot], m[col]
        m[col] = [v / m[col][col] for v in m[col]]
        for r in range(n):
            if r != col and m[r][col] != 0:
                m[r] = [a - m[r][col] * b for a, b in zip(m[r], m[col])]
    return [m[r][n] for r in range(n)]


def dot(u, v):
    return sum((F(a) * F(b) for a, b in zip(u, v)), F(0))


def verify(c, A, b, x, y) -> F:
    """The optimum of max c x, A x <= b, proved by the primal point ``x`` and the dual ``y``; raises otherwise."""
    assert all(dot(row, x) <= bi for row, bi in zip(A, b)), "primal infeasible"
    assert all(yi >= 0 for yi in y), "dual sign"
    assert all(dot([row[j] for row in A], y) == F(c[j]) for j in range(len(c))), "dual row"
    assert dot(y, b) == dot(c, x), "duality gap"
    return dot(c, x)


def lp_max(c, A, b):
    """(value, x, y) of max c x over A x <= b: a basis both primal and dual feasible, found by enumeration."""
    n = len(c)
    for basis in itertools.combinations(range(len(A)), n):
        x = solve_square([A[i] for i in basis], [b[i] for i in basis])
        if x is None or any(dot(row, x) > bi for row, bi in zip(A, b)):
            continue
        duals = solve_square([[A[i][j] for i in basis] for j in range(n)], c)
        if duals is None or any(d < 0 for d in duals):
            continue
        y = [F(0)] * len(A)
        for i, d in zip(basis, duals):
            y[i] = d
        return verify(c, A, b, x, y), x, y
    raise ValueError("no optimal basis: infeasible, unbounded or without a vertex")


def lex_max(order, A, b):
    """The lexicographic maximum over A x <= b of the variables in ``order``, each stage LP-certified."""
    A, b, n = [list(r) for r in A], list(b), len(A[0])
    x = None
    for j in order:
        unit = [F(int(k == j)) for k in range(n)]
        value, x, _ = lp_max(unit, A, b)
        A.append([-u for u in unit])
        b.append(-value)
    return x


# ---- 1. box corner --------------------------------------------------------------------------------------------------
# A rule's exponent on a ray, over box coordinates x: ("aff", coeffs, const) | ("max", *e) | ("min", *e) | ("add", *e)
# | ("neg", e).  `dnf` rewrites it as a max of mins of affine forms; each min's largest value over the box is one LP.

def _sum(forms) -> tuple:
    return tuple(map(sum, zip(*(a for a, _ in forms)))), sum(k for _, k in forms)


def dnf(e) -> list[list[tuple]]:
    kind = e[0]
    if kind == "aff":
        return [[(tuple(map(F, e[1])), F(e[2]))]]
    parts = [dnf(sub) for sub in e[1:]]
    if kind == "max":
        return [term for part in parts for term in part]
    if kind == "min":
        return [sum(choice, []) for choice in itertools.product(*parts)]
    if kind == "add":
        return [[_sum(combo) for combo in itertools.product(*choice)] for choice in itertools.product(*parts)]
    if kind == "neg":       # -max_i min_j a_ij = max over choices f of min_i -a_i,f(i)
        return [[(tuple(-v for v in a), -k) for a, k in choice] for choice in itertools.product(*parts[0])]
    raise ValueError(kind)


def value(e, x) -> F:
    return max(min(dot(a, x) + k for a, k in term) for term in dnf(e))


def box_peak(e, box):
    """(largest value over the box, a point attaining it): exact, the largest of one certified LP per min term."""
    n, best = len(box), None
    for term in dnf(e):         # variables (x, t): max t, t <= a x + k, lo <= x <= hi
        A = [[-v for v in a] + [F(1)] for a, _ in term]
        b = [k for _, k in term]
        for i, (lo, hi) in enumerate(box):
            unit = [F(int(j == i)) for j in range(n)] + [F(0)]
            A += [unit, [-u for u in unit]]
            b += [F(hi), -F(lo)]
        v, point, _ = lp_max([F(0)] * n + [F(1)], A, b)
        if best is None or v > best[0]:
            best = (v, point[:n])
    return best


def decide_box_corner(e, box) -> tuple[bool, F, F, list]:
    """(the corners' reading is the box's largest value, corners' reading, box peak, a peak point)."""
    corners = max(value(e, corner) for corner in itertools.product(*box))
    peak, at = box_peak(e, box)
    assert value(e, at) == peak >= corners
    return peak == corners, corners, peak, at


def aff(*coeffs, k=0):
    return ("aff", coeffs, k)


# ---- 2. previous-solve fixed point ----------------------------------------------------------------------------------
# Variables z = (x..., r...): `rows` A z <= b are the solve's rows with the reads r as variables; read k is the min of
# its `pieces` (affine in z).  A solve at held reads r0 is lex_max over x with r pinned; a point is self-consistent
# where its reads are the mins at it.  Every self-consistent point lies in some active-piece system (r_k = one piece,
# <= the others), so the lexicographically greatest of those systems' maxima bounds them all; where that point is
# itself self-consistent it is the greatest one, start-independent.

def solve_at(rows, b, nx, reads):
    n = len(rows[0])
    A, rhs = [list(r) for r in rows], list(b)
    for k, r in enumerate(reads):
        unit = [F(int(j == nx + k)) for j in range(n)]
        A += [unit, [-u for u in unit]]
        rhs += [r, -r]
    return lex_max(range(nx), A, rhs)


def reads_at(pieces, z):
    return [min(dot(a, z) + k for a, k in ps) for ps in pieces]


def iterate(rows, b, nx, pieces, start, limit=64):
    """The previous-solve iteration from ``start``: the point where the reads reproduce themselves."""
    reads = list(map(F, start))
    for _ in range(limit):
        z = solve_at(rows, b, nx, reads)
        new = reads_at(pieces, z)
        if new == reads:
            return z
        reads = new
    raise ValueError("no fixed point reached")


def self_consistent(rows, b, nx, pieces, z) -> bool:
    return solve_at(rows, b, nx, z[nx:]) == z and reads_at(pieces, z) == z[nx:]


def greatest(rows, b, nx, pieces):
    """The lexicographically greatest maximum over the active-piece systems (None: none feasible)."""
    n, best = len(rows[0]), None
    for active in itertools.product(*(range(len(ps)) for ps in pieces)):
        A, rhs = [list(r) for r in rows], list(b)
        for k, ps in enumerate(pieces):
            for i, (a, const) in enumerate(ps):         # r_k - a z <= const, with equality for the active piece
                row = [F(int(j == nx + k)) - F(a[j]) for j in range(n)]
                A.append(row)
                rhs.append(F(const))
                if i == active[k]:
                    A.append([-v for v in row])
                    rhs.append(-F(const))
        try:
            z = lex_max(range(n), A, rhs)
        except ValueError:
            continue
        if best is None or z > best:
            best = z
    return best


def decide_fixed_point(rows, b, nx, pieces, returned) -> str:
    """'greatest' (discharged), 'not greatest' (refuted: a greater self-consistent point), 'not a fixed point', or
    'undecided' (the systems' greatest maximum is not self-consistent: the bound is not attained)."""
    if not self_consistent(rows, b, nx, pieces, returned):
        return "not a fixed point"
    top = greatest(rows, b, nx, pieces)
    assert top >= returned
    if top == returned:
        return "greatest"
    return "not greatest" if self_consistent(rows, b, nx, pieces, top) else "undecided"


# ---- 3. slice maximality (the per-axis product kept) ----------------------------------------------------------------
# One coefficient's stage: max c x over A x <= sum_a rho_a b_a, rho >= 0 the ray.  Its value v(rho) is concave and
# positively homogeneous, so v(rho) >= sum_a rho_a v(e_a) (the per-axis product, always attainable) with equality on
# every ray iff it holds on the central ray rho = 1; the central ray's dual y then certifies every ray:
# v(rho) <= y b(rho) = sum_a rho_a y b_a = sum_a rho_a v(e_a).

def decide_slice(c, A, axis_rhs) -> tuple[bool, list[F], F]:
    """(the per-axis product is the joint maximum on every ray, per-axis values, the central ray's joint value)."""
    per_axis = [lp_max(c, A, b)[0] for b in axis_rhs]
    centre = [sum(col) for col in zip(*axis_rhs)]
    joint = lp_max(c, A, centre)[0]
    assert joint >= sum(per_axis)
    if joint > sum(per_axis):
        return False, per_axis, joint
    # a dual optimal on the central ray with y b_a = v(e_a) on each axis: the cone-wide certificate
    m = len(A)
    for basis in itertools.combinations(range(m), len(c)):
        duals = solve_square([[A[i][j] for i in basis] for j in range(len(c))], c)
        if duals is None or any(d < 0 for d in duals):
            continue
        y = [F(0)] * m
        for i, d in zip(basis, duals):
            y[i] = d
        if all(dot(y, b) == v for b, v in zip(axis_rhs, per_axis)):
            return True, per_axis, joint
    raise AssertionError("no common dual although the central ray is tight")


# ---- cases ----------------------------------------------------------------------------------------------------------

def main() -> int:
    x, y = aff(1, 0), aff(0, 1)
    unit2 = [(F(0), F(1)), (F(-1), F(2))]

    # 1a. max-plus rule (P448 Lemma 0's class): discharged
    ok, corners, peak, _ = decide_box_corner(("max", ("add", x, y), aff(2, -1, k=1), aff(0, 0, k=-3)), unit2)
    assert ok and corners == peak == 4
    # 1b. a damping min under a normaliser's fall, outside the lemma, still peaks at a corner: discharged by the LPs
    damped = ("add", ("min", aff(0, 0), aff(1, -1)), ("neg", ("max", y, aff(0, 0, k=F(1, 2)))))
    ok, corners, peak, _ = decide_box_corner(damped, unit2)
    assert ok and corners == peak
    # 1c. NEGATIVE CONTROL: a min envelope peaking inside, which the engine's centre probe (`solve._boxed`) misses:
    #     min(4x, 1 - 4x) on [0, 1] is 0 and -3 at the corners, -1 at the centre, 1/2 at x = 1/8
    inside = ("min", aff(4), aff(-4, k=1))
    box = [(F(0), F(1))]
    ok, corners, peak, at = decide_box_corner(inside, box)
    assert not ok and corners == 0 and peak == F(1, 2) and at == [F(1, 8)]
    assert value(inside, [F(1, 2)]) == -1 <= corners        # the centre probe passes: it is no decision

    # 2. variables (x, r): rows x <= r, x <= 1; the read is r = min(x, 1) (a trained scale read at the previous solve)
    rows, b, pieces = [[F(1), F(-1)], [F(1), F(0)]], [F(0), F(1)], [[((F(1), F(0)), F(0)), ((F(0), F(0)), F(1))]]
    from_top = iterate(rows, b, 1, pieces, [1])
    assert from_top == [1, 1] and decide_fixed_point(rows, b, 1, pieces, from_top) == "greatest"
    # 2b. NEGATIVE CONTROL: the same system iterated from a low start stays at a lower self-consistent point
    from_low = iterate(rows, b, 1, pieces, [0])
    assert from_low == [0, 0] and decide_fixed_point(rows, b, 1, pieces, from_low) == "not greatest"
    assert decide_fixed_point(rows, b, 1, pieces, [F(1, 2), F(1)]) == "not a fixed point"
    # 2c. a read that loosens a row as it falls (x <= 2 - r, read r = x): outside `frozen_reads._monotone`, decided
    rows_c, b_c, pieces_c = [[F(1), F(1)]], [F(2)], [[((F(1), F(0)), F(0))]]
    assert decide_fixed_point(rows_c, b_c, 1, pieces_c, [F(1), F(1)]) == "greatest"

    # 3a. separable rows (x <= rho_1 + 2 rho_2): the per-axis product is the joint maximum on every ray
    ok, per_axis, joint = decide_slice([F(1)], [[F(1)]], [[F(1)], [F(2)]])
    assert ok and per_axis == [1, 2] and joint == 3
    # 3b. NEGATIVE CONTROL: x <= rho_1, x <= rho_2: each axis alone gives 0, the joint ray gives 1
    ok, per_axis, joint = decide_slice([F(1)], [[F(1)], [F(1)]], [[F(1), F(0)], [F(0), F(1)]])
    assert not ok and per_axis == [0, 0] and joint == 1

    print("box corner: discharged (max-plus), discharged (damped, outside the lemma), refuted "
          f"(min envelope: corners {corners}, peak {peak} at x = {at[0]}; the centre probe passes)")
    print("fixed point: greatest from the top start, 'not greatest' from the low start (control), "
          "decided for a non-monotone read")
    print(f"slice: discharged (separable), refuted (control: per-axis {per_axis}, joint {joint})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
