"""F200-G08: hand LPs, in exact rationals, against the '@' (rate-0 constant axis) path-law calculus.

Coordinates are logs: rho = log n (a size), beta = log c (an O(1) constant, the '@' coordinate, any sign).
A "law" is the optimal dual's beta-part: the claimed monomial dependence of an output constant on the input ones.
Run from the repo root: python -m fleet.G08.path_law_breaks [--engine]   (--engine also probes
tensor_engine.exponents with an '@' axis; the rest needs only the standard library)
"""
import sys
from fractions import Fraction as F
from itertools import combinations


def solve_square(rows, rhs):
    """Exact solution of a square system, None if singular."""
    n = len(rows)
    m = [list(map(F, r)) + [F(v)] for r, v in zip(rows, rhs)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if m[r][col] != 0), None)
        if pivot is None:
            return None
        m[col], m[pivot] = m[pivot], m[col]
        m[col] = [v / m[col][col] for v in m[col]]
        for r in range(n):
            if r != col and m[r][col] != 0:
                m[r] = [v - m[r][col] * w for v, w in zip(m[r], m[col])]
    return [m[r][n] for r in range(n)]


def lp(A, b, c):
    """max c.x over A x <= b by basis enumeration: (value, the set of optimal dual vertices as full row vectors)."""
    n, best, duals = len(c), None, set()
    for basis in combinations(range(len(A)), n):
        x = solve_square([A[i] for i in basis], [b[i] for i in basis])
        if x is None or any(sum(a * v for a, v in zip(A[i], x)) > b[i] for i in range(len(A))):
            continue
        y = solve_square([[A[i][j] for i in basis] for j in range(n)], c)
        if any(v < 0 for v in y):
            continue
        value = sum(F(ci) * v for ci, v in zip(c, x))
        assert best is None or best == value        # every optimal basis agrees (strong duality)
        best = value
        full = [F(0)] * len(A)
        for i, v in zip(basis, y):
            full[i] = v
        duals.add(tuple(full))
    return best, duals


def tropical_max(terms, rho, betas):
    """log of max_i n^a_i c_i as the LP  min y : y >= a_i rho + beta_i ; the dual is the law (weights on the betas)."""
    A = [[-1] for _ in terms]
    b = [-(F(a) * rho + beta) for a, beta in zip(terms, betas)]
    value, duals = lp(A, b, [-1])
    return -value, duals


def check(label, ok):
    print(("  ok   " if ok else "  FAIL ") + label)
    assert ok, label


print("LP-A  signed constants vs a cone read off its nonnegative faces (solve._cone_family)")
# x = min(n^a, n^a c): rows x <= a rho, x <= a rho + beta.  _cone_family samples the unit rays of `comp` and the
# interior ray, accepts the family when interior == sum of faces, and then reads it linearly.
a = F(1, 2)
pin = lambda rho, beta: lp([[1], [1]], [a * rho, a * rho + beta], [1])[0]
faces, interior = [pin(1, 0), pin(0, 1)], pin(1, 1)
check(f"faces {list(map(str, faces))}, interior {interior}: the linearity test `interior == sum(faces)` passes", interior == sum(faces))
linear = lambda rho, beta: faces[0] * rho + faces[1] * beta
check(f"c = e^-1 < 1 (beta = -1): LP gives {pin(1, -1)}, the family read off the faces gives {linear(1, -1)}",
      pin(1, -1) != linear(1, -1))
# with beta = beta+ - beta- (two nonnegative axes) the same test rejects, as it should: the map is not linear
pin2 = lambda rho, bp, bm: pin(rho, bp - bm)
faces2, interior2 = [pin2(1, 0, 0), pin2(0, 1, 0), pin2(0, 0, 1)], pin2(1, 1, 1)
check(f"split axes beta+/-: faces {list(map(str, faces2))}, interior {interior2}: the test now refuses", interior2 != sum(faces2))

print("LP-B  a tie is a sum, not a max: the true law has infinitely many pieces (Mono.max, calculus.py:579, "
      "residual.py:105)")
# y = n c1 + n c2 (two tied terms: a residual stream and its branch, sqrt(v) and eps at Adam's hybrid point).
for b1, b2 in ((F(1), F(0)), (F(0), F(1)), (F(0), F(0))):
    value, duals = tropical_max([1, 1], F(1), [b1, b2])
    print(f"    beta = ({b1}, {b2}): LP value {value}, optimal dual vertices {[tuple(map(str, d)) for d in sorted(duals)]}")
all_duals = set().union(*(tropical_max([1, 1], F(1), [F(k, 4), F(0)])[1] for k in range(-8, 9)))
slopes = {d[0] for d in all_duals}
check(f"over 17 values of beta1 the dual's law d log y / d log c1 takes only the values {sorted(map(str, slopes))}",
      slopes == {F(0), F(1)})
truth = lambda c1, c2: c1 + c2                                   # the sum itself, at n = 1 (n factors out)
elasticity = lambda c1, c2: c1 / (c1 + c2)                       # d log(c1 + c2) / d log c1, exactly
exact = [elasticity(F(k), F(1)) for k in range(1, 41)]
check(f"the sum's exact law at c1 = 1..40, c2 = 1 takes {len(set(exact))} distinct values ({exact[0]}, {exact[1]}, "
      f"..., {exact[-1]}): no finite set of dual vertices", len(set(exact)) == 40 and not set(exact) & slopes)
check(f"at c1 = c2 = 1 the LP's constant is 1, the sum's is {truth(F(1), F(1))}", truth(F(1), F(1)) == 2)
# the same for a CLT sum (sqrt(c1^2 + c2^2), law c1^2 / (c1^2 + c2^2)) and Adam's g / (|g| + eps) (law eps / (g + eps))
clt = {F(k * k, k * k + 1) for k in range(1, 41)}
adam = {F(1, 1 + k) for k in range(1, 41)}
check("CLT sum and Adam's damped ratio: 40 distinct exact laws each", len(clt) == len(adam) == 40)
# where the calculus is exact: every tied row has the same beta-gradient (a rescaling symmetry)
value, duals = tropical_max([1, 1], F(1), [F(3), F(3)])
check(f"common factor c1 = c2 = c: every optimal dual gives slope {sorted(str(d[0] + d[1]) for d in duals)} in c, as the "
      "sum does", {d[0] + d[1] for d in duals} == {F(1)})

print("LP-C  rate 0 erases a real piece; a positive rate changes the engine's answers (crossover.py)")
# y = max(n^(1/2) c1, c2), c1 = 1, c2 = 8 (a base count above 1).  theta = beta2 / rho is the constant's rate.
a1, a2 = F(1, 2), F(0)
pieces = {theta: tropical_max([a1, a2], F(1), [F(0), theta])[1] for theta in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1))}
for theta, duals in pieces.items():
    print(f"    theta = {theta}: optimal dual vertices {[tuple(map(str, d)) for d in sorted(duals)]}")
check("at rate theta = 0 the law is piece 1 alone (y independent of c2)", pieces[F(0)] == {(F(1), F(0))})
check("for theta > 1/2 it is piece 2 alone: the breakpoint theta = a1 - a2 is not at rate 0",
      pieces[F(1)] == {(F(0), F(1))} and len(pieces[F(1, 2)]) == 2)
n, c2 = 16, 8
check(f"exactly: at n = 16, n^(1/2) = 4 < c2 = 8 (4^2 = {4 * 4} = n, crossover n* = c2^2 = {c2 * c2}): the base build "
      "sits on the piece rate 0 says never occurs", 4 * 4 == n and 4 < c2 and c2 ** 2 > n)

if "--engine" in sys.argv:
    from tensor_engine.exponents import ONE, Mono
    print("engine probe: '@' as one more Mono axis")
    n1, up, down = Mono.of(width=1), Mono.from_dict({"width": 1, "@": 1}), Mono.from_dict({"width": 1, "@": -1})
    at = Mono.from_dict({"@": 1})
    print(f"    max(n, n@) = {n1.max(up)}    max(n, n/@) = {n1.max(down)}    (n/@).le(n) = {down.le(n1)}")
    print(f"    min(@, 1) = {at.min(ONE)}    min(1/@, 1) = {(-at).min(ONE)}    @.strictly_below(n) = "
          f"{at.strictly_below(n1)}")
    check("max(n, n/@) drops the term that leads when c < 1", n1.max(down) == n1)
    check("a constant is not strictly below a growing size", not at.strictly_below(n1))
print("all demonstrations hold")
