import itertools, sys
sys.path.insert(0, "/home/user/ans/results/pro_answers/HARD_narrowing-claude.d/theory")
from fractions import Fraction as Fr
import lexlp, staged
# first field, non-nested, all normals and shifts in {0,+-1}: y <= 0, y + sum z_e <= C, z_e >= +-(th_u - th_v)
def lp(n, edges, C):
    rows = [({0: Fr(1)}, Fr(0)), ({0: Fr(1), **{1 + e: Fr(1) for e in range(len(edges))}}, Fr(C))]
    shifts = {v: {} for v in range(n)}
    for e, (u, v) in enumerate(edges):
        rows.append(({1 + e: Fr(-1)}, Fr(0))); shifts[u][len(rows) - 1] = Fr(-1); shifts[v][len(rows) - 1] = Fr(1)
        rows.append(({1 + e: Fr(-1)}, Fr(0))); shifts[u][len(rows) - 1] = Fr(1); shifts[v][len(rows) - 1] = Fr(-1)
    return rows, shifts, 1 + len(edges)
for name, n, edges in (("triangle", 3, [(0, 1), (1, 2), (0, 2)]), ("C5", 5, [(i, (i + 1) % 5) for i in range(5)]), ("K4", 4, list(itertools.combinations(range(4), 2)))):
    mc = max(sum(1 for u, v in edges if s[u] != s[v]) for s in itertools.product((0, 1), repeat=n))
    for C in (2 * mc - 1, 2 * mc):
        rows, shifts, nv = lp(n, edges, C)
        vals = {lexlp.lex_solve(staged.shifted_rows(rows, shifts, dict(enumerate(sg))), nv, [0])[1][0] for sg in itertools.product((Fr(1), Fr(-1)), repeat=n)}
        mid = lexlp.lex_solve(staged.shifted_rows(rows, shifts, {v: Fr(k % 3 - 1, 2) for k, v in enumerate(range(n))}), nv, [0])[1][0]
        print(name, "maxcut", mc, "C", C, "values at vertices", sorted(vals), "interior sample", mid, "invariant" if vals == {0} and mid == 0 else "moves")
# sep iii: the true prefix graph lies in the plane w_x - w_y = theta
print("sep iii plane:", all(min(t, 0) - min(-t, 0) == t for t in (Fr(k, 8) for k in range(-8, 9))))
