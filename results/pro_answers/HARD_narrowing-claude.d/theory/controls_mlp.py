"""P153 negative controls and the basis/cell test on MLP-Adam solve 0 (exact)."""
import itertools
from fractions import Fraction as Fr
import mlp, lexlp, staged
rows, n, order, disj = mlp.COMMON, mlp.N, mlp.ORDER, mlp.DISJ
shifts = {g: {r: Fr(1) for r in rs} for g, (rs, lo, hi) in mlp.BOX.items()}
names = mlp.names
def fm(form):
    return str(form[0]) + "".join(f" {'+' if c > 0 else '-'} {abs(c)}{g.lower()}" for g, c in form[1].items() if c)
# 1. value forms read off two nominal lex-dual systems (no witness needed for the forms)
st, vals, duals, pt = lexlp.lex_solve(rows, n, order)
print("nominal (engine's Uniqueness.lex) dual system: forms")
for k, f in enumerate(lexlp.value_forms(rows, order, duals, shifts)[:5]):
    print("  ", names[order[k]], "=", fm(f), "  rows", sorted(duals[k]))
# dual system found at an interior point of the box of O = {E,T,U} (P,B,V held): the I1 rule
theta = {"E": Fr(1, 4), "T": Fr(1, 4), "U": Fr(-1, 4)}
st, vals2, duals2, pt2 = lexlp.lex_solve(staged.shifted_rows(rows, shifts, theta), n, order)
forms2 = lexlp.value_forms(rows, order, duals2, shifts)
print("dual system at interior point of box{E,T,U}:")
for k, f in enumerate(forms2[:5]):
    print("  ", names[order[k]], "=", fm(f), "  rows", sorted(duals2[k]))
# 2. cell membership: T_Lambda(theta) = {x in relaxation(theta): rows of S+ tight} nonempty?  (exact via lex_solve status)
def cell_nonempty(duals, theta, K=5):
    sr = staged.shifted_rows(rows, shifts, theta)
    splus = sorted({r for d in duals[:K] for r in d})
    eq = [({i: -c for i, c in sr[r][0].items()}, -sr[r][1]) for r in splus]
    full = sr + eq
    for alts in disj:
        pass
    # union: some arm of every disjunction; enumerate arms lazily (DFS)
    def dfs(extra, d):
        res = lexlp.lp.Polyhedron(full + extra, n).maximize({})
        if res.status != "optimal":
            return False
        if d == len(disj):
            return True
        return any(dfs(extra + [arm], d + 1) for arm in disj[d])
    return dfs([], 0)
zero = {g: Fr(0) for g in mlp.BOX}
print("nominal theta in cell of interior dual system:", cell_nonempty(duals2, zero))
print("control A (row 16 tightened to -2, u=-1): in cell?", cell_nonempty(duals2, {**zero, "U": Fr(-1)}),
      "| form predicts mu[W_h1] =", forms2[4][0], "but row 16 forces <= -2")
print("control A with u=+1/2 (weakened):          in cell?", cell_nonempty(duals2, {**zero, "U": Fr(1, 2)}))
print("control B (rows 3,9,13 weakened by 1/2): in cell?", cell_nonempty(duals2, {**zero, "T": Fr(1, 2)}),
      "| coefficient of T in sigma[W_h1] form:", forms2[3][1]["T"], "-> predicted", forms2[3][0] + forms2[3][1]["T"] / 2)
print("row 2 weakened by 1/2 (E): in cell?", cell_nonempty(duals2, {**zero, "E": Fr(1, 2)}),
      "| coefficient of E in sigma[W_h1]:", forms2[3][1]["E"], " in mu[W_in]:", forms2[1][1]["E"])
# 3. AW with P,B,V held / P,B,U,V held
for R in [("P", "B", "V"), ("P", "B", "U", "V"), ("P", "B", "T", "V")]:
    box = {g: (mlp.BOX[g][1], mlp.BOX[g][2]) for g in mlp.BOX if g not in R}
    out = staged.staged(rows, n, order, disj, shifts, box, 5, False)
    print("AW, held", R, ":", [staged.show(o[1]) if o else "FAIL" for o in out])
