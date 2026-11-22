"""Exact single-piece test by corners (Theorem 2.7) versus the AW LP on MLP-Adam, all 64 subsets, stages 1..5; LP counts."""
import itertools, time
from fractions import Fraction as Fr
import mlp, lexlp, staged, witness
rows, n, order, disj = mlp.COMMON, mlp.N, mlp.ORDER, mlp.DISJ
shifts = {g: {r: Fr(1) for r in rs} for g, (rs, lo, hi) in mlp.BOX.items()}
G = list(mlp.BOX)
calls = {"aw": 0}
orig = witness.affine_witness
def counted(*a, **k):
    calls["aw"] += 1
    return orig(*a, **k)
staged.affine_witness = counted

def in_cell(duals, theta, K):
    sr = staged.shifted_rows(rows, shifts, theta)
    splus = sorted({r for d in duals[:K] for r in d})
    full = sr + [({i: -c for i, c in sr[r][0].items()}, -sr[r][1]) for r in splus]
    def dfs(extra, d):
        if lexlp.lp.Polyhedron(full + extra, n).maximize({}).status != "optimal":
            return False
        return d == len(disj) or any(dfs(extra + [arm], d + 1) for arm in disj[d])
    return dfs([], 0)

mismatch = 0
tally = {}
for r in range(len(G) + 1):
    for O in itertools.combinations(G, r):
        box = {g: (mlp.BOX[g][1], mlp.BOX[g][2]) for g in O}
        centre = {g: (lo + hi) / 2 for g, (lo, hi) in box.items()}
        st, vals, duals, _ = lexlp.lex_solve(staged.shifted_rows(rows, shifts, centre), n, order[:5])
        corners = [dict(zip(box, c)) for c in itertools.product(*box.values())]
        out = staged.staged(rows, n, order, disj, shifts, box, 5, False)
        for K in range(1, 6):
            exact = all(in_cell(duals, c, K) for c in corners)
            aw = len(out) >= K and all(o is not None for o in out[:K])
            mismatch += exact != aw
            tally[K] = tally.get(K, 0) + exact
print("subsets O with the prefix of K stages in one piece (corner test), K=1..5:", tally, "| disagreements with AW:", mismatch)
# LP counts of one L run on the box of O = G \ {T,V}
calls["aw"] = 0
t0 = time.time()
box = {g: (mlp.BOX[g][1], mlp.BOX[g][2]) for g in G if g not in ("T", "V")}
out = staged.staged(rows, n, order, disj, shifts, box, 9, True)
print("one L run, all 9 stages, O = {P,B,E,U}:", calls["aw"], "witness LPs,", 2 + 2 * len(box), "sample lex solves (9 LPs each),",
      round(time.time() - t0, 2), "s")
for k, o in enumerate(out):
    print("  ", mlp.names[order[k]], "=", staged.show(o[1], mlp.names) if o and o[0] == "affine" else ("lifted" if o else "FAIL"))
for mode in ("axis", "corners"):
    staged.SAMPLING = mode
    calls["aw"] = 0
    t0 = time.time()
    out = staged.staged(rows, n, order, disj, shifts, {g: (mlp.BOX[g][1], mlp.BOX[g][2]) for g in G}, 9, True)
    print(f"one L run, all 9 stages, FULL box, upper duals sampled at {mode}:", calls["aw"], "witness LPs,", round(time.time() - t0, 2), "s")
    for k, o in enumerate(out):
        print("  ", mlp.names[order[k]], "=", staged.show(o[1], mlp.names) if o and o[0] == "affine" else ("lifted" if o else "FAIL (no affine lower witness on the envelope)"))
