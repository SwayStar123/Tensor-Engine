import itertools, sys, time
from fractions import Fraction as Fr
import mlp, lexlp, staged
rows, n, order, disj = mlp.COMMON, mlp.N, mlp.ORDER, mlp.DISJ
shifts = {g: {r: Fr(1) for r in rs} for g, (rs, lo, hi) in mlp.BOX.items()}
G = list(mlp.BOX)
K = 5
fields = {0: "sigma[W_in]", 3: "sigma[W_h1]", 4: "mu[W_h1]"}
nominal = {0: Fr(0), 3: Fr(-1, 2), 4: Fr(-1)}
res = {}
t0 = time.time()
for lift in (False, True):
    for r in range(len(G) + 1):
        for R in itertools.combinations(G, r):          # R held nominal, O = the rest free
            O = [g for g in G if g not in R]
            box = {g: (mlp.BOX[g][1], mlp.BOX[g][2]) for g in O}
            out = staged.staged(rows, n, order, disj, shifts, box, K, lift)
            cert = {}
            for k in fields:
                ok = k < len(out) and out[k] is not None and all(o is not None for o in out[:k + 1]) and out[k][0] == "affine" \
                     and not out[k][1][1] and out[k][1][0] == nominal[k]
                cert[k] = ok
            res[(lift, R)] = (cert, out)
for lift in (False, True):
    print("=== test:", "L (lifted)" if lift else "AW (affine witness, single piece)")
    for k, name in fields.items():
        sup = [set(R) for (l, R), (cert, _) in res.items() if l == lift and cert[k]]
        minimal = [s for s in sup if not any(o < s for o in sup)]
        print(f"  {name}: minimal certified supports: {[''.join(sorted(s)) or '{}' for s in minimal]}  (#certified sets {len(sup)})")
print("time", round(time.time() - t0, 1), "s;  log entries:", len(staged.LOG), staged.LOG[:3])
# details for the exact supports
for R in [("P", "B"), ("T", "V"), ("T", "U")]:
    for lift in (False, True):
        cert, out = res[(lift, R)]
        print("R =", R, "lift" if lift else "AW", cert)
        for k, o in enumerate(out):
            if o is None:
                print("   stage", k, "FAILED"); break
            if o[0] == "affine":
                print("   stage", k, mlp.names[order[k]], "=", staged.show(o[1], mlp.names), "| duals", {r: str(y) for r, y in o[2].items()}, "eta", {mlp.names[j]: str(e) for j, e in o[3].items() if e}, "| arms", o[4])
            else:
                print("   stage", k, mlp.names[order[k]], "LIFTED: upper", [staged.show(u, mlp.names) for u in o[1]], "lower", staged.show(o[2], mlp.names), "| arms", o[3])
