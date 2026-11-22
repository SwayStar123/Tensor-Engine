"""Independent checks of the exact kernel and of the union search.
1. HiGHS (the engine's `lp.Polyhedron.maximize`, floats) stage by stage on the common rows at random box points
   against the exact kernel's root lex values.
2. Brute force over ALL leaves of the MLP-Adam union (9720 products of alternatives) with HiGHS at a few box points
   against the exact branch and bound."""
import sys, time, random, itertools
from fractions import Fraction as F
sys.path.insert(0, "/home/user/Tensor-Engine")
from tensor_engine.lp import Polyhedron
import nlp, param, mlp_box, data

TOL = 1e-7


def highs_lex(rows, n, order, extra=()):
    poly = Polyhedron(rows, n)
    fixed, vals = {}, []
    for t in order:
        r = poly.maximize({t: 1.0}, fixed, extra)
        if not r.optimal:
            return r.status, vals
        vals.append(r.value)
        fixed[t] = r.value
    return "optimal", vals


def main():
    out = open("out/crosscheck.md", "w")
    def log(s=""):
        print(s, flush=True); out.write(s + "\n")
    rng = random.Random(1)
    for name, k, box in [("MlpAdam", 0, mlp_box.box(("E", "T"))), ("TransformerAdam", 0, None), ("LlamaDense", 0, None)]:
        cap = data.load_json(name)[k]
        prob = data.problem(cap)
        if box is None:
            rule = [r for r in range(prob.stab) if cap["whys"][r].startswith("term of")]
            box = param.Box({g: rng.sample(rule, 3) for g in "ABCDEF"}, {g: (-F(1, 2), F(1, 2)) for g in "ABCDEF"})
        bad = n = 0
        t = time.time()
        for _ in range(60 if prob.n < 200 else 12):
            theta = {g: box.bounds[g][0] + (box.bounds[g][1] - box.bounds[g][0]) * F(rng.randint(0, 8), 8) for g in box.names}
            b = prob.rhs(box.shift(theta))
            rows = [(prob.A[r], b[r]) for r in prob.common]
            st, hv = highs_lex(rows, prob.n, prob.order)
            st2, vals, x, _ = prob.node(b, prob.common, prob.root_basis("common", prob.common))
            n += 1
            if (st == "optimal") != (st2 == "optimal") or (st == "optimal" and any(abs(float(a) - h) > TOL for a, h in zip(vals, hv))):
                bad += 1
        log(f"- {name} solve {k}: exact kernel vs HiGHS on the common rows at {n} random box points: {bad} mismatches ({time.time() - t:.1f}s)")
    prob, cap, lex = mlp_box.load()
    box = mlp_box.box(("E", "T"))
    H = F(1, 2)
    points = [dict(), dict(U=F(-1)), dict(T=-H, P=F(1, 4), V=-H)]
    for th in points:
        theta = {g: F(0) for g in box.names}
        theta.update(th)
        b = prob.rhs(box.shift(theta))
        rows = [(prob.A[r], b[r]) for r in prob.common]
        poly = Polyhedron(rows, prob.n)
        best, leaves, feasible = None, 0, 0
        t = time.time()
        for combo in itertools.product(*prob.disj):
            leaves += 1
            extra = [(prob.A[r], b[r]) for r in combo]
            fixed, vals, ok = {}, [], True
            for j, tvar in enumerate(prob.order):
                r = poly.maximize({tvar: 1.0}, fixed, extra)
                if not r.optimal:
                    ok = False
                    break
                vals.append(r.value)
                fixed[tvar] = r.value
                if best is not None and vals[j] < best[j] - TOL:     # lex-worse than the incumbent: drop the leaf
                    ok = None
                    break
                if best is not None and vals[j] > best[j] + TOL:
                    best = None                                         # strictly better from here on
            if ok is False:
                continue
            feasible += 1
            if ok and (best is None or vals > best):
                best = vals
        exact = prob.union(b)
        agree = exact is not None and all(abs(float(a) - h) < TOL for a, h in zip(exact["vals"], best))
        log(f"- MLP-Adam at {({g: str(v) for g, v in th.items()}) or 'nominal'}: brute force over {leaves} leaves ({feasible} feasible) = "
            f"{[round(v, 6) for v in best]}; exact branch and bound = {[str(v) for v in exact['vals']]}; agree: {agree} ({time.time() - t:.0f}s)")


main()
