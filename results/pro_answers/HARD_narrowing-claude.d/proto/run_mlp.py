"""MLP-Adam solve 0, P166's six-group box: all 64 subsets O, every test, against the oracle; then the box variants."""
import sys, time
from fractions import Fraction as F
import nlp, param, mlp_box, differential as D

out = open("out/mlp.md", "w")
def log(s=""):
    print(s); out.write(s + "\n"); out.flush()

prob, cap, lex = mlp_box.load()
point = cap["point"]
fields = {**param.lp_fields(prob), **param.unit_fields(prob)}
focus = ["sigma[W_in]", "mu[W_in]", "sigma[W_h1]", "mu[W_h1]", "unit_lr[W_in]", "unit_lr[W_h1]", "sigma[W_out]", "mu[W_out]"]
log("fields: " + ", ".join(fields))
all_viol = {}
for label, two in [("one-sided E, T (P166's box)", ()), ("T two-sided [-1/2, 1/2]", ("T",)), ("E two-sided [-1/2, 1/2]", ("E",)),
                   ("E and T two-sided", ("E", "T"))]:
    box = mlp_box.box(two)
    t = time.time()
    tests = ["corner", "corner_unguarded", "cert_const", "cert_corner", "basis", "split", "component", "dual_only"]
    res = D.differential(prob, box, fields, lex, point, steps=4, budget=200, log=log,
                         tests=tests[:6] + ["prefix_split"] * (not two) + tests[6:])
    if not two:
        bad = sum(1 for pt, (m, v) in res["table"].items() if m != "union" or v != mlp_box.formula3(dict(zip(box.names, pt))))
        log(f"grid vs formula (3): {bad} mismatches on {len(res['table'])} points")
    viol = D.report(res, "MLP-Adam solve 0, box: " + label, focus, log)
    all_viol[label] = {n: v for n, v in viol.items() if v}
    if not two or two == ("E", "T"):
        D.table_by_O(res, focus, log)
    full = res["cells"][tuple(box.names)]
    U_alone, T_alone = res["truth"][("U",)], res["truth"][("T",)]
    log("\nNegative controls on this box:")
    log(f"- row 16 at -2 (O = U): oracle moves mu[W_h1]: {'mu[W_h1]' not in U_alone}; the dual-support-only control certifies it: "
        f"{'mu[W_h1]' in res['rows'][('dual_only', ('U',))]}; real tests certifying it: "
        f"{[n for n in tests[:7] if 'mu[W_h1]' in res['rows'][(n, ('U',))]] or 'none'}")
    log(f"- rows 3/9/13 at +1/2 (O = T): oracle moves sigma[W_h1]: {'sigma[W_h1]' not in T_alone}; the control certifies it: "
        f"{'sigma[W_h1]' in res['rows'][('dual_only', ('T',))]}; real tests certifying it: "
        f"{[n for n in tests[:7] if 'sigma[W_h1]' in res['rows'][(n, ('T',))]] or 'none'}")
    log(f"\nFull box: {full[0]} certified cells, {full[1]} open, {full[2]} distinct affine pieces. Wall {time.time() - t:.1f}s.")
log("\n### Violations by test (expected: only the two unsound controls)\n")
for label, v in all_viol.items():
    for n, items in v.items():
        log(f"- {label}: {D.LABEL[n]}: {len(items)}; e.g. " + "; ".join(f"O={''.join(O)} {f}" for O, f in items[:6]))
