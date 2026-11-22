"""The toys of the referee reports, each through the tests and the oracle."""
import sys, time
from fractions import Fraction as F
import nlp, param, differential as D
from nlp import Problem

out = open("out/toys.md", "w")
def log(s=""):
    print(s); out.write(s + "\n"); out.flush()

TESTS = ["corner", "corner_unguarded", "basis", "split", "prefix_split", "component", "endpoint_field", "single_toggle"]


def run(title, prob, box, expect=None, budget=200, steps=8):
    fields = param.lp_fields(prob)
    res = D.differential(prob, box, fields, None, None, steps=steps, budget=budget, tests=TESTS, log=lambda s: None)
    viol = D.report(res, title, list(fields), log)
    D.table_by_O(res, list(fields), log)
    full = res["cells"][tuple(box.names)]
    log(f"\nnominal {res['nominal'][0]} {[str(v) for v in res['nominal'][1] or []]}; full box: {full[0]} cells, {full[1]} open, {full[2]} pieces")
    return res, viol


def fallback():
    """P166 (b): stability 0 <= x <= 2, desideratum x >= z, max -x; z = -theta in [0, 3]."""
    prob = Problem(2, [({0: 1}, 2), ({0: -1}, 0), ({0: 1, 1: 1}, 0), ({0: -1, 1: -1}, 0), ({0: -1}, 0)], [], [1], stab=4,
                   names=["x", "minus_x"])
    return prob, param.Box(dict(Z=[4]), dict(Z=(-3, 0)))


def unbounded_leaf(control=False):
    """P305 (c): x <= 0, {y <= 0 | x <= -1}, order (x, y); control: second alternative x <= 0."""
    prob = Problem(2, [({0: 1}, 0)], [[({1: 1}, 0), ({0: 1}, 0 if control else -1)]], [0, 1], names=["x", "y"])
    return prob, param.Box(dict(A=[0]), dict(A=(-F(1, 2), F(1, 2))))


def endpoints():
    """P166 verdict 6: x <= t, y <= x, y <= 2 - x; t in [0, 2]."""
    prob = Problem(2, [({0: 1}, 0), ({1: 1, 0: -1}, 0), ({1: 1, 0: 1}, 2)], [], [0, 1], names=["x", "y"])
    return prob, param.Box(dict(T=[0]), dict(T=(0, 2)))


def coupling():
    """P153 (b)4: x <= a, x + y <= 1, y <= 1; a in [0, 1]."""
    prob = Problem(2, [({0: 1}, 0), ({0: 1, 1: 1}, 1), ({1: 1}, 1)], [], [0, 1], names=["x", "y"])
    return prob, param.Box(dict(A=[0]), dict(A=(0, 1)))


def duplicates():
    """Duplicate rows: x <= a, x <= b, each weakened on [0, 1]; plus an unrelated z <= 0."""
    prob = Problem(2, [({0: 1}, 0), ({0: 1}, 0), ({1: 1}, 0)], [], [0, 1], names=["x", "z"])
    return prob, param.Box(dict(A=[0], B=[1]), dict(A=(0, 1), B=(0, 1)))


def jump():
    """P305 verdict 5 (as rows): x <= theta, 0 <= y <= 1, {y <= 0 | x <= 0}; theta in [-1, 1]."""
    prob = Problem(2, [({0: 1}, 0), ({1: 1}, 1), ({1: -1}, 0)], [[({1: 1}, 0), ({0: 1}, 0)]], [0, 1], names=["x", "y"])
    return prob, param.Box(dict(T=[0]), dict(T=(-1, 1)))


def tent(k, tail=True):
    """P305 verdict 4: x_0 <= t, 0 <= x_i <= min(2 x_{i-1}, 2 - 2 x_{i-1}); then an unrelated z <= 0; t in [0, 1]."""
    rows = [({0: 1}, 0)]
    for i in range(1, k + 1):
        rows += [({i: -1}, 0), ({i: 1, i - 1: -2}, 0), ({i: 1, i - 1: 2}, 2)]
    n = k + 1
    if tail:
        rows.append(({n: 1}, 0))
        n += 1
    prob = Problem(n, rows, [], list(range(n)), names=[f"x{i}" for i in range(k + 1)] + ["z"] * tail)
    return prob, param.Box(dict(T=[0]), dict(T=(0, 1)))


if __name__ == "__main__":
    viols = {}
    log("### Toy: unbounded losing leaf (P305 c)\n")
    for label, control in (("x <= 0, {y <= 0 | x <= -1}", False), ("control x <= 0, {y <= 0 | x <= 0}", True)):
        prob, box = unbounded_leaf(control)
        res = prob.union(prob.b0)
        log(f"- {label}: lex max over the union = {[str(v) for v in res['vals']]}; modelled engine outcome = {prob.engine(prob.b0)[0]} "
            "(executed on the engine through `solve._solve_axis`: raises `Unbounded` in both cases)")
    for name, (prob, box) in [("fallback (P166 b)", fallback()),
                              ("endpoints miss (P166 v6)", endpoints()), ("coupling x<=a, x+y<=1, y<=1 (P153)", coupling()),
                              ("duplicate rows (joint dependence)", duplicates()), ("union jump (P305 v5)", jump())]:
        res, viol = run("Toy: " + name, prob, box)
        viols[name] = {n: v for n, v in viol.items() if v}
    log("\n### Tent-map chain (P305 verdict 4): cells against k\n")
    log("| k | pieces of the full solution | certified cells | open | cell attempts | exact LPs | theta-LPs | s | I4 budget 16 certifies | component test certifies |")
    log("|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for k in range(1, 8):
        prob, box = tent(k)
        fields = param.lp_fields(prob)
        nominal = prob.engine(prob.b0)
        before, t = dict(nlp.COUNT), time.time()
        done, opened = param.decompose(prob, box, budget=100000)
        dt = time.time() - t
        pieces = {tuple((a[0], tuple(sorted(a[1].items()))) for a in c["vals"]) for _, c in done if not _.eqs}
        small = param.test_split(prob, box, ["T"], fields, nominal[1], budget=16)
        comp = param.test_component(prob, box, ["T"], fields, nominal[1])
        log(f"| {k} | {len(pieces)} | {len(done)} | {len(opened)} | {nlp.COUNT['cells'] - before['cells']} | {nlp.COUNT['lp'] - before['lp']} | "
            f"{nlp.COUNT['theta_lp'] - before['theta_lp']} | {dt:.2f} | {sorted(small) or '-'} | {sorted(comp) or '-'} |")
    log("\n### Violations on the toys (expected: only unguarded / control tests)\n")
    for name, v in viols.items():
        for n, items in v.items():
            log(f"- {name}: {D.LABEL[n]}: " + "; ".join(f"O={''.join(O)} {f}" for O, f in items))
