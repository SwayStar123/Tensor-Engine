"""F200-G43 referee check: 'criterion-free' coefficients and the stage-dual sign test, on exact-rational hand LPs.

Pure Python (Fractions, Fourier-Motzkin with multipliers); imports nothing from the engine. `python fleet/G43/check.py`.
A row is (form, bound): form . x <= bound, as `tensor_engine.lp.Row`. A stage dual is the engine's
(`solve._lexicographic_solve`): y >= 0 with y.A = e_k off the fixed coordinates; lam_j = -(y.A)_j on an earlier
objective j, so x_k <= y.b + sum_j lam_j x_j on the whole feasible set.
"""
from fractions import Fraction as F
from itertools import permutations, product

INF = "unbounded"


def row(bound, **coeffs):
    return ({v: F(c) for v, c in coeffs.items()}, F(bound))


def _tracked(rows):
    return [(dict(form), bound, {r: F(1)}) for r, (form, bound) in enumerate(rows)]


def _eliminate(rows, var):
    pos = [r for r in rows if r[0].get(var, 0) > 0]
    neg = [r for r in rows if r[0].get(var, 0) < 0]
    out = [r for r in rows if not r[0].get(var, 0)]
    for pf, pb, pm in pos:
        for nf, nb, nm in neg:
            s, t = 1 / pf[var], -1 / nf[var]
            form = {}
            for f, w in ((pf, s), (nf, t)):
                for v, c in f.items():
                    form[v] = form.get(v, F(0)) + w * c
            mult = {}
            for m, w in ((pm, s), (nm, t)):
                for r, y in m.items():
                    mult[r] = mult.get(r, F(0)) + w * y
            out.append(({v: c for v, c in form.items() if c}, s * pb + t * nb, mult))
    seen, kept = set(), []
    for form, bound, mult in out:
        if not form and bound >= 0:
            continue
        key = (tuple(sorted(form.items())), bound)
        if key not in seen:
            seen.add(key)
            kept.append((form, bound, mult))
    return kept


def project(rows, keep):
    """Fourier-Motzkin projection onto ``keep``; every derived row carries its multipliers on the input rows."""
    rows = _tracked(rows)
    for var in sorted({v for form, _, _ in rows for v in form} - set(keep)):
        rows = _eliminate(rows, var)
    return rows


def fix(rows, fixed):
    return [({v: c for v, c in form.items() if v not in fixed},
             bound - sum(c * fixed[v] for v, c in form.items() if v in fixed)) for form, bound in rows]


def maximum(rows, form, fixed=None):
    """max form . x over the rows (exact); None if infeasible, INF if unbounded."""
    rows = fix(rows, fixed or {}) + [({"_t": F(1), **{v: -F(c) for v, c in form.items() if v not in (fixed or {})}},
                                      sum(F(c) * (fixed or {}).get(v, 0) for v, c in form.items()))]
    out = project(rows, ["_t"])
    if any(not f and b < 0 for f, b, _ in out):
        return None
    ups = [b / f["_t"] for f, b, _ in out if f.get("_t", 0) > 0]
    return min(ups) if ups else INF


def lex(rows, order):
    """The lexicographic maximum (the engine's stages); None if infeasible."""
    fixed = {}
    for v in order:
        value = maximum(rows, {v: 1}, fixed)
        if value is None:
            return None
        assert value != INF, f"{v} unbounded"
        fixed[v] = value
    return fixed


def lex_union(rows, disjunctions, order):
    """`desiderata.enforce`: the largest leaf maximum; returns (point, winning leaf rows)."""
    best = None
    for choice in product(*disjunctions):
        leaf = rows + list(choice)
        point = lex(leaf, order)
        if point is not None and (best is None or [point[v] for v in order] > [best[0][v] for v in order]):
            best = (point, leaf)
    return best


def stage_duals(rows, order, point):
    """Per stage k: every optimal dual FM finds (the tight facets of the projection onto x_k and the earlier
    objectives), as {earlier objective: lam}. Each is checked as a certificate."""
    out = {}
    for k, target in enumerate(order):
        earlier = order[:k]
        found = []
        for form, bound, mult in project(rows, [target, *earlier]):
            c = form.get(target, F(0))
            if c <= 0:
                continue
            lam = {j: -form.get(j, F(0)) / c for j in earlier if form.get(j, 0)}
            if bound / c + sum(l * point[j] for j, l in lam.items()) != point[target]:
                continue
            assert all(y >= 0 for y in mult.values())
            combined = {}
            for r, y in mult.items():
                for v, a in rows[r][0].items():
                    combined[v] = combined.get(v, F(0)) + y * a / c
            assert {v: a for v, a in combined.items() if a and v not in earlier} == {target: 1}
            if lam not in found:
                found.append(lam)
        assert found, f"no tight dual for {target}"
        out[target] = found
    return out


def sign_class(lam):
    if not lam:
        return "criterion-free"
    return "order-dependent" if any(l < 0 for l in lam.values()) else "free given upstream-first"


def c2(duals):
    """The sign test per coefficient, for every optimal dual a solver may return: a set of verdicts each."""
    return {k: sorted({sign_class(lam) for lam in found}) for k, found in duals.items()}


def by_order(rows, objectives, disjunctions=()):
    """Every priority order's value of each objective (all are strictly monotone criteria)."""
    values = {v: set() for v in objectives}
    for order in permutations(objectives):
        point = lex_union(rows, disjunctions, list(order))[0]
        for v in objectives:
            values[v].add(point[v])
    return values


def greatest(rows, objectives, disjunctions=()):
    """The greatest element of the projection onto ``objectives`` (coordinate maxima jointly feasible), else None."""
    leaves = [rows + list(choice) for choice in product(*disjunctions)]
    leaves = [leaf for leaf in leaves if maximum(leaf, {}) is not None]
    top = {v: max(maximum(leaf, {v: 1}) for leaf in leaves) for v in objectives}
    return top if any(maximum(leaf, {}, top) is not None for leaf in leaves) else None


def fibre_free(rows, objectives, K):
    """The exact per-coefficient condition (polyhedron): pi_K has a greatest element g, and every x in S is dominated
    on the other objectives by a point of S with x_K = g. Equivalent to: every strictly monotone criterion with a
    maximiser selects x_K = g (REPORT section 1)."""
    g = greatest(rows, K)
    if g is None:
        return False
    rest = [v for v in objectives if v not in K]
    shadow = [({f"z{v}": F(1), v: F(-1)}, F(0)) for v in rest]
    facets = project(fix(rows + shadow, g), [f"z{v}" for v in rest])
    if any(not form for form, _, _ in facets):
        return False
    return all(maximum(rows, {v[1:]: c for v, c in form.items()}) <= bound for form, bound, _ in facets)


def show(title, rows, order, objectives=None, disjunctions=()):
    objectives = objectives or order
    point, leaf = lex_union(rows, list(disjunctions), order)
    duals = stage_duals(leaf, order, point)
    print(f"\n== {title}")
    print("   engine order", order, "->", {v: str(point[v]) for v in order})
    print("   stage duals (lam on earlier objectives):",
          {k: [{j: str(l) for j, l in lam.items()} for lam in found] for k, found in duals.items()})
    print("   C2 sign verdicts:", c2(duals))
    values = by_order(rows, objectives, disjunctions)
    print("   values over all priority orders:", {v: sorted(map(str, s)) for v, s in values.items()})
    top = greatest(rows, objectives, disjunctions)
    print("   greatest element:", None if top is None else {v: str(x) for v, x in top.items()})
    return point, c2(duals), values, top


# --- E0: the theorem's true case. Chain, all lam >= 0 -> greatest element -> every order agrees.
rows = [row(1, a=1), row(F(1, 2), b=1, a=-1), row(F(-1, 4), c=1, b=-1, a=-1)]
point, verdict, values, top = show("E0 monotone chain (theorem holds)", rows, ["a", "b", "c"])
assert top == point and all(len(s) == 1 for s in values.values())
assert all(v != ["order-dependent"] for v in verdict.values())
assert maximum(rows, {"a": 1, "b": 2, "c": 3}) == point["a"] + 2 * point["b"] + 3 * point["c"]   # a linear criterion
# weakly monotone criteria do not select it: min(a, b) on {a <= 1, b <= 2} is maximal at (1, 1) and at (1, 2)
box = [row(1, a=1), row(2, b=1)]
assert greatest(box, ["a", "b"]) == {"a": 1, "b": 2} and min(1, 1) == min(1, 2)
assert maximum(box, {}, {"a": F(1), "b": F(1)}) is not None

# --- E1: a greatest element of a SUBSET's projection is not enough. lam^a is empty, a = max_S a, yet b-first moves a.
rows = [row(1, a=1), row(1, b=1), row(1, a=1, b=1)]
point, verdict, values, top = show("E1 subset greatest element (claim false per coefficient)", rows, ["a", "b"])
assert verdict["a"] == ["criterion-free"] and greatest(rows, ["a"]) == {"a": 1} == {"a": point["a"]}
assert values["a"] == {F(0), F(1)} and top is None and not fibre_free(rows, ["a", "b"], ["a"])

# --- E2: the sign of a stage dual is not canonical (degenerate stage): both verdicts for one coefficient.
rows = [row(1, a=1), row(1, b=1), row(2, a=1, b=1)]
point, verdict, values, top = show("E2 degenerate dual (negative sign proves nothing)", rows, ["a", "b"])
assert verdict["b"] == ["criterion-free", "order-dependent"] and top == point == {"a": 1, "b": 1}
assert fibre_free(rows, ["a", "b"], ["b"])

# --- E3: disjunctive desideratum. The winning leaf's duals are all lam = 0; the union has no greatest element.
rows, disj = [row(2, a=1), row(2, b=1)], [[row(0, a=1), row(0, b=1)]]
point, verdict, values, top = show("E3 disjunction (winning-leaf duals unsound)", rows, ["a", "b"], disjunctions=disj)
assert point == {"a": 2, "b": 0} and verdict == {"a": ["criterion-free"], "b": ["criterion-free"]}
assert top is None and values == {"a": {F(0), F(2)}, "b": {F(0), F(2)}}
# E3b: the theorem itself survives a union: with b <= -1 the union has a greatest element and every order takes it.
rows_b = [row(2, a=1), row(-1, b=1)]
point, verdict, values, top = show("E3b disjunction with a greatest element", rows_b, ["a", "b"], disjunctions=disj)
assert top == point == {"a": 2, "b": -1} and all(len(s) == 1 for s in values.values())

# --- E4: depth. m = branch multiplier exponent in L, u = per-block update exponent. Forward sum of L incoherent
# blocks: m + 1/2 <= 0; the L coherent (depth-tied) writes: m + u + 1 <= 0; u <= 0. alpha = 1/2 against alpha = 1.
rows = [row(F(-1, 2), m=1), row(-1, m=1, u=1), row(0, u=1)]
point, verdict, values, top = show("E4 depth trade (alpha 1/2 vs 1)", rows, ["m", "u"])
assert point == {"m": F(-1, 2), "u": F(-1, 2)} and verdict == {"m": ["criterion-free"], "u": ["order-dependent"]}
assert values["m"] == {F(-1, 2), F(-1)} and not fibre_free(rows, ["m", "u"], ["m"])

# --- E4b: tying. a = b (one rule shared by two tied coefficients), b trades with c. The tie carries the trade to a.
rows = [row(1, a=1), row(0, a=1, b=-1), row(0, b=1, a=-1), row(2, b=1, c=1), row(5, c=1)]
point, verdict, values, top = show("E4b tie a = b, b + c <= 2", rows, ["a", "b", "c"])
assert verdict == {"a": ["criterion-free"], "b": ["free given upstream-first"], "c": ["order-dependent"]}
assert values["a"] == values["b"] == {F(1), F(-3)}
assert lex(rows, ["c", "a", "b"])["b"] == -3        # a before b ("upstream first" for b), b still moves
assert not fibre_free(rows, ["a", "b", "c"], ["a"]) and not fibre_free(rows, ["a", "b", "c"], ["a", "b"])

# --- E5: hidden row. a <= b is in no stage dual, so a is isolated in the dual sign graph (even flagging both ends
# of a negative lam and closing transitively leaves it clean), and a is at its maximum over S ("determined").
rows = [row(1, a=1), row(0, a=1, b=-1), row(1, b=1), row(2, b=1, c=1), row(5, c=1)]
point, verdict, values, top = show("E5 hidden row a <= b", rows, ["a", "b", "c"])
assert verdict["a"] == ["criterion-free"] and "criterion-free" in verdict["b"]
assert maximum(rows, {"a": 1}) == point["a"] == 1 and lex(rows, ["c", "b", "a"])["a"] == -3
assert not fibre_free(rows, ["a", "b", "c"], ["a"])
# E5b: without the hidden row a really is criterion-free while b, c trade: per-coefficient classes exist, and the
# fibre condition (not a sign) separates E5 from E5b; the stage duals of a are identical in both.
rows_b = [r for r in rows if r != row(0, a=1, b=-1)]
point, verdict_b, values, top = show("E5b same duals, no hidden row", rows_b, ["a", "b", "c"])
assert verdict_b["a"] == verdict["a"] and values["a"] == {F(1)} and top is None
assert fibre_free(rows_b, ["a", "b", "c"], ["a"]) and not fibre_free(rows_b, ["a", "b", "c"], ["b"])

# --- E6: exchange through a bound variable t (a <= t <= 1; a desideratum-style row reads t from below:
# a + b - t <= 1). Over the LP set S (t slack) a and b trade; over the exact set (t = a) they do not.
rows = [row(0, a=1, t=-1), row(1, t=1), row(1, a=1, b=1, t=-1), row(3, b=1)]
point, verdict, values, top = show("E6 relaxed bound variable: LP set S", rows, ["a", "b"])
assert verdict["b"] == ["order-dependent"] and values["a"] == {F(1), F(-1)}
exact = rows + [row(0, t=1, a=-1)]
point_e, verdict_e, values_e, top_e = show("E6 exact set (t = a)", exact, ["a", "b"])
assert point_e == point == top_e and all(len(s) == 1 for s in values_e.values())
witness = lex(rows, ["b", "a"])
assert maximum(exact, {}, witness) is None            # the trade's witness point is not exact

# --- E7: exchange of two siblings through a product's bound variable t (a + b <= t <= 0), each capped at 1. The
# engine ships the orders' mean (solve.py module docstring); the walk order's duals call a criterion-free at 1.
rows = [row(1, a=1), row(1, b=1), row(0, a=1, b=1, t=-1), row(0, t=1)]
point, verdict, values, top = show("E7 sibling exchange through t", rows, ["a", "b"])
other = lex(rows, ["b", "a"])
mean = {v: (point[v] + other[v]) / 2 for v in ("a", "b")}
assert verdict["a"] == ["criterion-free"] and point["a"] == 1 and mean == {"a": 0, "b": 0}
assert maximum(rows, {}, mean) is not None            # the midpoint is feasible, and no order's stage optimum

# --- The sound core of C2: all lam >= 0 (for some dual choice) on one polyhedron => the point is the greatest element.
for case in ([row(1, a=1), row(F(1, 2), b=1, a=-1), row(F(-1, 4), c=1, b=-1, a=-1)],
             [row(1, a=1), row(1, b=1), row(2, a=1, b=1)]):
    order = sorted({v for form, _ in case for v in form})
    point = lex(case, order)
    duals = stage_duals(case, order, point)
    assert all(any(all(l >= 0 for l in lam.values()) for lam in found) for found in duals.values())
    assert greatest(case, order) == point
print("\nall checks passed")
