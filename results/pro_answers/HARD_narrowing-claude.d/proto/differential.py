"""The differential: every test on every subset O of a box's groups against the oracle (grid + confirmed witnesses)."""
import itertools, time, json
from fractions import Fraction as F
import nlp, param, oracle

TESTS = ["corner", "corner_unguarded", "cert_const", "cert_corner", "basis", "split", "prefix_split", "component", "dual_only", "endpoint_field", "single_toggle"]
LABEL = dict(corner="(a) corner + guard", corner_unguarded="(a0) corner, no guard", cert_const="(c1) I2 stored cert, const witness",
             cert_corner="(c2) I2 stored bounds + tight-corner witness", basis="(b) I1 one cell", split="(d) I4 split",
             prefix_split="(e) I4 per prefix", component="(f) component + guard", endpoint_field="CONTROL endpoint-field (unsound)", single_toggle="CONTROL single-toggle (unsound)", dual_only="CONTROL dual-support-only (unsound)")


def run_test(name, prob, box, O, fields, nominal, lex, point, budget):
    if name == "corner":
        return param.test_corner(prob, box, O, fields, nominal[1])
    if name == "corner_unguarded":
        return param.test_corner(prob, box, O, fields, nominal[1], guard=False)
    if name == "cert_const":
        return param.test_cert_const(prob, box, O, fields, nominal[1], lex, point)
    if name == "cert_corner":
        return param.test_cert_corner(prob, box, O, fields, nominal[1], lex, point)
    if name == "basis":
        return param.test_basis(prob, box, O, fields, nominal[1])
    if name == "split":
        return param.test_split(prob, box, O, fields, nominal[1], budget=budget)
    if name == "prefix_split":
        return param.test_prefix_split(prob, box, O, fields, nominal[1], budget=budget)
    if name == "component":
        return param.test_component(prob, box, O, fields, nominal[1])
    if name == "endpoint_field":
        return param.control_endpoint_field(prob, box, O, fields, nominal[1])
    if name == "single_toggle":
        return param.control_single_toggle(prob, box, O, fields, nominal[1])
    if name == "dual_only":
        return param.control_dual_only(prob, box, O, fields, nominal[1], lex, point)


def exact_oracle(prob, box, O, fields, nominal, table_bad, budget=5000):
    """Invariant fields on the box of O: grid-invariant, and no cell of the unbudgeted decomposition moves the field at
    its interior point (each such move is confirmed by a direct solve at that point).
    Returns (invariant, cells, open, pieces, disagreements between grid and decomposition)."""
    sub = box.sub(O)
    done, opened = param.decompose(prob, sub, budget=budget)
    inv = oracle.invariant(table_bad, O)
    sym_moved = set()
    for cell, c in done:
        theta = c["theta"]
        direct = prob.engine(prob.rhs(sub.shift(theta)))
        assert direct[0] == c["mode"], (O, theta, direct[0], c["mode"])
        cellvals = [param.aff_eval(a, theta) for a in c["vals"]]
        assert tuple(cellvals) == direct[1], (O, theta)
        for f, form in fields.items():
            if direct[0] != nominal[0] or param.field_value(form, direct[1]) != param.field_value(form, nominal[1]):
                sym_moved.add(f)
            elif param.field_aff(form, c["vals"])[1] and c["mode"] == "union" and not cell.eqs:
                raise AssertionError(("affine field with nonzero slope equal to nominal at a generic point", O, f))
    pieces = {(c["mode"], tuple((a[0], tuple(sorted(a[1].items()))) for a in c["vals"])) for cell, c in done if not cell.eqs}
    grid_only = (set(fields) - inv) - sym_moved if not opened else set()      # grid says moved, cells say not
    cells_only = sym_moved & inv                                              # cells found a move the grid missed
    return inv - sym_moved, len(done), len(opened), len(pieces), dict(grid_only=sorted(grid_only), cells_only=sorted(cells_only))


def differential(prob, box, fields, lex, point, steps=4, budget=200, tests=TESTS, subsets=None, log=print, oracle_budget=5000):
    names = box.names
    nominal = prob.engine(prob.b0)
    t = time.time()
    table = oracle.grid(prob, box, steps)
    bad = oracle.moved(table, box, fields, nominal)
    log(f"grid oracle: {len(table)} points, {time.time() - t:.1f}s; modes {sorted({m for m, _ in table.values()})}")
    if subsets is None:
        subsets = [tuple(c) for k in range(len(names) + 1) for c in itertools.combinations(names, k)]
    rows, cost = {}, {n: dict(lp=0, pivots=0, theta_lp=0, cells=0, sec=0.0) for n in tests}
    truth, cellinfo, disagree = {}, {}, {}
    for O in subsets:
        truth[O], nc, no, npieces, dis = exact_oracle(prob, box, O, fields, nominal, bad, oracle_budget)
        cellinfo[O] = (nc, no, npieces)
        if dis["grid_only"] or dis["cells_only"] or no:
            disagree[O] = dict(dis, open=no)
        for name in tests:
            before = dict(nlp.COUNT)
            t = time.time()
            rows[(name, O)] = run_test(name, prob, box, O, fields, nominal, lex, point, budget)
            cost[name]["sec"] += time.time() - t
            for k in ("lp", "pivots", "theta_lp", "cells"):
                cost[name][k] += nlp.COUNT[k] - before[k]
    return dict(names=names, nominal=nominal, subsets=subsets, rows=rows, truth=truth, cost=cost, cells=cellinfo,
                disagree=disagree, table=table, bad=bad, fields=fields)


def report(res, title, focus=None, log=print):
    names, fields = res["names"], res["fields"]
    tests = sorted({n for n, _ in res["rows"]}, key=TESTS.index)
    subsets = res["subsets"]
    focus = focus or list(fields)
    log(f"\n### {title}\n")
    log(f"Oracle disagreements (grid vs cells) or open cells: {res['disagree'] or 'none'}\n")
    log("| test | sound? (certified but moving) | certified pairs | missed pairs (invariant, not certified) | exact LPs | pivots | theta-LPs | cell attempts | s |")
    log("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    total = sum(len(res["truth"][O]) for O in subsets)
    viol = {}
    for n in tests:
        v = [(O, f) for O in subsets for f in sorted(res["rows"][(n, O)] - res["truth"][O])]
        viol[n] = v
        cert = sum(len(res["rows"][(n, O)] & res["truth"][O]) for O in subsets)
        c = res["cost"][n]
        log(f"| {LABEL[n]} | {'SOUND' if not v else f'**{len(v)} VIOLATIONS**'} | {cert} | {total - cert} | {c['lp']} | {c['pivots']} | {c['theta_lp']} | {c['cells']} | {c['sec']:.2f} |")
    log(f"\n(pairs = (O, field) over {len(subsets)} subsets O and {len(fields)} fields; the oracle has {total} invariant pairs.)\n")

    def supports(cert_of):
        out = {}
        for f in focus:
            ok = [frozenset(names) - frozenset(O) for O in subsets if f in cert_of(O)]
            out[f] = sorted(("".join(g for g in names if g in R) or "{}" for R in ok if not any(S < R for S in ok)), key=lambda r: (len(r), r))
        return out

    if len(subsets) == 2 ** len(names):
        sup = {"ORACLE": supports(lambda O: res["truth"][O])}
        for n in tests:
            sup[LABEL[n]] = supports(lambda O, n=n: res["rows"][(n, O)])
        log("Inclusion-minimal supports (R such that the field is certified with every group outside R free); `-` = never certified:\n")
        log("| field | " + " | ".join(sup) + " |")
        log("|---|" + "---|" * len(sup))
        for f in focus:
            log(f"| {f} | " + " | ".join(", ".join(sup[k][f]) or "-" for k in sup) + " |")
    return viol


def table_by_O(res, focus, log=print):
    names = res["names"]
    tests = sorted({n for n, _ in res["rows"]}, key=TESTS.index)
    short = {f: i for i, f in enumerate(focus)}
    log("\nPer O: fields certified invariant (by index: " + ", ".join(f"{i}={f}" for f, i in short.items()) + "); cells = certified cells / distinct affine pieces of the exact solution on the box of O.\n")
    log("| O (free groups) | cells/pieces | ORACLE | " + " | ".join(LABEL[n].split()[0] for n in tests) + " |")
    log("|---|---|---|" + "---|" * len(tests))
    for O in res["subsets"]:
        cell = res["cells"][O]
        f2 = lambda s: "".join(str(short[f]) for f in focus if f in s) or "-"
        log(f"| {''.join(O) or '{}'} | {cell[0]}/{cell[2]} | {f2(res['truth'][O])} | " + " | ".join(f2(res["rows"][(n, O)]) for n in tests) + " |")


def spot_check(prob, box, done, opened, points):
    """Every point: each certified cell that contains it off the cell's excluded faces gives the direct solve's mode
    and values, and (with no open cell) at least one does. Returns (checked, covering failures, value mismatches)."""
    uncovered, wrong = [], []
    for theta in points:
        direct = prob.engine(prob.rhs(box.shift(theta)))
        hit = 0
        for cell, c in done:
            if not cell.contains(theta) or any(param.aff_eval(h, theta) == 0 for h in c["faces"]):
                continue
            hit += 1
            if direct[0] != c["mode"] or tuple(param.aff_eval(a, theta) for a in c["vals"]) != direct[1]:
                wrong.append((theta, c["mode"], direct[0]))
        if not hit and not opened:
            uncovered.append(theta)
    return len(points), uncovered, wrong


def sample_points(box, n, seed=0, steps=4):
    """All grid points (if few) or a random sample of them, plus random rational points of the box."""
    import random
    rng = random.Random(seed)
    vals = oracle.grid_values(box, steps)
    pts = [{g: rng.choice(vals[g]) for g in box.names} for _ in range(n)]
    pts += [{g: box.bounds[g][0] + (box.bounds[g][1] - box.bounds[g][0]) * F(rng.randint(0, 1000), 1000) for g in box.names}
            for _ in range(n)]
    return pts
