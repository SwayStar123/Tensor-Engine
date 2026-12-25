"""F200-V21: computational check of the coincidence theorem on logged axis solves.

Per `_solve_axis` call of a derivation's final solve, classify each maximised variable by the signs of its stage dual
(v <= beta - sum_u g_u x_u over earlier-fixed u), then re-solve under permuted orders, permuted desiderata tuples and
two strictly monotone rival criteria, and report which variables move.

usage: python fleet/V21/coincidence.py NAME OUT.json
"""
import itertools
import json
import random
import sys
import time
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from tensor_engine import ADAM, MUON, SGD, derive_for, solve
from tensor_engine import lp
from tensor_engine.model_zoo import models as M

GRAPHS = {
    "MlpSgd": lambda: derive_for(M.mlp(), SGD),
    "MlpAdam": lambda: derive_for(M.mlp(), ADAM),
    "MlpMuon": lambda: derive_for(M.mlp(), MUON),
    "MlpPositionsAdam": lambda: derive_for(M.mlp_with_positions(), ADAM),
    "TransformerAdam": lambda: derive_for(M.transformer(), ADAM),
    "DeepTransformerAdam": lambda: derive_for(M.deep_transformer(), ADAM, init_independent_of=("depth",)),
    "AttentionScaledAdam": lambda: derive_for(M.attention_block("scaled"), ADAM),
    "DeepTiedAdam": lambda: derive_for(M.deep_transformer(tied=True), ADAM, init_independent_of=("depth",)),
    "PrenormTanhHalfSgd": lambda: derive_for(M.prenorm_tanh_stack(Fraction(1, 2)), SGD),
    "GptAdam": lambda: derive_for(M.gpt(), ADAM),
}
PERMS, TOL, BOX, BUDGET = 6, 1e-6, 10.0, 1500.0
FAILURES = (solve.Infeasible, solve.Unbounded, solve.CaseSplitLimitError, solve.CertificateValidationError)


def weights_of(axis):
    return {axis: Fraction(1)} if isinstance(axis, str) else axis


def exact_rows(exprs, variables, axis):
    index = {v: i for i, v in enumerate(variables)}
    return [exact for _, exact in solve._row_entries(exprs, index, weights_of(axis))]


def branch(call, targets):
    """Rows of one polyhedron of the union whose lexicographic maximum is the call's solution (None: not found)."""
    plain = [(d.alternatives[0], d.why) for d in call.desiderata if len(d.alternatives) == 1]
    choices = [d for d in call.desiderata if len(d.alternatives) > 1]
    base = list(call.rows) + plain
    if 4 ** len(choices) > 4096:
        choices, skipped = [], True
    for picks in itertools.islice(itertools.product(*(d.alternatives for d in choices)), 256):
        rows = base + [(alt, "desideratum alternative") for alt in picks]
        try:
            got = solve._lexicographic_solve(rows, call.variables, call.order, call.axis, call.pinned)
        except FAILURES:
            continue
        if all(got[v] == call.solution[v] for v in targets):
            return rows
    return None


def classify(rows, call, targets):
    """v -> (class, favourable parents, unfavourable parents) from the engine's own exact stage duals."""
    certificates = []
    token = solve._solve_certificates.set(certificates)
    try:
        solve._lexicographic_solve(rows, call.variables, call.order, call.axis, call.pinned)
    finally:
        solve._solve_certificates.reset(token)
    (certificate,) = certificates
    exact = exact_rows([e for e, _ in rows], call.variables, call.axis)
    index = {v: i for i, v in enumerate(call.variables)}
    name = {index[v]: v for v in targets}
    out = {}
    for i, dual in certificate.steps:
        g = lp.combination(exact, dual)
        assert g.get(i) == 1, (call.variables[i], g.get(i))
        good = [name[j] for j, c in g.items() if j != i and j in name and c < 0]
        bad = [name[j] for j, c in g.items() if j != i and j in name and c > 0]
        out[name[i]] = ("order-dependent" if bad else "upstream-first" if good else "criterion-free", good, bad)
    return out


def float_lp(rows, call):
    exact = exact_rows([e for e, _ in rows], call.variables, call.axis)
    n = len(call.variables)
    data, r, c = [], [], []
    for k, (form, _) in enumerate(exact):
        for j, coefficient in form.items():
            data.append(float(coefficient))
            r.append(k)
            c.append(j)
    A = csr_matrix((data, (r, c)), shape=(len(exact), n))
    b = np.array([float(bound) for _, bound in exact])
    bounds = [(None, None)] * n
    for v, value in call.pinned.items():
        if v in call.variables:
            j = call.variables.index(v)
            bounds[j] = (float(value), float(value))
    return A, b, bounds


def rival(rows, call, targets, weight):
    """Per target, the [min, max] over the optimal face of max sum_k weight(k) x_k; boxed below if unbounded."""
    A, b, bounds = float_lp(rows, call)
    index = {v: i for i, v in enumerate(call.variables)}
    cost = np.zeros(len(call.variables))
    for k, v in enumerate(targets):
        cost[index[v]] = -weight(k, len(targets))
    first = linprog(cost, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    boxed = first.status == 3
    if boxed:
        bounds = list(bounds)
        for v in targets:
            bounds[index[v]] = (float(call.solution[v]) - BOX, None)
        first = linprog(cost, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if first.status != 0:
        return {"status": first.message}
    A2 = csr_matrix(np.vstack([A.toarray(), cost]))
    b2 = np.append(b, first.fun + 1e-9 * max(1.0, abs(first.fun)))
    ranges = {}
    for v in targets:
        unit = np.zeros(len(call.variables))
        unit[index[v]] = 1.0
        lo = linprog(unit, A_ub=A2, b_ub=b2, bounds=bounds, method="highs")
        hi = linprog(-unit, A_ub=A2, b_ub=b2, bounds=bounds, method="highs")
        ranges[str(v)] = [lo.fun if lo.status == 0 else None, -hi.fun if hi.status == 0 else None]
    return {"status": "boxed" if boxed else "ok", "ranges": ranges}


def unconditional_max(rows, call, targets):
    A, b, bounds = float_lp(rows, call)
    index = {v: i for i, v in enumerate(call.variables)}
    out = {}
    for v in targets:
        unit = np.zeros(len(call.variables))
        unit[index[v]] = -1.0
        res = linprog(unit, A_ub=A, b_ub=b, bounds=bounds, method="highs")
        out[v] = -res.fun if res.status == 0 else None
    return out


def study(call, rng, deadline):
    targets = [v for v in call.order if v not in call.pinned]
    record = {"axis": str(call.axis), "n": len(targets), "desiderata": len(call.desiderata),
              "disjunctive": sum(len(d.alternatives) > 1 for d in call.desiderata)}
    if not targets:
        return record
    rows = branch(call, targets) if call.desiderata else list(call.rows)
    if rows is None:
        record["skipped"] = "no branch of the desiderata union reproduces the logged solution"
        return record
    classes = classify(rows, call, targets)
    best = unconditional_max(rows, call, targets)
    moved = {v: [] for v in targets}
    runs = []

    def compare(label, got):
        runs.append(label)
        for v in targets:
            if got[v] != call.solution[v]:
                moved[v].append(label)

    orders = [list(reversed(call.order))] + [rng.sample(call.order, len(call.order)) for _ in range(PERMS)]
    for k, order in enumerate(orders):
        if time.time() > deadline:
            record["truncated"] = True
            break
        label = "reverse" if k == 0 else f"perm{k}"
        try:
            compare(label, solve._solve_axis_unlogged(call.rows, call.variables, order, call.axis, call.pinned,
                                                      call.desiderata))
        except solve.Unbounded as error:
            runs.append(label + ":unbounded")
            for v in targets:
                if v in error.ray:
                    moved[v].append(label + ":unbounded")
        except FAILURES as error:
            runs.append(f"{label}:{type(error).__name__}")
    for k in range(2 if len(call.desiderata) > 1 else 0):
        shuffled = tuple(rng.sample(call.desiderata, len(call.desiderata)))
        try:
            compare(f"desiderata{k}", solve._solve_axis_unlogged(call.rows, call.variables, call.order, call.axis,
                                                                 call.pinned, shuffled))
        except FAILURES as error:
            runs.append(f"desiderata{k}:{type(error).__name__}")
    for label, weight in (("sum", lambda k, n: 1.0), ("downstream-weighted", lambda k, n: 1.0 + k)):
        result = rival(rows, call, targets, weight)
        runs.append(f"{label}:{result['status']}")
        for v in targets:
            lo, hi = result.get("ranges", {}).get(str(v), (0, 0)) if "ranges" in result else (None, None)
            x = float(call.solution[v])
            if "ranges" in result and (lo is None or hi is None or abs(lo - x) > TOL or abs(hi - x) > TOL):
                strict = lo is not None and hi is not None and abs(hi - lo) <= TOL
                moved[v].append(f"{label}:{'point' if strict else 'face'}:{result['status']}")
    traded = {u for v in targets for u in classes[v][2]}
    record["runs"] = runs
    record["vars"] = {str(v): {"class": classes[v][0], "favourable": [str(u) for u in classes[v][1]],
                               "unfavourable": [str(u) for u in classes[v][2]], "traded_against": v in traded,
                               "value": str(call.solution[v]), "unconditional_max": best[v], "moved": moved[v]}
                      for v in targets}
    return record


def main(name, out):
    start = time.time()
    with solve.solve_log() as log:
        GRAPHS[name]()
    calls = [call for logged in log.solves for call in logged.calls]
    rng = random.Random(21)
    records = []
    for k, call in enumerate(calls):
        if time.time() - start > BUDGET:
            records.append({"skipped": "time budget"})
            continue
        records.append(study(call, rng, start + BUDGET))
    json.dump({"graph": name, "seconds": time.time() - start, "solves": len(log.solves), "calls": records},
              open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
