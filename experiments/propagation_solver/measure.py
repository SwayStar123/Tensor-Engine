"""Measure the propagation solver (`solver.py`) against the shipped LP path, per model.

    python -m experiments.propagation_solver.measure [--models m ...] [--out results/propagation_solver]

Per model, two derivations:

* ``lps``: a plain derive with `solve._lexicographic_solve` wrapped, so every LP the engine solves (probes and case
  split branches included) is also given to the propagation solver: outcomes agreeing (the ordered exponents, or the
  same failure), the solver's `Incomplete` kinds, and both run times.
* ``chain``: `certificate.emit`, then per final solve the propagation certificate on the selected piece (targets and
  point equal to the LP's, `lp.verify`'s problems, dual support) and the Lean checker's strict verdicts
  (`certificate.check`) under three choices of step duals: the shipped ones (`certificate.redual`), raw propagation
  duals over the base rows, and propagation duals re-derived over the rows and pins the checker accepts (`redual`'s
  loop with propagation in HiGHS's place).

Models: `tools.cert_whatif.MODELS` (the 355-coefficient strict count's) and the release replicas of
`tools.behaviour_dump.REPLICA_GOLDENS`.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from tensor_engine import certificate, lp, solve
from tensor_engine.claims import solver_certificates as sc
from tools.behaviour_dump import REPLICA_GOLDENS
from tools.cert_whatif import MODELS
from tools.derivation_certificate import plain

from .solver import Incomplete, Propagator, multipliers, solve as propagate

REPLICAS = tuple(f"replica_{model}_{optimizer}" for model, optimizer in REPLICA_GOLDENS)


def derive(name: str):
    """The model's derivation, as the strict count (`tools.cert_whatif`) or the replica golden makes it."""
    if name.startswith("case:"):       # a propagation case (`tests/propagation_cases.py`), under Adam
        from tensor_engine import ADAM, derive_for
        from tests.propagation_cases import CASES
        return derive_for(next(c for c in CASES if c.name == name.removeprefix("case:")).build(), ADAM)
    if name not in REPLICAS:
        return plain(name)
    import torch

    from experiments.frontier_rules import OPTIMIZERS
    from experiments.models.frontier import REDUCED
    from tensor_engine import derive_for, trace
    from tensor_engine.objectives import CROSS_ENTROPY
    model, optimizer = next(pair for pair in REPLICA_GOLDENS if name == f"replica_{pair[0]}_{pair[1]}")
    replica = REDUCED[model]
    torch.manual_seed(0)
    traced = trace(replica.build, lambda m: (torch.randint(0, 256, (2, replica.seq)),), None, {"idx": "BT"},
                   axes=replica.trace_axes, objective=CROSS_ENTROPY)
    return derive_for(traced.graph, OPTIMIZERS[optimizer])


def rederive(name: str):
    """`derive` as a call `certificate.emit` can log: a zoo model re-derived on its graph, as `tools.cert_whatif.emit`
    does."""
    if name in REPLICAS:
        return lambda: derive(name)
    from tensor_engine import ADAM, derive_for
    graph = plain(name).graph
    return lambda: derive_for(graph, ADAM)


# ----- every LP of a derivation ----------------------------------------------------------------------

def lps(name: str) -> dict:
    """A plain derive with every `_lexicographic_solve` call replayed by the propagation solver."""
    shipped = solve._lexicographic_solve
    stats = Counter()
    clock = Counter()
    misses = []

    def both(rows, variables, order, axis, pinned, point=None, constraint_set="stability constraints"):
        start = time.perf_counter()
        failure = None
        try:
            solution = shipped(rows, variables, order, axis, pinned, point, constraint_set)
        except (solve.Infeasible, solve.Unbounded) as error:
            failure = error
        clock["lp"] += time.perf_counter() - start
        weights = {axis: Fraction(1)} if isinstance(axis, str) else axis
        index = {v: i for i, v in enumerate(variables)}
        start = time.perf_counter()
        exact = solve._exact_rows([expr for expr, _ in rows], index, weights)
        pins = {index[v]: Fraction(q) for v, q in pinned.items() if v in index}
        targets = [index[v] for v in order if v not in pinned]
        clock["rows"] += time.perf_counter() - start
        start = time.perf_counter()
        try:
            mine = propagate(exact, [str(v) for v in variables], targets, pins)
            outcome = "solved"
        except Incomplete as error:
            mine, outcome = None, error.kind
        clock["propagation"] += time.perf_counter() - start
        stats["lps"] += 1
        stats["rows"] += len(exact)
        expected = "solved" if failure is None else type(failure).__name__.lower()
        stats["targets"] += len(targets) if failure is None else 0
        agree = outcome == expected and (mine is None or all(mine.point[index[v]] == solution[v] for v in order))
        if agree and mine is not None:
            stats["targets matched"] += len(targets)
            if lp.verify(mine):
                agree = False
        stats["agree" if agree else "differ"] += 1
        stats[f"lp {expected} / propagation {outcome}"] += 1
        if not agree and len(misses) < 20:
            misses.append({"axis": str(axis), "rows": len(exact), "lp": expected, "propagation": outcome})
        if failure is not None:
            raise failure
        return solution

    solve._lexicographic_solve = both
    start = time.perf_counter()
    try:
        derive(name)
    finally:
        solve._lexicographic_solve = shipped
    total = time.perf_counter() - start - clock["propagation"] - clock["rows"]
    return {"derive seconds": round(total, 2), "seconds": {k: round(v, 3) for k, v in clock.items()},
            "counts": dict(stats), "misses": misses}


# ----- the final solves' certificates ------------------------------------------------------------------

def parsed(text: str) -> tuple[list, list, list, dict]:
    """An emitted solve's base rows, point, steps and pins."""
    lines = text.split("\n")
    rows = [(certificate.entries(form), Fraction(b)) for _, b, form in (l.split() for l in lines if l.startswith("row "))]
    point = [Fraction(q) for q in next(l for l in lines if l.startswith("point ")).split()[1:]]
    steps = [int(l.split()[1]) for l in lines if l.startswith("step ")]
    pins = {int(l.split()[1]) for l in lines if l.startswith("pin ")}
    return rows, point, steps, {i: point[i] for i in pins}


def restepped(e: certificate.Emitted, keep: list[int] | None, fixed: dict[int, Fraction], chain: bool) -> certificate.Emitted:
    """``e`` with each step's dual replaced by the propagation dual over the rows ``keep`` (None: all) with ``fixed``
    held (``chain``: and every earlier target, at x*; else only those whose own dual reached x*), where propagation
    bounds the target at x*; other steps keep their line."""
    rows, point, _, _ = parsed(e.text)
    keep = list(range(len(rows))) if keep is None else keep
    p = Propagator([rows[r] for r in keep], len(e.variables), fixed, [str(v) for v in e.variables])
    memo, out = {}, []
    for line in e.text.split("\n"):
        if not line.startswith("step "):
            out.append(line)
            continue
        target = int(line.split()[1])
        try:
            p.run()
            top = p.hi[target]
        except Incomplete:
            top = None
        reached = top is not None and top.value == point[target]
        if reached:
            line = f"step {target} {sc.form_text({keep[r]: q for r, q in multipliers(top, memo).items()})}"
        if reached or chain:
            p.fix(target, point[target])
        out.append(line)
    return replace(e, text="\n".join(out))


def propagation_redual(emitted: list[certificate.Emitted]) -> list[certificate.Emitted]:
    """`certificate.redual`'s loop with propagation finding the duals: over the rows the checker does not reject,
    holding the pins it justified and the targets bounded at x* so far."""
    previous, out = {}, list(emitted)
    for _ in range(8):
        reports = certificate.check(out)
        changed = False
        for k, report in enumerate(reports):
            if previous.get(k) == report.justified:
                continue
            previous[k] = report.justified
            rows, point, _, _ = parsed(emitted[k].text)
            keep = [r for r in range(len(rows)) if r not in report.rejected]
            fixed = {i: q for i, q in emitted[k].solution.items() if emitted[k].variables[i] in report.justified}
            new = restepped(emitted[k], keep, fixed, chain=False)
            changed |= new != out[k]
            out[k] = new
        if not changed:
            break
    return out


def verdicts(reports: list[certificate.Report]) -> Counter:
    """`tools.cert_whatif.strict`'s count: first blockers, `certified` or `given`, per coefficient; and the certified
    count per variable kind."""
    counts = Counter()
    for report in reports:
        for v, verdict in report.verdicts.items():
            given = report.justified.get(v) == "given"
            counts["given" if given else report.blockers.get(v, (verdict,))[0]] += 1
            if verdict == "certified" and not given:
                counts[f"certified {v.kind}"] += 1
    return counts


def evaluated(d, e: certificate.Emitted, mine: lp.Certificate) -> dict:
    """On a single-axis solve: how many of the point's forward bounds ``F[t]`` equal the exponent of the evaluator's
    forward scale (`Derivation.forward`), and how many tensors' largest change bound (the ``D`` kinds) equal its
    change's (`Derivation.delta`): where the solve's point already is what `solve._propagate` recomputes."""
    axis = next(l for l in e.text.split("\n") if l.startswith("axis ")).split()
    if len(axis) != 2:
        return {}
    forward, change, largest = [0, 0], [0, 0], {}
    for v, x in zip(e.variables, mine.point):
        scale = d.forward.get(v.owner)
        if v.kind == "F" and hasattr(scale, "get"):
            forward[0] += scale.get(axis[1]) == x
            forward[1] += 1
        if v.kind.startswith("D"):
            largest[v.owner] = max(largest.get(v.owner, x), x)
    for owner, x in largest.items():
        scale = d.delta.get(owner)
        if hasattr(scale, "get"):
            change[0] += scale.get(axis[1]) == x
            change[1] += 1
    return {"forward equal": forward, "change equal": change}


def chain(name: str) -> dict:
    certs = []
    shipped = sc.certify

    def recorded(call, label):
        certs.append(shipped(call, label))
        return certs[-1]

    sc.certify = recorded
    start = time.perf_counter()
    try:
        d, emitted = certificate.emit(rederive(name))
    finally:
        sc.certify = shipped
    out = {"emit seconds": round(time.perf_counter() - start, 2), "solves": []}
    for cert in certs:
        row = {"axis": cert.label, "rows": len(cert.rows), "base rows": cert.base_row_count,
               "targets": len(cert.order), "variables": len(cert.names)}
        start = time.perf_counter()
        poly, prefix = lp.Polyhedron(cert.rows, len(cert.names)), dict(cert.pin_values)
        for t in cert.order:
            lp.bounding_dual(poly, prefix, {t: Fraction(1)})
            prefix[t] = cert.point[t]
        lp.complete_point(cert.rows, len(cert.names), prefix)
        row["lp seconds"] = round(time.perf_counter() - start, 4)
        start = time.perf_counter()
        try:
            mine = propagate(cert.rows, cert.names, cert.order, cert.pin_values, cert.label, cert.whys)
        except Incomplete as error:
            row["incomplete"] = str(error)
        else:
            row["propagation seconds"] = round(time.perf_counter() - start, 4)
            row["targets matched"] = sum(mine.point[i] == cert.point[i] for i in cert.order)
            row["point matched"] = sum(a == b for a, b in zip(mine.point, cert.point))
            row["verify problems"] = lp.verify(mine, rows=cert.rows, objectives=cert.order, pins=cert.pin_values)
            row["support"] = sum(len(y) for _, y in mine.steps)
            row.update(evaluated(d, emitted[len(out["solves"])], mine))
            row["lp support"] = sum(len(y) for _, y in cert.steps)
        out["solves"].append(row)
    raw = [restepped(e, None, parsed(e.text)[3], chain=True) for e in emitted]
    out["strict"] = {"shipped duals": dict(verdicts(certificate.check(emitted))),
                     "propagation duals": dict(verdicts(certificate.check(raw))),
                     "propagation redual": dict(verdicts(certificate.check(propagation_redual(emitted))))}
    out["steps replaced"] = [sum(a != b for a, b in zip(e.text.split("\n"), r.text.split("\n")))
                             for e, r in zip(emitted, raw)]
    return out


# ----- lr, eps and weight decay --------------------------------------------------------------------------

def coefficients(name: str) -> dict:
    """Per final solve and stepped parameter, what a certificate of its lr, eps and weight decay would rest on: each is
    the optimizer calculus applied to the parameter's `ParamResult`, so it reads the solved init and update (LP
    exponents the chain certifies or not) and, where shifting every gradient field moves it, the backward gradient,
    which no LP row bounds. `inherits`: reads no gradient and its mu and sigma are certified strictly; `gradient`: the
    same but for a gradient read; `upstream`: its mu or sigma is uncertified."""
    from tensor_engine import ADAM, Mono
    from tensor_engine.exponents import Var
    from tensor_engine.parameterization import MultiplierFree
    optimizer = ADAM
    if name in REPLICAS:
        from experiments.frontier_rules import OPTIMIZERS
        optimizer = OPTIMIZERS[next(o for m, o in REPLICA_GOLDENS if name == f"replica_{m}_{o}")]
    d, emitted = certificate.emit(rederive(name))
    reports = certificate.check(emitted)
    d = solve.eps_sized_for(d, optimizer)
    shift = Mono.of(width=1)
    gauge = MultiplierFree()

    def rule(r):
        alpha = gauge.multiplier(r)
        lr = optimizer.lr(r, alpha)
        return {"lr": lr, "eps": optimizer.eps(r, alpha), "wd": optimizer.weight_decay(r, lr)}

    def shifted(r):
        moved = {f: getattr(r, f) + shift for f in ("grad", "grad_peak", "eps_gradient", "proven_grad")
                 if getattr(r, f) is not None}
        return replace(r, **moved, layer_grads=tuple(g + shift for g in r.layer_grads))

    counts = Counter()
    for report in reports:
        for pname, r in d.params.items():
            if r.mu is None:
                continue
            try:
                base, moved = rule(r), rule(shifted(r))
            except Exception as error:
                counts[f"error {type(error).__name__}"] += 1
                continue
            certified = all(report.verdicts.get(Var(kind, pname), "certified") == "certified"
                            for kind in ("mu", "sigma"))
            for field, value in base.items():
                if value is None:
                    continue
                reads = str(moved[field]) != str(value)
                counts[f"{field} total"] += 1
                counts[f"{field} reads gradient"] += reads
                counts[f"{field} {'upstream' if not certified else 'gradient' if reads else 'inherits'}"] += 1
    return {"solves": len(reports), "counts": dict(counts)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=[*MODELS, *REPLICAS])
    parser.add_argument("--out", type=Path, default=Path("results/propagation_solver"))
    parser.add_argument("--only", choices=("lps", "chain", "coefficients"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore")
    for name in args.models:
        result = {"model": name}
        for part, run in (("lps", lps), ("chain", chain), ("coefficients", coefficients)):
            if args.only == part or (args.only is None and part != "coefficients"):
                try:
                    result[part] = run(name)
                except Exception as error:      # a model the emitter or a trace does not reach: reported, not hidden
                    result[part] = {"error": f"{type(error).__name__}: {error}"[:500]}
        path = args.out / f"{name}.json"
        if args.only and path.exists():     # one part re-run: the others kept
            result = {**json.loads(path.read_text(encoding="utf-8")), **result}
        path.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
        print(json.dumps(result, default=str), flush=True)


if __name__ == "__main__":
    main()
