"""Path-law spike, stage 0: the three measurements the design needs before anything is built.

1. FAMILY EXPORT: per model, whether `solve._cone_family` exports the scaling LP over every axis (None where a face
   changes the pins), what the engine's own calls return, and what the exported family holds fixed.
3. COST: one `_solve_region` at the log-sizes, padded to 10 and 20 parameters ('@' axes: zero columns), the cells a
   width 256 -> 2048 path and a depth 4 -> 32 path cross, and the path-mix rows (`crossover.PATH_MIX`).

    python -m experiments.path_law.stage0 [--only NAME ...] [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from dataclasses import replace
from fractions import Fraction

from tensor_engine import solve
from tensor_engine._parametric_affine import _has_symbolic_bounds, _linear_cell
from tensor_engine.parametric import RegionalCertificate
from tensor_engine.parametric_explore import _at, _branch_guards, _solve_region
from tensor_engine.parametric_verify import verify_region

OTHER_LOG2 = Fraction(4)        # every axis off the path sits at size 16
PATHS = {"width": (Fraction(8), Fraction(11)), "depth": (Fraction(2), Fraction(5))}     # log2 of 256 -> 2048, 4 -> 32
GRID = 2 ** 12      # the next cell is sampled at the first grid point past a guard's breakpoint (small denominators)
MAX_CELLS = 60


def captured(derive):
    """``derive()``'s result, the arguments of each `_couplings` call it made and each `_cone_family` call's outcome."""
    calls, cones = [], []
    couplings, cone = solve._couplings, solve._cone_family

    def keep(graph, rows, stability, mandatory, variables, order, axes, values, pins, evaluate_at, *rest, **named):
        calls.append({"rows": rows, "stability": stability, "mandatory": mandatory, "variables": variables,
                      "order": order, "axes": axes, "pins": pins, "held": named.get("held", False), "graph": graph})
        return couplings(graph, rows, stability, mandatory, variables, order, axes, values, pins, evaluate_at, *rest,
                         **named)

    def seen(variables, order, rows, branches, comp, pins):
        family = cone(variables, order, rows, branches, comp, pins)
        cones.append((tuple(comp), family is not None))
        return family

    solve._couplings, solve._cone_family = keep, seen
    try:
        return derive(), calls, cones
    finally:
        solve._couplings, solve._cone_family = couplings, cone


def pin_changes(call, hold: bool) -> dict:
    """Why `_cone_family` returns None over every axis: the pins whose support or value a face changes."""
    axes, pins = call["axes"], call["pins"]
    interior = pins({axis: Fraction(1) for axis in axes}, hold)
    faces = {chosen: pins({axis: Fraction(axis == chosen) for axis in axes}, hold) for chosen in axes}
    support = sorted({f"{chosen}: {v}" for chosen, face in faces.items() for v in set(face) ^ set(interior)})
    shared = [v for v in interior if all(v in face for face in faces.values())]
    values = sorted(str(v) for v in shared if interior[v] != sum(face[v] for face in faces.values()))
    return {"support": support, "values": values}


def export(call, hold: bool, reserved: tuple[str, ...] = ()):
    """The family over every axis of the solve and the ``reserved`` '@' axes, inits floated (``hold`` False) or held."""
    axes = [*call["axes"], *reserved]
    branches = call["stability"] + call["mandatory"](axes)
    return solve._cone_family(call["variables"], call["order"], call["rows"], branches, axes,
                              lambda w: call["pins"](w, hold))


def padded(family, extra: int):
    """``family`` with ``extra`` reserved '@' axes no row reads (rate 0 on every ray)."""
    def wide(form):
        return form if not isinstance(form, tuple) else (form[0], form[1] + (Fraction(0),) * extra)

    def row(item):
        return replace(item, bound=wide(item.bound))

    groups = tuple(tuple(replace(branch, rows=tuple(row(r) for r in branch.rows),
                                 pins=tuple(replace(p, value=wide(p.value)) for p in branch.pins))
                         for branch in group) for group in family.disjunctions)
    return replace(family, parameters=family.parameters + tuple(f"@{i}" for i in range(extra)),
                   rows=tuple(row(r) for r in family.rows),
                   pins=tuple(replace(p, value=wide(p.value)) for p in family.pins), disjunctions=groups)


def cell(family, point):
    """(certificate, the guards of its cell, per disjunction the branch the relaxation's optimum meets or None)."""
    linear, guards = _linear_cell(family, point) if _has_symbolic_bounds(family) else (family, ())
    certificate = _solve_region(replace(linear, disjunctions=()), point)
    guards = list(guards) + list(certificate.region.nonnegative)
    choices = []
    if isinstance(certificate, RegionalCertificate):
        for group in linear.disjunctions:
            chosen = None
            for index, branch in enumerate(group):
                found = _branch_guards(branch, certificate.primal, len(point))
                if found is not None and all(_at(f, point) >= 0 for f in found[0]) and all(
                        _at(f, point) == 0 for f in found[1]):
                    chosen = index
                    guards += found[0]
                    break
            choices.append(chosen)
    return linear, certificate, guards, choices


def walk(family, start, end, rule_stages):
    """The cells the segment ``start`` -> ``end`` crosses, sampled on a grid of `GRID` steps (a narrower cell is
    skipped): (t sampled, the certificate's kind, the rule stages' duals, branch choices)."""
    direction = tuple(b - a for a, b in zip(start, end))
    t, cells = Fraction(0), []
    while t <= 1 and len(cells) < MAX_CELLS:
        point = tuple(a + t * d for a, d in zip(start, direction))
        _, certificate, guards, choices = cell(family, point)
        duals = None
        if isinstance(certificate, RegionalCertificate):
            duals = tuple(tuple(sorted(certificate.duals[stage].items())) for stage in rule_stages)
        cells.append((t, type(certificate).__name__, duals, tuple(choices)))
        leave = None
        for constant, slopes in guards:
            slope = sum(a * d for a, d in zip(slopes, direction))
            value = constant + sum(a * p for a, p in zip(slopes, point))
            if slope < 0 and value >= 0:
                leave = min(leave, t - value / slope) if leave is not None else t - value / slope
        if leave is None:
            break
        t = Fraction(math.floor(leave * GRID) + 1, GRID)
    return cells


def measure(name: str, derive, mix: bool = True, progress=lambda label, found: None, paths: bool = True) -> dict:
    out = {"model": name}
    started = time.perf_counter()
    d, calls, cones = captured(derive)
    out["derive_seconds"] = round(time.perf_counter() - started, 2)
    out["engine_cone_calls"] = [{"axes": list(axes), "exported": ok} for axes, ok in cones]
    out["crossovers"] = crossover_census(d)
    progress("derived", {k: out[k] for k in ("derive_seconds", "engine_cone_calls", "crossovers")})
    if not calls:
        return out | {"note": "no coupled solve"}
    call = calls[-1]
    axes = call["axes"]
    out["axes"] = axes
    try:        # a reserved axis no row reads, through the engine's own export
        family = export(call, False, ("@reserved",))
        out["reserved_axis"] = "None" if family is None else f"exported, {len(family.parameters)} parameters"
    except Exception as error:
        out["reserved_axis"] = f"{type(error).__name__}: {error}"
    for label, hold in (("floated", False), ("held", True)):
        try:
            family = export(call, hold)
        except Exception as error:      # the spike reports what refuses, it does not stop on it
            out[label] = {"error": f"{type(error).__name__}: {error}"}
            continue
        if family is None:
            out[label] = {"exported": False, "changes": pin_changes(call, hold)}
            progress(label, out[label])
            continue
        names = family.names
        free = [names[i] for i in family.order]
        info = {"exported": True, "variables": len(names), "rows": len(family.rows), "pins": len(family.pins),
                "free": len(free), "free_kinds": sorted({n.split("[")[0] for n in free}),
                "pinned_kinds": sorted({names[p.variable].split("[")[0] for p in family.pins}),
                "disjunctions": len(family.disjunctions), "symbolic": _has_symbolic_bounds(family)}
        rule_stages = [i for i, v in enumerate(family.order) if names[v].split("[")[0] in solve.RULE_KINDS]
        base = tuple(OTHER_LOG2 for _ in axes)
        try:
            for extra in (0, max(0, 10 - len(axes)), max(0, 20 - len(axes))):
                wide = padded(family, extra)
                point = base + (Fraction(-3),) * extra
                started = time.perf_counter()
                linear, certificate, _, choices = cell(wide, point)
                seconds = time.perf_counter() - started
                kind = type(certificate).__name__
                timing = {"parameters": len(wide.parameters), "seconds": round(seconds, 3), "certificate": kind,
                          "unmet_disjunctions": sum(c is None for c in choices)}
                if isinstance(certificate, RegionalCertificate):
                    started = time.perf_counter()
                    timing["verify_problems"] = len(verify_region(replace(linear, disjunctions=()), certificate))
                    timing["verify_seconds"] = round(time.perf_counter() - started, 3)
                info.setdefault("solve_region", []).append(timing)
            progress(label, info)
            for axis, (low, high) in PATHS.items():
                if axis not in axes or not paths:
                    continue
                start = tuple(low if a == axis else OTHER_LOG2 for a in axes)
                end = tuple(high if a == axis else OTHER_LOG2 for a in axes)
                started = time.perf_counter()
                cells = walk(family, start, end, rule_stages)
                distinct = [c for i, c in enumerate(cells) if i == 0 or c[1:] != cells[i - 1][1:]]
                info[f"path_{axis}"] = {"cells": len(cells), "dual_pieces": len(distinct),
                                        "kinds": sorted({c[1] for c in cells}),
                                        "unmet_disjunctions": max(sum(x is None for x in c[3]) for c in cells),
                                        "breaks": [float(c[0]) for c in distinct[1:]],
                                        "capped": len(cells) == MAX_CELLS,
                                        "seconds": round(time.perf_counter() - started, 2)}
                progress(f"{label} path_{axis}", info[f"path_{axis}"])
        except Exception as error:
            info["error"] = f"{type(error).__name__}: {error}"
            info["trace"] = traceback.format_exc(limit=4)
        out[label] = info
    if mix:
        out["path_mix"] = path_mix(d, axes)
    return out


def crossover_census(d) -> list:
    """Per (claim, kind, holds, axis): the crossovers, those located (a ratio to the base build) and those whose ratio
    lies on an 8x path from the base build (256 -> 2048, 4 -> 32)."""
    census: dict = {}
    for c in {c for found in d.crossovers.values() for c in found}:
        entry = census.setdefault((c.claim, c.kind, c.holds, c.axis), [0, 0, 0])
        entry[0] += 1
        located = c.crossover is not None and c.crossover != float("inf")
        entry[1] += located
        entry[2] += located and 1 <= c.crossover <= 8
    return [[*key, *counts] for key, counts in sorted(census.items(), key=str)]


def path_mix(d, axes) -> dict:
    """Per axis, the rows a crossover reaches and those reached as a path mix (`crossover.PATH_MIX`), with the time
    the engine's probes take to read the reach coefficients a dual would give."""
    mixes = {}
    for axis in axes:
        started = time.perf_counter()
        try:
            reach = d.crossover_reach(axis)
        except Exception as error:
            mixes[axis] = f"{type(error).__name__}: {error}"
            continue
        found = [r for reached in reach.values() for r in reached]
        rows = sorted(f"{q}[{t}]" for (q, t), reached in reach.items() if any(r.mixed for r in reached))
        mixes[axis] = {"rows_reached": len(reach), "mixed_rows": len(rows), "reaches": len(found),
                       "tied": sum(r.tied for r in found), "cycle": sum(r.cycle for r in found),
                       "crossovers": len({(r.crossover.claim, r.crossover.tensor) for r in found}),
                       "seconds": round(time.perf_counter() - started, 1), "mixed": rows[:8]}
    return mixes


def models() -> dict:
    import torch

    from experiments.frontier_rules import OPTIMIZERS
    from experiments.models.frontier import REDUCED
    from tensor_engine import derive_for, trace
    from tensor_engine.objectives import CROSS_ENTROPY
    from tests.derivation_grid import GRAPHS
    from tests.derivation_grid import OPTIMIZERS as GRID
    from tools.behaviour_dump import REPLICA_GOLDENS

    def replica(model, optimizer):
        def derive():
            spec = REDUCED[model]
            torch.manual_seed(0)
            traced = trace(spec.build, lambda m: (torch.randint(0, 256, (2, spec.seq)),), None, {"idx": "BT"},
                           axes=spec.trace_axes, objective=CROSS_ENTROPY)
            return derive_for(traced.graph, OPTIMIZERS[optimizer])
        return derive

    adam = GRID["adam"] if isinstance(GRID, dict) else GRID
    found = {f"replica_{m}_{o}": replica(m, o) for m, o in REPLICA_GOLDENS}
    found.update({f"zoo_{name}": (lambda make=make: derive_for(make(), adam)) for name, make in GRAPHS.items()})
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--out")
    parser.add_argument("--no-mix", action="store_true")
    parser.add_argument("--no-paths", action="store_true")
    args = parser.parse_args()
    results = []
    for name, derive in models().items():
        if args.only and not any(key in name for key in args.only):
            continue
        try:
            result = measure(name, derive, not args.no_mix,
                             lambda label, found: print(f"# {name} {label}: {json.dumps(found)}", flush=True),
                             not args.no_paths)
        except Exception as error:
            result = {"model": name, "error": f"{type(error).__name__}: {error}",
                      "trace": traceback.format_exc(limit=6)}
        results.append(result)
        print(json.dumps(result), flush=True)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
