"""Path-law spike: the Gram atom G(N, c) = (1 - c) N + c N^2 against the shipped finite-width law and the depth law.

Sign step: `finite_width.SignAction` at u = 0 is G(n, 2 / (pi P_eff)), meeting at pi P_eff / 2 - 1; per read of a
derivation, `finite_width.report`'s delivered step is the atom's; whether its claim's reading moves any LP row
(`probed_rows`). Depth: the depth axis's LP with the blocks' change
sum's exponent as a right-hand-side parameter tau (0: coherent, 1: independent), walked over [0, 1]: its pieces, its
stage values against the engine's derivations at beta = 0, 1/4, 1/2, 3/4, 1, and each rule's dual read at the actual
log-values (log L, log G) against the cut depth law's L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind) (2a00b92^).

    python -m experiments.path_law.gram_atom [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction

from tensor_engine import ADAM, crossover, derive_for, solve
from tensor_engine import finite_width as fw
from tensor_engine.assumptions import Assumptions, Beta
from tensor_engine.effective_positions import declared
from tensor_engine.parametric import (ParametricBranch, ParametricFamily, ParametricPin, ParametricRow,
                                      RegionalCertificate)

from .stage0 import cell, walk

BETAS = ("0", "1/4", "1/2", "3/4", "1")
RHOS = (0.0, 0.01, 0.05, 0.25, 1.0)
DEPTHS = (4, 32)


def gram(n: float, c: float) -> float:
    return (1 - c) * n + c * n * n


def sign_formula() -> dict:
    """The largest relative gap between the shipped sign law and the atom, and the design's check number."""
    worst = 0.0
    for p in (1.0, 28.0, 170.5, 1024.0, 42206.0):
        law, c = fw.SignAction(declared(p, "path-law spike"), 0.0), 2 / (math.pi * p)
        for n in (1, 16, 256, 2048, 65536):
            worst = max(worst, abs(law.action_sq(n) / gram(n, c) - 1))
        worst = max(worst, abs(law.meeting / ((1 - c) / c) - 1), abs(law.meeting / (math.pi * p / 2 - 1) - 1))
    c = 2 / (math.pi * 1024)
    return {"max_relative_gap": worst, "meeting_P1024": (1 - c) / c,
            "action_ratio_P1024_256_to_2048": math.sqrt(gram(2048, c) / gram(256, c)), "exponent_ratio": 2048 / 256}


def sign_reads(d, p_eff: float, ratios=(1, 2, 4, 8)) -> dict:
    """`finite_width.report`'s delivered steps and lr drifts along width against the atom's, per determined read."""
    c = 2 / (math.pi * p_eff)
    reads = fw.report(d, ADAM, declared(p_eff, "path-law spike"), "width", ratios, damping=0.0)
    worst, used = 0.0, 0
    for read in reads:
        if read.undetermined is not None:
            continue
        used += 1
        base = read.base_fan_in
        for w in read.widths:
            step = (base / w.fan_in) * math.sqrt(gram(w.fan_in, c) / gram(base, c))
            rate = math.log(w.fan_in / base) / math.log(w.ratio) if w.ratio != 1 else None
            slope = (1 - c + 2 * c * w.fan_in) * w.fan_in / (2 * gram(w.fan_in, c))     # d log sqrt(G) / d log n
            worst = max(worst, abs(w.step[0] / step - 1), abs(w.step[1] / step - 1))
            if rate is not None:
                worst = max(worst, abs(w.lr_drift[0] - rate * (1 - slope)))
    return {"reads": len(reads), "determined": used, "max_gap": worst}


def axis_lp(graph, optimizer, assumptions, axis: str):
    """The derivation, its fullest lexicographic solve along ``axis`` alone and how many it made there."""
    made, inner = [], solve._solve_axis_unlogged

    def keep(rows, variables, order, along, pinned, desiderata=()):
        solution = inner(rows, variables, order, along, pinned, desiderata)
        if along == axis:
            made.append((rows, list(variables), list(order), dict(pinned), tuple(desiderata), dict(solution)))
        return solution

    solve._solve_axis_unlogged = keep
    try:
        d = derive_for(graph, optimizer, assumptions)
    finally:
        solve._solve_axis_unlogged = inner
    def free(call):
        return sum(v.kind in solve.RULE_KINDS and v not in call[3] for v in call[2])

    if not made:
        raise LookupError(f"no solve along {axis} alone")
    return d, max(reversed(made), key=free), len(made)      # the last of the fullest solves (later ones are staged)


def form(expr):
    return tuple(sorted((str(v), c) for v, c in expr.coeffs))


def tightest(rows, axis: str) -> dict:
    """Per distinct form, its smallest bound along ``axis`` (a form listed twice keeps the binding copy)."""
    found: dict = {}
    for expr, _ in rows:
        key, bound = form(expr), -expr.const.get(axis)
        if key not in found or bound < found[key][1]:
            found[key] = (expr, bound)
    return found


def tau_family(coherent, independent, axis: str):
    """The one-parameter family b(tau) = b_coh + tau (b_ind - b_coh) of the two ends' solves, or why there is none."""
    rows0, variables, order, pins0, splits0 = coherent[:5]
    rows1, variables1, order1, pins1, splits1 = independent[:5]
    if variables != variables1 or order != order1:
        return None, "the ends differ in variables or order"
    ends = tightest(rows0, axis), tightest(rows1, axis)
    if set(ends[0]) != set(ends[1]):
        return None, f"the ends' rows differ in form ({len(ends[0])} and {len(ends[1])} distinct forms)"
    if set(pins0) != set(pins1):
        return None, "the ends pin different variables"
    if [[form(a) for a in s.alternatives] for s in splits0] != [[form(a) for a in s.alternatives] for s in splits1]:
        return None, "the ends' case splits differ in form"
    index = {v: i for i, v in enumerate(variables)}

    def affine(a, b):
        return a, (b - a,)

    def row(expr, low, high):
        return ParametricRow({index[v]: Fraction(c) for v, c in expr.coeffs}, affine(low, high))

    rows = tuple(row(expr, low, ends[1][key][1]) for key, (expr, low) in ends[0].items())
    family = ParametricFamily(
        tuple(map(str, variables)), ("tau",), rows,
        tuple(ParametricPin(index[v], affine(Fraction(pins0[v]), Fraction(pins1[v]))) for v in sorted(pins0, key=str)),
        tuple(index[v] for v in order if v not in pins0),
        tuple(tuple(ParametricBranch(rows=(row(a0, -a0.const.get(axis), -a1.const.get(axis)),))
                    for a0, a1 in zip(s0.alternatives, s1.alternatives)) for s0, s1 in zip(splits0, splits1)))
    return family, {"rows_listed": [len(rows0), len(rows1)], "distinct_forms": len(rows),
                    "rows_moved_by_tau": sum(r.bound[1][0] != 0 for r in rows),
                    "splits_moved_by_tau": sum(b.rows[0].bound[1][0] != 0 for g in family.disjunctions for b in g),
                    "pins_moved_by_tau": sum(p.value[1][0] != 0 for p in family.pins)}


def depth(name: str, make, optimizer) -> dict:
    out = {"model": name}
    ends = {beta: axis_lp(make(), optimizer, Assumptions(depth_coherence=Beta(beta)), "depth") for beta in BETAS}
    family, info = tau_family(ends["0"][1], ends["1"][1], "depth")
    if family is None:
        return out | {"family": info}
    out["family"] = info
    out["axis_solves_per_derive"] = ends["0"][2]
    names = family.names
    stages = list(range(len(family.order)))
    cells = walk(family, (Fraction(0),), (Fraction(1),), stages)
    distinct = [c for i, c in enumerate(cells) if i == 0 or c[1:] != cells[i - 1][1:]]
    out["tau_cells"] = len(cells)
    out["tau_dual_pieces"] = len(distinct)
    out["tau_breaks"] = [str(c[0]) for c in distinct[1:]]
    out["certificates"] = sorted({c[1] for c in cells})
    out["unmet_splits"] = max(sum(x is None for x in c[3]) for c in cells)
    # the family's optimum at each beta against the engine's own solve there
    mismatches, values = {}, {}
    for beta in BETAS:
        tau = Fraction(beta)
        _, certificate, _, _ = cell(family, (tau,))
        if not isinstance(certificate, RegionalCertificate):
            mismatches[beta] = type(certificate).__name__
            continue
        solution = ends[beta][1][5]
        found = {names[v]: f[0] + f[1][0] * tau for v, f in zip(family.order, certificate.stage_values)}
        values[beta] = (certificate, found)
        wrong = sorted(n for n, x in found.items() if n.split("[")[0] in solve.RULE_KINDS
                       and x != next(val for var, val in solution.items() if str(var) == n))
        if wrong:
            mismatches[beta] = wrong[:6]
    out["family_vs_engine_mismatches"] = mismatches
    # the dual read at the actual log-values against the cut depth law, where one piece holds the path
    if len(distinct) == 1 and "0" in values and "1" in values and not mismatches:
        certificate = values["0"][0]
        coherent, independent = values["0"][1], values["1"][1]
        worst, moved = 0.0, 0
        for v, (constant, (slope,)) in zip(family.order, certificate.stage_values):
            name = names[v]
            if name.split("[")[0] not in solve.RULE_KINDS:
                continue
            e_coh, e_ind = float(coherent[name]), float(independent[name])
            moved += e_coh != e_ind
            for rho in RHOS:
                def law(depth_units):       # the cut depth law
                    return depth_units ** e_ind * (1 + (depth_units - 1) * rho) ** (e_coh - e_ind)

                def dual(depth_units):      # constant . log L + slope . (2 log L - log G): the rows' values, not rates
                    g = gram(depth_units, rho)
                    return math.exp(float(constant) * math.log(depth_units)
                                    + float(slope) * (2 * math.log(depth_units) - math.log(g)))
                worst = max(worst, abs(dual(DEPTHS[1]) / dual(DEPTHS[0]) / (law(DEPTHS[1]) / law(DEPTHS[0])) - 1))
        out["dual_vs_depth_law"] = {"rules": sum(names[v].split("[")[0] in solve.RULE_KINDS for v in family.order),
                                    "rules_moved_by_coherence": moved, "max_relative_gap": worst}
    return out


def probed_rows(make, optimizer, axis: str = "width") -> dict:
    """How many of ``axis``'s LP rows move when `derive` runs with every sign-coherence reading lowered by its whole
    gap (`solve._PROBE`, `crossover.probe` on the real axis): the claim's own-term end, were it in the LP."""
    d, plain, _ = axis_lp(make(), optimizer, Assumptions(), axis)
    carried: dict = {}
    for found in d.crossovers.values():
        for c in found:
            if c.axis == axis and c.claim == fw.SignAction.claim:
                carried.setdefault((c.tensor, c.quantity), set()).add((c.claim, c.leading, c.dropped))
    probe = crossover.probe
    crossover.probe = lambda kept, tensor, quantity, share, counts: probe(kept, tensor, quantity, share, counts, axis)
    token = solve._PROBE.set((carried, Fraction(1)))
    try:
        _, lowered, _ = axis_lp(make(), optimizer, Assumptions(), axis)
    finally:
        solve._PROBE.reset(token)
        crossover.probe = probe
    ends = tightest(plain[0], axis), tightest(lowered[0], axis)
    return {"readings_probed": len(carried), "forms": len(ends[0]), "same_forms": set(ends[0]) == set(ends[1]),
            "rows_moved": sum(ends[0][key][1] != ends[1][key][1] for key in set(ends[0]) & set(ends[1]))}


def head(base_uses: int = 200):
    """`tests/test_finite_width.py`'s two-read model: features (base 32) -> W1 -> d (base 64) -> head -> vocab."""
    from tensor_engine import Graph
    g = Graph()
    features, d = g.dim("features", width=1, base_size=32), g.dim("d", width=1, base_size=64)
    h = g.linear(g.input("x", features, encoding="dense"), d, "W1", base_uses=base_uses)
    g.loss(g.linear(h, g.dim("vocab", base_size=50), "head", base_uses=base_uses))
    return g


def replica(model: str):
    import torch

    from experiments.models.frontier import REDUCED
    from tensor_engine import trace
    from tensor_engine.objectives import CROSS_ENTROPY
    spec = REDUCED[model]
    torch.manual_seed(0)
    return trace(spec.build, lambda m: (torch.randint(0, 256, (2, spec.seq)),), None, {"idx": "BT"},
                 axes=spec.trace_axes, objective=CROSS_ENTROPY).graph


def main():
    from tests.derivation_grid import GRAPHS
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    parser.add_argument("--replicas", nargs="*", default=[])
    args = parser.parse_args()
    results = {"sign_formula": sign_formula(), "sign_reads": {}, "sign_rows_probed": {}, "depth": []}
    print(json.dumps(results["sign_formula"]), flush=True)
    makers = {"head": head, **{name: (lambda name=name: replica(name)) for name in args.replicas}}
    for name, make in makers.items():
        try:
            d = derive_for(make(), ADAM)
            results["sign_reads"][name] = {p: sign_reads(d, p) for p in (64.0, 1024.0)}
        except Exception as error:
            results["sign_reads"][name] = f"{type(error).__name__}: {error}"
        print(name, json.dumps(results["sign_reads"][name]), flush=True)
    results["sign_rows_probed"] = {name: probed_rows(make, ADAM) for name, make in
                                   {"head": head, "mlp2_relu": GRAPHS["mlp2_relu"],
                                    "transformer": GRAPHS["transformer"]}.items()}
    print(json.dumps(results["sign_rows_probed"]), flush=True)
    deep = {name: make for name, make in GRAPHS.items()
            if name.startswith(("deep", "attnres", "post_norm", "readout", "pretrained_deep", "pretrained_ngpt"))}
    for name, make in {**deep, **{name: makers[name] for name in args.replicas}}.items():
        try:
            found = depth(name, make, ADAM)
        except Exception as error:
            found = {"model": name, "error": f"{type(error).__name__}: {error}"}
        results["depth"].append(found)
        print(json.dumps(found), flush=True)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
