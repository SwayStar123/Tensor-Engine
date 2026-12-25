"""The generic proposer: measured terms -> rational rows -> exact lexicographic LP -> a certificate of the LP only.

Rows (the engine's recipe, on measured terms; ``a_q`` lowers parameter q's init by ``n^-a_q``, ``c_p`` its lr):
  init    S_v(a) <= 0            at each site's input, each parameter's first data use, the output
  move    E_{v,p}(a, c) <= 0     at the same values, for each parameter's update
  learn   E_{u(p),p}(a, c) = 0   each update moves its own first use by order one (dropped together if infeasible)
with S and E affine in (a, c) by the measured degrees. A parameter some row term is not homogeneous in is pinned at the
measured point (a site's own scale). The solve minimises a in first-use order, then c; every step has an exact dual.
The rows' coefficients are measurements: the certificate proves the optimum of these rows, not the rows."""
from __future__ import annotations

import math
import os
import statistics
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog
from scipy.stats import trim_mean

from tensor_engine import lp

from . import measure

GRID = Fraction(1, 2)       # exponents are proposed on halves
# A slope further than this from the grid is not proposed. PROPOSE_SLOPE_TOL=0.26 always snaps: the always-answer
# mode, measured only to show what refusing buys.
SLOPE_TOL = float(os.environ.get("PROPOSE_SLOPE_TOL", 0.13))
SLOPE_ERR = 0.08            # nor one whose seed standard error exceeds this
DEGREE_TOL = 0.04
BOOTSTRAP = 200


class Unproposed(Exception):
    """The proposer has no answer; the message is the reason reported."""


@dataclass
class Fact:
    """One measured number a row rests on."""
    kind: str               # "slope" (a term's exponent) or "degree" (a term's degree in a parameter's scale)
    term: str
    value: Fraction
    raw: float
    error: float


@dataclass
class Proposal:
    params: list[str]
    table: dict[str, dict[str, Fraction | str]]      # param -> init / lr / eps exponents, or a reason
    rows: list[lp.Row]
    whys: list[str]
    facts: list[list[Fact]]                          # per row
    names: list[str]
    steps: list[tuple[int, dict[int, Fraction], Fraction]]      # variable, exact dual, value
    pinned: dict[str, str]
    notes: list[str] = field(default_factory=list)
    sites: list[str] = field(default_factory=list)
    nodes: list[str] = field(default_factory=list)
    keys: list[tuple] = field(default_factory=list)      # per row: ("S", node) or ("E", node, param)
    point: list[Fraction | None] = field(default_factory=list)


def snap(x: float, grid: Fraction = GRID) -> Fraction:
    return Fraction(round(x / float(grid))) * grid


def _slope(widths, logs) -> float:
    return float(np.polyfit([math.log(n) for n in widths], logs, 1)[0])


def _typical(logs: np.ndarray) -> np.ndarray:
    """Per width, the interquartile mean of the seeds' logs."""
    return trim_mean(logs, 0.25, axis=0)


def slope_fact(term: str, widths, per_seed: list[list[float | None]]) -> Fact | None:
    """The term's exponent over the widths: the slope of its typical log over the seeds (an interquartile mean: a
    plain mean is heavy-tailed where one scalar weight multiplies the term, a mean square is one rare draw's), with a
    bootstrap error over the seeds (half its 16-84% range). None: zero at every width, typically; raises if it is not
    a power."""
    logs = np.array([[-math.inf if v is None else v for v in seed] for seed in per_seed])
    typical = _typical(logs)
    if np.isneginf(typical).all():
        return None
    if not np.isfinite(typical).all():
        raise Unproposed(f"{term} is zero at some widths or seeds only")
    mean = _slope(widths, typical)
    draws = np.random.default_rng(0).integers(len(per_seed), size=(BOOTSTRAP, len(per_seed)))
    slopes = [_slope(widths, m) for m in (_typical(logs[rows]) for rows in draws) if np.isfinite(m).all()]
    low, high = np.percentile(slopes, [16, 84]) if len(slopes) > BOOTSTRAP // 2 else (-math.inf, math.inf)
    error = float(high - low) / 2
    value = snap(mean)
    if abs(mean - float(value)) > SLOPE_TOL or error > SLOPE_ERR:
        raise Unproposed(f"{term} has no clean exponent: slope {mean:+.2f} +- {error:.2f}")
    return Fact("slope", term, value, mean, error)


def collect(make, widths, seeds, optimizer, shifts=None, degree_seeds=None):
    """Terms at every width and seed at the reference; with each parameter scaled either way at the first
    ``degree_seeds`` seeds of the end widths (default: everywhere)."""
    shifts = shifts or {}
    data, structure = {}, None
    for n in widths:
        for seed in range(seeds):
            model, inputs, cotangent = measure.build(make, n, seed, shifts, widths[0])
            base, run = measure.terms(model, inputs, cotangent, optimizer)
            names = [node.name for node in run.nodes]
            if structure is None:
                structure = run
            elif names != [node.name for node in structure.nodes]:
                raise Unproposed("the program's op sequence changes with the width or seed")
            else:
                for node, first in zip(run.nodes, structure.nodes, strict=True):
                    if (node.degree is None) != (first.degree is None):
                        raise Unproposed(f"{node.name} is homogeneous at some widths or seeds only")
            scaled = {}
            params = dict(model.named_parameters())
            degrees_here = degree_seeds is None or (seed < degree_seeds and n in (widths[0], widths[-1]))
            for q in base.grad if degrees_here else ():
                for factor in measure.LAMBDAS:
                    with torch_no_grad():
                        params[q].mul_(factor)
                    scaled[q, factor] = measure.terms(model, inputs, cotangent, optimizer, list(base.init))[0]
                    with torch_no_grad():
                        params[q].mul_(1 / factor)
            data[n, seed] = (base, scaled)
    return structure, data


def torch_no_grad():
    import torch
    return torch.no_grad()


def _degree(term: str, q: str, triples) -> Fact | None:
    """The term's degree in q's scale from (below, at, above) logs; None: the term does not depend on q's scale
    cleanly (not homogeneous in it)."""
    low, high = measure.LAMBDAS
    both, sides = [], []
    for below, at, above in triples:
        if at is None and below is None and above is None:
            continue
        if None in (below, at, above):
            return None
        both.append((above - below) / math.log(high / low))
        sides.append(abs((above - at) / math.log(high) - (at - below) / -math.log(low)))
    if not both:
        return Fact("degree", f"{term} in {q}", Fraction(0), 0.0, 0.0)
    mean, spread = statistics.fmean(both), max(both) - min(both)
    value = snap(mean)
    if abs(mean - float(value)) > DEGREE_TOL or spread > 2 * DEGREE_TOL or max(sides) > 2 * DEGREE_TOL:
        return None
    return Fact("degree", f"{term} in {q}", value, mean, spread)


def propose(make, widths, seeds=6, optimizer="adam", degree_seeds=None) -> Proposal:
    """``degree_seeds``: the degrees are measured at that many seeds of the end widths only (default: everywhere),
    and after the exponents, so that a term that is not a power costs no degree measurement."""
    structure, data = collect(make, widths, seeds, optimizer, degree_seeds=0 if degree_seeds else degree_seeds)
    nodes = structure.nodes
    trained = sorted(structure.grads)
    if not trained:
        raise Unproposed("no parameter receives a gradient")
    output = max(i for i, node in enumerate(nodes) if node.value is not None)

    def first_use(p):
        return next((i for i, node in enumerate(nodes)
                     if {p, "data"} <= node.deps and node.value is not None), None)

    uses = {p: first_use(p) for p in trained}
    order = sorted((p for p in trained if uses[p] is not None), key=lambda p: uses[p])
    sites = [i for i, node in enumerate(nodes) if node.degree is None]
    watched = sorted({j for i in sites for j in nodes[i].inputs if nodes[j].value is not None}
                     | {uses[p] for p in order} | {output})
    label = {i: f"{nodes[i].name}#{i}" for i in range(len(nodes))}

    def series(pick):
        return [[pick(data[n, seed][0]) for n in widths] for seed in range(seeds)]

    def triples(pick, q):
        return [(pick(scaled[q, measure.LAMBDAS[0]]), pick(base), pick(scaled[q, measure.LAMBDAS[1]]))
                for base, scaled in degree_data.values() if scaled]

    def exponents(values):
        """The terms the rows read at these values, with their exponents: key -> (slope fact, picker)."""
        found = {}
        for v in values:
            fact = slope_fact(f"init {label[v]}", widths, series(lambda t, v=v: t.init.get(v)))
            if fact is not None:
                found["S", v] = (fact, lambda t, v=v: t.init.get(v))
            for p in order:
                fact = slope_fact(f"update of {p} at {label[v]}", widths,
                                  series(lambda t, v=v, p=p: t.change.get((v, p))))
                if fact is not None:
                    found["E", v, p] = (fact, lambda t, v=v, p=p: t.change.get((v, p)))
        return found

    weights = {p: slope_fact(f"weight {p}", widths, series(lambda t, p=p: t.weight.get(p))) for p in order}
    grads = {p: slope_fact(f"gradient {p}", widths, series(lambda t, p=p: t.grad.get(p))) for p in order}
    terms = exponents(watched)      # before the degrees: a term that is not a power costs no degree measurement
    degree_data = collect(make, (widths[0], widths[-1]), degree_seeds, optimizer)[1] if degree_seeds else data
    while True:
        pinned, degrees, mixed = {}, {}, set()
        for key, (fact, pick) in terms.items():
            for q in order:
                d = _degree(fact.term, q, triples(pick, q))
                if d is None:
                    pinned.setdefault(q, f"{fact.term} is not homogeneous in its scale")
                    mixed.add(key[1])
                degrees[key, q] = d
        # A homogeneous op of several computed operands whose value is not homogeneous in a parameter is a sum of
        # terms that scale differently: the rows read its operands in its place (every term at the value's scale).
        split = {v for v in mixed if nodes[v].degree is not None and len(set(nodes[v].inputs)) > 1
                 and v not in uses.values()}
        if not split:
            break
        watched = sorted(set(watched) - split | {j for v in split for j in nodes[v].inputs
                                                 if nodes[j].value is not None})
        terms = exponents(watched)
    free = [q for q in order if q not in pinned]
    names = [f"a[{q}]" for q in free] + [f"c[{p}]" for p in order]
    index = {name: i for i, name in enumerate(names)}

    rows, whys, facts, keys = [], [], [], []

    def add(key, why, sign=1, lr=None):
        fact = terms[key][0]
        form, used = {}, [fact]
        for q in free:
            d = degrees[key, q]
            if d.value:
                form[index[f"a[{q}]"]] = -sign * d.value
                used.append(d)
        if lr is not None:
            form[index[f"c[{lr}]"]] = Fraction(-sign)
        rows.append((form, -sign * fact.value))
        whys.append(why)
        facts.append(used)
        keys.append(key)

    learn = []
    for key in terms:
        if key[0] == "S":
            add(key, f"init {label[key[1]]}")
        else:
            _, v, p = key
            add(key, f"move {p} at {label[v]}", lr=p)
            if v == uses[p]:
                learn.append(len(rows))
                add(key, f"learn {p} at {label[v]}", sign=-1, lr=p)

    notes = []
    steps, point = lex_min(rows, len(names))
    if steps is None:
        notes.append("the learn rows are infeasible with the rest: dropped (some update cannot move its own layer "
                     "by order one)")
        keep = [r for r in range(len(rows)) if r not in learn]
        rows, whys, facts, keys = ([x[r] for r in keep] for x in (rows, whys, facts, keys))
        steps, point = lex_min(rows, len(names))
        if steps is None:
            raise Unproposed("the init and move rows are infeasible at the pinned scales")

    table = {}
    for p in trained:
        if uses[p] is None:
            table[p] = {"reason": "no data-dependent use"}
            continue
        weight, grad = weights[p], grads[p]
        a = point[index[f"a[{p}]"]] if p in free else Fraction(0)
        c = point[index[f"c[{p}]"]]
        entry = {"init": "zero" if weight is None else None if a is None else weight.value - a,
                 "lr": None if c is None else -c}
        if grad is not None and optimizer == "adam":
            shift, clean = Fraction(0), True
            for q in free:
                d = _degree(f"gradient {p}", q, triples(lambda t, p=p: t.grad.get(p), q))
                if d is None or point[index[f"a[{q}]"]] is None:
                    clean = False
                else:
                    shift -= d.value * point[index[f"a[{q}]"]]
            entry["eps"] = grad.value + shift if clean else None
        table[p] = entry
    return Proposal(trained, table, rows, whys, facts, names, steps, pinned, notes,
                    [label[i] for i in sites], [label[i] for i in watched], keys, point)


def self_check(make, widths, seeds, optimizer, p: Proposal, tolerance: float = 0.2) -> dict:
    """A coordinate check of the proposal: the model rebuilt at the proposed init scales, every row's term measured
    again, against the exponent the rows predicted for it. It tests the proposer's affine model (degrees, pins) at
    its own answer; it is a measurement, never a certificate."""
    index = {name: i for i, name in enumerate(p.names)}
    shifts = {name[2:-1]: float(p.point[i]) for name, i in index.items() if name.startswith("a[") and p.point[i] is not None}
    _, data = collect(make, widths, seeds, optimizer, shifts=shifts, degree_seeds=0)
    worst, misses = 0.0, []
    for (form, bound), why, key in zip(p.rows, p.whys, p.keys):
        if why.startswith("learn"):
            continue
        pick = (lambda t: t.init.get(key[1])) if key[0] == "S" else (lambda t: t.change.get((key[1], key[2])))
        logs = np.array([[-math.inf if (v := pick(data[n, seed][0])) is None else v for n in widths]
                         for seed in range(seeds)])
        typical = _typical(logs)
        if not np.isfinite(typical).all():
            misses.append(f"{why}: zero at the proposed point")
            continue
        measured = _slope(widths, typical)
        # the row reads term(a) - c <= 0 with term(a) = -bound + form_a . a: its predicted exponent at the point
        predicted = -float(bound) + sum(float(c) * float(p.point[j]) for j, c in form.items()
                                        if p.names[j].startswith("a[") and p.point[j] is not None)
        worst = max(worst, abs(measured - predicted))
        if abs(measured - predicted) > tolerance:
            misses.append(f"{why}: predicted {predicted:+.2f}, measured {measured:+.2f}")
    return {"worst": round(worst, 3), "misses": misses}


def lower_bound(rows, n, i, fixed):
    """``(exact dual, value)`` of min x_i over the rows with ``fixed`` held; "infeasible" / "unbounded" otherwise."""
    a = np.zeros((len(rows), n))
    b = np.zeros(len(rows))
    for r, (form, bound) in enumerate(rows):
        for j, c in form.items():
            a[r, j] = float(c)
        b[r] = float(bound)
    cost = np.zeros(n)
    cost[i] = 1.0
    bounds = [(float(fixed[j]), float(fixed[j])) if j in fixed else (None, None) for j in range(n)]
    result = linprog(cost, A_ub=a, b_ub=b, bounds=bounds, method="highs")
    if result.status in (2, 3):
        return "infeasible" if result.status == 2 else "unbounded"
    if result.status != 0:
        raise Unproposed(f"LP solver status {result.status}")
    dual = lp.exact_dual(rows, set(fixed), {i: Fraction(-1)}, -result.ineqlin.marginals)
    value = -sum(y * (rows[r][1] - sum(c * fixed[j] for j, c in rows[r][0].items() if j in fixed))
                 for r, y in dual.items())
    return dual, value


def lex_min(rows, n):
    """Minimise each variable in turn over the rows, exactly. ``(steps, point)``; ``(None, None)`` if infeasible; a
    variable unbounded below is None in the point, and is left free in the later steps."""
    fixed, steps = {}, []
    point = [None] * n
    for i in range(n):
        found = lower_bound(rows, n, i, fixed)
        if found == "infeasible":
            return None, None
        if found == "unbounded":
            continue
        dual, value = found
        fixed[i] = point[i] = value
        steps.append((i, dual, value))
    probe = [Fraction(0) if x is None else x for x in point]
    if all(x is not None for x in point) and not lp.satisfies(rows, probe):
        raise Unproposed("the exact point violates a row (a dual bound is not attained)")
    return steps, point
