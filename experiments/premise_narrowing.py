"""Research prototype (docs/research/premise_narrowing.md): the stated premises each coefficient is charged with under
three rules, from a derivation's certificate chain and the verified core's reports. Nothing shipped reads this.

    python -m experiments.premise_narrowing mlp transformer deepseek_v41 kimi_k3 llama-dense [--out DIR]

Per solve, a row's reads are the premises whose knock (the stated lines dropped, `tools/derivation_certificate.py`)
makes the strict check reject it (`--no-shift`: found by bisection over groups); a rejected row reads none; a
non-vacuous disjunction reads every premise whose knock changes more than rows.
  closure  the core's report today (`readsOf`): the rows the step's closure's duals weigh. Unsound for the value.
  prefix   the duals of every step up to the coefficient's. Sound only if a failed premise can only loosen its rows.
  shift    design 2: prefix, and every row with no absorber: a recession direction of the other rows that lowers
           the row and fixes the pins and the prefix's targets. Sound if a failed premise only moves its rows' bounds.
  shift-rows  shift without the alternatives' reads (which the report does not give per alternative): not a rule, a
           bound on what shift could free with them.
  solve    design 1: every row of every solve the coefficient's exponent is solved in. Sound for any change of the
           rows that read a failed premise.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from tensor_engine import ADAM, MultiplierFree, certificate, derive_for, parameterize
from tensor_engine.exponents import Mono
from tensor_engine.parameterization import COEFFICIENTS
from tools.derivation_certificate import ZOO, knocked_reports

WHOLE = "*"     # every stated premise: a read the prototype cannot bound


@dataclasses.dataclass
class Solve:
    rows: list          # (form, bound)
    selected: list      # per non-vacuous disjunction, the form of an alternative x* satisfies
    pins: list
    order: list
    n: int


def parse(e: certificate.Emitted) -> Solve:
    lines = e.text.split("\n")
    listed = (x.split() for x in lines if x.startswith("row "))
    rows = [(certificate.entries(form), Fraction(b)) for _, b, form in listed]
    point = [Fraction(q) for q in next(x for x in lines if x.startswith("point ")).split()[1:]]
    at = lambda form: sum((c * point[i] for i, c in form.items()), Fraction(0))     # noqa: E731
    selected = []
    for line in (x for x in lines if x.startswith("disj ")):
        parts = (a.split("@") for a in line.split()[1].split("|"))
        alts = [(certificate.entries(form), Fraction(b)) for b, form in parts]
        if any(not form and b >= 0 for form, b in alts):
            continue        # an alternative `0 <= b` holds everywhere: the disjunction constrains nothing
        selected.append(next(form for form, b in alts if at(form) <= b))
    order = next(x for x in lines if x.startswith("order ")).split()[1]
    return Solve(rows, selected, [int(x.split()[1]) for x in lines if x.startswith("pin ")],
                 [] if order == "-" else [int(t) for t in order.split(",")], len(e.variables))


def absorber(s: Solve, d: dict, others: list, fixed: list) -> bool:
    """Whether some u has form . u <= 0 on ``others``, d . u <= -1 and u = 0 on ``fixed`` (HiGHS proposes it; it is
    rounded and checked exactly)."""
    forms = [*others, d]
    data = [(k, i, float(c)) for k, form in enumerate(forms) for i, c in form.items()]
    a = csr_matrix(([c for _, _, c in data], ([k for k, _, _ in data], [i for _, i, _ in data])), (len(forms), s.n))
    bounds = [(0, 0) if i in fixed else (-64, 64) for i in range(s.n)]
    found = linprog(np.zeros(s.n), A_ub=a, b_ub=[0] * len(others) + [-1], bounds=bounds, method="highs")
    if found.status != 0:
        return False
    u = [Fraction(float(x)).limit_denominator(64) for x in found.x]
    dot = lambda form: sum((c * u[i] for i, c in form.items()), Fraction(0))    # noqa: E731
    return all(dot(f) <= 0 for f in others) and dot(d) < 0 and all(u[i] == 0 for i in fixed)


def reach(s: Solve, movable: list) -> list[int]:
    """Per row and then per selected alternative, how many leading targets an absorber of it can hold fixed (-1: none
    even fixing no target); only ``movable`` rows are asked (the others never shift)."""
    forms = [form for form, _ in s.rows] + s.selected
    out = []
    for k, form in enumerate(forms):
        if not movable[k]:
            out.append(len(s.order))
            continue
        others = forms[:k] + forms[k + 1:]
        test = lambda n: absorber(s, form, others, set(s.pins) | set(s.order[:n]))     # noqa: E731, B023
        if not test(0):
            out.append(-1)
            continue
        lo, hi = 0, len(s.order)        # test(lo) holds; the largest n with test(n)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if test(mid) else (lo, mid - 1)
        out.append(lo)
    return out


def moved(report, other, gone: set) -> bool:
    """Whether a knock of the premises ``gone`` changes a solve's report beyond their own names."""
    less = lambda r: (r[0], tuple(q for q in r[1] if q not in gone))       # noqa: E731
    return (other.rejected.keys() != report.rejected.keys() or other.verdicts != report.verdicts
            or other.covered != report.covered
            or {v: less(r) for v, r in other.reads.items()} != {v: less(r) for v, r in report.reads.items()})


def read_alone(emitted: list, reports: list, stated: tuple) -> dict:
    """The knocked reports of each premise no step reports whose knock changes some report, by bisection: a group whose
    knock changes nothing holds no premise a justified row reads (a row reading one would be rejected)."""
    found = {}
    reported = {p for report in reports for r in report.reads.values() for p in r[1]}      # read by a step: no knock
    todo = [[p for p in stated if p not in reported]]
    while todo:
        group = todo.pop()
        if not group or not any(moved(r, o, set(group)) for r, o in zip(reports, knocked_reports(emitted, group))):
            continue
        if len(group) == 1:
            found[group[0]] = knocked_reports(emitted, group)
        else:
            todo += [group[:len(group) // 2], group[len(group) // 2:]]
    return found


def charges(emitted: list, reports: list, stated: tuple, shift: bool) -> tuple[dict, dict]:
    """By variable, under each rule, the premises charged over the chain (`WHOLE`: all); and the chain's statistics."""
    knocked = {p: knocked_reports(emitted, [p]) for p in stated} if shift else read_alone(emitted, reports, stated)
    by_var: dict = {}
    stats = Counter()
    earlier: dict = {}      # a variable's charges in the solves before, which a product pin inherits
    for k, (e, report) in enumerate(zip(emitted, reports)):
        s = parse(e)
        reads = [set() for _ in s.rows]     # a rejected row reads nothing: no premise justifies it (counted)
        union = set()       # the premises whose knock moves more than rows: the desiderata's alternatives may read them
        for p in knocked:
            other = knocked[p][k]
            for i in other.rejected.keys() - report.rejected.keys():
                reads[i].add(p)
            if moved(dataclasses.replace(report, rejected=other.rejected), other, {p}):
                union.add(p)
        reads += [union] * len(s.selected)
        product = [e.variables[i] for i in s.pins if report.justified.get(e.variables[i]) != "given"]
        pinned = {rule: set().union(*(earlier.get(v, {}).get(rule, {WHOLE}) for v in product)) for rule in RULES}
        everything = set().union(*reads, *(set(r[1]) for r in report.reads.values()))
        limit = reach(s, [bool(r) for r in reads]) if shift else [0] * len(reads)   # unasked: every row held
        stats.update(rows=len(s.rows), rejected=len(report.rejected), disjunctions=len(s.selected),
                     premise_rows=sum(bool(r) for r in reads), unabsorbed=sum(x < 0 for x in limit),
                     steps=len(s.order), certified=sum(report.verdicts[e.variables[t]] == "certified" for t in s.order),
                     product_pins=len(product))
        prefix: set = set()
        for position, target in enumerate(s.order):
            var = e.variables[target]
            if report.verdicts[var] != "certified":
                prefix = {WHOLE}
                here = dict.fromkeys(RULES, {WHOLE})
            else:
                prefix = prefix | set(report.reads[var][1])
                held = set().union(*(reads[i] for i, n in enumerate(limit) if n <= position))
                rows = set().union(*(reads[i] for i, n in enumerate(limit[:len(s.rows)]) if n <= position))
                here = {"closure": set(report.reads[var][1]), "prefix": prefix | pinned["prefix"],
                        "shift": prefix | held | pinned["shift"],
                        "shift-rows": prefix | rows | pinned["shift-rows"], "solve": everything | pinned["solve"]}
            merged = by_var.setdefault(var, {rule: set() for rule in RULES})
            for rule in RULES:
                merged[rule] |= here[rule]
        for i in s.pins:        # a pinned exponent's value is another solve's, or given
            merged = by_var.setdefault(e.variables[i], {rule: set() for rule in RULES})
            if report.verdicts[e.variables[i]] != "certified":
                for rule in RULES:
                    merged[rule].add(WHOLE)
        earlier = {v: {rule: set(c[rule]) for rule in RULES} for v, c in by_var.items()}
    stats["row_read"] = len(set().union(*(c["solve"] for c in by_var.values())) - {WHOLE}) if by_var else 0
    return by_var, dict(stats)


RULES = ("closure", "prefix", "shift-rows", "shift", "solve")


def reads_of(optimizer, r, coefficient: str) -> set[str]:
    """Which of ``r``'s sigma / mu / gradient the rendered coefficient reads: a probe factor on each in turn."""
    probe = Mono.of(tokens=7)

    def render(result):
        alpha = MultiplierFree().multiplier(result)
        lr = None if result.mu is None else optimizer.lr(result, alpha)
        return {"multiplier": alpha, "init_std": None if result.sigma is None else result.sigma - alpha, "lr": lr,
                "eps": None if result.mu is None else optimizer.eps(result, alpha),
                "weight_decay": None if lr is None else optimizer.weight_decay(result, lr)}.get(coefficient)

    base = render(r)
    out = set()
    for field in ("sigma", "mu", "grad", "grad_peak", "eps_gradient", "proven_grad"):
        value = getattr(r, field)
        if isinstance(value, Mono) and render(dataclasses.replace(r, **{field: value + probe})) != base:
            out.add(field if field in ("sigma", "mu") else "grad")
    return out


def narrowed(name: str, run, optimizer=ADAM, render=None, shift: bool = True) -> dict:
    start = time.perf_counter()
    d, emitted = certificate.emit(run)
    reports = certificate.check(emitted)
    stated = reports[0].stated
    by_var, stats = charges(emitted, reports, stated, shift)
    print(f"{name}: chain checked and knocked, {time.perf_counter() - start:.0f} s", flush=True)
    variables = {str(v): c for v, c in by_var.items()}
    rules = render(d) if render else parameterize(d, optimizer)
    today = Counter()
    sizes = {rule: [] for rule in RULES}
    moved = Counter()
    for param, rule in rules.items():
        for c, v in (rule.verification or {}).items():
            if c not in COEFFICIENTS:
                continue
            today[v.level.value] += 1
            total = len(v.stated)
            outside = set(v.stated) - set(stated)       # premises no certificate line states: rendering's, kept
            needs = reads_of(optimizer, d.params[param], c) if param in d.params else {"grad"}
            for kind in RULES:
                if "grad" in needs:                     # a gradient scale is no solved exponent: no narrowing
                    charged = {WHOLE}
                else:
                    found = [variables.get(f"{field}[{param}]") for field in sorted(needs)]
                    charged = {WHOLE} if None in found else set().union(*(f[kind] for f in found))
                size = total if WHOLE in charged else len(outside | (charged & set(v.stated)))
                sizes[kind].append(size)
                moved[kind, "smaller" if 0 < size < total else "none stated" if size == 0 else "same"] += 1
    return {"model": name, "shift computed": shift, "seconds": round(time.perf_counter() - start, 1),
            "solves": len(emitted),
            "stated": len(stated), **stats, "coefficients": sum(today.values()), "today": dict(today),
            **{f"{kind} {what}": moved[kind, what] for kind in RULES for what in ("smaller", "none stated", "same")},
            **{f"{kind} mean premises": round(sum(sizes[kind]) / max(len(sizes[kind]), 1), 1) for kind in RULES},
            "variables": {v: {kind: sorted(c[kind]) for kind in RULES} for v, c in variables.items()}}


def release(model: str):
    """A release model's derivation thunk and rendering, as `tools.formalization_map.release_rules` renders it."""
    import torch

    from experiments.release import arms
    from tensor_engine import trace
    from tensor_engine.objectives import CROSS_ENTROPY
    render = lambda d: parameterize(d, ADAM, MultiplierFree(), training=arms.engine_training(d))    # noqa: E731
    if model == "llama-dense":
        from experiments.demos.predictions import TRACE_SEQ, proxy_config
        graph = arms.derived(proxy_config("dense", seq=TRACE_SEQ))[1].graph
    else:
        from experiments.models.frontier import REDUCED
        rep = REDUCED[model]
        torch.manual_seed(0)
        graph = trace(rep.build, lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"},
                      axes=rep.trace_axes, objective=CROSS_ENTROPY).graph
    return (lambda: derive_for(graph, ADAM)), render


def main() -> None:
    from tensor_engine.model_zoo import models
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-shift", action="store_true", help="skip the absorber search: shift then equals solve")
    args = parser.parse_args()
    for model in args.models:
        if model in ZOO:
            graph = getattr(models, model)()
            result = narrowed(model, lambda: derive_for(graph, ADAM), shift=not args.no_shift)       # noqa: B023
        else:
            run, render = release(model)
            result = narrowed(model, run, render=render, shift=not args.no_shift)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{model}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "variables"}))


if __name__ == "__main__":
    main()
