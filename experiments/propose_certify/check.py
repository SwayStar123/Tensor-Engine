"""The checker's obligations on a proposal, in exact arithmetic: a Python model of what the verified core would run
(`formal/TensorEngine/Core/Lp.lean` already checks duals; the fact obligations are the new part). Not verified code.

Per coefficient, in order:
  1. dual: each LP step's multipliers are nonnegative, combine to the minimised variable off the earlier pins, and
     give its value; the point satisfies every row.
  2. order: a dual that fixes no other variable proves the same value (`order_free`): the coefficient then does not
     depend on the lexicographic order or on the criterion (certified_autop.md, T1; `MaxClosed.lean` proves the
     row scan under which every coefficient has such a dual). Reported, not required.
  3. facts: every measured number in the dual's support (and in the supports of the pins it reads) is decided by the
     core. A measurement decides nothing, so a proposal is certified only through ``decided``.
The first failing obligation is the verdict's reason."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from tensor_engine import lp

from .propose import Proposal, lower_bound


@dataclass
class Verdict:
    status: str         # certified / conditional / proposed-uncertified / refused
    reason: str
    order_free: bool | None = None


def dual_ok(p: Proposal) -> str | None:
    """None if every step's dual proves its value over the rows; else the first failure."""
    fixed = {}
    for i, dual, value in p.steps:
        if any(y < 0 for y in dual.values()):
            return f"step {p.names[i]}: a negative multiplier"
        combined = lp.combination(p.rows, dual)
        residual = {j: c for j, c in combined.items() if j not in fixed and c and not (j == i and c == -1)}
        if residual or combined.get(i) != -1:
            return f"step {p.names[i]}: the multipliers do not combine to the variable"
        bound = -sum(y * (p.rows[r][1] - sum(c * fixed[j] for j, c in p.rows[r][0].items() if j in fixed))
                     for r, y in dual.items())
        if bound != value:
            return f"step {p.names[i]}: the dual value {bound} is not the reported {value}"
        fixed[i] = value
    if len(fixed) == len(p.names) and not lp.satisfies(p.rows, [fixed[i] for i in range(len(p.names))]):
        return "the point violates a row"
    return None


def exchange_rows(p: Proposal) -> list[int]:
    """Rows with two or more maximised variables on the maximising side: outside `MaxClosed.lean`'s scan, so the
    feasible set need not have a greatest point there."""
    return [r for r, (form, _) in enumerate(p.rows) if sum(c < 0 for c in form.values()) > 1]


def order_free(p: Proposal) -> dict[int, bool]:
    """Per solved variable: a dual that holds nothing fixed proves the same value, so the value is the variable's
    optimum over the rows alone, whatever the order of the other steps and whatever criterion selects among them."""
    out = {}
    for i, _, value in p.steps:
        found = lower_bound(p.rows, len(p.names), i, {})
        out[i] = not isinstance(found, str) and found[1] == value
    return out


def support(p: Proposal, variable: int) -> set[int]:
    """The rows a variable's value rests on: its dual's, and those of every earlier pin they read."""
    steps = {i: dual for i, dual, _ in p.steps}
    order = [i for i, _, _ in p.steps]
    seen, rows, todo = set(), set(), [variable]
    while todo:
        i = todo.pop()
        if i in seen or i not in steps:
            continue
        seen.add(i)
        rows |= set(steps[i])
        earlier = set(order[:order.index(i)])
        todo.extend(j for r in steps[i] for j in p.rows[r][0] if j in earlier)
    return rows


def verdicts(p: Proposal, decided=None) -> dict[tuple[str, str], Verdict]:
    """``decided(fact) -> (bool, premises)``: whether the core decides a measured fact, and under which premises."""
    decided = decided or (lambda fact: (False, ()))
    broken = dual_ok(p)
    free = order_free(p)
    index = {name: i for i, name in enumerate(p.names)}
    out = {}
    for param, entry in p.table.items():
        for kind in ("init", "lr", "eps"):
            if "reason" in entry:
                out[param, kind] = Verdict("refused", entry["reason"])
                continue
            if kind not in entry:
                continue
            if entry[kind] is None:
                out[param, kind] = Verdict("refused", "the rows leave it unbounded or a degree is not clean")
                continue
            if broken:
                out[param, kind] = Verdict("proposed-uncertified", f"dual: {broken}")
                continue
            variables = {"init": [f"a[{param}]"], "lr": [f"c[{param}]"],
                         "eps": [n for n in p.names if n.startswith("a[")]}[kind]
            rows = set().union(*(support(p, index[v]) for v in variables if v in index)) if variables else set()
            solved = [index[v] for v in variables if v in index and index[v] in free]
            unordered = all(free[i] for i in solved)
            premises, failure = [], None
            if kind == "init" and param in p.pinned:
                failure = f"pin: {p.pinned[param]} (a site's own scale, measured)"
            for r in sorted(rows):
                for fact in p.facts[r]:
                    ok, needs = decided(fact)
                    if not ok and failure is None:
                        failure = (f"row {r} ({p.whys[r]}): {fact.kind} of {fact.term} = {fact.value} is measured "
                                   f"({fact.raw:+.3f}), no core decision")
                    premises.extend(needs)
            if failure:
                out[param, kind] = Verdict("proposed-uncertified", failure, unordered)
            elif premises:
                out[param, kind] = Verdict("conditional", ", ".join(sorted(set(premises))), unordered)
            else:
                out[param, kind] = Verdict("certified", "dual and every fact decided", unordered)
    return out


def as_text(x) -> str:
    return str(x) if isinstance(x, Fraction) else repr(x)
