"""A change row's class parts: to first order a step's change of a tensor sums one part per stepped class, so its slope
along an axis lies between its least part and the row (`assumptions.CLASS_PARTS`). `interval` is the exact decision;
`class_bounds` turns it into the one-sided `Bound` validation gates (open below only down to the least part)."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from typing import Iterable, Mapping

from . import solve
from .assumptions import CLASS_PARTS, Propagation
from .bounds import UPPER, Bound
from .errors import REFUSALS, DerivationError
from .exponents import Scale, mono_max
from .provenance import contractions, scoped, zero_set


def interval(row: Fraction, parts: Iterable[Fraction | None]) -> tuple[Fraction | None, Fraction]:
    """(least, ``row``): the exponents a nonnegative sum of power laws of exponents ``parts`` (None: unread) with its
    largest at ``row`` has its local and secant slopes between over any window; least None where a part is unread. A
    part above the row raises: the row is the largest of its terms."""
    parts = list(parts)
    if above := [p for p in parts if p is not None and p > row]:
        raise DerivationError(f"class parts {above} above their row's exponent {row}: the row is their largest")
    return None if None in parts else min(parts, default=row), row


def mixed_uses(d, scales: Mapping) -> frozenset[str]:
    """The contractions (`provenance.contractions`) whose input two or more stepped classes of ``scales`` reach: their
    built share is a ratio over the classes' sum, not any one class's."""
    graph = d.graph
    reach = [{t.name for t in graph.downstream_tensors([op.output for op in graph.ops if op.param is not None
                                                        and op.param.name == name])}
             for name, s in scales.items() if s.mu is not None]
    return frozenset(op.output.name for op in contractions(graph)
                     if sum(op.inputs[0].name in reached for reached in reach) > 1)


def parts(d, scales: Mapping) -> dict[str, dict[str, Scale | None] | str]:
    """By stepped class of ``scales`` (the step ``d`` reads), its part of every change: ``d``'s sweep at its own init
    forward scales and assumptions with every other class's step off (init, grown and pretrained weights kept: one
    pre-step state), each `mixed_uses` contraction read with no built part (the CLT action, PROPAGATION_SPLIT's lower
    term: each part read at most its own); or why that sweep refuses or does not settle."""
    shares = d.assumptions.propagation or Propagation()
    lower = replace(d.assumptions, propagation=Propagation(
        tuple({**dict(shares.shares), **dict.fromkeys(mixed_uses(d, scales))}.items()), shares.default))
    found = {}
    with scoped(zero_set(d)):
        for name in sorted(n for n, s in scales.items() if s.mu is not None):
            alone = {other: s if other == name else replace(s, mu=None) for other, s in scales.items()}
            try:
                ctx, _, change, _ = solve._sweep(d.graph, alone, lower, d.evaluated_factors, forward=d.forward)
            except REFUSALS as error:
                found[name] = f"{type(error).__name__}: {error}"
                continue
            found[name] = ({t.name: mono_max(v for v in by.values() if v is not None) for t, by in change.items()}
                           if ctx.settled else f"its sweep does not settle: {'; '.join(ctx.unsettled)}")
    return found


def class_bounds(d, scales: Mapping, axis: str) -> dict[tuple[str, str], Bound]:
    """By change row of ``d`` (read at ``scales``) that two or more classes reach (`parts`), its `Bound` along ``axis``
    where a part sits below it: upper, floored at its least part (`interval`), unfloored where a part is unread."""
    found, out = parts(d, scales), {}
    for t, change in d.delta.items():
        reached = {name: part if isinstance(part, str) else part.get(t) for name, part in found.items()}
        reached = {name: part for name, part in reached.items() if part is not None}
        if change is None or len(reached) < 2:
            continue
        unread = {name: why for name, why in reached.items() if isinstance(why, str)}
        rates = {name: part.get(axis) for name, part in reached.items() if name not in unread}
        least, row = interval(change.get(axis), [*rates.values(), *[None] * len(unread)])
        if unread:
            out["delta", t] = Bound(UPPER, "it sums one part per stepped class, and the parts of "
                                           + "; ".join(f"{name} ({why})" for name, why in unread.items())
                                           + " are unread: its slope may fall below it to theirs", CLASS_PARTS)
        elif least < row:
            below = {name: rate for name, rate in rates.items() if rate < row}
            out["delta", t] = Bound(
                UPPER, "it sums one part per stepped class, and the parts of "
                       + ", ".join(f"{name} ({axis}^{rate})" for name, rate in sorted(below.items(), key=lambda i: i[1]))
                       + f" sit below it along {axis}: they meet it where their base constants put them", CLASS_PARTS,
                min((reached[name] for name in below), key=lambda part: part.get(axis)))
    return out
