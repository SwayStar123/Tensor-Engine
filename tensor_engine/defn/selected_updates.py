"""Update premises of a selected sum, bound to its ranking and member operands."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from .. import provenance, rules
from ..assumptions import (FIXED_COUNT_ROUTER_UPDATE, SPREAD_ROUTING, SUMMED_ROUTER_UPDATE, UNSPLIT_ROUTED_UPDATE,
                           NotDerived, Stated, Structure)
from ..exponents import ONE
from ..graph import Graph, Op, Tensor
from ..primitives.base import ALL, LOCAL, PARAM, POSITIVE, entry_floor
from . import evidence, term
from .memo import dependent, term_for


@dataclass(frozen=True)
class Members:
    scores: Tensor
    values: Tensor
    selection: term.Sel
    score_index: int
    biased: bool

    @property
    def axis(self):
        return self.selection.along.dim


@dependent
def binding(op):
    from ..primitives import of
    from .selection import parts
    scores, values, sel, *_ = parts(term_for(of(op), op).out)
    return Members(op.inputs[scores.index], op.inputs[values.index], sel, scores.index, sel.arg is not scores)


def spreads(op: Op) -> tuple[Stated, ...]:
    """`SPREAD_ROUTING` unless `spread_decided`."""
    return () if spread_decided(op) else (SPREAD_ROUTING,)


def spread_decided(op: Op) -> bool:
    """Whether route ``op``'s members are fixed in number and its scores, selected without a bias, lie in a bracket
    [a, b] of fixed ratio (claims.ROUTE_NORMALIZER's hypothesis): a floor at a positive constant (`base.entry_floor`)
    and a finite interval (`Primitive.value_bounds`). An uncapped growing part or a sigmoid of a growing signed sum
    (no positive floor) spreads the selected weights with width."""
    from ..primitives import of
    read = binding(op)
    producer = read.scores.producer
    if producer is None:
        return False
    return evidence.proves("spread", evidence.powers(read.axis.size), int(read.biased),
                           int(entry_floor(read.scores) == POSITIVE),
                           int(of(producer).value_bounds(producer) is not None))


SPLIT_STRUCTURES = {Structure.SIGN, Structure.ALIGNED}       # those `rules.update_gains` splits or sums


def _score_uses(route: Op) -> set[int]:
    """The parameter uses whose outputs reach the route's scores along their member axis (the router's rows)."""
    read = binding(route)
    over, pending, seen, uses = read.axis, [read.scores], set(), set()
    while pending:
        t = pending.pop()
        if id(t) in seen or t.producer is None or over not in t.dims:
            continue
        seen.add(id(t))
        if t.producer.param is not None:
            uses.add(id(t.producer))
        pending += t.producer.inputs
    return uses


def router_use_splits(route: Op, use: Op, structure: Structure | str) -> bool:
    """Whether the use supports the route's split reading of its scores' change: a flat one only where it is not
    the router's (it reaches the scores through the router's rows) or it carries the route's selection on its rows
    (`defn.matrix.ROUTED`: read on the selected rows)."""
    if structure != Structure.FLAT:
        return structure in SPLIT_STRUCTURES
    if id(use) not in _score_uses(route):
        return True
    over = binding(route).axis
    rows = use.param.in_dims if use.attrs.get("transpose") else use.param.out_dims
    return use.attrs.get("support_over") == over and over in rows


def _fixed_selection(op: Op) -> bool:
    """With fixed k and N, the split weights' change reads the coherent sum up to a constant and exposure is fixed."""
    read = binding(op)
    return read.selection.k == ONE and not provenance.count_grows(read.axis.size)


RESCALED = " rescaled by the whole step"      # `_trained_uses`: a split structure its executed step does not keep


def _trained_uses(op: Op, assumptions, routed: bool) -> Iterator[tuple[Op, Structure | str]]:
    """The trained parameters upstream of route ``op``'s scores (``routed``: of its values, the routed members' only),
    by the update structure their executed step keeps. A step rescaled by a size of the whole step
    (`Assumptions.fraction_steps`) is dW = c u with one scalar c, so every reading linear in dW keeps u's coherent /
    own split and only rms(u) enters: Theta(1) for a sign u on a dense use, which keeps its structure
    (`SUMMED_ROUTER_UPDATE` states the premise). Where the step reaches only the selected members' entries (a routed member, a use carrying a selection,
    a parameter with the route's member dim) rms(u) reads the touched share, and where u is aligned it reads the
    gradient's size: those keep no split structure (`RESCALED`)."""
    from ..solve import upstream_ops
    read = binding(op)
    rescaled = set(assumptions.fraction_steps)
    for use in upstream_ops([read.values if routed else read.scores]):
        if use.param is not None and use.param.trainable and (not routed or "support_over" in use.attrs):
            how = rules.param_structure(use, assumptions)
            sparse = routed or "support_over" in use.attrs or read.axis in use.param.shape
            lost = use.param.name in rescaled and how in SPLIT_STRUCTURES and (sparse or how != Structure.SIGN)
            yield use, f"{how.value}{RESCALED}" if lost else how


def row_keeping_use(op: Op, graph: Graph) -> Op | None:
    """The op whose parameter's never-selected rows the graph keeps at their init, or None: it
    reads each member's own parameter row against a shared input (a use linear in both whose input lacks the member
    axis), only strictly monotone entrywise maps (`Primitive.order_preserving`) lead from it to the route, no other op
    or output reads a tensor on that chain, and no other op or layer (`Param.tied`) uses the parameter. A coupling map (a softmax's shared
    denominator) or another reader gives the unselected rows a gradient."""
    from ..primitives import of
    readers: dict[int, list[Op]] = {}
    for o in graph.ops:
        for t in o.inputs:
            readers.setdefault(id(t), []).append(o)
    ends = {id(t) for t in (*graph.loss_inputs, *graph.return_inputs)}
    t, reader = binding(op).scores, op
    while True:
        if readers.get(id(t)) != [reader] or id(t) in ends:
            return None
        p = t.producer
        if p is None or p.param is not None or not of(p).order_preserving(p, t.dims[-1]):
            break
        if of(p).scalar_function(p) is None or len(p.inputs) != 1:
            return None
        t, = p.inputs
        reader = p
    if p is None or p.param is None or len(p.inputs) != 1:
        return None
    source, = p.inputs
    kept = (set(of(p).linear_inputs(p)) >= {PARAM, *range(len(p.inputs))}
            and t.dims[-1] not in source.dims and not p.param.tied
            and sum(o.param is p.param for o in graph.ops) == 1)
    return p if kept else None


def update_stated(op: Op, assumptions, split: bool) -> tuple[Stated, ...]:
    """State the members' aligned sum and the router's split, kept whole-step sign or fixed-count reading where
    supported."""
    refused = rescaled_members(op, assumptions)
    members = {how for use, how in _trained_uses(op, assumptions, True) if use.param.name not in refused}
    uses = list(_trained_uses(op, assumptions, False))
    router = [router_use_splits(op, use, how) for use, how in uses]
    read = not (_fixed_selection(op) or _scores_unread(op, assumptions))      # `unsplit` refuses there
    kept = read and any(how == Structure.SIGN and use.param.name in assumptions.fraction_steps for use, how in uses)
    return (((UNSPLIT_ROUTED_UPDATE,) if members - SPLIT_STRUCTURES else ())
            + ((SUMMED_ROUTER_UPDATE,) if split and any(router) or kept else ())
            + ((FIXED_COUNT_ROUTER_UPDATE,) if _fixed_selection(op) and not all(router) else ()))


def unsplit(op: Op, assumptions) -> dict[str, Structure | str]:
    """The router updates lacking a derived reading of the weights' change."""
    if assumptions is None or _fixed_selection(op) or _scores_unread(op, assumptions):
        return {}
    return {use.param.name: how for use, how in _trained_uses(op, assumptions, False)
            if not router_use_splits(op, use, how)}


def _scores_unread(op: Op, assumptions) -> bool:
    """Whether the route reads no change of its scores (`Route.invariance`): normalised weights over one selected
    member are identically 1, exactly for small changes (`LOCAL`), and at every change where the selection is held."""
    from ..primitives import of
    read = binding(op)
    kinds = of(op).invariance(op, frozenset(), [frozenset() for _ in op.inputs])[read.score_index]
    return ALL <= kinds and (LOCAL not in kinds or assumptions.held_selection)


def unsplit_reason(op: Op, unsplit: dict[str, Structure | str]) -> str:
    reasons = [f"{name} (flat): its output carries the members without the route's selection on its rows, so its "
               "selected-row change is not read" if how == Structure.FLAT else
               f"{name} ({getattr(how, 'value', how)}): no derived bound over a growing selection or member count"
               for name, how in unsplit.items()]
    return f"route {op.output.name}: updates of parameters upstream of its scores " + ", ".join(reasons)


def unsplit_router(op: Op, assumptions) -> tuple[NotDerived, ...]:
    """`unsplit`: their coefficients are not derived (`selection._decided` records the failure)."""
    refused = unsplit(op, assumptions)
    return (NotDerived(f"coefficients not derived: {unsplit_reason(op, refused)}", tuple(refused)),) if refused else ()


def rescaled_members(op: Op, assumptions) -> dict[str, str]:
    """The routed members whose sign or aligned step is rescaled by the whole step (`_trained_uses`), the selection
    not fixed (`_fixed_selection`; a fixed one fixes the selected share the rescale reads, up to a constant):
    `RESCALED_ROUTED_UPDATE`. The scores' reading (`_scores_unread`) does not enter: the members' change is read."""
    if assumptions is None or _fixed_selection(op):
        return {}
    return {use.param.name: how for use, how in _trained_uses(op, assumptions, True)
            if str(how).endswith(RESCALED)}


def rescaled_reason(op: Op, rescaled: dict) -> str:
    names = ", ".join(f"{name} ({how})" for name, how in rescaled.items())
    return (f"route {op.output.name}: its routed members {names} step by a size of the whole step, which reads only "
            "the selected members' positions; neither the coherent / own split nor the aligned sum over the selected "
            "members is shown a bound for it")


def rescaled_refused(op: Op, assumptions) -> tuple[NotDerived, ...]:
    """`rescaled_members`: their coefficients are not derived (`selection._decided` records the failure)."""
    rescaled = rescaled_members(op, assumptions)
    return ((NotDerived(f"coefficients not derived: {rescaled_reason(op, rescaled)}", tuple(rescaled)),)
            if rescaled else ())
