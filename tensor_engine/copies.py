"""Propagate deviations from copy symmetry and their centered gradients."""
from __future__ import annotations

import functools
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace

from . import core, provenance, rules
from .assumptions import EXACT_COPIES, Propagation, Stated
from .defn import copy, fold
from .exponents import ONE, Mono, Scale as Exponent, message, mono_max
from .errors import DerivationError
from .graph import Graph, Op, Tensor
from .primitives import differs_at_init, of
from .rules import CHANGE_CHANNELS, Channel, ParamScales
from .claims import HYPER_DEVIATION_SUM
from .claims.core import claim_reads
from .rulelang import (Absent, And, Cat, Change, Claim, Cond, Deviation, DeviatingAlong, Each, Emit, Expr, FixedSums,
                       Flag, If, Item, Let, Not, OnCopies, Or, Ref, Scale, Str, StrIn, Sum, Times)
from .rulelang import vocabulary
from .rulelang.vocabulary import fixes_sums

COPY_DEVIATION = Stated(
    "copy deviation",
    "A copy-axis deviation is the larger of an init part, through a primitive's forward rule where it is linear in the "
    "deviating operand (read independent of the other operands across every sum: a covariance premise), its own "
    "deviation rule where one holds, else its change rule (over-stating), and a trained part: every change read by the "
    "change rule, its coherence tracked as outside copies (per-copy draws and init parts met by changes included), a "
    "shared update on a non-linear op bounded by its action on the whole output (over-stating); a non-linear op's init "
    "part met by its operands' changes keeps its init reading (second order). No deviation is capped at its tensor's "
    "trained scale: an over-stated one can make a derivation falsely infeasible. Centered gradients use each "
    "primitive's Jacobian rule (first order), else the whole gradient; activation-kink crossings assume bounded input "
    "density at each kink. On a mixed Fold's matrix input only, the null on its copy axis is a I + b 11ᵀ: "
    "it transports constant streams to constant streams under transpose, not necessarily with equal slices.")


CENTERED_BUILT = Stated(
    "centered changes built through the transpose",
    "the runs of a copy deviation's trained part on centered changes (the operands' trained parts, and their products "
    "with the other operands' changes) read each contraction's input change as built entirely through the weight's "
    "transpose (the operator-norm bound): the propagation analysis tracks the whole change's built share, which a "
    "centered change need not share (over-states where the centered change is independent of the weight)")


# runs read a deviation's projection off the copies' mean (`projected`): the (init, trained) drifts of the mean its
# rules' `Channel.RESCALING` is read through (`mean_drift`); None: the whole deviation
_PROJECTED = ContextVar("projected", default=None)
_DRIFT = ContextVar("drift", default=None)          # the drift of the part being run (None: the whole rescaling)


@dataclass(frozen=True)
class Flow:
    """Copy-symmetry flow for one graph axis."""
    axis: str
    tensors: frozenset[str]
    derived: frozenset[str]
    exact: frozenset[str]
    per_copy: dict[str, bool]
    streams: frozenset[str]     # the streams (by start) a deviation reaches (`deviating_streams`)
    tie: bool                   # the axis is an exact tie (`ties`): its tied parameters' updates are copies


def shared(op: Op, zero: bool = False) -> bool:
    """Whether op's parameter (if any) is identical along every axis at init: ``zero`` (zero there) or not drawn per
    entry (`primitives.differs_at_init`)."""
    return op.param is None or zero or not differs_at_init(op)


def exact_axes(graph: Graph) -> dict[str, frozenset[int]]:
    """The axes (positions) along which each tensor's slices are structurally exact copies in the first block at init,
    the graph's zero-init parameters zero (`Primitive.copy_flow`; `onset._blocks` also reads derive-time zeros)."""
    exact: dict[str, frozenset[int]] = {}
    for op in graph.ops:
        exact[op.output.name] = of(op).copy_flow(op, [exact.get(t.name, frozenset()) for t in op.inputs], shared(op))
    return exact


def computed(graph: Graph) -> dict[str, frozenset[int]]:
    """The exact copy axes of each tensor an op computed from copies, not created (an expand's new axes are a broadcast:
    bitwise identical whatever the arithmetic, `assumptions.EXACT_COPIES`)."""
    exact = exact_axes(graph)
    out = {}
    for op in graph.ops:
        axes = exact[op.output.name] - set(of(op).copy_axes(op, repeated=True))
        if axes:
            out[op.output.name] = axes
    return out


def exact_copies(graph: Graph) -> tuple[Stated, ...]:
    """The exact-arithmetic assumption on copies computed from copies (`computed`). Cancellations (`onset.cancelled`)
    are stated per parameter by `solve.derive_for`, where the optimizer says whether a residue acts."""
    return (EXACT_COPIES,) if computed(graph) else ()


def flows(graph: Graph) -> tuple[Flow, ...]:
    """The flows of the graph's copy axes with a tensor off the exact copies or a trainable per-copy parameter (whose
    updates make exact copies deviate; nothing to propagate otherwise). Keyed by dim name, unlike the init copy sets
    (`exact_axes`): a mix with targets carries one stream's deviation from block l's index space into block l+1's, so
    index spaces would split it; every axis of the name joins the flow (open: a per-primitive "same copy axis"
    declaration would key it). Only equivariant ops derive a flow tensor (the deviation rules are theirs)."""
    names = dict.fromkeys(op.output.dims[j].name for op in graph.ops for j in of(op).copy_axes(op))
    streams: dict[str, list[str]] = {}       # stream start -> its update ops' outputs (the typical layer carries them)
    for op in graph.ops:
        if op.stream_role == "update":
            streams.setdefault(Graph.stream_of(op.output).name, []).append(op.output.name)
    out = []
    for axis in names:
        tensors = frozenset(name for name, t in graph.tensors.items() if any(d.name == axis for d in t.dims))
        per_copy, derived, sources, paired = {}, set(), {}, set()
        unpaired = {t.name for t in graph.loss_inputs + graph.return_inputs}
        for op in graph.ops:
            near = op.output.name in tensors or any(t.name in tensors for t in op.inputs)
            if op.param is not None and near and any(d.name == axis for d in op.param.shape):
                per_copy[op.param.name] = per_copy.get(op.param.name, False) or differs_at_init(op)
        for op in graph.ops:
            name = op.output.name
            carried = any(t.name in tensors for t in op.inputs) or axis in {op.output.dims[j].name
                                                                             for j in of(op).copy_axes(op)}
            whole = _unpaired(op, axis)
            unpaired.update(whole)
            if (name in tensors and of(op).equivariant_at(op, axis) and carried
                    and paired.isdisjoint(whole)):
                derived.add(name)
                if not of(op).alike_at(op, axis):
                    paired.add(name)
                sources[name] = [t.name for t in op.inputs if t.name in tensors] + streams.get(name, [])
        # a paired tensor read by any other rule, or by the loss or a return, deviates fully
        derived -= paired & unpaired
        # the largest set closed under: exact sources, no per-copy parameter (one not indexed by the axis is shared)
        exact = set(derived)
        while broken := {name for name in exact if any(s not in exact for s in sources[name])
                         or ((p := graph.tensors[name].producer.param) is not None and per_copy.get(p.name, False))}:
            exact -= broken
        if tensors - exact or any(graph.params[name].trainable for name in per_copy):
            out.append(Flow(axis, tensors, frozenset(derived), frozenset(exact), per_copy,
                            deviating_streams(graph, tensors, exact, per_copy), ties(graph, axis)))
    return tuple(out)


def _unpaired(op: Op, axis: str) -> set[str]:
    """Any occurrence outside the transport null counts, even another occurrence of the very same tensor."""
    paired = copy.paired(op, axis)
    return {t.name for i, t in enumerate(op.inputs) if i not in paired}


def _no_tie(graph: Graph, axis: str) -> bool:
    """Without the core: no tie, the conservative side (a tied update read as an untied one's)."""
    return False


@core.verified(_no_tie)
def ties(graph: Graph, axis: str) -> bool:
    """Whether copy axis ``axis`` (every dim of that name, as `flows`) is an exact tie (`Core/Ties.lean`,
    `tie_invariant`): every op touching it commutes with permuting them (`Primitive.permutes`) with no parameter drawn
    per copy (`differs_at_init`), and no graph input or loss boundary carries it. Then the loss is invariant under
    permuting the copies, so from a tied init every step's gradient and update is invariant under permuting them
    (`tied_trajectory`, its trusted hypotheses `COPY_TIE_PAIRING`'s): identical across copies over one copy dim."""
    ids = {name: k for k, name in enumerate(graph.tensors)}
    on = [ids[name] for name, t in graph.tensors.items() if any(d.name == axis for d in t.dims)]
    inputs = [ids[name] for name, t in graph.tensors.items() if t.producer is None]
    losses = [ids[t.name] for t in graph.loss_inputs]
    ops = []
    for op in graph.ops:
        indexed = op.param is not None and any(d.name == axis for d in op.param.shape)
        flags = (of(op).permutes(op, axis), indexed, indexed and differs_at_init(op))
        ops.append([ids[op.output.name], len(op.inputs), *(ids[t.name] for t in op.inputs), *map(int, flags)])
    fields = [len(on), *on, len(inputs), *inputs, len(losses), *losses, len(ops), *(k for o in ops for k in o)]
    return _decided(" ".join(["ties", *map(str, fields)]))


@functools.lru_cache(maxsize=1 << 10)
def _decided(text: str) -> bool:
    """The core's verdict on a `ties` request; a refusal raises and is not cached."""
    return core._truth(core.ask(text))


def deviating_streams(graph: Graph, tensors, exact, per_copy: dict) -> frozenset[str]:
    """The streams (by start) a deviation reaches: from every op that deviates at init (on the axis, off its exact
    copies) or updates a trainable per-copy parameter, through its consumers and each stream's feedback (one of its ops
    deviating, its start does: later blocks read the earlier blocks' writes), to a fixed point."""
    stream = {op.output.name: Graph.stream_of(op.output).name for op in graph.ops if op.stream_role is not None}
    sources = {op.output.name for op in graph.ops
               if (op.output.name in tensors and op.output.name not in exact)
               or (op.param is not None and op.param.name in per_copy and graph.params[op.param.name].trainable)}
    found: set[str] = set()
    while True:
        reached = set(sources)
        for op in graph.ops:
            if any(t.name in reached for t in op.inputs) or stream.get(op.output.name) in found:
                reached.add(op.output.name)
        more = {stream[name] for name in reached if name in stream}
        if more <= found:
            return frozenset(found)
        found |= more


def inputs(graph: Graph, flow: Flow) -> list[Tensor]:
    """The graph inputs on the flow: no op derived them from the copies, so they deviate fully (their own scale)."""
    return [t for t in graph.tensors.values() if t.producer is None and t.name in flow.tensors]


def stream_updates(graph: Graph) -> dict[str, list[Tensor]]:
    """The residual-update outputs added to each stream."""
    residuals: dict[str, list[Tensor]] = {}
    for op in graph.ops:
        if op.stream_role == "update":
            residuals.setdefault(Graph.stream_of(op.output).name, []).append(op.output)
    return residuals


def deviation_dependencies(graph: Graph, flow: Flow, name: str,
                           residuals: dict[str, list[Tensor]]) -> tuple[frozenset[str], frozenset[str]]:
    """Trained tensor values and parameter updates read to establish one deviation in ``flow`` (``residuals``:
    `stream_updates`)."""
    values, params = set(), set()
    seen = set()
    pending = [graph.tensors[name]]
    while pending:
        tensor = pending.pop()
        if tensor.name in seen:
            continue
        seen.add(tensor.name)
        values.add(tensor.name)
        if tensor.name not in flow.derived or tensor.producer is None:
            continue
        op = tensor.producer
        values.update(t.name for t in op.inputs)
        pending.extend(t for t in op.inputs if t.name in flow.tensors)
        pending.extend(residuals.get(tensor.name, ()))
        if op.param is not None and op.param.name in flow.per_copy:
            params.add(op.param.name)
    return frozenset(values), frozenset(params)


def _rule_run(op: Op, xs: list, ins: list, q: ParamScales | None, ctx, flow: Flow, base, noise=None,
              tied: bool = False) -> list:
    """op's change rule run on the deviations ``ins`` (and q's ``mu``: a parameter deviation) along the flow's axis,
    under the assumptions ``base`` or a noise channel's (`rules.noise_assumptions`); ``tied``: q's ``mu`` is a tied
    parameter's update (`Context.tied`)."""
    from .solve import rule_delta     # cycle: solve imports this module
    ctx.assumptions = base if noise is None else rules.noise_assumptions(base, noise)
    ctx.channel, ctx.deviation_axis, ctx.tied = Channel.DEVIATION, flow.axis, tied
    ctx.emitted = {c: [] for c in Channel}
    terms = rule_delta(op, xs, ins, q, ctx) + ctx.emitted[Channel.DEVIATION]
    drift = _DRIFT.get()
    return terms + [e if drift is None else e + drift for e in ctx.emitted[Channel.RESCALING]]


@contextmanager
def _deviation_rule(op: Op, ctx, flow: Flow):
    """The deviation rules run: their claim readings kept apart and counted as op's change rule's
    (`solve._crossovers`), ``ctx``'s channel state restored after. Yields ``ctx``'s assumptions."""
    saved = (ctx.assumptions, ctx.channel, ctx.deviation_axis, ctx.tied, ctx.emitted, ctx.checking)
    try:
        with ctx.rule(op, "delta", kept_as=deviation_row(flow.axis)):
            yield saved[0]
    finally:
        ctx.assumptions, ctx.channel, ctx.deviation_axis, ctx.tied, ctx.emitted, ctx.checking = saved


def deviation_rule(op: Op, axis: str) -> bool:
    """Whether op's change rule, run on deviations along ``axis``, takes a branch of its own for them: an arm a
    `DeviatingAlong` along it selects, its guards holding for op (e.g. a mixing whose weights fix their sums,
    `FixedSums`), a reading its forward rule does not know (the copies' exact cancellation). Refused where that arm is
    not monotone in its slots: the whole rule as the deviation run executes it, the guards op decides taken
    (`_monotone`). Once per op and axis within a `provenance.memoized` derive: it reads op's rule set and the dims and
    producers its trace recorded, fixed there (`provenance.refreshing`)."""
    return provenance.once_in_scope("deviation_rule", (id(op), axis), op, lambda: _own_deviation_rule(op, axis))


def _own_deviation_rule(op: Op, axis: str) -> bool:
    rs = of(op).rule_set
    arms = [] if rs is None else _own_arms(rs.delta, op, axis)
    decide = lambda c: _holds(c, op, axis, True)     # noqa: E731
    if arms and (why := _monotone(rs.delta, _lets(rs.delta, decide), decide)) is not None:
        raise DerivationError(f"{op.kind} {op.output.name}: its deviation rule along {axis} {why}, so its products "
                              "cannot be told from its parts' terms (`copies.init_meets_own`)")
    return bool(arms)


def _lets(rule, decide=lambda cond: None) -> dict:
    """``rule``'s `Let` values by name, every binding of each a run takes (`_executed`)."""
    lets = {}
    for n in _executed(rule, decide):
        if isinstance(n, Let):
            lets.setdefault(n.name, []).append(n.value)
    return lets


def _children(node) -> list:
    return [c[1] if isinstance(c, tuple) else c for value in vars(node).values()
            for c in (value if isinstance(value, tuple) else (value,))]


def _own_arms(node, op: Op, axis: str) -> list:
    """The arms of ``node`` a `DeviatingAlong` along ``axis`` selects for op (guards op cannot decide explore both)."""
    if isinstance(node, If):
        held = _holds(node.cond, op, axis, True)
        arms = [node.then, node.orelse] if held is None else [node.then if held else node.orelse]
        if held != _holds(node.cond, op, axis, False):
            return arms
        return [found for arm in arms for found in _own_arms(arm, op, axis)]
    return [found for c in _children(node) if isinstance(c, Expr) for found in _own_arms(c, op, axis)]


# terms each a term of the run on more slots (an `Emit` to a channel `_rule_run` collects joins every run's terms)
_TERMWISE = (Cat, Sum, Scale, Times, Claim, Each, Let, Ref, If, Emit)
_COLLECTED = (Channel.DEVIATION, Channel.RESCALING)


def _executed(node, decide):
    """The nodes under ``node`` (as `walk`) a run takes: a branch whose condition ``decide`` settles (not None) is its
    taken arm alone."""
    if isinstance(node, If) and (held := decide(node.cond)) is not None:
        yield from _executed(node.then if held else node.orelse, decide)
        return
    yield node
    for child in _children(node):
        if isinstance(child, (Expr, Cond, Str)):
            yield from _executed(child, decide)


def _monotone(arm, lets: dict, decide=lambda cond: None) -> str | None:
    """Why ``arm``'s terms are not each a term of the arm run on more slots (None: they are): a node reading a slot
    (`Change`, an `Item` of the changes; `Deviation` and `OnCopies` too, stricter than needed) other than those
    combining terms termwise (`_TERMWISE`, a deliberately narrow allow-list; a max, prune, fallback or term pick
    collapses them), or a branch that reads a slot other than by its absence or whose terms some slot's presence
    drops. ``lets``: the rule's `Let` values by name (each binding), which a `Ref` reads; ``decide``: the conditions the
    run settles (`_executed`)."""
    def reached(node) -> list:
        nodes, todo, seen = [], [node], set()
        while todo:
            for n in _executed(todo.pop(), decide):
                nodes.append(n)
                if isinstance(n, Ref) and n.name not in seen:
                    seen.add(n.name)
                    todo += lets.get(n.name, [])
        return nodes

    def reads(node) -> bool:
        return any(isinstance(n, (Change, Deviation, OnCopies)) or (isinstance(n, Item) and n.what == "change")
                   for n in reached(node))
    for node in reached(arm):
        if isinstance(node, Cond) or not reads(node) or isinstance(node, (Change, Deviation, Item)):
            continue
        if isinstance(node, Emit) and node.channel not in _COLLECTED:
            return f"emits to {node.channel}, which its deviation run drops"
        if not isinstance(node, _TERMWISE):
            return f"combines its slots' terms through {type(node).__name__}"
        if isinstance(node, If) and reads(node.cond):
            atoms = _atoms(node.cond)
            slots = {repr(a) for a in atoms if isinstance(a, Absent) and reads(a.e)}
            if any(reads(a) for a in atoms if repr(a) not in slots):
                return "branches on its slots other than by their absence"
            names = sorted({repr(a) for a in atoms})
            taken = {}
            for k in range(1 << len(names)):
                held = frozenset(name for i, name in enumerate(names) if k >> i & 1)
                taken[held] = node.then if _evaluate(node.cond, lambda a: repr(a) in held) else node.orelse
            if any(taken[h] is not taken[h - {s}] and not (isinstance(taken[h], Cat) and not taken[h].parts)
                   for h in taken for s in h & slots):
                return "emits terms where a slot is absent that its presence drops"
    return None


def _atoms(cond) -> list:
    """The conditions ``cond`` combines by `Not`, `And` and `Or`."""
    if isinstance(cond, Not):
        return _atoms(cond.c)
    if isinstance(cond, (And, Or)):
        return _atoms(cond.a) + _atoms(cond.b)
    return [cond]


def _evaluate(cond, atom) -> bool | None:
    """``cond`` with each of its atoms read by ``atom`` (None: undecided), three-valued."""
    if isinstance(cond, Not):
        held = _evaluate(cond.c, atom)
        return None if held is None else not held
    if isinstance(cond, (And, Or)):
        parts = (_evaluate(cond.a, atom), _evaluate(cond.b, atom))
        decided = False if isinstance(cond, And) else True
        return decided if decided in parts else None if None in parts else not decided
    return atom(cond)


def _holds(cond, op: Op, axis: str, deviating: bool) -> bool | None:
    """``cond`` for op in its change rule's deviation run along ``axis``, a `DeviatingAlong` along it read as
    ``deviating`` (None: not decided by op alone)."""
    def atom(c) -> bool | None:
        if isinstance(c, DeviatingAlong):
            return deviating and op.attrs.get(c.axis) is not None and op.attrs[c.axis].name == axis
        if isinstance(c, StrIn) and isinstance(c.s, Str) and c.s.name == "channel":
            return str(Channel.DEVIATION) in c.values
        if isinstance(c, FixedSums):
            return fixes_sums(op, c.input, c.axis)
        return None
    return _evaluate(cond, atom)


def linear_in(op: Op, axis: str) -> frozenset:
    """The operands whose deviation along ``axis`` op's forward rule carries: those op is linear in, the rest fixed
    (f(x_b) - f(x_bar) = f(x_b - x_bar)): `Primitive.linear_inputs`, and the one operand of a parameter-free op both
    affine and homogeneous of degree one in it (so f(0) = 0); none where op's change rule has a `deviation_rule`."""
    if deviation_rule(op, axis):
        return frozenset()
    single = (of(op).affine(op) and op.param is None and len(rules.operands(op)) == 1
              and 0 in of(op).rescaling(op).homogeneous)
    return frozenset(of(op).linear_inputs(op)) | ({0} if single else set())


def init_terms(op: Op, xs: list, inits: list, p: ParamScales | None, ctx, flow: Flow) -> list:
    """Terms of the init part of op's output deviation (what the copies' init draws leave) at the operands' trained
    scales ``xs``, from their init parts ``inits`` (None: none): a per-copy random parameter's draws, read as a noise,
    and each operand's init part through op's forward rule where `linear_in`, its change rule elsewhere."""
    from .solve import rule_forward   # cycle: solve imports this module
    linear = linear_in(op, flow.axis)
    frozen = None if p is None else ParamScales(p.sigma, None, p.grown)
    terms = []
    with _deviation_rule(op, ctx, flow) as base:
        if op.param is not None and flow.per_copy.get(op.param.name, False):
            terms += _rule_run(op, xs, [None] * len(xs), ParamScales(p.sigma, p.sigma, p.grown), ctx, flow, base,
                               Channel.NOISE)
        curved = [None if i in linear else d for i, d in enumerate(inits)]
        if any(d is not None for d in curved):
            terms += _rule_run(op, xs, curved, frozen, ctx, flow, base)
        ctx.assumptions, ctx.channel, ctx.deviation_axis, ctx.tied = base, Channel.DEVIATION, flow.axis, False
        ctx.checking = False        # op's forward requirements are its own forward's, at the whole operands
        # (a zero-init parameter carries nothing at init: its grown part meets the init part in `trained_terms`)
        for i, d in enumerate(inits):
            if d is not None and i in linear and (p is None or p.sigma is not None):
                terms += rule_forward(op, [d if j == i else x for j, x in enumerate(xs)], p, ctx,
                                      str(Channel.DEVIATION))
    return terms


def trained_terms(op: Op, xs: list, inits: list, trains: list, changes: dict, p: ParamScales | None, update, ctx,
                  flow: Flow) -> list:
    """Terms of the trained part of op's output deviation, every read of a change by op's change rule (its coherence
    tracked as outside copies): the operands' trained parts ``trains`` and a per-copy parameter's ``update``, then
    `draws_meet_changes` and `init_meets_changes` (``changes``: the operands' changes by channel). A tied parameter's
    update (on a `Flow.tie` axis) is its own run (`Context.tied`: its pairing `COPY_TIE_PAIRING`, an upper bound), the
    operands' trained parts as for a shared parameter. A run on centered changes (the trained parts) reads every part
    of them as built through each weight's transpose (`CENTERED_BUILT`): the share `Assumptions.propagation` tracks is
    the whole change's."""
    per_copy = op.param is not None and op.param.name in flow.per_copy
    # a tie keeps an update invariant under permuting the copies: alike across them only over one copy dim (over two,
    # c1 I + c2 11^T)
    tied = per_copy and flow.tie and sum(d.name == flow.axis for d in op.param.shape) == 1
    own = update if per_copy and not tied else None
    with _deviation_rule(op, ctx, flow) as base:
        outer = ctx.checking, ctx.requirements_only
        built = replace(base, propagation=Propagation())

        def run(at: list, ins: list, q: ParamScales | None, discard: bool = False, centered: bool = False,
                tied: bool = False) -> list:
            """The rule run; ``discard``: its terms only compared (no requirement, row or claim reading kept; an exact
            minimum it reads still adds its true rows); ``centered``: on centered changes; ``tied``: q's update a tied
            parameter's."""
            assumptions = built if centered else base
            if not discard:
                return _rule_run(op, at, ins, q, ctx, flow, assumptions, tied=tied)
            ctx.checking, ctx.requirements_only = False, True
            try:
                with claim_reads():
                    return _rule_run(op, at, ins, q, ctx, flow, assumptions)
            finally:
                ctx.checking, ctx.requirements_only = outer
        terms = []
        if any(d is not None for d in trains) or own is not None:
            terms += run(xs, trains, None if p is None else ParamScales(p.sigma, own, p.grown), centered=True)
        # a tie's update is alike in every copy: its product with the operands' trained parts is a shared parameter's,
        # read through its grown part above; alone it is read whole (an upper bound on an exact zero)
        if tied and update is not None and p is not None:
            terms += run(xs, [None] * len(xs), ParamScales(p.sigma, update, p.grown), centered=True, tied=True)
        terms += draws_meet_changes(op, xs, changes, p, flow, run)
        terms += init_meets_changes(op, xs, inits, trains, changes, p, flow, run)
    return terms


def draws_meet_changes(op: Op, xs: list, changes: dict, p: ParamScales | None, flow: Flow, run) -> list:
    """A per-copy random parameter's draws met by the operands' changes, which backpropagation through those draws builds
    coherent with them: read as the change rule reads an init weight on a change (`Assumptions.propagation`), in every
    channel (over-stating one not built through the draws)."""
    if op.param is None or not flow.per_copy.get(op.param.name, False):
        return []
    draws = ParamScales(p.sigma, None, None)
    return [t for moved in changes.values() if any(dx is not None for dx in moved) for t in run(xs, moved, draws)]


def init_meets_changes(op: Op, xs: list, inits: list, trains: list, changes: dict, p: ParamScales | None, flow: Flow,
                       run) -> list:
    """The operands' init parts met by the other operands' changes and the parameter's update (live in the shared
    channel only): `init_meets_linear`, `init_meets_own`, `update_meets_curved`."""
    return (init_meets_linear(op, xs, inits, changes, p, flow, run)
            + init_meets_own(op, xs, inits, trains, changes, p, flow, run) + update_meets_curved(op, xs, inits, p, flow, run))


def _live(c: Channel, p: ParamScales | None) -> ParamScales | None:
    """The parameter as channel ``c`` reads it: its update live in the shared channel only."""
    return p if p is None or c == Channel.SHARED else ParamScales(p.sigma, None, p.grown)


def init_meets_linear(op: Op, xs: list, inits: list, changes: dict, p: ParamScales | None, flow: Flow, run) -> list:
    """Where op is linear in an operand with an init part (`linear_in`): f at that init part with the others' changes and
    the parameter's update (f(x_b) - f(x_bar) = f(x_b - x_bar) at the trained others)."""
    linear = linear_in(op, flow.axis)
    terms = []
    for c, moved in changes.items():
        q = _live(c, p)
        for i, d in enumerate(inits):
            if d is None or i not in linear:
                continue
            dxs = [None if j == i else change for j, change in enumerate(moved)]
            if any(dx is not None for dx in dxs) or (q is not None and q.mu is not None):
                terms += run([d if j == i else x for j, x in enumerate(xs)], dxs, q)
    return terms


def init_meets_own(op: Op, xs: list, inits: list, trains: list, changes: dict, p: ParamScales | None, flow: Flow,
                   run) -> list:
    """Where op has a `deviation_rule`: each operand's init part met through it by the others' trained parts (on the
    flow: its reading cancels their shared change, a fixed-sum mixing's) and changes (off the flow: alike for every copy,
    no copy sum cancels them), its products only: the joint run's terms less, as a multiset, the init part's own run's
    and the others' (a product equal in value to an init term stays; the init part's own transport stays init)."""
    if not deviation_rule(op, flow.axis):
        return []
    on = [t.name in flow.tensors for t in rules.operands(op)]
    terms, seen = [], set()
    for c, moved in changes.items():
        q = _live(c, p)
        met = [t if flowing else dx for t, dx, flowing in zip(trains, moved, on)]
        for i, d in enumerate(inits):
            others = [None if j == i else m for j, m in enumerate(met)]
            if d is None or all(m is None for m in others) or (i, tuple(others), q) in seen:
                continue
            seen.add((i, tuple(others), q))
            alone = [d if j == i else None for j in range(len(xs))]
            products = Counter(run(xs, [d if j == i else m for j, m in enumerate(met)], q, centered=True))
            products.subtract(run(xs, alone, q, discard=True, centered=True)
                              + run(xs, others, q, discard=True, centered=True))
            terms += [t for t, k in products.items() if k > 0 and t not in terms]
    return terms


def update_meets_curved(op: Op, xs: list, inits: list, p: ParamScales | None, flow: Flow, run) -> list:
    """Where op is not linear in an operand with an init part: its shared parameter's update acting on op's whole output
    bounds its action on that init part (|du_b - du_bar| <= 2 max_b |du_b|)."""
    linear = linear_in(op, flow.axis)
    if (p is None or p.mu is None or op.param.name in flow.per_copy
            or all(d is None or i in linear for i, d in enumerate(inits))):
        return []
    return run(xs, [None] * len(xs), p)


DEVIATION_ROW = "deviation@"


def deviation_row(axis: str) -> str:
    """The quantity a deviation run along copy axis ``axis`` keeps its claim readings under (`solve._crossovers`)."""
    return DEVIATION_ROW + axis


def deviation_of(op: Op, xs: list, parts: list, changes: dict, p, update, ctx, flow: Flow) -> tuple:
    """The (init, trained) parts of op's output deviation along the flow's axis (None: none), from the operands' parts
    and changes by channel (`trained_terms`)."""
    inits, trains = [part[0] for part in parts], [part[1] for part in parts]
    drifts = _PROJECTED.get() or (None, None)
    with _drifted(drifts[0]):
        init = None if op.output.name in flow.exact else mono_max(init_terms(op, xs, inits, p, ctx, flow))
    with _drifted(drifts[1]):
        return init, mono_max(trained_terms(op, xs, inits, trains, changes, p, update, ctx, flow))


def total(parts: tuple):
    """A deviation from its (init, trained) parts (None: exact)."""
    return mono_max(part for part in parts[:2] if part is not None)


def projected(parts: tuple):
    """A deviation off the copies' mean (`Channel.RESCALING` through the mean's drift) from `deviation_pass`'s parts
    (None: none)."""
    return mono_max(part for part in parts[2:] if part is not None)


def deviations(graph: Graph, flow: Flow, fwd: dict, change: dict, scales: dict, updates: dict, ctx,
               sweeps: int | None = None) -> dict:
    """Every flow tensor's deviation parts (`deviation_pass`), iterated to their fixed point (a stream's deviation feeds
    its own blocks) within ``sweeps`` (default `solve.MAX_STREAM_ITERATIONS`); one that does not settle unsettles
    ``ctx``."""
    from .solve import MAX_STREAM_ITERATIONS
    sweeps = MAX_STREAM_ITERATIONS if sweeps is None else sweeps
    parts: dict[Tensor, tuple] = {}
    for _ in range(sweeps):
        previous = parts
        parts = deviation_pass(graph, flow, fwd, change, scales, updates, ctx, previous)
        if parts == previous:
            return parts
    with message():
        ctx.unsettle(f"copy deviations along {flow.axis} did not reach a fixed point within {sweeps} sweeps; last "
                     f"state: {parts}")
    return parts


def kept_over_depth(graph: Graph, op: Op, axis: str, init_terms: list, trained_terms: list,
                    a) -> tuple[list, list]:
    """A stream update's added deviation terms, each block's (its run without the incoming stream's deviation), kept
    over its `fold.kept_count` blocks (O(1) so far at its block's earliest layer, as `rulelang` reads a
    stream op's depth). Untied blocks passing the centering screen assume orthogonality at init
    (claims.HYPER_DEVIATION_SUM); otherwise add coherently. Training uses the deviation channel's coherence."""
    from . import roles
    depth = ONE if vocabulary.earliest(op, op.output, a) else fold.kept_count(op, axis)
    gain = rules.aligned_gain(depth, rules.depth_coherence(Channel.DEVIATION, op, a))
    orthogonal = not rules.stream_depth_tied(op, a) and roles.centered_additions(graph, op, fold.transport(op))
    init = ([e for t in init_terms for e in HYPER_DEVIATION_SUM.exponent(depth=depth, deviation=t)] if orthogonal else
            [t + depth for t in init_terms])
    return init, [t + gain for t in trained_terms]


def cut_stream(op: Op, values: list) -> list:
    """A stream update's per-operand ``values`` with its incoming stream's (whose deviation op transports) None: the
    run of one block's added deviation (`kept_over_depth`)."""
    return [None if t is op.inputs[op.stream_input] else v for t, v in zip(rules.operands(op), values)]


@functools.cache
def rescales(kind: str) -> bool:
    """Whether a primitive's deviation rule can hand back a part along the copies' mean (`Channel.RESCALING`)."""
    from .primitives import PRIMITIVES
    rs = PRIMITIVES[kind].rule_set
    return rs is not None and any(isinstance(n, Emit) and n.channel == Channel.RESCALING
                                  for n in _executed(rs.delta, lambda cond: None))


def rescales_at(op: Op) -> bool:
    """Whether op's deviation rule, its flags read off op, hands back a part along the copies' mean: op's readings of
    the copies rest on a reader blind to their scale projecting it out (`FORCING_ALONG_THE_MEAN`)."""
    if not rescales(op.kind):
        return False
    rs = of(op).rule_set
    decide = lambda c: _evaluate(c, lambda atom: _flag(atom, op))     # noqa: E731
    return any(isinstance(n, Emit) and n.channel == Channel.RESCALING for n in _executed(rs.delta, decide))


def rescaled(graph: Graph) -> frozenset[str]:
    """The tensors whose copy deviation may carry a part along the copies' mean: the outputs of ops handing one back
    (`rescales_at`), the streams they update and what reads them."""
    streams = {Graph.stream_of(op.output).name for op in graph.ops if op.stream_role == "update" and rescales_at(op)}
    found: set[str] = set()
    for op in graph.ops:
        if rescales_at(op) or op.output.name in streams or any(t.name in found for t in op.inputs):
            found.add(op.output.name)
    return frozenset(found)


class _ReadsCall(Exception):
    pass


@dataclass(frozen=True)
class _OpOnly:
    op: Op

    def __getattribute__(self, name):
        try:
            return super().__getattribute__(name)
        except AttributeError:
            raise _ReadsCall(name) from None


def _flag(c, op: Op) -> bool | None:
    """A `Flag` op alone settles (None: any other condition, or a flag reading more than op: undecided, both arms)."""
    if not isinstance(c, Flag):
        return None
    try:
        return bool(vocabulary.FLAGS[c.name](_OpOnly(op)))
    except _ReadsCall:  # it reads the call's scales or assumptions
        return None


@contextmanager
def _projection(drifts: tuple | None):
    token = _PROJECTED.set(drifts)
    try:
        yield
    finally:
        _PROJECTED.reset(token)


@contextmanager
def _drifted(drift: Mono | None):
    token = _DRIFT.set(drift)
    try:
        yield
    finally:
        _DRIFT.reset(token)


def deviation_pass(graph: Graph, flow: Flow, fwd: dict, change: dict, scales: dict, updates: dict, ctx,
                   previous: dict) -> dict:
    """One sweep of `deviations` at the init scales ``fwd`` and changes ``change`` (by tensor and channel): each
    stream's parts read at ``previous`` (the last sweep's). A graph input deviates fully at init; a tensor no
    equivariant op derived deviates fully, its init scale at init and its change in training."""
    starts = stream_updates(graph)
    trained = {t: mono_max([fwd[t], *(v for v in change[t].values() if v is not None)]) for t in fwd}
    parts: dict[Tensor, tuple] = {t: (fwd[t], None) * 2 for t in inputs(graph, flow)}
    for op in graph.ops:
        out = op.output
        if out.name not in flow.tensors:
            continue
        if out.name not in flow.derived:
            found = (fwd[out], mono_max(v for v in change[out].values() if v is not None)) * 2
        else:
            found = _derived_parts(graph, op, parts, fwd, trained, change, scales, updates, ctx, flow)
        joined = [found, *(previous[r] for r in starts.get(out.name, ()) if r in previous)]
        parts[out] = tuple(mono_max(part[k] for part in joined if part[k] is not None) for k in range(4))
    return parts


def mean_drift(op: Op, fwd: dict, change: dict, factor) -> tuple[Exponent, Exponent | None]:
    """Relative drift seen through a rescaling. Even at earliest the full Fold count can lie ahead."""
    from .claims import HYPER_DEPTH_SUM_COHERENT
    w = fold.transport(op)
    if w is None:
        return ONE, None
    write, = w.coefficients
    branch, = w.subjects
    init = mono_max(HYPER_DEPTH_SUM_COHERENT.exponent(
        factor=factor, depth=w.depth, write=fwd[op.inputs[write]], branch=fwd[op.inputs[branch]],
        stream=fwd[op.inputs[w.state]]))
    moved = mono_max(v for v in change[op.output].values() if v is not None)
    return init, None if moved is None else moved - fwd[op.output]


def _derived_parts(graph: Graph, op: Op, parts: dict, fwd: dict, trained: dict, change: dict, scales: dict,
                   updates: dict, ctx, flow: Flow) -> tuple:
    """A derived tensor's (init, trained) deviation and their projections off the copies' mean (`projected`): read
    on the operands' projections, its rescaling part through the mean's drift, where op's rule hands back one
    (`rescales`), else the whole."""
    operands = rules.operands(op)
    channels = {c: [change[t][c] for t in operands] for c in CHANGE_CHANNELS}
    p, update = (scales.get(op.param.name), updates.get(op.param.name)) if op.param else (None, None)
    kept = fold.kept_count(op, flow.axis) is not None
    xs = [trained[t] for t in operands]

    def run(drifts: tuple | None) -> tuple:
        k = 0 if drifts is None else 2
        at = [parts.get(t, (None,) * 4)[k:k + 2] for t in operands]
        with _projection(drifts):
            found = deviation_of(op, xs, at, channels, p, update, ctx, flow)
            if not kept:
                return found
            alone = deviation_of(op, xs, [a or (None, None) for a in cut_stream(op, at)], channels, p, update, ctx,
                                 flow)
        added = kept_over_depth(graph, op, flow.axis, *([] if v is None else [v] for v in alone), ctx.assumptions)
        return tuple(mono_max(([] if f is None else [f]) + a) for f, a in zip(found, added))
    whole = run(None)
    if not rescales(op.kind):
        return whole + whole
    init, moved = mean_drift(op, fwd, change, ctx.factor(op))
    return whole + run((init, init if moved is None else mono_max([init, moved])))


# ----- gradients ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class OpSymmetry:
    """Copy-axis state for one primitive's backward rule."""
    axes: tuple[frozenset[str], ...]
    devs: tuple[dict, ...]
    shown: tuple[dict, ...]     # the inputs' deviations off the copies' mean (`projected`)
    out_axes: frozenset[str]
    out_dev: dict
    out_scale: Mono
    centered: dict
    param_relative: dict
    invariance: frozenset


@dataclass(frozen=True)
class Symmetry:
    """Copy-axis state read by a backward pass."""
    flows: tuple[Flow, ...]
    deviations: dict
    shown: dict                 # by (tensor, axis): its deviation off the copies' mean (`projected`)
    relative: dict
    invariance: dict[str, frozenset]

    def axes(self, t: Tensor) -> frozenset[str]:
        return frozenset(f.axis for f in self.flows if t.name in f.tensors)

    def at(self, op: Op, out_scale: Mono, centered_part: dict) -> OpSymmetry:
        def devs(t, of=self.deviations):
            return {a: of[(t, a)] for a in self.axes(t)}
        name = op.param.name if op.param else None
        return OpSymmetry(tuple(self.axes(t) for t in op.inputs), tuple(devs(t) for t in op.inputs),
                          tuple(devs(t, self.shown) for t in op.inputs),
                          self.axes(op.output), devs(op.output), out_scale, centered_part,
                          {a: r for (p, a), r in self.relative.items() if p == name},
                          self.invariance.get(op.output.name, frozenset()))


def jacobian(op, xs, grads, p, factor, a, sym, variation, carried_only=False):
    """First-order centred pullback: J dg + dJ[dx] g. The latter terms come from variation."""
    out = [{} for _ in grads]
    for axis in frozenset().union(*sym.axes):
        part = sym.centered.get(axis)
        passed = (None if part is None or carried_only and axis not in sym.out_axes else
                  rules.backward(op, xs, part, p, factor, a))
        for i, g in enumerate(grads):
            if axis not in sym.axes[i]:
                continue
            if carried_only and axis not in sym.out_axes:
                out[i][axis] = g
            elif g is not None:
                terms = [] if passed is None else [passed[i]]
                terms.extend(variation(i, axis))
                out[i][axis] = mono_max(terms) if terms else None
    return out


def centered(primitive, op: Op, xs: list, grads: list, p, factor, a, sym: OpSymmetry) -> list[dict]:
    """A relative deviation of the coefficient on a carried axis."""
    if primitive.parameter_jacobian(op):
        check_weight(op, sym)

    def variation(i, axis):
        dev = sym.out_dev.get(axis)
        plain = primitive.parameter_jacobian(op)
        rho = sym.param_relative.get(axis) if plain else (None if dev is None else dev - sym.out_scale)
        if rho is not None:
            yield grads[i] + rho
    return jacobian(op, xs, grads, p, factor, a, sym, variation, carried_only=True)


def check_weight(op, sym):
    if (op.param is not None and op.param.zero_init and op.param.is_matrix
            and any(sym.param_relative[k] is None for k in sym.out_axes & sym.param_relative.keys())):
        raise DerivationError(f"{op.kind} {op.output.name}: centered gradient of zero-initialized per-copy weight "
                              f"{op.param.name} is undetermined before that weight has grown")
