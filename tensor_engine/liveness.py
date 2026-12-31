"""Index-level liveness: which entries of each executed tensor, and of each parameter, can reach the loss.

A backward demand pass over the dataflow of one executed forward (`GraphModel.tape`; the run supplies only shapes and
which op instance reads which). Every entry of a loss or returned tensor, at every instance, is demanded
(`LOSS_READS_ALL`); each
op's output demand maps to its inputs' and its parameter's through its executed definition (`structural.gradients`:
an entry is undemanded iff its gradient is proved zero), given which input entries are structural constants (a forward
pass of `Primitive.constants`: an exact zero, a masked score). An undemanded entry has an identically zero gradient by
structure; an entry not proved zero is demanded (conservative: a cancellation reads live). An op without a constants
rule is taken to vary everywhere: conservative, it can only call live an entry an exact zero upstream makes dead.
Granularity:
every executed axis (batch, positions, keys, entries, features, heads, groups, experts) and every parameter entry.

A parameter entry is also dead (up to rounding) when the loss is invariant to its changes: the same pass carries, per
invariance kind, the entries a change of that kind must leave unchanged, mapped through each op's demand (`_demand`)
at the output kinds its invariance rule turns that change into (`_covers`; the contract in `Primitive.invariance`),
exact ones only (`Primitive.unpremised`: a norm's scale invariance with eps > 0 leaves an eps-sized gradient, so
live).
Floats: an index-structure zero is exact (finite values); a cancellation is not (`EXACT_CANCELLATION`). A cancelled
verdict of one op's definition (`structural`: x / x) is read live, conservatively; a declared invariance is an identity
of the whole loss, so its entries are dead up to rounding, which `lint` reports as redundant unless the identity holds
of small changes only (`LOCAL`, or a positive rescaling, `primitives.base.signed`) or a finite change reaches the loss
through a read that passes no gradient (a stop-gradient): a second pass without those invariances in which each op
reads what its forward reads (`_forward`), `Liveness.local`; against the same pass with backward reads, the entries
only such a read carries, named by the reads a change of them reaches forward (`Cut` ``carried``)."""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace
from typing import Mapping

import torch

from . import roles, structural
from .assumptions import Stated
from .defn import memo as term_memo
from .errors import DerivationError
from .exponents import ONE
from .physical_layout import factors, holds_features
from .parameterization import Rule, Status
from .primitives import of
from .primitives.base import ALL, ANY, LOCAL, passes, signed
from .primitives.dependence import ANY as ANY_KIND, Known, Step, varying, viewed
from .torch_model import GraphModel, Shape
from .torch_ops import selection_chooser

LOSS_READS_ALL = Stated(
    "loss reads every output entry",
    "Liveness demands every entry of each loss and returned tensor at every instance: the loss depends on all of them, "
    "and a loss inside a repeated block (e.g. a selector's own objective) is a loss at each layer, though the executor "
    "returns the last layer's instance only.")


# `Cut.kind`
CUTS = ("blocks", "drops", "unread", "detached", "parameter", "stops", "zeroed", "invariant", "local", "carried",
        "unproved")


@dataclass(frozen=True)
class Cut:
    """Why entries of a parameter are dead: an op that ``blocks`` the gradient to an input whatever its output's demand
    (a stop-gradient, a zero, a selection), an op that ``drops`` entries it reads (``detail``: which it keeps), a tensor
    left ``unread``, a ``detached`` use, an op reading only part (or none) of its ``parameter`` whatever its output's
    demand, an op whose forward reads entries of it that its backward ``stops`` (a custom gradient; ``zeroed`` where
    the forward's read was not checked), or an op whose output a change of it reaches unchanged, the loss thereby
    ``invariant`` to it (``local``: a small change only; ``carried``: the ops in ``detail`` are, but this op carries a
    finite change to the loss without a gradient; ``unproved``: may, the interpreter refused it)."""
    kind: str               # one of `CUTS`
    op: str = ""            # the op, as "kind 'output'@layer"
    detail: str = ""

    def __str__(self) -> str:
        return {"blocks": f"{self.op} passes no gradient to {self.detail}",
                "drops": f"{self.op} reads {self.detail}", "unread": f"{self.op} {self.detail}",
                "detached": f"{self.op} uses it detached", "parameter": f"{self.op} reads {self.detail} of its parameter",
                "stops": f"{self.op} reads {self.detail} of its parameter and passes them no gradient",
                "zeroed": f"{self.op} passes {self.detail} of its parameter no gradient (whether its forward reads "
                          "them is unchecked)",
                "invariant": f"{self.op} is invariant to its changes",
                "local": f"{self.op} is invariant to its small changes only",
                "carried": f"{self.detail} is invariant to its changes, but {self.op} carries them to the loss with no "
                           "gradient",
                "unproved": f"{self.detail} is invariant to its changes; whether {self.op} carries them to the loss "
                            "with no gradient is unchecked (the interpreter refused it)"}[self.kind]


@dataclass(frozen=True)
class Liveness:
    tensors: dict[tuple[str, int], torch.Tensor]    # (tensor, layer) -> its demanded entries (executed shape)
    params: dict[str, torch.Tensor]                 # parameter copy (`GraphModel` key) -> its live entries
    dims: dict[str, tuple[str, ...]]                # parameter copy -> its stored axes' dim names
    reasons: dict[str, tuple[Cut, ...]]             # parameter copy with a dead entry -> why
    # parameter copy with an entry dead by invariance (demanded, a cancellation) -> those entries
    invariant: dict[str, torch.Tensor]
    # parameter copy with an entry dead by a `LOCAL` or positive-rescaling invariance only, or whose finite change
    # reaches the loss through a read with no gradient (a finite change of it matters) -> those entries
    local: dict[str, torch.Tensor]

    @property
    def dead(self) -> list[str]:
        """Parameter copies none of whose entries is live."""
        return [key for key, live in self.params.items() if not live.any()]

    def dead_slices(self, key: str, entries: torch.Tensor | None = None) -> dict[str, list[int]]:
        """Per stored axis (by dim name) of a parameter copy, the indices whose whole slice is in ``entries`` (default:
        the dead ones)."""
        kept = _kept(self.params[key] if entries is None else ~entries)
        return {dim: (~k).nonzero().flatten().tolist() for dim, k in zip(self.dims[key], kept) if not k.all()}


@dataclass(frozen=True)
class Sweep:
    """`liveness`'s invariance pass."""
    visible: dict[str, torch.Tensor]    # parameter copy -> the entries whose changes the loss sees
    stopped: dict[str, set[str]]        # parameter copy -> the ops its changes reach with their output unchanged
    # (tape entry, operand slot) whose forward read widened what it reads -> whether the interpreter refused that read,
    # and the entries the widening added (the forward reads, the backward does not)
    widened: dict[tuple[int, int], tuple[bool, torch.Tensor]]


class Unexecuted(Exception):
    """The executor could not run the graph (e.g. sizes that disagree with a reshape, a table it does not hold)."""


def _kept(mask: torch.Tensor) -> list[torch.Tensor]:
    """Per axis of ``mask``, which indices have a set entry in their slice."""
    return [mask.movedim(axis, 0).reshape(mask.shape[axis], -1).any(1) for axis in range(mask.dim())]


def _name(op, layer: int) -> str:
    return f"{op.kind} {op.output.name!r}@{layer}"


CHANGES = tuple(sorted(ALL - {ANY}))    # the invariance kinds a tensor's change can have; ANY: liveness's demand


def _covers(op, finite: bool) -> list[dict[str, frozenset | None]]:
    """Per operand (the inputs, then the parameter): per kind of its changes (for the parameter, any change), the output
    kinds such a change is one of (`Primitive.derived_invariance` at each single output kind, exact only:
    `Primitive.unpremised`, and ``finite``: none `LOCAL` nor a positive rescaling, `signed`; always ANY, a change that
    only the output's undemanded entries see), or None if the output does not change at all."""
    rule, blank = of(op), [frozenset()] * len(op.inputs)

    def kinds(out):
        found = rule.unpremised(op, out, rule.derived_invariance(op, out, blank))
        return [passes(out) if LOCAL in k else k for k in signed(found)] if finite else found

    held = {out: kinds(out) for out in (frozenset(), *(frozenset({kind}) for kind in ALL))}
    unchanged, single = held[frozenset()], {kind: held[frozenset({kind})] for kind in ALL}
    slots = [CHANGES] * len(op.inputs) + [(ANY,)] * (op.param is not None)
    return [{k: None if k in unchanged[slot] else frozenset({ANY} | {o for o in ALL if k in single[o][slot]})
             for k in kinds} for slot, kinds in enumerate(slots)]


def _demand(step: Step, out: torch.Tensor) -> tuple[list, torch.Tensor | None, bool]:
    """Which entries of each input and of the parameter some demanded entry of the output (``out``) depends on: those
    whose gradient the executed definition does not prove zero (`structural.gradients`; an open entry is demanded).
    A definition the interpreter refuses (`structural.Refused`: a varying value read in Python) demands every entry;
    and whether it did."""
    try:
        ins, w = structural.gradients(step.run, list(zip(step.shapes, step.constants)),
                                      None if step.w_shape is None else (step.w_shape, None), out, step.same,
                                      seeds=1)      # only the zeros are read, and one point proves them
        return [~v.zero for v in ins], None if w is None else ~w.zero, False
    except structural.Refused:
        return ([torch.ones(shape, dtype=torch.bool) for shape in step.shapes],
                None if step.w_shape is None else torch.ones(step.w_shape, dtype=torch.bool), True)


def _forward(step: Step, out: torch.Tensor, ins: list, w) -> tuple[list, torch.Tensor | None, set[int], set[int]]:
    """``ins``, ``w`` (the backward's demand at ``out``, `_demand`) widened to the entries the forward at ``out`` reads:
    an operand whose undemanded entries it varies with (a read the backward passes no gradient: a stop-gradient, a
    stopped read) is read whole, coarse (it may count entries the forward does not read, never misses one); and the
    slots (inputs, then the parameter) so widened, and those widened as the interpreter refused the forward."""
    operands, widened, refused = [*ins, *([] if w is None else [w])], set(), set()
    for slot, demanded in enumerate(operands):
        if demanded.all() or not out.any():
            continue
        try:
            hit = bool((_varies(step, {slot: ~demanded}) & out).any())
        except structural.Refused:
            refused.add(slot)
            hit = True
        if hit:
            operands[slot] = torch.ones_like(demanded)
            widened.add(slot)
    return operands[:len(ins)], None if w is None else operands[-1], widened - refused, refused


def _varies(step: Step, entries: Mapping[int, torch.Tensor]) -> torch.Tensor:
    """The output entries the forward varies with, given the varying ``entries`` of operands (by slot: the inputs, then
    the parameter; `structural.reads`)."""
    slots = len(step.shapes) + (step.w_shape is not None)
    return structural.reads(step.run, list(zip(step.shapes, step.constants)), step.w_shape,
                            [entries.get(slot) for slot in range(slots)])


def ranges(indices: list[int]) -> str:
    """Indices as runs, e.g. "[0, 4-9]"."""
    runs: list[list[int]] = []
    for i in indices:
        if runs and i == runs[-1][1] + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return "[" + ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs) + "]"


def _part(mask: torch.Tensor, tensor) -> str:
    """The entries of an executed ``tensor`` that ``mask`` sets, per axis that it restricts (features by dim name)."""
    names = [f"axis {a}" for a in range(mask.dim() - len(tensor.dims))] + [d.name for d in tensor.dims]
    parts = [f"{name} {ranges(kept.nonzero().flatten().tolist())} of {len(kept)}"
             for name, kept in zip(names, _kept(mask)) if not kept.all()]
    return "; ".join(parts) or f"{int(mask.sum())} of {mask.numel()} entries"


def _isolated(fn):
    """An analysis: it draws from its own random state, holds none of the caller's top-k selections and shares its
    terms across its executions (`defn.memo.scope`)."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        with torch.random.fork_rng(), selection_chooser(None), term_memo.scope():
            return fn(*args, **kwargs)
    return run


def forward_constants(model, tape) -> tuple[list[Step], list[Known]]:
    """Each tape entry's `Step` and its output's structural constants (`Primitive.constants`), the graph inputs varying;
    an op whose rule gives none varies and may be anything (`ANY`)."""
    producer: dict[int, int] = {}
    sources = []
    for i, (op, layer, xs, out) in enumerate(tape):
        sources.append([producer.get(id(x)) for x in xs])
        producer[id(out)] = i
    steps: list[Step] = []
    constants: list[Known] = []
    for (op, layer, xs, out), srcs in zip(tape, sources):
        key = None if op.param is None else model._key(op, layer)
        w_shape = None if key is None else tuple(model.params[key].shape)
        ctx = replace(model.ctx, buffer=lambda name, layer=layer: model.fixed_buffer(name, layer))    # as `_run`
        step = Step(op, ctx, [tuple(x.shape) for x in xs], tuple(out.shape), w_shape,
                    [varying(x.shape) if src is None else constants[src].value for x, src in zip(xs, srcs)],
                    lambda values, w, op=op, ctx=ctx: of(op).run(op, values, viewed(op, w), ctx), tuple(srcs),
                    tuple(None if src is None else constants[src].kind for src in srcs))
        steps.append(step)
        known = of(op).constants(op, step)
        constants.append(Known(varying(out.shape), torch.full(out.shape, ANY_KIND)) if known is None else known)
    return steps, constants


@_isolated
def liveness(model, tokens=None, inputs=None, roots: Mapping[str, object] | None = None) -> Liveness:
    """Run ``model`` (a `GraphModel`) forward once on ``tokens`` / ``inputs`` and sweep its demand backward from
    ``roots`` (tensor name -> its demanded entries at every instance, e.g. a loss inside a repeated block at each
    layer: a bool tensor broadcast to its executed shape; default: every entry of each loss and returned tensor)."""
    model.tape = []
    try:
        with torch.no_grad():
            model(tokens, inputs=inputs)
    except DerivationError:
        raise                       # the engine's refusal, not sizes the graph does not execute at
    except (RuntimeError, ValueError) as error:     # torch's shape errors and the executor's size checks
        after = f" after {model.tape[-1][0].output.name!r}" if model.tape else ""
        raise Unexecuted(f"the graph does not execute at these sizes{after}: {error}") from error
    finally:
        tape, model.tape = model.tape, None
    graph = model.graph
    steps, _ = forward_constants(model, tape)
    sources = [step.sources for step in steps]
    seeds = [torch.zeros(step.out_shape, dtype=torch.bool) for step in steps]     # the roots' entries
    if roots is None:
        roots = {t.name: True for t in (*graph.loss_inputs, *graph.return_inputs) if t.producer is not None}
    for name, mask in roots.items():
        for i in (i for i, step in enumerate(tape) if step[0].output.name == name):
            seeds[i] |= torch.as_tensor(mask, dtype=torch.bool).expand_as(seeds[i])
    demand = [seed.clone() for seed in seeds]
    params: dict[str, torch.Tensor] = {}                # parameter copy -> its demanded entries
    uses: dict[str, list[int]] = {}
    keys = [None if op.param is None else model._key(op, layer) for op, layer, _, _ in tape]
    memo: dict[tuple, tuple] = {}       # (tape entry, forward, output entries) -> its `reads`
    opaque: set[int] = set()            # the tape entries whose backward the interpreter refused (`_demand`)
    for i in reversed(range(len(tape))):
        op, layer, xs, out = tape[i]
        ins, w, refused = _demand(steps[i], demand[i])
        if refused:
            opaque.add(i)
        for slot, m in enumerate(ins):
            if tuple(m.shape) != steps[i].shapes[slot]:
                raise ValueError(f"liveness: {_name(op, layer)} returned demand {tuple(m.shape)} for input {slot}")
        if op.param is not None and (w is None or tuple(w.shape) != steps[i].w_shape):
            raise ValueError(f"liveness: {_name(op, layer)} returned no parameter demand of {steps[i].w_shape}")
        memo[i, False, demand[i].numpy().tobytes()] = (ins, w, set(), set())
        for slot, src in enumerate(sources[i]):
            if src is not None:
                demand[src] |= ins[slot]
        if keys[i] is not None:
            if op.attrs.get("parameter_detached"):
                w = torch.zeros_like(w)
            params[keys[i]] = params[keys[i]] | w if keys[i] in params else w
            uses.setdefault(keys[i], []).append(i)

    def reads(i: int, entries: torch.Tensor, forward: bool) -> tuple:
        """What the output ``entries`` of tape entry ``i`` read: the backward's demand (`_demand`), or (``forward``)
        the forward's reads (`_forward`); cached."""
        at = (i, forward, entries.numpy().tobytes())
        if at not in memo:
            if forward:
                memo[at] = _forward(steps[i], entries, *reads(i, entries, False)[:2])
            else:
                *back, refused = _demand(steps[i], entries)
                opaque.update({i} if refused else ())
                memo[at] = (*back, set(), set())
        return memo[at]

    def sweep(finite: bool, forward: bool) -> Sweep:
        """The invariance pass: per tape entry and kind K, the entries a K-change must leave unchanged for the loss to
        stay the same, mapped through each op's reads at the output kinds its invariance rule turns that change into
        (``finite``: invariances under every finite change only, not `LOCAL` or `SCALE`); each op reads what its
        backward demands, or (``forward``) what its forward reads (a stop-gradient's operand, a detached use)."""
        fix = [{kind: seed.clone() for kind in CHANGES} for seed in seeds]
        reach = [seed.clone() for seed in seeds]    # the entries any change must leave unchanged
        # per tape entry and kind: the ops downstream that a change of that kind reaches with their output unchanged
        stop: list[dict[str, set[str]]] = [{kind: set() for kind in CHANGES} for _ in steps]
        result = Sweep({}, {}, {})
        for i in reversed(range(len(tape))):
            op, layer, _, _ = tape[i]
            name, key = _name(op, layer), keys[i]
            covers = _covers(op, finite)
            needed = set().union(*(outs for slot in covers for outs in slot.values() if outs is not None)) - {ANY}
            read = {kind: reads(i, entries, forward) for kind, entries in ((ANY, reach[i]),
                                                                            *((k, fix[i][k]) for k in needed))}
            for kind, (_, _, checked, refused) in read.items():
                if not checked | refused:
                    continue
                ins, w = reads(i, reach[i] if kind == ANY else fix[i][kind], False)[:2]
                backward = [*ins, *([] if w is None else [w])]
                for slot in checked | refused:      # refused only if no read of it was checked
                    was, added = result.widened.get((i, slot), (True, torch.zeros_like(backward[slot])))
                    result.widened[i, slot] = (was and slot not in checked, added | ~backward[slot])
            for slot, src in enumerate(sources[i]):
                if src is None:
                    continue
                reach[src] |= read[ANY][0][slot]
                for kind, outs in covers[slot].items():
                    # any one covering kind suffices; uniting their reads is sound (a change zero on the union meets
                    # each), and ANY's read, which holds the others' (fixed lies within the reach), is needed only
                    # alone
                    if outs is not None:
                        fix[src][kind] |= torch.stack([read[o][0][slot] for o in outs - {ANY} or {ANY}]).any(0)
                    stop[src][kind] |= {name} if outs is None else set().union(*(stop[i][o] for o in outs - {ANY}))
            if key is not None:
                # a change of the parameter is a sum of single-entry changes: each entry needs one covering kind
                outs = covers[-1][ANY]
                seen = torch.zeros_like(params[key]) if outs is None else torch.stack([read[o][1] for o in outs]).all(0)
                result.stopped.setdefault(key, set()).update(
                    {name} if outs is None else set().union(*(stop[i][o] for o in outs - {ANY})))
                if op.attrs.get("parameter_detached"):      # read by its forward only
                    if forward and seen.any():
                        result.widened[i, len(op.inputs)] = (False, seen)
                    else:
                        seen = torch.zeros_like(seen)
                result.visible[key] = result.visible[key] | seen if key in result.visible else seen
        return result

    consumers: dict[int, list[tuple[int, int]]] = {}
    for i, srcs in enumerate(sources):
        for slot, src in enumerate(srcs):
            if src is not None:
                consumers.setdefault(src, []).append((i, slot))

    def reads_all(i: int) -> tuple:
        """The demand tape entry ``i`` sends with every entry of its output demanded: what it reads at all."""
        return reads(i, torch.ones(steps[i].out_shape, dtype=torch.bool), False)[:2]

    def narrowed(i: int, seen: set[int]) -> set[Cut]:
        """Why some entries of tape entry ``i``'s output are not demanded: the reads downstream that drop them."""
        if i in seen or bool(demand[i].all()):
            return set()
        seen.add(i)
        op = tape[i][0]
        if not consumers.get(i):
            return {Cut("unread", _name(*tape[i][:2]), f"is demanded at {_part(demand[i], op.output)}"
                        if demand[i].any() else "is never read")}
        found = set()
        for c, slot in consumers[i]:
            own = reads_all(c)[0][slot]
            if not own.any():
                found.add(Cut("blocks", _name(*tape[c][:2]), f"input {slot}"))
            elif not own.all():
                found.add(Cut("drops", _name(*tape[c][:2]), f"only {_part(own, tape[c][0].inputs[slot])} of input {slot}"))
            found |= narrowed(c, seen)
        return found

    def unreached(i: int, key: str) -> set[Cut]:
        """Why use ``i`` gives some entries of its parameter no gradient: its forward reads them and its backward
        stops them (`structural.reads`: per axis of whole-zero slices, split per index only where read), it never reads
        them, or the interpreter refused the forward (``zeroed``: unchecked)."""
        zero = ~reads_all(i)[1]
        if not zero.any():
            return set()
        step, name = steps[i], _name(*tape[i][:2])

        def read(entries: torch.Tensor) -> bool | None:
            try:
                return bool(_varies(step, {len(step.shapes): entries}).any())
            except structural.Refused:
                return None

        verdict = read(zero)
        parts = [(f"{int(zero.sum())} entries", verdict)]
        if verdict:         # some of them may be read and others not: per axis of whole-zero slices, then the rest
            parts, covered = [], torch.zeros_like(zero)
            for axis, dim in enumerate(dims[key]):
                kept = [j for j in range(zero.shape[axis]) if zero.select(axis, j).all()]
                if not kept:
                    continue
                entries = torch.zeros_like(zero).index_fill_(axis, torch.tensor(kept), True)
                covered |= entries
                together = read(entries)
                if together is not True or len(kept) == 1:
                    parts.append((f"{dim} {ranges(kept)}", together))
                    continue
                for j in kept:
                    row = torch.zeros_like(zero).index_fill_(axis, torch.tensor([j]), True)
                    parts.append((f"{dim} {ranges([j])}", read(row)))
            if (zero & ~covered).any():
                parts.append((f"{int((zero & ~covered).sum())} entries", read(zero & ~covered)))
        found = set()
        for flag, kind in ((True, "stops"), (None, "zeroed")):
            where = ", ".join(label for label, v in parts if v is flag)
            if where:
                found.add(Cut(kind, name, where))
        if any(v is False for _, v in parts):
            found.add(Cut("parameter", name, "only part" if reads_all(i)[1].any() else "none"))
        return found

    exact, finite, forward = sweep(False, False), sweep(True, False), sweep(True, True)

    def carriers(key: str, entries: torch.Tensor) -> set[tuple[int, int | None]]:
        """The widened reads (`Sweep.widened`) whose added entries a finite change of the parameter's ``entries``
        reaches: carried forward through the tape from its uses (`_varies`; a refusal varies everywhere), with the
        kinds the change is of (`_covers`, finite), stopped at an op whose output it leaves unchanged. Coarse: a read
        whose change an invariance further on stops is named too. Where it reaches none, the refused backwards it
        reaches (`_demand`; slot None): whether those pass a gradient is unchecked."""
        varied: dict[int, tuple[torch.Tensor, frozenset]] = {}  # tape entry -> the output entries changed, the kinds
        found, refused = set(), set()
        for i in range(min(uses[key]), len(tape)):
            at = {slot: varied[src] for slot, src in enumerate(sources[i]) if src in varied}
            if keys[i] == key:
                at[len(sources[i])] = (entries, frozenset({ANY}))
            covers, kinds, moved = _covers(tape[i][0], True), [], {}
            for slot, (mask, of_kinds) in at.items():
                outs = [covers[slot].get(k) for k in of_kinds if k in covers[slot]]
                if outs and any(o is None for o in outs):
                    continue                    # a change of one of its kinds leaves the output unchanged
                moved[slot] = mask
                kinds.append(frozenset().union(*outs) if outs else frozenset({ANY}))
                widened = forward.widened.get((i, slot))
                if widened is not None and (mask & widened[1]).any():
                    found.add((i, slot))
            if not moved:
                continue
            refused |= {(i, None)} if i in opaque else set()
            try:
                out = _varies(steps[i], moved)
            except structural.Refused:
                out = torch.ones(steps[i].out_shape, dtype=torch.bool)
            if out.any():                       # a sum of the slots' changes is of the kinds they share
                varied[i] = (out, frozenset.intersection(*kinds))
        return found or refused
    reasons, dims, invariant, local = {}, {}, {}, {}
    for key, demanded in params.items():
        param = tape[uses[key][0]][0].param
        dims[key] = (tuple(d.name for d in param.shape) if len(param.shape) == demanded.dim()
                     else tuple(f"axis {a}" for a in range(demanded.dim())))
        found = set()
        if not demanded.all():
            seen: set[int] = set()
            found = set().union(*(narrowed(i, seen) for i in uses[key]))
            for i in uses[key]:
                found |= unreached(i, key)
            found |= {Cut("detached", _name(*tape[i][:2])) for i in uses[key]
                      if tape[i][0].attrs.get("parameter_detached")}
        zero = exact.visible[key]
        if not torch.equal(zero, demanded):
            invariant[key] = demanded & ~zero
            if not exact.stopped[key]:     # a change unseen through a covering kind ends at an op it leaves unchanged
                raise RuntimeError(f"liveness: {key} is invariant with no op its changes reach unchanged")
            found |= {Cut("invariant", name) for name in finite.stopped[key]}
            found |= {Cut("local", name) for name in exact.stopped[key] - finite.stopped[key]}
            seen = invariant[key] & forward.visible[key]
            if seen.any():
                local[key] = seen
                at = " and ".join(sorted(finite.stopped[key]))
                carried = seen & ~finite.visible[key]
                if carried.any():
                    named = carriers(key, carried)
                    if not named:   # a carried entry reaches the loss through a widened read or a refused one
                        raise RuntimeError(f"liveness: {key} has entries carried by no widened read")
                    found |= {Cut("unproved" if slot is None or forward.widened[i, slot][0] else "carried",
                                  _name(*tape[i][:2]), at) for i, slot in named}
        if not zero.all():
            reasons[key] = tuple(sorted(found, key=str))
    tensors = {}
    for i, (op, layer, _, _) in enumerate(tape):
        key = (op.output.name, layer)
        tensors[key] = demand[i] if key not in tensors else tensors[key] | demand[i]
    return Liveness(tensors, exact.visible, dims, reasons, invariant, local)


@_isolated
def executed(graph, sizes: Mapping[str, int] | None = None, size: int = 4, depth: int = 2, batch: int = 2,
             seq: int | None = None, buffers: Mapping[str, tuple[torch.Tensor, tuple]] | None = None,
             layouts: Mapping[str, tuple[int, ...]] | None = None):
    """A float64 `GraphModel` of ``graph`` and a batch of its inputs (dense, standard normal: a generic point of every
    input encoding, one-hot ones included) laid out as each input's executed layout, for `liveness`: every dim its exact
    extent, else what its op's contract fixes (a concatenation's sum, `Primitive.derived_extents`), else ``size``
    (``sizes``: per-dim overrides, e.g. a trace's `Traced.base_sizes`), each stream ``depth`` blocks, ``seq`` positions
    where the trace recorded no count (default: more than twice every dim, so a block, window or kernel of positions
    fits twice with an incomplete tail). ``buffers``: the module buffers the graph loads, each serving every layer, with
    their extents (a trace's `Traced.buffers`); ``layouts``: a trace's `Traced.executed_layouts`, by which an input
    executed without its position axes gets none. Structure only: plain unit rules, multipliers 1."""
    rules = {name: Rule(name, "liveness", ONE, ONE, ONE if p.trainable else None, ONE if p.trainable else None,
                        role=None, stock=None, status=Status.STEPPED if p.trainable else Status.FROZEN)
             for name, p in graph.params.items()}
    given = dict(sizes or {})
    derived: dict[str, int] = {}
    known = lambda dim: given.get(dim.name, dim.extent or derived.get(dim.name, size))     # noqa: E731
    for _ in range(len(graph.ops) + 1):     # to a fixpoint: a concatenation may read a dim a later one fixes
        pairs = [(name, extent) for op in graph.ops for name, extent in of(op).derived_extents(op, known).items()
                 if name not in given]
        found = dict(pairs)
        if found == derived:
            conflicts = sorted({name for name, extent in pairs if found[name] != extent})
            if conflicts:
                raise Unexecuted(f"the dims {conflicts} are fixed to different extents by different ops")
            break
        derived = found
    else:
        raise Unexecuted(f"the dims {sorted(derived)} fix each other's extents without end")
    sizes = {d.name: known(d) for d in graph.dims.values()} | given
    shape = Shape(sizes, dict.fromkeys(graph.scaling_axes, 1.0), {s: depth for s in roles.blocks(graph)})
    model = GraphModel(graph, None, rules, shape).double()
    model.factors = {op.output.name: 1.0 for op in graph.free_scales}
    at_base = all(sizes[d.name] == d.base_size for d in graph.dims.values())
    for (name, _), storage in model._fixed_buffer_names.items():
        if name in (buffers or {}):
            value, extents = buffers[name]
            held = tuple(value.shape)
            needed = tuple(sizes[e] if isinstance(e, str) else held[k] if e is None and at_base else e
                           for k, e in enumerate(extents))
            if held != needed:
                raise Unexecuted(f"the module buffer {name!r} is held at the trace's base shape {held}, not at its "
                                 f"shape {needed} at these sizes")
            setattr(model, storage, value.to(model._dtype_anchor.device, copy=True,       # a trace's device may differ
                                             dtype=torch.float64 if value.is_floating_point() else value.dtype))
    seq = seq or 2 * max((shape.size(graph, d) for d in graph.dims), default=2) + 1

    def extent(t, axis: int, entry) -> int:
        if entry == "batch":
            return batch
        if holds_features(entry):
            return math.prod(shape.size(graph, d.name) for d in factors(entry))
        if isinstance(entry, int):
            return entry
        recorded = graph.counts.position_extents.get((t.name, axis))     # (base extent, scale): every ratio here is 1
        return seq if recorded is None else recorded[0]

    def axes(t) -> list[int]:
        """The physical layout's axes the executed input holds: every one, or (an executed layout of an axis per
        entry but the positions) all but the positions."""
        kept = [a for a, e in enumerate(t.physical_layout) if e == "batch" or holds_features(e)]
        count = len((layouts or {}).get(t.name, t.physical_layout))
        if count not in (len(t.physical_layout), len(kept)):
            raise Unexecuted(f"input {t.name}: an executed layout of {count} axes is neither its physical layout "
                             f"{t.physical_layout} nor that layout without its positions")
        return list(range(len(t.physical_layout))) if count == len(t.physical_layout) else kept

    inputs = {t.name: torch.randn([extent(t, a, t.physical_layout[a]) for a in axes(t)], dtype=torch.float64)
              for t in graph.tensors.values() if t.producer is None}
    return model, inputs
