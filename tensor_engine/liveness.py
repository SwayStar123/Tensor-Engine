"""Index-level liveness: which entries of each executed tensor, and of each parameter, can reach the loss.

A backward demand pass over the dataflow of one executed forward (`GraphModel.tape`; the run supplies only shapes and
which op instance reads which). Every entry of a loss or returned tensor is demanded (`LOSS_READS_ALL`); each
primitive maps its output's demanded entries to its inputs' and its parameter's (`Primitive.demand`), given which
input entries are structural constants (a forward pass of `Primitive.constants`: an exact zero, a masked score). An
entry is demanded iff some demanded output entry depends on it at a generic point (inputs and parameters in general
position, no exact cancellation), so an undemanded entry has an identically zero gradient by structure. An op without
a constants rule is taken to vary everywhere (the delta-rule scan, convolutions, the sinkhorn): conservative, it can
only call live an entry an exact zero upstream makes dead. Granularity:
every executed axis (batch, positions, keys, entries, features, heads, groups, experts) and every parameter entry. A
parameter is also dead when the loss is invariant to it (`onset.invariant_params`), a cancellation rather than an index
structure.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping

import torch

from . import roles
from .assumptions import Stated
from .exponents import ONE
from .graph import Dim
from .onset import invariant_params
from .parameterize import Rule
from .primitives import of
from .primitives.dependence import Step, varying
from .torch_model import GraphModel, Shape

LOSS_READS_ALL = Stated(
    "loss reads every output entry",
    "Liveness demands every entry of each loss and returned tensor: the loss depends on all of them.")


@dataclass(frozen=True)
class Liveness:
    tensors: dict[tuple[str, int], torch.Tensor]    # (tensor, layer) -> its demanded entries (executed shape)
    params: dict[str, torch.Tensor]                 # parameter copy (`GraphModel` key) -> its live entries
    dims: dict[str, tuple[str, ...]]                # parameter copy -> its stored axes' dim names
    reasons: dict[str, tuple[str, ...]]             # parameter copy with a dead entry -> why
    invariant: frozenset[str]                       # parameter copies dead because the loss is invariant to them

    @property
    def dead(self) -> list[str]:
        """Parameter copies none of whose entries is live."""
        return [key for key, live in self.params.items() if not live.any()]

    def dead_slices(self, key: str) -> dict[str, list[int]]:
        """Per stored axis (by dim name) of a parameter copy, the indices whose whole slice is dead."""
        live = self.params[key]
        return {dim: dead for axis, dim in enumerate(self.dims[key])
                if (dead := (~live.movedim(axis, 0).reshape(live.shape[axis], -1).any(1)).nonzero().flatten().tolist())}


def _name(op, layer: int) -> str:
    return f"{op.kind} {op.output.name!r}@{layer}"


def _part(mask: torch.Tensor, tensor) -> str:
    """The entries of an executed ``tensor`` that ``mask`` sets, per axis that it restricts (features by dim name)."""
    names = [f"axis {a}" for a in range(mask.dim() - len(tensor.dims))] + [d.name for d in tensor.dims]
    parts = []
    for axis, name in enumerate(names):
        kept = mask.movedim(axis, 0).reshape(mask.shape[axis], -1).any(1)
        if not kept.all():
            parts.append(f"{name} {kept.nonzero().flatten().tolist()} of {mask.shape[axis]}")
    return "; ".join(parts) or f"{int(mask.sum())} of {mask.numel()} entries"


def liveness(model, tokens=None, inputs=None, roots: Mapping[str, object] | None = None) -> Liveness:
    """Run ``model`` (a `GraphModel`) forward once on ``tokens`` / ``inputs`` and sweep its demand backward from
    ``roots`` (tensor name -> its demanded entries at its last instance, a bool tensor broadcast to its executed shape;
    default: every entry of each loss and returned tensor)."""
    model.tape = []
    try:
        with torch.no_grad():
            model(tokens, inputs=inputs)
        tape = model.tape
    finally:
        model.tape = None
    producer: dict[int, int] = {}
    sources = []
    for i, (op, layer, xs, out) in enumerate(tape):
        sources.append([producer.get(id(x)) for x in xs])
        producer[id(out)] = i
    graph = model.graph
    steps: list[Step] = []
    constants: list[torch.Tensor] = []      # per tape entry: its output's structural constants
    for (op, layer, xs, out), srcs in zip(tape, sources):
        key = None if op.param is None else model._key(op, layer)
        w_shape = None if key is None else tuple(model.params[key].shape)
        ctx = replace(model.ctx, buffer=lambda name, layer=layer: model.fixed_buffer(name, layer))    # as `_run`
        step = Step(op, ctx, [tuple(x.shape) for x in xs], tuple(out.shape), w_shape,
                    [varying(x.shape) if src is None else constants[src] for x, src in zip(xs, srcs)],
                    lambda values, w, op=op, ctx=ctx: of(op).run(op, values, w, ctx), tuple(srcs))
        steps.append(step)
        known = of(op).constants(op, step)
        constants.append(varying(out.shape) if known is None else known)
    demand = [torch.zeros(step.out_shape, dtype=torch.bool) for step in steps]
    if roots is None:
        roots = {t.name: True for t in (*graph.loss_inputs, *graph.return_inputs) if t.producer is not None}
    for name, mask in roots.items():
        last = max(i for i, step in enumerate(tape) if step[0].output.name == name)
        demand[last] |= torch.as_tensor(mask, dtype=torch.bool).expand_as(demand[last])
    params: dict[str, torch.Tensor] = {}
    uses: dict[str, list[int]] = {}
    reads: dict[tuple[int, int], torch.Tensor] = {}     # (consumer, input slot) -> the demand it sends that input
    for i in reversed(range(len(tape))):
        op, layer, xs, out = tape[i]
        ins, w = of(op).demand(op, steps[i], demand[i])
        for slot, (src, m) in enumerate(zip(sources[i], ins)):
            if tuple(m.shape) != steps[i].shapes[slot]:
                raise ValueError(f"liveness: {_name(op, layer)} returned demand {tuple(m.shape)} for input {slot}")
            reads[(i, slot)] = m
            if src is not None:
                demand[src] |= m
        if op.param is not None:
            key = model._key(op, layer)
            if w is None or tuple(w.shape) != steps[i].w_shape:
                raise ValueError(f"liveness: {_name(op, layer)} returned no parameter demand of {steps[i].w_shape}")
            if op.attrs.get("parameter_detached"):
                w = torch.zeros_like(w)
            params[key] = params[key] | w if key in params else w
            uses.setdefault(key, []).append(i)
    consumers: dict[int, list[tuple[int, int]]] = {}
    for i, srcs in enumerate(sources):
        for slot, src in enumerate(srcs):
            if src is not None:
                consumers.setdefault(src, []).append((i, slot))

    full: dict[int, tuple] = {}

    def reads_all(i: int) -> tuple:
        """The demand tape entry ``i`` sends with every entry of its output demanded: what it reads at all."""
        if i not in full:
            op = tape[i][0]
            full[i] = of(op).demand(op, steps[i], torch.ones(steps[i].out_shape, dtype=torch.bool))
        return full[i]

    def narrowed(i: int, seen: set[int]) -> set[str]:
        """Why some entries of tape entry ``i``'s output are not demanded: the reads downstream that drop them."""
        if i in seen or bool(demand[i].all()):
            return set()
        seen.add(i)
        op = tape[i][0]
        if not consumers.get(i):
            return ({f"{_name(*tape[i][:2])} is demanded at {_part(demand[i], op.output)}"} if demand[i].any()
                    else {f"{_name(*tape[i][:2])} is never read"})
        found = set()
        for c, slot in consumers[i]:
            own = reads_all(c)[0][slot]
            if not own.any():
                found.add(f"{_name(*tape[c][:2])} reads none of input {slot}")
            elif not own.all():
                found.add(f"{_name(*tape[c][:2])} reads only {_part(own, tape[c][0].inputs[slot])} of input {slot}")
            found |= narrowed(c, seen)
        return found

    invariant = invariant_params(graph)
    reasons, dims = {}, {}
    for key, live in params.items():
        param = tape[uses[key][0]][0].param
        dims[key] = (tuple(d.name for d in param.shape) if len(param.shape) == live.dim()
                     else tuple(f"axis {a}" for a in range(live.dim())))
        if param.name in invariant:
            params[key] = torch.zeros_like(live)
            reasons[key] = ("the loss is invariant to it (onset.invariant_params)",)
        elif not live.all():
            seen: set[int] = set()
            found = set().union(*(narrowed(i, seen) for i in uses[key]))
            found |= {f"{_name(*tape[i][:2])} reads only part of its parameter" for i in uses[key]
                      if not reads_all(i)[1].all()}
            found |= {f"{_name(*tape[i][:2])} uses it detached" for i in uses[key]
                      if tape[i][0].attrs.get("parameter_detached")}
            reasons[key] = tuple(sorted(found))
    tensors = {}
    for i, (op, layer, _, _) in enumerate(tape):
        key = (op.output.name, layer)
        tensors[key] = demand[i] if key not in tensors else tensors[key] | demand[i]
    return Liveness(tensors, params, dims, reasons, frozenset(k for k, p in params.items()
                                                              if tape[uses[k][0]][0].param.name in invariant))


def executed(graph, sizes: Mapping[str, int] | None = None, size: int = 4, depth: int = 2, batch: int = 2,
             seq: int | None = None):
    """A float64 `GraphModel` of ``graph`` and a batch of its inputs (dense, standard normal: a generic point of every
    input encoding, one-hot ones included) laid out as each input's executed layout, for `liveness`: every dim ``size``
    (``sizes``: per-dim overrides, e.g. a trace's `Traced.base_sizes`), each stream ``depth`` blocks, ``seq`` positions
    where the trace recorded no count (default: more than twice every dim, so a block, window or kernel of positions
    fits twice with an incomplete tail). Structure only: plain unit rules, multipliers 1."""
    rules = {name: Rule(name, "liveness", ONE, ONE, ONE if p.trainable else None, ONE if p.trainable else None,
                        plain_step=True) for name, p in graph.params.items()}
    sizes = dict(sizes or {})
    shape = Shape({d: sizes.get(d, size) for d in graph.dims}, dict.fromkeys(graph.scaling_axes, 1.0),
                  {s: depth for s in roles.blocks(graph)})
    model = GraphModel(graph, None, rules, shape).double()
    model.factors = {op.output.name: 1.0 for op in graph.free_scales}
    seq = seq or 2 * max((shape.size(graph, d) for d in graph.dims), default=2) + 1

    def extent(t, axis: int, entry) -> int:
        if entry == "batch":
            return batch
        if isinstance(entry, Dim):
            return shape.size(graph, entry.name)
        return entry if isinstance(entry, int) else graph.position_extents.get((t.name, axis), seq)

    inputs = {t.name: torch.randn([extent(t, a, e) for a, e in enumerate(t.physical_layout)], dtype=torch.float64)
              for t in graph.tensors.values() if t.producer is None}
    return model, inputs
