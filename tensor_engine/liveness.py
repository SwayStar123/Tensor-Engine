"""Index-level liveness: which entries of each executed tensor, and of each parameter, can reach the loss.

A backward demand pass over the dataflow of one executed forward (`GraphModel.tape`; the run supplies only shapes and
which op instance reads which). Every entry of a loss or returned tensor is demanded (`LOSS_READS_ALL`); each
primitive maps its output's demanded entries to its inputs' and its parameter's (`Primitive.demand`), given which
input entries are structural constants (a forward pass of `Primitive.constants`: an exact zero, a masked score). An
entry is demanded iff some demanded output entry depends on it at a generic point (inputs and parameters in general
position, no exact cancellation), so an undemanded entry has an identically zero gradient by structure. Granularity:
every executed axis (batch, positions, keys, entries, features, heads, groups, experts) and every parameter entry. A
parameter is also dead when the loss is invariant to it (`onset.invariant_params`), a cancellation rather than an index
structure.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from .assumptions import Stated
from .onset import invariant_params
from .primitives import of
from .primitives.dependence import Step, varying

LOSS_READS_ALL = Stated(
    "loss reads every output entry",
    "Liveness demands every entry of each loss and returned tensor: the loss depends on all of them.")


@dataclass(frozen=True)
class Liveness:
    tensors: dict[tuple[str, int], torch.Tensor]    # (tensor, layer) -> its demanded entries (executed shape)
    params: dict[str, torch.Tensor]                 # parameter copy (`GraphModel` key) -> its live entries
    dims: dict[str, tuple[str, ...]]                # parameter copy -> its stored axes' dim names
    reasons: dict[str, tuple[str, ...]]             # parameter copy with a dead entry -> why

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
    graph, ctx = model.graph, model.ctx
    steps: list[Step] = []
    constants: list[torch.Tensor] = []      # per tape entry: its output's structural constants
    for (op, layer, xs, out), srcs in zip(tape, sources):
        key = None if op.param is None else model._key(op, layer)
        w_shape = None if key is None else tuple(model.params[key].shape)
        step = Step(op, ctx, [tuple(x.shape) for x in xs], tuple(out.shape), w_shape,
                    [varying(x.shape) if src is None else constants[src] for x, src in zip(xs, srcs)],
                    lambda values, w, op=op: of(op).run(op, values, w, ctx))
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

    def narrowed(i: int, seen: set[int]) -> set[str]:
        """Where the demand of tape entry ``i`` loses entries: the consumers reading part of it."""
        if i in seen or bool(demand[i].all()):
            return set()
        seen.add(i)
        if not consumers.get(i):
            return set() if demand[i].any() else {f"{_name(*tape[i][:2])} is never read"}
        found = set()
        for c, slot in consumers[i]:
            if demand[c].all() or not demand[c].any() and not consumers.get(c):
                if not reads[(c, slot)].all():
                    found.add(f"{_name(*tape[c][:2])} reads {reads[(c, slot)].sum()} of "
                              f"{reads[(c, slot)].numel()} entries of input {slot}")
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
            found |= {f"{_name(*tape[i][:2])} reads its parameter at {int(live.sum())} of {live.numel()} entries"
                      for i in uses[key] if demand[i].all()}
            reasons[key] = tuple(sorted(found))
    tensors = {}
    for i, (op, layer, _, _) in enumerate(tape):
        key = (op.output.name, layer)
        tensors[key] = demand[i] if key not in tensors else tensors[key] | demand[i]
    return Liveness(tensors, params, dims, reasons)


def executed(graph, sizes: Mapping[str, int] | None = None, size: int = 4, depth: int = 2, batch: int = 2,
             seq: int = 5):
    """A float64 `GraphModel` of ``graph`` and a batch of its inputs (dense, standard normal: a generic point of every
    input encoding, one-hot ones included), for `liveness`: every dim ``size`` (``sizes``: per-dim overrides), each
    stream ``depth`` blocks, ``seq`` positions. Structure only: plain unit rules, multipliers 1."""
    from .exponents import ONE
    from .parameterize import Rule
    from .torch_model import GraphModel, Shape
    from . import roles
    rules = {name: Rule(name, "liveness", ONE, ONE, ONE if p.trainable else None, ONE if p.trainable else None,
                        plain_step=True) for name, p in graph.params.items()}
    sizes = dict(sizes or {})
    shape = Shape({d: sizes.get(d, size) for d in graph.dims}, dict.fromkeys(graph.scaling_axes, 1.0),
                  {s: depth for s in roles.blocks(graph)})
    model = GraphModel(graph, None, rules, shape).double()
    model.factors = {op.output.name: 1.0 for op in graph.free_scales}
    inputs = {t.name: torch.randn(batch, seq, *(shape.size(graph, d.name) for d in t.dims), dtype=torch.float64)
              for t in graph.tensors.values() if t.producer is None}
    return model, inputs
