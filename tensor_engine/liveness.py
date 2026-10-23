"""Index-level liveness: which entries of each executed tensor, and which parameters, can reach the loss.

A backward demand pass over the dataflow of one executed forward (`GraphModel.tape`; the run supplies only shapes and
which op instance reads which). Every entry of a loss or returned tensor is demanded (`LOSS_READS_ALL`); each
primitive maps its output's demanded indices to its inputs' and says whether its parameter is reached
(`Primitive.demand`), given which entries of each input are not structurally constant (a forward pass of
`Primitive.support`: a masked score, a zero attention weight). An entry is demanded iff some demanded output entry
depends on it at a generic point (inputs and parameters in general position, no exact cancellation), so an
undemanded entry has an identically zero gradient by structure. A parameter is dead when no demanded entry depends
on it, or when the loss is invariant to it (`onset.invariant_params`). Granularity: the non-feature axes of each
tensor (`lead_shape`); a parameter copy is live or dead as a whole.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from .assumptions import Stated
from .onset import invariant_params
from .primitives import of
from .primitives.base import lead_shape

LOSS_READS_ALL = Stated(
    "loss reads every output entry",
    "Liveness demands every entry of each loss and returned tensor: the loss depends on all of them.")


@dataclass(frozen=True)
class Liveness:
    tensors: dict[tuple[str, int], torch.Tensor]    # (tensor, layer) -> its demanded non-feature indices
    params: dict[str, bool]                         # parameter copy (`GraphModel` key) -> live
    reasons: dict[str, tuple[str, ...]]             # dead parameter copy -> why

    @property
    def dead(self) -> list[str]:
        return [key for key, live in self.params.items() if not live]


def _name(step) -> str:
    op, layer = step[0], step[1]
    return f"{op.kind} {op.output.name!r}@{layer}"


def liveness(model, tokens=None, inputs=None, roots: Mapping[str, object] | None = None) -> Liveness:
    """Run ``model`` (a `GraphModel`) forward once on ``tokens`` / ``inputs`` and sweep its demand backward from
    ``roots`` (tensor name -> its demanded non-feature indices at its last instance, a bool tensor broadcast to its
    lead shape; default: every entry of each loss and returned tensor)."""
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
    support: list[torch.Tensor] = []            # per tape entry: its output's structurally nonconstant entries
    read: list[list[torch.Tensor]] = []         # per tape entry: those of its inputs
    for (op, _, xs, out), srcs in zip(tape, sources):
        read.append([torch.ones(lead_shape(t, x.shape), dtype=torch.bool) if src is None else support[src]
                     for t, x, src in zip(op.inputs, xs, srcs)])
        known = of(op).support(op, read[-1], [x.shape for x in xs], model.ctx)
        support.append(torch.ones(lead_shape(op.output, out.shape), dtype=torch.bool) if known is None else known)
    demand = [torch.zeros(lead_shape(op.output, out.shape), dtype=torch.bool) for op, _, _, out in tape]
    if roots is None:
        roots = {t.name: True for t in (*graph.loss_inputs, *graph.return_inputs) if t.producer is not None}
    for name, mask in roots.items():
        last = max(i for i, step in enumerate(tape) if step[0].output.name == name)
        demand[last] |= torch.as_tensor(mask, dtype=torch.bool).expand_as(demand[last])
    params: dict[str, bool] = {}
    uses: dict[str, list[int]] = {}
    cuts: dict[tuple[int, int], bool] = {}      # (consumer, input slot) -> the consumer's output was demanded
    for i in reversed(range(len(tape))):
        op, layer, xs, out = tape[i]
        ins, live = of(op).demand(op, demand[i], [x.shape for x in xs], model.ctx, read[i])
        for slot, (src, x, m) in enumerate(zip(sources[i], xs, ins)):
            if tuple(m.shape) != lead_shape(op.inputs[slot], x.shape):
                raise ValueError(f"liveness: {_name(tape[i])} returned demand {tuple(m.shape)} for input {slot}")
            if src is not None:
                demand[src] |= m
                cuts[(i, slot)] = bool(demand[i].any()) and not bool(m.any())
        if op.param is not None:
            key = model._key(op, layer)
            params[key] = params.get(key, False) or (bool(live) and not op.attrs.get("parameter_detached"))
            uses.setdefault(key, []).append(i)
    invariant = invariant_params(graph)
    consumers: dict[int, list[tuple[int, int]]] = {}
    for i, srcs in enumerate(sources):
        for slot, src in enumerate(srcs):
            if src is not None:
                consumers.setdefault(src, []).append((i, slot))

    def cut_points(i: int, seen: set[int]) -> set[str]:
        if i in seen:
            return set()
        seen.add(i)
        if not consumers.get(i):
            return {f"{_name(tape[i])} is never read"}
        found = set()
        for c, slot in consumers[i]:
            if cuts[(c, slot)]:
                found.add(f"{_name(tape[c])} reads input {slot} at no demanded index")
            else:
                found |= cut_points(c, seen)
        return found

    reasons = {}
    for key, live in params.items():
        name = tape[uses[key][0]][0].param.name
        if name in invariant:
            params[key] = False
            reasons[key] = ("the loss is invariant to it (onset.invariant_params)",)
        elif not live:
            seen: set[int] = set()
            found = set().union(*(cut_points(i, seen) for i in uses[key] if not demand[i].any()))
            found |= {f"{_name(tape[i])} reads its parameter at no demanded index" for i in uses[key] if demand[i].any()}
            reasons[key] = tuple(sorted(found))
    tensors = {}
    for i, (op, layer, _, _) in enumerate(tape):
        key = (op.output.name, layer)
        tensors[key] = demand[i] if key not in tensors else tensors[key] | demand[i]
    return Liveness(tensors, params, reasons)
