"""How often an execution applies each stored parameter entry per example: the executed half of `solve._one_use`."""
import math
from dataclasses import replace

import torch

from .counts import is_batch_axis
from .graph import Dim
from .liveness import Unexecuted, executed, taped
from .primitives import of


def applied_once(graph) -> frozenset[str]:
    """The parameters each executed use of which (`liveness.executed`: a float64 run at small sizes) stores its
    logical size and applies each stored entry to at most one output entry of an example: example 0's entries are
    those that move when its inputs are redrawn, an entry's reach is where its Jacobian (at a random value) is
    nonzero. A graph that does not execute certifies none."""
    try:
        model, inputs = executed(graph)
        tape = _seeded(model, inputs)
        moved = _seeded(model, {name: _example_moved(graph.tensors[name], x) for name, x in inputs.items()})
    except Unexecuted:
        return frozenset()
    once: dict[str, bool] = {}
    for (op, layer, xs, out), (_, _, _, other) in zip(tape, moved, strict=True):
        if op.param is not None:
            once[op.param.name] = once.get(op.param.name, True) and _once(model, op, layer, xs, out != other)
    return frozenset(name for name, ok in once.items() if ok)


def _seeded(model, inputs) -> list:
    """`liveness.taped` under one fixed random state, so two runs differ only where their inputs do."""
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return taped(model, inputs=inputs)


def _example_moved(t, x: torch.Tensor) -> torch.Tensor:
    """``x``, input ``t`` as executed, with example 0 redrawn (every entry where it places no example axis)."""
    layout = t.physical_layout
    entries = layout if x.dim() == len(layout) else [e for e in layout if is_batch_axis(e) or isinstance(e, Dim)]
    axis = next((k for k, entry in enumerate(entries) if is_batch_axis(entry)), None)
    moved = x.clone()
    part = moved if axis is None else moved.select(axis, 0)
    part.copy_(torch.randn_like(part))
    return moved


def _once(model, op, layer: int, xs, example: torch.Tensor) -> bool:
    """Whether ``op`` at ``layer`` stores its parameter's logical size and each stored entry reaches at most one entry
    of the output where ``example`` is set."""
    stored = model.params[model._key(op, layer)].detach()
    if not example.any() or stored.numel() != math.prod(model.ctx.size(d) for d in op.param.shape):
        return False
    ctx = replace(model.ctx, buffer=lambda name: model.fixed_buffer(name, layer))
    xs = [x.detach() for x in xs]
    reach = torch.autograd.functional.jacobian(lambda w: of(op).run(op, xs, model.use(op, w), ctx)[example],
                                               torch.randn_like(stored))
    return bool(((reach.reshape(reach.shape[0], -1) != 0).sum(0) <= 1).all())
