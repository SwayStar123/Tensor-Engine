"""How often an execution applies each stored parameter entry per example: the executed half of `solve._one_use`."""
import math
from dataclasses import replace

import torch

from .counts import is_batch_axis
from .errors import DerivationError
from .graph import Dim
from .liveness import Unexecuted, _isolated, executed, taped
from .primitives import of

DRAWS = 8       # random parameter values whose Jacobians' nonzeros make up an entry's reach


@_isolated
def applied_once(graph) -> frozenset[str]:
    """The parameters every executed use of which (`liveness.executed`: float64, small sizes, two examples) stores its
    logical size and makes each stored entry reach at most one output entry of each example (those that move when that
    example's inputs are redrawn), some entry reaching one (a run blind to its parameter, e.g. detaching it, reaches
    none). An op whose inputs no example moves, or a graph that does not run, certifies nothing."""
    try:
        model, inputs = executed(graph)
        tapes = [_seeded(model, inputs)] + [
            _seeded(model, {name: _redrawn(graph.tensors[name], x, b) for name, x in inputs.items()}) for b in (0, 1)]
        once: dict[str, bool] = {}
        for (op, layer, xs, out), *others in zip(*tapes, strict=True):
            if op.param is not None:
                examples = [out != other[3] for other in others]
                once[op.param.name] = once.get(op.param.name, True) and _once(model, op, layer, xs, examples)
    except (Unexecuted, DerivationError, ValueError, RuntimeError):     # not run as traced: nothing certified
        return frozenset()
    return frozenset(name for name, ok in once.items() if ok)


def _seeded(model, inputs) -> list:
    """`liveness.taped` from one fixed random state, so two runs differ only where their inputs do."""
    torch.manual_seed(0)
    return taped(model, inputs=inputs)


def _redrawn(t, x: torch.Tensor, example: int) -> torch.Tensor:
    """``x``, input ``t`` as executed, with ``example`` redrawn (every entry where its layout places no example axis,
    which then certifies nothing)."""
    layout = t.physical_layout
    entries = layout if x.dim() == len(layout) else [e for e in layout if is_batch_axis(e) or isinstance(e, Dim)]
    axis = next((k for k, entry in enumerate(entries) if is_batch_axis(entry)), None)
    moved = x.clone()
    part = moved if axis is None else moved.select(axis, example)
    part.copy_(torch.randn_like(part))
    return moved


def _once(model, op, layer: int, xs, examples: list[torch.Tensor]) -> bool:
    """Whether ``op`` at ``layer`` stores its parameter's logical size and each stored entry reaches (its Jacobian's
    nonzeros at `DRAWS` random values) at most one output entry where each of ``examples`` is set, some entry one."""
    stored = model.params[model._key(op, layer)].detach()
    if not all(e.any() for e in examples) or stored.numel() != math.prod(model.ctx.size(d) for d in op.param.shape):
        return False
    ctx = replace(model.ctx, buffer=lambda name: model.fixed_buffer(name, layer))
    xs = [x.detach() for x in xs]
    reach = sum((torch.autograd.functional.jacobian(lambda w: of(op).run(op, xs, model.use(op, w), ctx),
                                                    torch.randn_like(stored)) != 0).reshape(-1, stored.numel()).int()
                for _ in range(DRAWS)) > 0
    return bool(reach.any()) and all(bool((reach[e.reshape(-1)].sum(0) <= 1).all()) for e in examples)
