"""How often an execution applies each stored parameter entry per example: the executed half of `solve._one_use`."""
import math
from dataclasses import replace

import torch

from .counts import is_batch_axis
from .errors import DerivationError
from .graph import Dim
from .liveness import Unexecuted, _isolated, executed, taped
from .primitives import of

DRAWS = 8       # random operand and parameter values whose Jacobians' nonzeros make up an entry's reach


@_isolated
def applied_once(graph) -> frozenset[str]:
    """The parameters each executed use of which (`liveness.executed`) stores its logical size and makes each stored
    entry reach at most one output entry per example, some entry one. A graph that does not run certifies nothing."""
    try:
        model, inputs = executed(graph)
        tapes = [_seeded(model, inputs)] + [
            _seeded(model, {name: _redrawn(graph.tensors[name], x, b) for name, x in inputs.items()}) for b in (0, 1)]
        once: dict[str, bool] = {}
        for (op, layer, xs, out), *others in zip(*tapes, strict=True):
            if op.param is not None:
                moved = [out != other[3] for other in others]
                shared = ~(moved[0] | moved[1])     # moved by no example's inputs: counted in every example
                examples = [m | shared for m in moved]
                once[op.param.name] = once.get(op.param.name, True) and _once(model, op, layer, xs, examples)
    except (Unexecuted, DerivationError, ValueError, RuntimeError):     # not run as traced: nothing certified
        return frozenset()
    return frozenset(name for name, ok in once.items() if ok)


def _seeded(model, inputs) -> list:
    """`liveness.taped` from one fixed random state, so two runs differ only where their inputs do."""
    torch.manual_seed(0)
    return taped(model, inputs=inputs)


def _redrawn(t, x: torch.Tensor, example: int) -> torch.Tensor:
    """``x``, input ``t`` as executed, with ``example`` redrawn (every entry where its layout has no example axis)."""
    layout = t.physical_layout
    entries = layout if x.dim() == len(layout) else [e for e in layout if e == "batch" or isinstance(e, Dim)]
    axis = next((k for k, entry in enumerate(entries) if is_batch_axis(entry)), None)
    moved = x.clone()
    part = moved if axis is None else moved.select(axis, example)
    part.copy_(torch.randn_like(part))
    return moved


def _once(model, op, layer: int, xs, examples: list[torch.Tensor]) -> bool:
    """Whether ``op`` at ``layer`` stores its parameter's logical size and each stored entry reaches (its Jacobian's
    nonzeros at the executed operands and at `DRAWS` random float operands and weights, so no zero operand hides a
    use) at most one output entry where each of ``examples`` is set, some entry one."""
    stored = model.params[model._key(op, layer)].detach()
    if not all(e.any() for e in examples) or stored.numel() != math.prod(model.ctx.size(d) for d in op.param.shape):
        return False
    ctx = replace(model.ctx, buffer=lambda name: model.fixed_buffer(name, layer))
    xs = [x.detach() for x in xs]
    draws = [xs] + [[torch.randn_like(x) if x.is_floating_point() else x for x in xs] for _ in range(DRAWS)]
    reach = sum((torch.autograd.functional.jacobian(lambda w: of(op).run(op, operands, model.use(op, w), ctx),
                                                    torch.randn_like(stored)) != 0).reshape(-1, stored.numel()).int()
                for operands in draws) > 0
    return bool(reach.any()) and all(bool((reach[e.reshape(-1)].sum(0) <= 1).all()) for e in examples)
