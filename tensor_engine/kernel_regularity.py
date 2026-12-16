"""Kernel regularity of the trained program (P450 round 2), decided from declarations, never names.

* `RANK_STABLE_LIMIT`: the Master Theorem holds for all-PL programs; a kernel that is not pseudo-Lipschitz (a kinked op
  below a trained parameter, `Primitive.kinked`; a sign-type step, `Transform.sign_type`) refutes its moment bound
  (Prop R), and each two-sided hidden matrix then rests on (RS_lim).
* `KINKED_NORM_STEP`: a parameter feeding a normalisation (`Primitive.projects_backward`) and then, coordinatewise, a
  kink with dead entries (`Primitive.dead_entries`) under a sign-type step has an in-law step-1 update (Example K).

A step is sign-type at a parameter whose eps is sized below its trained gradient (its relative eps vanishes along
width: `EPS_BELOW_TRAINED_GRADIENT`) or at every eps (sign, Lion)."""
from __future__ import annotations

from .assumptions import KINKED_NORM_STEP, RANK_STABLE_LIMIT, Stated
from .checks import Fired
from .graph import Graph, Op, Tensor
from .param_geometry import both_fans_grow
from .primitives import of


def eps_vanishes(r) -> bool:
    """Whether parameter result ``r``'s eps is sized below its trained gradient, so its share falls along width."""
    return r is not None and r.eps_gradient is not None and not r.grad.le(r.eps_gradient)


def _trained_upstream(op: Op) -> bool:
    return any(o.param is not None and o.param.trainable for o in Graph.upstream_ops(op.inputs))


def non_pl(graph: Graph, sign_steps: set[str]) -> Fired:
    """Whether the trained program reads a kernel that is not pseudo-Lipschitz: a sign-type step, or a kinked op whose
    jumping derivative the backward reads (a trained parameter upstream)."""
    return bool(sign_steps) or any(of(op).kinked(op) and _trained_upstream(op) for op in graph.ops)


def two_sided_hidden(graph: Graph, geometry: dict) -> set[str]:
    """The trained matrices with both fans growing whose transpose the backward reads (a trained parameter upstream of
    their input)."""
    return {op.param.name for op in graph.ops if op.param is not None and op.param.trainable
            and both_fans_grow(op.param, geometry[op.param.name]) and _trained_upstream(op)}


def _reached(graph: Graph, start: Tensor, stop) -> list[Op]:
    """The ops satisfying ``stop`` that read ``start`` or a tensor elementwise ops compute from it."""
    found, seen, todo = [], set(), [start]
    while todo:
        t = todo.pop()
        for op in graph.ops:
            if t not in op.inputs or id(op) in seen:
                continue
            seen.add(id(op))
            if stop(op):
                found.append(op)
            elif of(op).elementwise(op):
                todo.append(op.output)
    return found


def feeds_norm_kink(graph: Graph, name: str) -> Fired:
    """Whether parameter ``name``'s output reaches, coordinatewise, a normalisation projecting its backward whose output
    reaches, coordinatewise, a kink with dead entries: the dead entries' rows get a CLT-scale gradient."""
    def kink(op):
        return of(op).dead_entries(op)

    def norm(op):
        return of(op).projects_backward(op)
    starts = [op.output for op in graph.ops if op.param is not None and op.param.name == name]
    return any(_reached(graph, n.output, kink) for start in starts for n in _reached(graph, start, norm))


def stated(graph: Graph, d, optimizer, geometry: dict) -> dict[str, tuple[Stated, ...]]:
    """`RANK_STABLE_LIMIT` on every two-sided hidden matrix of a non-PL program; `KINKED_NORM_STEP` on each sign-type
    parameter feeding a norm and then a kink (derivation ``d``'s eps sizes decide vanishing relative eps)."""
    signs = {name for name, p in graph.params.items() if p.trainable
             and optimizer.transform_for(p, geometry[name]).sign_type(eps_vanishes(d.params.get(name)))}
    out = {name: (RANK_STABLE_LIMIT,) for name in two_sided_hidden(graph, geometry)} if non_pl(graph, signs) else {}
    for name in signs:
        if feeds_norm_kink(graph, name):
            out[name] = out.get(name, ()) + (KINKED_NORM_STEP,)
    return out
