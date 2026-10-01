"""Apply engine-derived rules to real PyTorch parameters.

Rules are exponents; turning them into numbers needs a *base* shape where the
base hyperparameters were tuned. Every quantity is ``base_value * ratio**exponent``,
with ratios such as ``{"width": width / base_width}``.
"""
from __future__ import annotations

from typing import Callable, Collection, Mapping

import torch

from .graph import Graph, Op, Param, Tensor
from .parameterize import Rule


def multipliers(rules: Mapping[str, Rule], ratios: Mapping[str, float]) -> dict[str, float]:
    """Forward multiplier per parameter; the model must use ``multiplier * W`` in its forward."""
    return {name: r.multiplier.value(ratios) for name, r in rules.items()}


@torch.no_grad()
def init_(params: Mapping[str, torch.Tensor], rules: Mapping[str, Rule], ratios: Mapping[str, float],
          base_std: float | Mapping[str, float] = 1.0) -> None:
    """Gaussian init with engine-scaled std. ``base_std`` may be per-parameter."""
    for name, p in params.items():
        if rules[name].init_std is None:
            p.zero_()
            continue
        std = base_std[name] if isinstance(base_std, Mapping) else base_std
        p.normal_(0.0, std * rules[name].init_std.value(ratios))


def param_groups(params: Mapping[str, torch.Tensor], rules: Mapping[str, Rule], ratios: Mapping[str, float],
                 base_lr: float, base_eps: float | None = None, *, optimizer=None, graph: Graph | None = None,
                 engine_name: Callable[[str], str] | None = None, transposed: Collection[str] = ()) -> list[dict]:
    """One optimizer param group per parameter, with its engine-scaled lr (and eps, for Adam-like
    optimizers). With an engine ``optimizer`` descriptor, also how the parameter is updated
    (`torch_optim.update_config`, plus ``out_ndim``), for `torch_optim.EngineOptimizer`.

    ``params``: name -> tensor (e.g. ``dict(model.named_parameters())``); each group is named by its key.
    ``engine_name`` maps a key to its engine parameter (default: the key itself; e.g. every block of a
    repeated stack maps to the representative block). ``graph``: the engine graph, needed with
    ``optimizer`` (each parameter's dims, and which side of it is the residual stream, the side of a
    per-row sphere: `stream_sides`). ``transposed``: engine parameters stored as (fan-in, fan-out), e.g.
    nn.Embedding's (vocab, d) weight, whose engine shape is (d, vocab).
    """
    if optimizer is not None and graph is None:
        raise ValueError("an optimizer descriptor needs the engine graph (parameter dims, stream sides)")
    engine_name = engine_name or (lambda key: key)
    sides = stream_sides(graph) if optimizer is not None else {}
    groups = []
    for key, p in params.items():
        name = engine_name(key)
        rule = rules[name]
        group = {"params": [p], "name": key, "lr": base_lr * rule.lr.value(ratios)}
        if base_eps is not None and rule.eps is not None:
            group["eps"] = base_eps * rule.eps.value(ratios)
        if optimizer is not None:
            group.update(_stored_update_config(optimizer, graph.params[name], sides.get(name, "in"),
                                               name in transposed))
        groups.append(group)
    return groups


def _stored_update_config(optimizer, param: Param, side: str, transposed: bool) -> dict:
    """`torch_optim.update_config` for a parameter as stored, whose ``out_ndim`` leading dims are the
    rows the optimizer sees. Stored transposed, the rows are its fan-in, so a per-row sphere's side and
    Shampoo's left / right exponents swap (per-matrix spheres, Muon and elementwise directions do not
    depend on the orientation)."""
    from .torch_optim import update_config     # (imports the claims package; only needed here)
    config = update_config(optimizer, param, param.is_matrix, side)
    if not transposed:
        return {**config, "out_ndim": len(param.out_dims)}
    args = dict(config["transform_args"])
    if "e_left" in args:
        args["e_left"], args["e_right"] = args["e_right"], args["e_left"]
    side = {"in": "out", "out": "in"}[config["side"]]
    return {**config, "transform_args": args, "side": side, "out_ndim": len(param.in_dims)}


# ----- which side of a weight is the residual stream ------------------------------------------------
# Ops whose output carries their inputs' feature coordinates (elementwise, per-coordinate and regrouping
# ops, sums, attention's mixing of values over positions): a vector read or written through them is a
# vector of the same space. Linear maps and contractions start a new space.
CARRIES = {"scale", "bias", "gain", "offset", "norm", "act", "rope", "reshape", "expand", "concat", "mul", "add",
           "lerp", "residual", "stream", "attend"}


def _carried(op: Op) -> tuple[Tensor, ...]:
    """The inputs whose coordinates ``op``'s output carries (attention: the values, not the weights)."""
    if op.kind == "attend":
        return op.inputs[1:]
    return op.inputs if op.kind in CARRIES else ()


def _depends_on(t: Tensor, source: Tensor) -> bool:
    """Whether ``source`` is used to compute ``t``."""
    seen, todo = set(), [t]
    while todo:
        x = todo.pop()
        if x is source:
            return True
        if id(x) not in seen and x.producer is not None:
            seen.add(id(x))
            todo.extend(x.producer.inputs)
    return False


def stream_tensors(graph: Graph) -> set[int]:
    """ids of the residual-stream tensors: the skip input and the output of every residual add, i.e. of
    a declared stream or residual op, or of an add / lerp ``x + f(x)`` one of whose operands is used to
    compute the other (the skip; the other is the branch written into the stream)."""
    out: set[int] = set()
    for op in graph.ops:
        if op.kind in ("stream", "residual"):
            out |= {id(op.inputs[0]), id(op.output)}
        elif op.kind in ("add", "lerp"):
            a, b = op.inputs
            for skip, branch in ((a, b), (b, a)):
                if skip is not branch and _depends_on(branch, skip):
                    out |= {id(skip), id(op.output)}
    return out


def stream_sides(graph: Graph) -> dict[str, str]:
    """For each weight matrix, which of its vectors run along the residual stream: "in" (fan-in vectors)
    for a weight that reads the stream, "out" (fan-out vectors) for one that writes it. nGPT normalises
    these (the fan-in of W_q / W_up / the head, the fan-out of W_o / W_down / the input embedding), so
    they are a per-row sphere's side.

    Read from the graph's structure, not from dim names (a traced d -> d weight has the same dim on both
    sides): a use reads the stream when its input is a stream tensor (`stream_tensors`) carried through
    coordinate-preserving ops (`CARRIES`: norms, gains, reshapes, ...), and writes it when its output is
    carried into a stream tensor. A transposed (tied) use swaps the weight's sides. A weight whose uses
    put the stream on neither side or on both falls back to dims: "out" if its fan-out dims are dims of
    declared streams and its fan-in dims are not, else "in"."""
    streams = stream_tensors(graph)
    consumers: dict[int, list[Op]] = {}
    for op in graph.ops:
        for x in _carried(op):
            consumers.setdefault(id(x), []).append(op)

    def reaches_stream(t: Tensor, step) -> bool:
        seen, todo = set(), [t]
        while todo:
            x = todo.pop()
            if id(x) in streams:
                return True
            if id(x) not in seen:
                seen.add(id(x))
                todo.extend(step(x))
        return False

    def upstream(x: Tensor):
        return _carried(x.producer) if x.producer is not None else ()

    def downstream(x: Tensor):
        return [op.output for op in consumers.get(id(x), ())]

    found: dict[str, set[str]] = {}
    for op in graph.ops:
        if op.kind != "linear":
            continue
        sides = found.setdefault(op.param.name, set())
        swap = bool(op.attrs.get("transpose"))
        if reaches_stream(op.inputs[0], upstream):
            sides.add("out" if swap else "in")
        if reaches_stream(op.output, downstream):
            sides.add("in" if swap else "out")
    stream_dims = {d for op in graph.ops if op.kind == "stream" for d in op.output.dims}
    result = {}
    for name, p in graph.params.items():
        if not p.is_matrix:
            continue
        sides = found.get(name, set())
        if len(sides) == 1:
            result[name] = next(iter(sides))
        else:
            result[name] = "out" if set(p.out_dims) <= stream_dims and not set(p.in_dims) <= stream_dims else "in"
    return result
