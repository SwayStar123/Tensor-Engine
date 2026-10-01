"""Apply engine-derived rules to real PyTorch parameters.

Rules are exponents; turning them into numbers needs a *base* shape where the
base hyperparameters were tuned. Every quantity is ``base_value * ratio**exponent``,
with ratios such as ``{"width": width / base_width}``.
"""
from __future__ import annotations

from typing import Callable, Collection, Mapping

import torch

from .graph import Graph, Param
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
    ``optimizer`` (each parameter's dims, and the residual-stream dims that pick a per-row sphere's
    side). ``transposed``: engine parameters stored as (fan-in, fan-out), e.g. nn.Embedding's
    (vocab, d) weight, whose engine shape is (d, vocab).
    """
    if optimizer is not None and graph is None:
        raise ValueError("an optimizer descriptor needs the engine graph (parameter dims, stream dims)")
    engine_name = engine_name or (lambda key: key)
    stream_dims = frozenset(d for op in graph.ops if op.kind == "stream" for d in op.output.dims) if graph else frozenset()
    groups = []
    for key, p in params.items():
        name = engine_name(key)
        rule = rules[name]
        group = {"params": [p], "name": key, "lr": base_lr * rule.lr.value(ratios)}
        if base_eps is not None and rule.eps is not None:
            group["eps"] = base_eps * rule.eps.value(ratios)
        if optimizer is not None:
            group.update(_stored_update_config(optimizer, graph.params[name], stream_dims, name in transposed))
        groups.append(group)
    return groups


def _stored_update_config(optimizer, param: Param, stream_dims, transposed: bool) -> dict:
    """`torch_optim.update_config` for a parameter as stored, whose ``out_ndim`` leading dims are the
    rows the optimizer sees. Stored transposed, the rows are its fan-in, so a per-row sphere's side and
    Shampoo's left / right exponents swap (per-matrix spheres, Muon and elementwise directions do not
    depend on the orientation)."""
    from .torch_optim import update_config     # (imports the claims package; only needed here)
    config = update_config(optimizer, param, param.is_matrix, stream_dims)
    if not transposed:
        return {**config, "out_ndim": len(param.out_dims)}
    args = dict(config["transform_args"])
    if "e_left" in args:
        args["e_left"], args["e_right"] = args["e_right"], args["e_left"]
    side = {"in": "out", "out": "in"}[config["side"]]
    return {**config, "transform_args": args, "side": side, "out_ndim": len(param.in_dims)}
