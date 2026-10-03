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
from .param_geometry import ParamGeometry, param_geometry
from .roles import stream_sides, stream_tensors  # noqa: F401  (stream_tensors: re-exported)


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
    """One optimizer param group per trainable parameter (frozen ones, requires_grad=False or a frozen engine
    parameter, `Param.trainable`, get none), with its engine-scaled lr (and eps, for Adam-like
    optimizers). With an engine ``optimizer`` descriptor, also how the parameter is updated
    (`torch_optim.update_config`, plus ``out_ndim``), for `torch_optim.EngineOptimizer`.

    ``params``: name -> tensor (e.g. ``dict(model.named_parameters())``); each group is named by its key.
    ``engine_name`` maps a key to its engine parameter (default: the key itself; e.g. every block of a
    repeated stack maps to the representative block). ``graph``: the engine graph, needed with
    ``optimizer`` (each parameter's dims, and which side of it is the residual stream, the side of a
    per-row sphere: `stream_sides`; and each parameter's geometry, `param_geometry`, which the descriptor assigns
    its update by). ``transposed``: engine parameters stored as (fan-in, fan-out), e.g.
    nn.Embedding's (vocab, d) weight, whose engine shape is (d, vocab).
    """
    if optimizer is not None and graph is None:
        raise ValueError("an optimizer descriptor needs the engine graph (parameter dims, stream sides)")
    engine_name = engine_name or (lambda key: key)
    sides = stream_sides(graph) if optimizer is not None else {}
    geometry = param_geometry(graph) if optimizer is not None else {}
    groups = []
    for key, p in params.items():
        if not p.requires_grad:
            continue        # frozen in torch (e.g. a LoRA base weight): not optimised, so no group
        name = engine_name(key)
        rule = rules[name]
        if rule.lr is None:
            continue        # a frozen engine parameter: no lr
        group = {"params": [p], "name": key, "lr": base_lr * rule.lr.value(ratios)}
        if base_eps is not None and rule.eps is not None:
            group["eps"] = base_eps * rule.eps.value(ratios)
        if optimizer is not None:
            group.update(_stored_update_config(optimizer, graph.params[name], geometry[name], sides.get(name, "in"),
                                               name in transposed))
            # stored with extra leading size-1 dims (e.g. a (1, positions, d) table): they carry no
            # coordinates, so the rows the optimizer sees start after them (a stack of matrices: before its members)
            extra = p.dim() - len(graph.params[name].shape)
            if extra > 0 and all(size == 1 for size in p.shape[:extra]):
                group["group_ndim" if group["group_ndim"] else "out_ndim"] += extra
        groups.append(group)
    return groups


def _stored_update_config(optimizer, param: Param, geometry: ParamGeometry, side: str, transposed: bool) -> dict:
    """`torch_optim.update_config` for a parameter as stored: its ``group_ndim`` leading dims stack independent
    members (`Param.group_dims`; each member is its own matrix), the next ``out_ndim`` are the rows the optimizer sees.
    Stored transposed, the rows are its fan-in, so a per-row sphere's side swaps and so does a sided transform
    (`calculus.Transform.transposed`, e.g. Shampoo's left / right exponents)."""
    from .torch_optim import update_config     # (imports the claims package; only needed here)
    config = {**update_config(optimizer, param, geometry, side), "group_ndim": len(param.group_dims)}
    if not transposed:
        return {**config, "out_ndim": len(param.out_dims)}
    if param.group_dims:
        raise NotImplementedError(f"{param.name}: a stack of matrices stored transposed")
    side = {"in": "out", "out": "in"}[config["side"]]
    transform = config["transform"].transposed()
    return {**config, "transform": transform, "direction": transform.name, "side": side, "out_ndim": len(param.in_dims)}
