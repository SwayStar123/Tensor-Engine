"""Apply engine-derived rules to real PyTorch parameters.

Rules are exponents; turning them into numbers needs a *base* shape where the
base hyperparameters were tuned. Every quantity is ``base_value * ratio**exponent``,
with ratios such as ``{"width": width / base_width}``.
"""
from __future__ import annotations

from typing import Callable, Collection, Mapping

import torch

from .assumptions import MOVING_BETA_STEP_BOUND, Rung
from .graph import Graph, Param
from .parameterization import Rule, rule_for
from .sde import Undetermined
from .param_geometry import ParamGeometry, param_geometry
from .roles import stream_sides


def param_groups(params: Mapping[str, torch.Tensor], rules: Mapping[str, Rule], ratios: Mapping[str, float],
                 base_lr: float, base_eps: float | None = None, *, base_betas: tuple[float, float] | None = None,
                 optimizer=None, graph: Graph | None = None, engine_name: Callable[[str], str] | None = None,
                 transposed: Collection[str] = (), base_weight_decay: float | None = None,
                 member_shapes: Mapping[str, tuple[int, int]] | None = None) -> list[dict]:
    """One optimizer param group per trainable parameter (frozen ones, requires_grad=False or a frozen engine
    parameter, `Param.trainable`, get none), with its engine-scaled lr (and eps, for Adam-like optimizers:
    ``base_eps`` is required where the rule scales eps). With an engine ``optimizer`` descriptor, also how the
    parameter is updated (`torch_optim.update_config`, plus ``out_ndim``), for `torch_optim.EngineOptimizer`.

    ``params``: name -> tensor (e.g. ``dict(model.named_parameters())``); each group is named by its key.
    ``engine_name`` maps a key to its engine parameter (default: the key itself; e.g. every block of a
    repeated stack maps to the representative block). ``graph``: the engine graph, needed with
    ``optimizer`` (each parameter's dims, and which side of it is the residual stream, the side of a
    per-row sphere: `stream_sides`; and each parameter's geometry, `param_geometry`, which the descriptor assigns
    its update by). ``transposed``: engine parameters stored as (fan-in, fan-out), e.g.
    nn.Embedding's (vocab, d) weight, whose engine shape is (d, vocab). ``base_weight_decay``: each group's
    ``weight_decay`` is the base value times the rule's (`Rule.weight_decay`; 0 where the rule has none, e.g. on a
    sphere), and 0 for every group if None (never the optimizer's own default): decay as torch.optim.AdamW and
    `EngineOptimizer` apply it, theta <- theta (1 - lr wd), as `codegen` renders.
    ``base_betas`` (every trainable group has beta clock rules) are rendered by scaling each complement,
    ``1 - beta``, by its rule. A rule derived at a declared base (`Rule.base`, from `calculus.Optimizer.with_base`) is
    rendered from it alone: ``base_betas`` and ``base_eps`` must be omitted, and a given ``optimizer`` must declare the
    same base. A rule without one needs ``base_betas`` (and no ``optimizer`` base).
    """
    from .torch_optim import PROVED_STEP_BOUND, validate_proved_step_bound
    if optimizer is not None and graph is None:
        raise ValueError("an optimizer descriptor needs the engine graph (parameter dims, stream sides)")
    given_betas, given_eps = base_betas, base_eps
    engine_name = engine_name or (lambda key: key)
    sides = stream_sides(graph) if optimizer is not None else {}
    geometry = param_geometry(graph) if optimizer is not None else {}
    groups = []
    for key, p in params.items():
        if not p.requires_grad:
            continue        # frozen in torch (e.g. a LoRA base weight): not optimised, so no group
        name = engine_name(key)
        rule = rule_for(rules, name, True)
        if rule.lr is None:
            continue        # a frozen engine parameter, or one the loss ignores: no lr
        for coefficient in ("lr", "eps", "weight_decay"):
            value = getattr(rule, coefficient)
            if isinstance(value, Undetermined):
                raise ValueError(f"{name}: {coefficient} is undetermined: {value.reason}")
        base_betas, base_eps = _base_values(name, rule, optimizer, given_betas, given_eps)
        if base_eps is None and rule.eps is not None:
            raise ValueError(f"{name}: its rule scales eps ({rule.eps}); pass base_eps")
        group = {"params": [p], "name": key, "lr": base_lr * rule.lr.value(ratios)}
        beta_factors = (rule.one_minus_beta1, rule.one_minus_beta2)
        if any(factor is None for factor in beta_factors):
            raise ValueError(f"{name}: trainable parameter has no beta clock rule")
        betas = tuple(1 - (1 - beta) * factor.value(ratios)
                      for beta, factor in zip(base_betas, beta_factors))
        invalid = [(index, beta) for index, beta in enumerate(betas, 1) if beta < 0 or beta >= 1]
        if invalid:
            index, beta = invalid[0]
            raise ValueError(f"{name}: rendered beta{index}={beta} is outside [0, 1)")
        group["betas"] = betas
        if any(a.name == MOVING_BETA_STEP_BOUND.name and a.rung is Rung.PROVED for a in rule.assumes):
            if rule.one_minus_beta1 != rule.one_minus_beta2:     # the proof is for one clock (`adam_clock_bound` (e))
                raise ValueError(f"{name}: its moving-beta step bound is proved for one beta clock, but the factors "
                                 f"differ: {rule.one_minus_beta1} vs {rule.one_minus_beta2}")
            group[PROVED_STEP_BOUND] = True
        if rule.eps is not None:
            group["eps"] = base_eps * rule.eps.value(ratios)
        if group.get(PROVED_STEP_BOUND):
            validate_proved_step_bound(group)
        no_decay = base_weight_decay is None or rule.weight_decay is None
        group["weight_decay"] = 0.0 if no_decay else base_weight_decay * rule.weight_decay.value(ratios)
        if base_weight_decay is not None:
            group["gradient_coupled_l2"] = rule.gradient_coupled_l2
        if optimizer is not None:
            group.update(_stored_update_config(optimizer, graph.params[name], geometry[name], sides.get(name, "in"),
                                               name in transposed))
            # stored with extra leading size-1 dims (e.g. a (1, positions, d) table): they carry no
            # coordinates, so the rows the optimizer sees start after them (a stack of matrices: before its members)
            extra = p.dim() - len(graph.params[name].shape)
            if extra > 0 and all(size == 1 for size in p.shape[:extra]):
                group["group_ndim" if group["group_ndim"] else "out_ndim"] += extra
            if member_shapes and name in member_shapes:
                group["member_shape"] = member_shapes[name]
        groups.append(group)
    return groups


def _base_values(name: str, rule: Rule, optimizer, betas, eps) -> tuple[tuple[float, float], float | None]:
    """The base betas and eps ``rule``'s group renders from: its recorded base, else the caller's."""
    declared = optimizer.base if optimizer is not None else None
    if rule.base is not None:
        if betas is not None or eps is not None:
            raise ValueError(f"{name}: its rule was derived at a declared base: omit base_betas and base_eps")
        if declared is not None and declared != rule.base:
            raise ValueError(f"{name}: the optimizer declares base {declared}, but the rule was derived at {rule.base}")
        return rule.base.betas, rule.base.eps
    if declared is not None:
        raise ValueError(f"{name}: the optimizer declares a base the rule was not derived at (derive with it)")
    if betas is None:
        raise ValueError("base_betas is required (or derive at a declared base: `Optimizer.with_base`)")
    if len(betas) != 2:
        raise ValueError(f"base_betas must contain beta1 and beta2, got {betas}")
    return betas, eps


def _stored_update_config(optimizer, param: Param, geometry: ParamGeometry, side: str, transposed: bool) -> dict:
    """`torch_optim.update_config` for a parameter as stored: its ``group_ndim`` leading dims stack independent
    members (`Param.group_dims`; each member is its own matrix), the next ``out_ndim`` are the rows the optimizer sees.
    Stored transposed, the rows are its fan-in, so a per-row sphere's side swaps and so does a sided transform
    (`calculus.Transform.transposed`, e.g. Shampoo's left / right exponents)."""
    from .torch_optim import update_config     # (imports the claims package; only needed here)
    config = {**update_config(optimizer, param, geometry, side), "group_ndim": len(param.group_dims)}
    rows = config["transform"].stored_rows(param, transposed)
    if not transposed:
        return {**config, "out_ndim": rows}
    if param.group_dims:
        raise NotImplementedError(f"{param.name}: a stack of matrices stored transposed")
    side = {"in": "out", "out": "in"}[config["side"]]
    transform = config["transform"].transposed()
    return {**config, "transform": transform, "direction": transform.name, "side": side, "out_ndim": rows}
