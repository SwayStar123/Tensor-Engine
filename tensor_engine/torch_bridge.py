"""Apply engine-derived rules to real PyTorch parameters.

Rules are exponents; turning them into numbers needs a *base* shape where the
base hyperparameters were tuned. Every quantity is ``base_value * ratio**exponent``,
with ratios such as ``{"width": width / base_width}``.
"""
from __future__ import annotations

from typing import Callable, Collection, Mapping

import torch

from .graph import Graph, Param
from .parameterization import Rule, rule_for
from .assumptions import MOVING_BETA_STEP_BOUND
from .calculus import StepForm
from .sde import H, Undetermined, clock_bound_record, horizon_bound_record
from .param_geometry import ParamGeometry, param_geometry
from .roles import stream_sides
from .errors import DerivationError


def param_groups(params: Mapping[str, torch.Tensor], rules: Mapping[str, Rule], ratios: Mapping[str, float],
                 base_lr: float, *, optimizer=None, graph: Graph | None = None,
                 engine_name: Callable[[str], str] | None = None, transposed: Collection[str] = (),
                 base_weight_decay: float | None = None,
                 member_shapes: Mapping[str, tuple[int, int]] | None = None) -> list[dict]:
    """One optimizer param group per trainable parameter (frozen ones, requires_grad=False or a frozen engine
    parameter, `Param.trainable`, get none), with its engine-scaled lr, betas and eps (where the rule scales eps), both
    from the rule's recorded base (`Rule.base`, the optimizer's `calculus.Optimizer.base`). With an engine
    ``optimizer`` descriptor (whose base must be the rules'), also how the parameter is updated
    (`torch_optim.update_config`, plus ``out_ndim``), for `torch_optim.EngineOptimizer`.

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
    Each base beta (every trainable group has beta clock rules) is rendered by scaling its complement, ``1 - beta``,
    by its rule. A rule's moving-beta record is proved for Adam's step: only with ``optimizer`` do the groups carry
    their transform, so only then is that checked; without one the caller runs Adam (torch's or `EngineOptimizer`'s).
    """
    if optimizer is not None and graph is None:
        raise ValueError("an optimizer descriptor needs the engine graph (parameter dims, stream sides); pass graph=...")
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
                raise DerivationError(f"{name}: {coefficient} is undetermined: {value.reason}")
        base = rule.base
        if base is None:
            raise ValueError(f"{name}: its stepped rule records no base betas and eps (render it with `parameterize`)")
        if optimizer is not None and optimizer.base != base:
            raise ValueError(f"{name}: the optimizer's base {optimizer.base} is not the one its rule was derived at, "
                             f"{base}")
        clock = [o for o in rule.decided if o.name == MOVING_BETA_STEP_BOUND.name]
        on_one_clock = clock == [clock_bound_record(base.betas, base.eps)]
        on_run_clock = clock == [horizon_bound_record(base.betas, base.eps)]
        if clock and not (on_one_clock or on_run_clock):
            raise ValueError(f"{name}: its rule's moving-beta step bound was decided at other betas or eps "
                             f"({clock[0].reason}) than its base {base}")
        if ((on_one_clock and base.betas[0] > base.betas[1]) or (on_run_clock and min(base.betas) < 0.5)
                or (clock and not base.eps > 0)):     # a loaded rule's
            raise ValueError(f"{name}: its rule's moving-beta step bound ({clock[0].reason}) is outside its proof at "
                             f"base {base}")
        group = {"params": [p], "name": key, "lr": base_lr * rule.lr.value(ratios)}
        beta_factors = (rule.one_minus_beta1, rule.one_minus_beta2)
        if any(factor is None for factor in beta_factors):
            raise DerivationError(f"{name}: trainable parameter has no beta clock rule")
        betas = tuple(1 - (1 - beta) * factor.value(ratios)
                      for beta, factor in zip(base.betas, beta_factors))
        invalid = [(index, beta) for index, beta in enumerate(betas, 1) if beta < 0 or beta >= 1]
        if invalid:
            index, beta = invalid[0]
            raise DerivationError(f"{name}: rendered beta{index}={beta} is outside [0, 1)")
        if clock and rule.one_minus_beta1 != rule.one_minus_beta2:
            raise DerivationError(f"{name}: its rule's moving-beta step bound ({clock[0].reason}) needs both betas on "
                                  f"one clock, got {beta_factors}")
        if on_one_clock and betas[1] == 0:      # `adam_clock_bound` (e) needs kappa h < 1
            raise DerivationError(f"{name}: its rule's moving-beta step bound ({clock[0].reason}) needs a rendered "
                                  f"beta2 > 0, got {betas}")
        if on_run_clock and rule.one_minus_beta1 != H:     # c_i fixed only on B/D
            raise DerivationError(f"{name}: its rule's moving-beta step bound ({clock[0].reason}) needs both beta "
                                  f"clocks on the run's step clock {H}, got {beta_factors}")
        if on_run_clock and min(betas) < 0.5:      # `adam_horizon_bound` needs c_i h <= 1/2 at this size
            raise DerivationError(f"{name}: its rule's moving-beta step bound ({clock[0].reason}) needs rendered betas "
                                  f">= 1/2, got {betas}")
        group["betas"] = betas
        if rule.eps is not None:
            group["eps"] = base.eps * rule.eps.value(ratios)
        if clock and not group.get("eps", 0) > 0:      # eps > 0: no executed 0/0
            raise DerivationError(f"{name}: its rule's moving-beta step bound ({clock[0].reason}) needs a rendered "
                                  f"eps > 0, got {group.get('eps')}")
        no_decay = base_weight_decay is None or rule.weight_decay is None
        group["weight_decay"] = 0.0 if no_decay else base_weight_decay * rule.weight_decay.value(ratios)
        if base_weight_decay is not None:
            group["gradient_coupled_l2"] = rule.gradient_coupled_l2
        if optimizer is not None:
            declared = optimizer.coupled_l2_decay(graph.params[name], geometry[name])
            if declared is not None and declared != (base_weight_decay or 0.0):
                raise ValueError(f"{name}: the descriptor declares coupled L2 lambda {declared}, the groups "
                                 f"base_weight_decay {base_weight_decay}")
            group.update(_stored_update_config(optimizer, graph.params[name], geometry[name], sides.get(name, "in"),
                                               name in transposed))
            if clock and group["transform"].step_form is not StepForm.ADAM:
                raise ValueError(f"{name}: its rule's moving-beta step bound ({clock[0].reason}) is proved for Adam's "
                                 f"step, not {group['transform']}")
            # stored with extra leading size-1 dims (e.g. a (1, positions, d) table): they carry no
            # coordinates, so the rows the optimizer sees start after them (a stack of matrices: before its members)
            extra = p.dim() - len(graph.params[name].shape)
            if extra > 0 and all(size == 1 for size in p.shape[:extra]):
                group["group_ndim" if group["group_ndim"] else "out_ndim"] += extra
            if member_shapes and name in member_shapes:
                group["member_shape"] = member_shapes[name]
        groups.append(group)
    return groups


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
        raise DerivationError(f"{param.name}: a stack of matrices stored transposed")
    side = {"in": "out", "out": "in"}[config["side"]]
    transform = config["transform"].transposed()
    return {**config, "transform": transform, "direction": transform.name, "side": side, "out_ndim": rows}
