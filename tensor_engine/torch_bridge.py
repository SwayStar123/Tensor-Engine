"""Apply engine-derived rules to real PyTorch parameters.

Rules are exponents; turning them into numbers needs a *base* shape where the
base hyperparameters were tuned. Every quantity is ``base_value * ratio**exponent``,
with ratios such as ``{"width": width / base_width}``.
"""
from __future__ import annotations

import copy
from fractions import Fraction
from typing import Callable, Collection, Mapping

import torch

from . import certified
from .calculus import _described, contract_item, contract_mismatch
from .exponents import Envelope, Mono, Scale, is_envelope, joint
from .graph import Graph, Param
from .parameterization import STEP_FIELDS, Rule, require_branch, rule_for
from .assumptions import MOVING_BETA_STEP_BOUND
from .sde import H, Undetermined, clock_bound_record, horizon_bound_record
from .decay_reading import DECAY_BOX, DecayRun, holds_at, run_record
from .param_geometry import ParamGeometry, param_geometry
from .roles import stream_sides
from .errors import DerivationError


def param_groups(params: Mapping[str, torch.Tensor], rules: Mapping[str, Rule], ratios: Mapping[str, float],
                 base_lr: float, base_eps: float | None = None, *, base_betas: tuple[float, float], optimizer,
                 graph: Graph | None = None, engine_name: Callable[[str], str] | None = None,
                 transposed: Collection[str] = (), base_weight_decay: float | None = None,
                 base_steps: float | None = None, member_shapes: Mapping[str, tuple[int, int]] | None = None,
                 moving: Callable[[Scale, Mapping[str, float], str], Scale] = joint,
                 confirmed: frozenset[str] = frozenset(),
                 branch_ratios: Mapping[str, float] | None = None) -> list[dict]:
    """One optimizer param group per trainable parameter (frozen ones, requires_grad=False or a frozen engine
    parameter, `Param.trainable`, get none), with its engine-scaled lr (and eps, for Adam-like optimizers:
    ``base_eps`` is required where the rule scales eps). ``optimizer``: the engine descriptor the rules were derived
    for: a stepped rule without an optimizer contract (`Rule.contract`), or whose contract is not ``optimizer``'s, is
    refused (`calculus.contract_mismatch`); each group carries a copy of it taken here (key "optimizer"), the rule's
    contract as plain data (key "contract", `Contract.update`: `EngineOptimizer` holds a momentum override and a resumed
    state to it) and how the parameter is updated (`torch_optim.update_config`, plus ``out_ndim``), for
    `torch_optim.EngineOptimizer`.

    ``params``: name -> tensor (e.g. ``dict(model.named_parameters())``); each group is named by its key.
    ``engine_name`` maps a key to its engine parameter (default: the key itself; e.g. every block of a
    repeated stack maps to the representative block). ``graph``: the engine graph (each parameter's dims,
    and which side of it is the residual stream, the side of a
    per-row sphere: `stream_sides`; and each parameter's geometry, `param_geometry`, which the descriptor assigns
    its update by). ``transposed``: engine parameters stored as (fan-in, fan-out), e.g.
    nn.Embedding's (vocab, d) weight, whose engine shape is (d, vocab). ``base_weight_decay``: each group's
    ``weight_decay`` is the base value times the rule's (`Rule.weight_decay`; 0 where the rule has none, e.g. on a
    sphere), and 0 for every group if None (never the optimizer's own default): decay as torch.optim.AdamW and
    `EngineOptimizer` apply it, theta <- theta (1 - lr wd), as `codegen` renders. ``base_steps``: the base run's
    steps, required with a rule whose decay reading a declared run chose (`decay_reading.DecayRun`): base lr, weight
    decay and steps must be that run's, and the sizes within the reading's range.
    ``base_betas`` (required: every trainable group has beta clock rules) are rendered by scaling each complement,
    ``1 - beta``, by its rule. ``ratios``: each axis's size over the one the base values hold at; each coefficient the
    groups read is rendered from ``moving``'s scale (`exponents.joint`: one branch, refused where an envelope's
    branches move apart). ``confirmed``: as `parameterization.require_branch` reads it at ``branch_ratios``, the
    build's sizes over the derivation's base build where each branch is selected (default ``ratios``).
    """
    if graph is None:
        raise ValueError("the optimizer descriptor needs the engine graph (parameter dims, stream sides); "
                         "pass graph=...")
    if len(base_betas) != 2:
        raise ValueError(f"base_betas must contain beta1 and beta2, got {base_betas}")
    engine_name = engine_name or (lambda key: key)
    sides = stream_sides(graph)
    geometry = param_geometry(graph)
    executed = copy.deepcopy(optimizer)     # what the groups run: a later change to ``optimizer`` reaches none of them
    groups = []
    for key, p in params.items():
        if not p.requires_grad:
            continue        # frozen in torch (e.g. a LoRA base weight): not optimised, so no group
        name = engine_name(key)
        rule = rule_for(rules, name, True)
        if rule.lr is None:
            continue        # a frozen engine parameter, or one the loss ignores: no lr
        if (why := contract_mismatch(rule.contract, executed, graph.params[name], geometry[name])) is not None:
            raise ValueError(f"{name}: {why}")

        def read(coefficient: str) -> Scale:
            value = getattr(rule, coefficient)
            if isinstance(value, Undetermined):
                raise DerivationError(f"{name}: {coefficient} is undetermined: {value.reason}")
            return moving(value, ratios, f"{name}.{coefficient}")

        # a build off the branch the step fields rest on is refused first; then an undetermined lr, eps or decay,
        # before any base value is asked for
        require_branch(rule, ratios if branch_ratios is None else branch_ratios, STEP_FIELDS, confirmed)
        lr = read("lr")
        eps = None if rule.eps is None else read("eps")
        if isinstance(rule.weight_decay, Undetermined):     # refused even unread; a determined one renders when read
            read("weight_decay")
        chosen = [o for o in rule.decided if o.name == DECAY_BOX.name]
        if chosen and (base_steps is None or base_weight_decay is None
                       or chosen != [run_record(DecayRun(base_lr, base_weight_decay, base_steps))]):
            raise ValueError(f"{name}: its decay reading was chosen for a run ({chosen[0].reason}) that base_lr "
                             f"{base_lr}, base_weight_decay {base_weight_decay} and base_steps {base_steps} are not")
        if base_eps is None and eps is not None:
            raise ValueError(f"{name}: its rule scales eps ({rule.eps}); pass base_eps")
        clock = [o for o in rule.decided if o.name == MOVING_BETA_STEP_BOUND.name]
        on_run_clock = clock == [horizon_bound_record(tuple(base_betas), base_eps)]
        if clock and not on_run_clock and clock != [clock_bound_record(tuple(base_betas), base_eps)]:
            raise ValueError(f"{name}: its rule's moving-beta step bound was decided at other betas or eps "
                             f"({clock[0].reason}) than the groups' base_betas {base_betas} and base_eps {base_eps}")
        group = {"params": [p], "name": key, "lr": lr.value(ratios, base_lr)}
        if rule.one_minus_beta1 is None or rule.one_minus_beta2 is None:
            raise DerivationError(f"{name}: trainable parameter has no beta clock rule")
        steps = [None if beta >= 1 else _Step(read(f"one_minus_beta{index}"), ratios, 1 - Fraction(beta))
                 for index, beta in enumerate(base_betas, 1)]
        betas = tuple(beta if step is None else step.beta() for beta, step in zip(base_betas, steps))
        invalid = [(index, beta) for index, (beta, step) in enumerate(zip(betas, steps), 1)
                   if step is None or step.exceeds(1) or beta >= 1]     # exactly < 0, or rendered as 1
        if invalid:
            index, beta = invalid[0]
            raise DerivationError(f"{name}: rendered beta{index}={beta} is outside [0, 1)")
        if on_run_clock and not rule.one_minus_beta1 == rule.one_minus_beta2 == H:     # c_i fixed only on B/D
            clocks = (rule.one_minus_beta1, rule.one_minus_beta2)
            raise DerivationError(f"{name}: its rule's moving-beta step bound ({clock[0].reason}) needs both beta "
                                  f"clocks on the run's step clock {H}, got {clocks}")
        if on_run_clock and any(step.exceeds(Fraction(1, 2)) for step in steps):    # `adam_horizon_bound`: c_i h <= 1/2
            raise DerivationError(f"{name}: its rule's moving-beta step bound ({clock[0].reason}) needs rendered betas "
                                  f">= 1/2, got {betas}")
        group["betas"] = betas
        if rule.verification is not None:       # how the group's step coefficients are verified (`Rule.verification`)
            group["verification"] = {c: v.level.value for c, v in rule.verification.items()
                                     if c not in ("multiplier", "init_std")}
        if eps is not None:
            group["eps"] = eps.value(ratios, base_eps)
        no_decay = base_weight_decay is None or rule.weight_decay is None
        group["weight_decay"] = 0.0 if no_decay else read("weight_decay").value(ratios, base_weight_decay)
        if chosen:
            outside = _decay_range(rule, ratios, group["lr"], base_lr, group["weight_decay"], base_steps)
            if outside:
                raise DerivationError(f"{name}: weight_decay is undetermined in c at these sizes: {outside} "
                                      f"(`decay_reading.holds_at`, run {chosen[0].reason})")
        if base_weight_decay is not None:
            group["gradient_coupled_l2"] = rule.gradient_coupled_l2
        group["optimizer"] = executed
        group["contract"] = rule.contract.update
        declared = executed.coupled_l2_decay(graph.params[name], geometry[name])
        if declared is not None and declared != (base_weight_decay or 0.0):
            raise ValueError(f"{name}: the descriptor declares coupled L2 lambda {declared}, the groups "
                             f"base_weight_decay {base_weight_decay}")
        group.update(_stored_update_config(executed, graph.params[name], geometry[name], sides.get(name, "in"),
                                           name in transposed))
        # stored with extra leading size-1 dims (e.g. a (1, positions, d) table): they carry no
        # coordinates, so the rows the optimizer sees start after them (a stack of matrices: before its members)
        extra = p.dim() - len(graph.params[name].shape)
        if extra > 0 and all(size == 1 for size in p.shape[:extra]):
            group["group_ndim" if group["group_ndim"] else "out_ndim"] += extra
        if member_shapes and name in member_shapes:
            group["member_shape"] = member_shapes[name]
        from .torch_optim import stored_layout     # (imports the claims package)
        group["contract"] += (contract_item("layout", _described(stored_layout(group))),)     # checked on execution
        groups.append(group)
    return groups


class _Step:
    """A beta clock's step 1 - beta = (1 - base beta) times its factor at the ratios, an envelope as a max of mins."""

    def __init__(self, factor: Mono | Envelope, ratios: Mapping[str, float], scale: Fraction):
        groups = factor.groups if is_envelope(factor) else ((factor,),)
        self.groups = [[m.power_terms(ratios, scale) for m in group] for group in groups]

    def beta(self) -> float:
        """1 - step rounded once (rounding is monotone, so the extremes of the rounded pieces are exact)."""
        return min(max(certified.one_minus(terms) for terms in group) for group in self.groups)

    def exceeds(self, level: Fraction) -> bool:
        """step > ``level``, decided exactly."""
        return any(all(certified.sign_of_log([*terms, (1 / Fraction(level), Fraction(1))]) > 0 for terms in group)
                   for group in self.groups)


def _stored_update_config(optimizer, param: Param, geometry: ParamGeometry, side: str, transposed: bool) -> dict:
    """`torch_optim.update_config` for a parameter as stored: its ``group_ndim`` leading dims stack independent
    members (`Param.group_dims`; each member is its own matrix), the next ``out_ndim`` are the rows the optimizer sees.
    Stored transposed, the rows are its fan-in, so a per-row sphere's side swaps and so does a sided transform
    (`calculus.Transform.transposed`, e.g. Shampoo's left / right exponents); ``transposed`` is kept in the config."""
    from .torch_optim import update_config     # (imports the claims package; only needed here)
    config = {**update_config(optimizer, param, geometry, side), "group_ndim": len(param.group_dims),
              "transposed": transposed}
    rows = config["transform"].stored_rows(param, transposed)
    if not transposed:
        return {**config, "out_ndim": rows}
    if param.group_dims:
        raise DerivationError(f"{param.name}: a stack of matrices stored transposed")
    side = {"in": "out", "out": "in"}[config["side"]]
    transform = config["transform"].transposed()
    return {**config, "transform": transform, "direction": transform.name, "side": side, "out_ndim": rows}


def _decay_range(rule: Rule, ratios, lr: float, base_lr: float, weight_decay: float, steps: float) -> str | None:
    """Why a rendered group is outside its chosen decay reading's range (None: inside), read off its actual recurrence
    and step share at ``ratios`` (at most 1: the stored weight includes its steps)."""
    if rule.decay_reading is None:
        return "no decay reading was chosen"
    if lr * weight_decay >= 1:      # the recurrence's retention reads ln(1 - lr wd)
        return f"lr * weight_decay = {lr * weight_decay:.3g} >= 1"
    if isinstance(rule.step_share, Undetermined):       # only the base edge, which reads no share, was decided
        moved = sorted(axis for axis, ratio in ratios.items() if ratio != 1)
        return f"its step share is not derived, so only the base build is decided, not {moved}" if moved else None
    share = min(1.0, rule.step_share.value(ratios))
    if holds_at(rule.decay_reading, share, lr, base_lr, weight_decay, steps):
        return None
    return f"its {rule.decay_reading} reading does not hold at step share {share:.3g}"
