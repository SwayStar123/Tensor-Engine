"""Apply engine-derived rules to real PyTorch parameters.

Rules are exponents; turning them into numbers needs a *base* shape where the
base hyperparameters were tuned. Every quantity is ``base_value * ratio**exponent``,
with ratios such as ``{"width": width / base_width}``.
"""
from __future__ import annotations

import copy
import math
from fractions import Fraction
from typing import Callable, Collection, Mapping

import torch

from . import certified, core
from .calculus import STOCK_CLASSES, STOCK_TRANSFORMS, STOCK_UPDATES, check_betas, stock_class, stock_of
from .contract import mismatch, stock_mismatch
from .exponents import Envelope, Mono, Scale, is_envelope, joint
from .graph import Graph, Param
from .parameterization import STEP_FIELDS, Rule, require_branch, rule_for
from .assumptions import MOVING_BETA_STEP_BOUND
from .sde import BASE_RECORDS, DOMINANT_EPS, FILTER_BASE, GAUSSIAN_RESPONSE, HYBRID_LIMIT, Undetermined, base_of
from .decay_reading import DECAY_BOX, DecayRun, holds_at, run_record
from .param_geometry import ParamGeometry, param_geometry
from .primitives.route import Run, executed_steps
from .solve import refreshed
from .errors import DerivationError, UnsupportedMeasurementError


def param_groups(params: Mapping[str, torch.Tensor], rules: Mapping[str, Rule], ratios: Mapping[str, float],
                 base_lr: float | Mapping[str, float], base_eps: float | Mapping[str, float] | None = None, *,
                 base_betas: tuple[float, float] | Mapping[str, tuple[float, float]], optimizer=None,
                 graph: Graph | None = None, engine_name: Callable[[str], str] | None = None,
                 transposed: Collection[str] = (), base_weight_decay: float | Mapping[str, float | None] | None = None,
                 base_steps: float | Run | tuple[float, float] | None = None,
                 member_shapes: Mapping[str, tuple[int, int]] | None = None,
                 built_sizes: Mapping[str, Mapping[str, int]] | None = None,
                 moving: Callable[[Scale, Mapping[str, float], str], Scale] = joint,
                 confirmed: frozenset[str] = frozenset(),
                 branch_ratios: Mapping[str, float] | None = None,
                 branch_reference: Mapping[str, float] | None = None, stock: bool = False) -> list[dict]:
    """One optimizer param group per trainable parameter (frozen ones, requires_grad=False or a frozen engine
    parameter, `Param.trainable`, get none), with its engine-scaled lr (and eps, for Adam-like optimizers:
    ``base_eps`` is required where the rule scales eps). Two targets, one of them asked for: with an engine
    ``optimizer`` descriptor, for `torch_optim.EngineOptimizer`, a copy of it taken here (key "optimizer"), the rule's
    contract as plain data (key "contract", `Contract.update`) and how the parameter is updated
    (`torch_optim.update_config`, plus ``out_ndim``); with ``stock``, a `torch.optim` class's groups: each names the
    class (``stock``) executing its update and carries that class's own settings (SGD: ``momentum``, ``dampening``,
    ``nesterov``; AdamW: ``betas``). The class is the descriptor's (`calculus.stock_class`) where one is given, which
    `Rule.stock` must match (a loaded rule's otherwise); an update no class executes exactly, or groups needing two,
    are refused. A descriptor given is checked against each rule's optimizer contract (`contract.mismatch`).

    ``params``: name -> tensor (e.g. ``dict(model.named_parameters())``); each group is named by its key.
    ``engine_name`` maps a key to its engine parameter (default: the key itself; e.g. every block of a
    repeated stack maps to the representative block). ``graph``: the engine graph, needed with
    ``optimizer`` (each parameter's dims, and which side of it is the residual stream, the side of a
    per-row sphere: `roles.stream_sides`; and each parameter's geometry, `param_geometry`, which the descriptor assigns
    its update by). ``transposed``: engine parameters stored as (fan-in, fan-out), e.g.
    nn.Embedding's (vocab, d) weight, whose engine shape is (d, vocab). ``base_weight_decay``: each group's
    ``weight_decay`` is the base value times the rule's (`Rule.weight_decay`; 0 where the rule has none, e.g. on a
    sphere), and 0 for every group if None (never the optimizer's own default): decay as torch.optim.AdamW and
    `EngineOptimizer` apply it, theta <- theta (1 - lr wd), as `codegen` renders. ``base_steps``: the base run's
    executed steps, or its trainer's rule for them (`route.Run`), required with a rule whose decay reading a declared
    run chose (`decay_reading.DecayRun`): base lr, weight decay and steps must be that run's, and the sizes within the
    reading's range at this build's steps (`route.executed_steps`); and to transfer an eps resting on a
    located selection tail across moving counts (`route.SelectionTail`: a `route.Run` gives each build's executed steps
    by the trainer's rule, a pair (base run's, this build's) gives them as run).
    Each base value (lr, eps, betas, weight decay) is one for every parameter or a mapping from engine name to that
    parameter's own (a torch optimizer's groups, `stock_reading.read_optimizer`): its coefficients scale its own base,
    and every check against a base (decided betas and eps, a decay run, a declared coupled lambda) reads its own.
    ``base_betas`` (required: every trainable group has beta clock rules) are rendered by scaling each complement,
    ``1 - beta``, by its rule; the rendered betas are checked against the claims the executed transform
    reads (`calculus.check_betas`: the ``optimizer``'s, else its stock class's). ``ratios``: each axis's size over the one the base values hold at; each coefficient the
    groups read is rendered from ``moving``'s scale (`exponents.joint`: one branch, refused where an envelope's
    branches move apart). ``confirmed``: as `parameterization.require_branch` reads it at ``branch_ratios``, the
    build's sizes over the derivation's base build where each branch is selected (default ``ratios``);
    ``branch_reference``: the base values' build over it (default: the base build itself).
    """
    if optimizer is None and not stock:
        raise ValueError("name the target: optimizer= (an engine descriptor, for EngineOptimizer) or stock=True (a "
                         "torch.optim class)")
    if optimizer is not None and graph is None:
        raise ValueError("an optimizer descriptor needs the engine graph (parameter dims, stream sides); pass graph=...")
    engine_name = engine_name or (lambda key: key)
    if optimizer is not None:
        graph = refreshed(graph)            # the routed support param_geometry reads, as a derive reads it
    geometry = param_geometry(graph) if optimizer is not None else {}
    run_steps = (base_steps.steps() if isinstance(base_steps, Run) else base_steps[0] if isinstance(base_steps, tuple)
                 else base_steps)
    executed = copy.deepcopy(optimizer)     # what the groups run: a later change to ``optimizer`` reaches none of them
    groups = []
    for key, p in params.items():
        if not p.requires_grad:
            continue        # frozen in torch (e.g. a LoRA base weight): not optimised, so no group
        name = engine_name(key)
        rule = rule_for(rules, name, True)
        if rule.lr is None:
            continue        # a frozen engine parameter, or one the loss ignores: no lr
        own_lr, own_eps = base_of(base_lr, name, "base_lr"), base_of(base_eps, name, "base_eps")
        own_decay = base_of(base_weight_decay, name, "base_weight_decay")
        own_betas = tuple(base_of(base_betas, name, "base_betas"))
        if len(own_betas) != 2:
            raise ValueError(f"{name}: base_betas must contain beta1 and beta2, got {own_betas}")
        if executed is not None and (why := mismatch(rule.contract, executed, graph.params[name],
                                                     geometry[name])) is not None:
            raise ValueError(f"{name}: {why}")

        def read(coefficient: str) -> Scale:
            value = getattr(rule, coefficient)
            if isinstance(value, Undetermined):
                raise DerivationError(f"{name}: {coefficient} is undetermined: {value.reason}")
            return moving(value, ratios, f"{name}.{coefficient}")

        # a build off the branch the step fields rest on is refused first; then an undetermined lr, eps or decay,
        # before any base value is asked for
        require_branch(rule, ratios if branch_ratios is None else branch_ratios, STEP_FIELDS, confirmed,
                       branch_reference, base_steps)
        lr = read("lr")
        eps = None if rule.eps is None else read("eps")
        if isinstance(rule.weight_decay, Undetermined):     # refused even unread; a determined one renders when read
            read("weight_decay")
        chosen = [o for o in rule.decided if o.name == DECAY_BOX.name]
        if chosen and (run_steps is None or own_decay is None
                       or chosen != [run_record(DecayRun(own_lr, own_decay, run_steps))]):
            raise ValueError(f"{name}: its decay reading was chosen for a run ({chosen[0].reason}) that base_lr "
                             f"{own_lr}, base_weight_decay {own_decay} and base_steps {run_steps} are not")
        if own_eps is None and eps is not None:
            raise ValueError(f"{name}: its rule scales eps ({rule.eps}); pass base_eps")
        rendered_eps = None if eps is None else eps.value(ratios, own_eps)
        positive = rendered_eps is not None and rendered_eps > 0
        if not positive and (eps is not None or executed is None
                             or executed.has_eps(graph.params[name], geometry[name])):
            if any(p.name in (HYBRID_LIMIT.name, DOMINANT_EPS) for p in rule.assumes):
                raise ValueError(f"{name}: its hybrid limit or dominant eps premise needs positive base_eps")
        # Exact-base decisions bind to the same inputs on render. Unbound filter proofs use the open box.
        for obligation, constructors in BASE_RECORDS.items():
            found = [o for o in rule.decided if o.name == obligation]
            missing_eps = obligation != FILTER_BASE.name and not positive
            if found and (missing_eps or not any(found == [make(own_betas)] for make in constructors.values())):
                raise ValueError(f"{name}: its rule's {obligation} was decided at other betas or eps "
                                 f"({found[0].reason}) than base_betas {own_betas} and base_eps {own_eps}")
            if obligation == FILTER_BASE.name and not found and rule.memory_class is not None:
                if not all(0 < beta < 1 for beta in own_betas):
                    raise ValueError(f"{name}: filter orders without a base require both base betas in (0, 1)")
        group = {"params": [p], "name": key, "lr": lr.value(ratios, own_lr)}
        if rule.one_minus_beta1 is None or rule.one_minus_beta2 is None:
            raise DerivationError(f"{name}: trainable parameter has no beta clock rule")
        betas = rendered_betas(name, read, ratios, own_betas)
        clocked = any(o.name == MOVING_BETA_STEP_BOUND.name for o in rule.decided)
        if clocked and any(beta < 1 and _Step(read(f"one_minus_beta{index}"), ratios, Fraction(1)).exceeds(1)
                           for index, beta in enumerate(own_betas, 1)):
            raise DerivationError(f"{name}: its moving-beta step bound (`adam_clock_bound` (d)) holds while each gap "
                                  f"1 - beta stays at most the base's, and rendered betas {betas} from base betas "
                                  f"{own_betas} exceed it: take the base at the largest gaps rendered")
        transform = (executed.transform_for(graph.params[name], geometry[name]) if executed is not None
                     else rule.update[0] if rule.update is not None
                     else next((t for t in STOCK_TRANSFORMS if t.stock == rule.stock
                                and (rule.update_identity is None or t.name == rule.update_identity[0])), None))
        if transform is not None:
            try:
                check_betas(transform, betas, name)
            except ValueError as refusal:
                raise DerivationError(str(refusal)) from refusal
        if any(s.name == GAUSSIAN_RESPONSE for s in rule.assumes):
            scope = None if transform is None else transform.response_scope
            if scope is None or not scope.window_holds(betas):
                raise DerivationError(f"{name}: its rule uses the Gaussian response claims, uniform over the window "
                                      f"only when {scope.window if scope else 'its window holds'}, and rendered "
                                      f"betas {betas} do not show it")
        if stock:
            group["stock"] = _stock(name, rule, own_decay, optimizer,
                                    *((graph.params[name], geometry[name]) if optimizer is not None else (None, None)))
        if stock and group["stock"] == "SGD":     # its own heavy-ball setting: SGD reads no betas
            momentum = betas[0] if transform.momentum_filter(betas).tails else 0.0     # none: no buffer
            group.update(momentum=momentum, dampening=0.0, nesterov=False)
        else:
            group["betas"] = betas
        if rule.verification is not None:       # how the group's step coefficients are verified (`Rule.verification`)
            group["verification"] = {c: v.level.value for c, v in rule.verification.items()
                                     if c not in ("multiplier", "init_std")}
        if eps is not None:
            group["eps"] = rendered_eps
        no_decay = own_decay is None or rule.weight_decay is None
        group["weight_decay"] = 0.0 if no_decay else read("weight_decay").value(ratios, own_decay)
        if chosen:     # the retention reads this build's steps, the record above the base run's
            runs = executed_steps(branch_reference or {}, ratios if branch_ratios is None else branch_ratios,
                                  base_steps, rule.step_positions)
            outside = runs if isinstance(runs, str) else _decay_range(rule, ratios, group["lr"], own_lr,
                                                                      group["weight_decay"], float(runs[1]))
            if outside:
                raise DerivationError(f"{name}: weight_decay is undetermined in c at these sizes: {outside} "
                                      f"(`decay_reading.holds_at`, run {chosen[0].reason})")
        if own_decay is not None:
            group["gradient_coupled_l2"] = rule.gradient_coupled_l2
        if executed is not None and not stock:
            group["optimizer"] = executed
            group["contract"] = rule.contract.update
            declared = executed.coupled_l2_decay(graph.params[name], geometry[name])
            if declared is not None and declared != (own_decay or 0.0):
                raise ValueError(f"{name}: the descriptor declares coupled L2 lambda {declared}, its "
                                 f"base_weight_decay {own_decay}")
            group.update(_stored_update_config(executed, graph.params[name], geometry[name], name in transposed))
            # stored with extra leading size-1 dims (e.g. a (1, positions, d) table) and no built sizes to count by
            # (`_stored_counts`): they carry no coordinates, so the rows the optimizer sees start after them (a stack
            # of matrices: before its members)
            extra, sizes = p.dim() - len(graph.params[name].shape), (built_sizes or {}).get(name)
            stripped = extra > 0 and sizes is None and all(size == 1 for size in p.shape[:extra])
            if stripped:
                group["group_ndim" if group["group_ndim"] else "out_ndim"] += extra
            if member_shapes and name in member_shapes:
                group["member_shape"] = member_shapes[name]
            elif p.dim() != len(graph.params[name].shape) and not stripped:
                group.update(_stored_counts(name, graph.params[name], tuple(p.shape), group["transposed"], sizes))
            from .torch_optim import layout_item     # (imports the claims package)
            group["contract"] += (layout_item(group),)     # checked on execution
        groups.append(group)
    if len(stocks := {group["stock"] for group in groups if "stock" in group}) > 1:
        raise UnsupportedMeasurementError(f"the groups need different torch.optim classes {sorted(stocks)}: one "
                                          "optimizer cannot run them; use EngineOptimizer")
    return groups


def _stock(name: str, rule: Rule, base_weight_decay: float | None, optimizer, param, geometry) -> str:
    """The `torch.optim` class executing ``rule``'s update from its group (`Rule.stock`), refused where none does, where
    the descriptor's (``optimizer``), the rendered update's, the update identity's or the optimizer contract's is
    another (or the rule records no contract), where the rule's eps is not the class's, or where nothing is there to
    check it against."""
    if optimizer is not None and rule.stock != (expected := stock_class(optimizer, param, geometry)):
        raise ValueError(f"{name}: its rule names torch.optim.{rule.stock} where the descriptor executes "
                         f"torch.optim.{expected}: render the rules for this descriptor")
    if rule.update is not None and rule.stock != (own := stock_of(rule.update)):
        executes = "no torch.optim class" if own is None else f"torch.optim.{own}"
        raise ValueError(f"{name}: its rule names torch.optim.{rule.stock} where its update executes {executes}: "
                         "render the rules again")
    if rule.stock not in (None, *STOCK_CLASSES):
        raise ValueError(f"{name}: unsupported torch.optim class {rule.stock!r} (supported: {STOCK_CLASSES})")
    if rule.stock is None:
        raise UnsupportedMeasurementError(f"{name}: no torch.optim class executes its update (`Rule.stock`; an engine "
                                          "transform, a sphere, Lion, coupled L2): pass optimizer= and use "
                                          "EngineOptimizer")
    if rule.update is None and rule.update_identity is None and optimizer is None:
        raise ValueError(f"{name}: its rule names torch.optim.{rule.stock} with no update identity or descriptor to "
                         "check it against: pass optimizer=")
    if rule.update_identity not in (None, *((update, False) for update in STOCK_UPDATES[rule.stock])):
        raise ValueError(f"{name}: its rule names torch.optim.{rule.stock}, which executes the "
                         f"{' or '.join(STOCK_UPDATES[rule.stock])} update on no manifold, where its update is "
                         f"{rule.update_identity}: render the rules again")
    if (why := stock_mismatch(rule.contract, rule.stock)) is not None:
        raise ValueError(f"{name}: {why}")
    if (rule.eps is None) != (rule.stock == "SGD"):     # as `rules_data._load_stock` requires of a loaded rule
        raise ValueError(f"{name}: torch.optim.{rule.stock} {'adds no' if rule.stock == 'SGD' else 'adds an'} eps, "
                         f"where its rule's eps is {rule.eps}: render the rules again")
    if rule.gradient_coupled_l2:
        raise ValueError(f"{name}: its rule adds L2 to the gradient, which torch.optim.{rule.stock} does not: render "
                         "the rules again")
    if rule.stock == "SGD" and base_weight_decay and rule.weight_decay is not None:
        raise UnsupportedMeasurementError(f"{name}: torch.optim.SGD adds weight decay to the gradient before its "
                                          "momentum, where the engine derived decoupled decay: pass optimizer= and use "
                                          "EngineOptimizer")
    return rule.stock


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
        return any(all(core.sign_of_product([*terms, (1 / Fraction(level), Fraction(1))]) > 0 for terms in group)
                   for group in self.groups)


def rendered_betas(name: str, read: Callable[[str], Mono | Envelope], ratios: Mapping[str, float],
                   base: tuple[float, float]) -> tuple[float, float]:
    """The betas at ``ratios``: 1 - (1 - ``base``) times the rule's clock factor (``read``), refused outside [0, 1)."""
    steps = [None if beta >= 1 else _Step(read(f"one_minus_beta{index}"), ratios, 1 - Fraction(beta))
             for index, beta in enumerate(base, 1)]
    betas = tuple(beta if step is None else step.beta() for beta, step in zip(base, steps))
    for index, (beta, step) in enumerate(zip(betas, steps), 1):
        if step is None or step.exceeds(1) or beta >= 1:     # exactly < 0, or rendered as 1
            raise DerivationError(f"{name}: rendered beta{index}={beta} is outside [0, 1)")
    return betas


def _stored_update_config(optimizer, param: Param, geometry: ParamGeometry, transposed: bool) -> dict:
    """`torch_optim.update_config` for a parameter as stored: its ``group_ndim`` leading dims stack independent
    members (`Param.group_dims`; each member is its own matrix), the next ``out_ndim`` are the rows the optimizer sees.
    Stored transposed, the rows are its fan-in, so a per-row sphere's side swaps and so does a sided transform
    (`calculus.Transform.transposed`, e.g. Shampoo's left / right exponents); ``transposed`` is kept in the config."""
    from .torch_optim import update_config     # (imports the claims package; only needed here)
    config = {**update_config(optimizer, param, geometry), "group_ndim": len(param.group_dims),
              "transposed": transposed}
    rows = config["transform"].stored_rows(param, transposed)
    if not transposed:
        return {**config, "out_ndim": rows}
    if param.group_dims:
        raise DerivationError(f"{param.name}: a stack of matrices stored transposed")
    side = {"in": "out", "out": "in"}[config["side"]]
    transform = config["transform"].transposed()
    return {**config, "transform": transform, "direction": transform.name, "side": side, "out_ndim": rows}


def _stored_counts(name: str, param: Param, shape: tuple[int, ...], transposed: bool,
                   sizes: Mapping[str, int] | None) -> dict:
    """``group_ndim`` and ``out_ndim`` of a parameter stored in other dims than its engine shape (a convolution's split
    kernel, a (1, positions, d) table, a (1, d) or (d, 1, 1) vector): the shortest leading stored dims holding its
    members', then its rows' entries at the built ``sizes`` (a vector is one row), refused where none do."""
    if sizes is None:
        raise ValueError(f"{name}: stored as {shape}, not its engine shape: pass its built dim sizes (`built_sizes`)")
    rows = (param.in_dims if transposed else param.out_dims) if param.is_matrix else ()
    counts, start = {}, 0
    for key, dims in (("group_ndim", param.group_dims), ("out_ndim", rows)):
        entries, end, held = math.prod(sizes[dim.name] for dim in dims), start, 1
        while held < entries and end < len(shape):
            held *= shape[end]
            end += 1
        if held != entries:
            raise ValueError(f"{name}: no leading dims of its stored shape {shape} hold its {key[:-5]} dims' "
                             f"{entries} entries")
        counts[key], start = end - start, end
    return counts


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
