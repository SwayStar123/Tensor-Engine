"""The engine descriptor a `torch.optim` optimizer's update is (`read_optimizer`): each stock class's step as a
composition of the calculus's transforms, read off its param groups' settings, or a refusal naming what no transform
rule expresses. A torch optimizer exposes its update only through its class (Adam and NAdam share every setting's
name), so each class maps to a reader of its settings; a subclass, whose step may differ, is refused. Settings that
change only how the step is computed (``foreach``, ``fused``, ``capturable``, ``differentiable``) are not read."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .calculus import (Assignment, Chain, Elementwise, Identity, MemoryClass, Momentum, Optimizer, Orthogonal,
                       SecondMoment)
from .filter_transforms import ScheduledNesterov
from .frontend import Traced
from .newton_schulz import NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS, Orthogonaliser
from .step_schedules import RECTIFIED_THRESHOLD, Rectified
from .update_norms import MUON_LR_ADJUSTMENTS, PostSecondMoment, ShapeScaled

# each group's base values, as `Traced.param_groups` takes them, by the group setting holding each; SGD's and RMSprop's
# torch groups hold no betas: SGD's momentum is its beta1 (`_bases`), a momentum-free reading's base betas the caller's
BASES = {"base_lr": "lr", "base_eps": "eps", "base_weight_decay": "weight_decay", "base_betas": "betas"}


@dataclass(frozen=True)
class Reading:
    """A torch optimizer as the engine reads it: the descriptor to derive with (`derive_for`, `parameterize`) and its
    groups' base values, the keywords `Traced.param_groups` and `codegen.generate` take (each one value where every
    trained parameter's group holds the same, else one per engine name). A group without weight decay reads None: its
    parameters get none. ``base_betas`` is absent where the caller passes it: RMSprop, ASGD, momentum-free SGD."""
    optimizer: Optimizer
    bases: dict


def _coupled(transform, decay: float) -> Chain:
    """``transform``'s chain with ``decay`` added to the gradient as L2 before it (torch's ``weight_decay`` there)."""
    return Chain(transform, gradient_coupled_l2=True, coupled_decay=decay) if decay else Chain(transform)


def _plain_sgd() -> Identity:
    # no momentum buffer: no beta read, no memory for a clock to scale
    return Identity(memory_class=MemoryClass.FIXED, form=None)


def _sgd(group: dict) -> Chain:
    if not group["momentum"]:
        return _coupled(_plain_sgd(), group["weight_decay"])     # torch reads no dampening either
    # torch refuses Nesterov with dampening; heavy ball's M_1 = G, then M <- mu M + (1 - dampening) G
    form = Momentum.NESTEROV if group["nesterov"] else Momentum.HEAVY_BALL
    return _coupled(Identity(form=form, dampening=group["dampening"]), group["weight_decay"])


def _adam(group: dict) -> Chain:
    if "decoupled_weight_decay" not in group:
        raise ValueError("the group holds no decoupled_weight_decay (this torch's Adam predates it), so whether its "
                         "weight_decay is coupled is not read: use a newer torch")
    step = Elementwise(amsgrad=group["amsgrad"])
    return Chain(step) if group["decoupled_weight_decay"] else _coupled(step, group["weight_decay"])


def _nadam(group: dict) -> Chain:
    step = ScheduledNesterov(decay=group["momentum_decay"])
    return Chain(step) if group["decoupled_weight_decay"] else _coupled(step, group["weight_decay"])


def _adamw(group: dict) -> Chain:
    return _adam({"decoupled_weight_decay": True, **group})     # decoupled by class where the group does not say


def _rmsprop(group: dict) -> Chain:
    if group["centered"]:
        raise ValueError("centered=True divides by sqrt(V - mean(g)^2), the gradient's noise rather than its size: "
                         "degree 0, but g / std(g) is unbounded where the gradient's mean dominates its noise, so no "
                         "step bound sizes it (its size is the gradient's signal-to-noise ratio, which no rule "
                         "derives)")
    if group["momentum"]:
        raise ValueError(f"momentum={group['momentum']} filters the normalised step g / (sqrt(V) + eps) (heavy ball "
                         "after the division): a fixed filter of O(1) entries, so the momentum-0 exponents with gain "
                         "1 / (1 - momentum), but no wrapper executes a filter after a normaliser and the duration "
                         "rule reads the filter of the gradient before it")
    # the gradient over its own uncorrected, zero-initialised running RMS; alpha is held fixed (fixed memory)
    step = PostSecondMoment(_plain_sgd(), SecondMoment.ENTRY, beta=group["alpha"])
    return _coupled(step, group["weight_decay"])


def _asgd(group: dict) -> Chain:
    if group["lambd"]:
        raise ValueError(f"lambd={group['lambd']}: torch.optim.ASGD steps by lr / (1 + lambd lr t)^alpha, a "
                         "step-indexed schedule, and decays theta (1 - lambd eta_t) beside its L2: no transform rule "
                         "(lambd=0 is plain SGD)")
    return _coupled(_plain_sgd(), group["weight_decay"])     # its average ax is not read by the step


def _radam(group: dict) -> Chain:
    beta2 = group["betas"][1]
    if 2 / (1 - beta2) - 1 <= RECTIFIED_THRESHOLD:     # rho_t rises to rho_inf: never rectified
        raise ValueError(f"betas[1]={beta2}: rho_inf = 2 / (1 - beta2) - 1 <= 5, so every step is the un-rectified "
                         "lr m_hat, bias-corrected momentum SGD, which no transform executes")
    step = Rectified()
    return Chain(step) if group["decoupled_weight_decay"] else _coupled(step, group["weight_decay"])


def _muon(group: dict) -> Chain:
    coefficients, steps = tuple(map(float, group["ns_coefficients"])), group["ns_steps"]
    if (coefficients, steps) != (NEWTON_SCHULZ, NEWTON_SCHULZ_STEPS):
        raise ValueError(f"ns_coefficients={coefficients}, ns_steps={steps}: the Newton-Schulz band and first-step "
                         f"readings are derived for the quintic {NEWTON_SCHULZ} at {NEWTON_SCHULZ_STEPS} steps only")
    # buf.lerp_(g, 1 - mu): an EMA; Nesterov's g.lerp(buf, mu); bfloat16 Newton-Schulz over max(||M||_F, eps)
    form = Momentum.NESTEROV_EMA if group["nesterov"] else Momentum.EMA
    step = Orthogonal(momentum=float(group["momentum"]), form=form, orthogonaliser=Orthogonaliser.NEWTON_SCHULZ_BF16)
    gamma, terms = MUON_LR_ADJUSTMENTS[group["adjust_lr_fn"] or "original"]
    return Chain(ShapeScaled(step, gamma, terms))     # decay lr * weight_decay, the unadjusted lr: decoupled


READERS = {torch.optim.SGD: _sgd, torch.optim.Adam: _adam, torch.optim.AdamW: _adamw, torch.optim.ASGD: _asgd,
           torch.optim.RMSprop: _rmsprop, torch.optim.NAdam: _nadam, torch.optim.RAdam: _radam, **({torch.optim.Muon: _muon} if hasattr(
               torch.optim, "Muon") else {})}
_REFUSALS = {
    "Adamax": "it divides by u = max(beta2 u, |g| + eps), degree 0 and bounded (|m_t| <= (1 - beta1) / (1 - beta1 / "
        "beta2) u_t for beta1 < beta2, since u_t >= beta2^k |g_{t-k}|), so at fixed betas its width exponents would be "
        "Adam's with eps tracking g; but u is its window's largest |g|, ~ sqrt(2 ln(1 / (1 - beta2))) times the RMS "
        "on Gaussian noise, a log factor along a slow memory's clock, no claim proves its run bound (`step_bound` and "
        "`adam_step_bound` read the root of an EMA of squares) and no `SecondMoment` estimator executes it",
    "Adagrad": "it divides by the root of the undecayed sum of g^2, t times the running mean's: its step is t^-1/2 "
        "times a degree-0 step and its eps is added to a quantity ~ sqrt(t) g, so along duration lr carries the "
        "horizon's K^1/2 and eps K^1/2 g; the duration rule (`sde.schedule`) reads a constant lr over the horizon "
        "with EMA clocks, not a step-indexed t^-1/2 schedule",
    "Adadelta": "its step is sqrt(E[dx^2] + eps) / sqrt(E[g^2] + eps) g, sized by eps and its own past "
        "steps: no transform is lr times a map of the gradient history alone",
    "Rprop": "its per-entry step sizes are state multiplied by etas on sign agreement and bounded in absolute "
        "units (step_sizes): the step is not lr times a map of the gradient history",
    "SparseAdam": "its moments decay only on rows the step's sparse gradient holds, so each row's memory "
        "runs on its own clock: no transform rule",
    "LBFGS": "its step is the inverse-Hessian estimate of its stored curvature pairs (s, y) applied to the gradient "
        "of all parameters at once, re-evaluating the loss through a closure up to max_iter times per step (line "
        "search only if line_search_fn is set; none by default): not a per-parameter map of a gradient history",
    "Adafactor": "its beta2_t = 1 - t^beta2_decay and its step size rho_t = min(lr, t^-1/2) are step-indexed "
        "schedules, rho_t relative to max(eps2, RMS(theta)): the calculus's Adafactor (`update_norms.ADAFACTOR`, "
        "`relative.Relative` over it) runs a fixed beta2 and a constant lr",
}

MOMENTUM_BETA1 = (torch.optim.SGD,)      # classes whose momentum setting is the descriptor's beta1
# older torch lacks some (Muon, Adafactor)
REFUSED = {cls: _REFUSALS[name] for name, cls in vars(torch.optim).items() if name in _REFUSALS}


def _base(setting: str, value):
    """A group's base value of ``setting``: betas as a tuple, no weight decay as None."""
    if setting == "betas":
        return tuple(map(float, value))
    return None if setting == "weight_decay" and not value else float(value)


def _bases(group: dict, momentum: float | None) -> dict:
    """``group``'s base values. ``momentum``: None, or where SGD groups hold momentum, the one a momentum-free group's
    unread base betas take. SGD's beta1 is its momentum; it holds and reads no beta2, given as beta1."""
    bases = {key: _base(setting, group[setting]) for key, setting in BASES.items() if setting in group}
    if momentum is not None:
        beta1 = float(group["momentum"]) or momentum
        bases["base_betas"] = (beta1, beta1)
    return bases


def read_optimizer(optimizers: torch.optim.Optimizer | Sequence[torch.optim.Optimizer], traced: Traced,
                   model: torch.nn.Module) -> Reading:
    """The update of ``optimizers`` (one, or several splitting the parameters: Muon's matrices beside AdamW's rest) on
    ``model``, the module ``traced`` traced, as the engine reads it (`Reading`): each parameter's descriptor and base
    values (lr, eps, betas, weight decay) its own group's. Groups reading different descriptors (Nesterov on some,
    coupled L2 on some, another class) give an `Assignment` by the trace's engine names. Raises ValueError naming why
    a class or a setting is refused, a parameter the trace trains and no optimizer does, one two optimizers hold, or
    an engine name (a stacked block, a tied weight) two groups read differently."""
    if isinstance(optimizers, torch.optim.Optimizer):
        optimizers = (optimizers,)
    kinds = [type(optimizer) for optimizer in optimizers]
    name = " + ".join(f"torch.optim.{kind.__name__}" for kind in kinds)
    groups, descriptors = [], []
    for optimizer, kind in zip(optimizers, kinds):
        own = f"torch.optim.{kind.__name__}"
        if kind in REFUSED:
            raise ValueError(f"{own}: {REFUSED[kind]}")
        if kind not in READERS:
            raise ValueError(f"{kind.__qualname__}: not a stock torch.optim class the engine reads (a subclass's step "
                             f"may differ from its base's; read: {sorted(c.__name__ for c in READERS)})")
        for index, group in enumerate(optimizer.param_groups):
            if group.get("maximize"):
                raise ValueError(f"{own} group {index}: maximize=True ascends the traced loss, which the derivation "
                                 "descends: trace the negated objective")
            try:
                descriptors.append(READERS[kind](group))
            except ValueError as refusal:
                raise ValueError(f"{own} group {index}: {refusal}") from None
            groups.append((kind, group))
    held_by = [id(p) for _, group in groups for p in group["params"]]
    if len(held_by) != len(set(held_by)):
        raise ValueError(f"{name}: a parameter is held by two optimizers")
    # SGD's momentum is its beta1, which a momentum-free SGD group's unread betas take
    momentum = next((float(g["momentum"]) for kind, g in groups if kind in MOMENTUM_BETA1 and g["momentum"]), None)
    read = {id(p): (descriptor, _bases(group, momentum if kind in MOMENTUM_BETA1 else None))
            for (kind, group), descriptor in zip(groups, descriptors) for p in group["params"]}
    named = list(model.named_parameters(remove_duplicate=False))
    if not read.keys() <= {id(p) for _, p in named}:
        raise ValueError(f"{name}: a parameter of its groups is not one of model's")
    held: dict[str, tuple[Optimizer, dict]] = {}
    for torch_name, p in named:
        engine = traced.engine_name(torch_name)
        param = traced.graph.params.get(engine)
        if param is None or not param.trainable:
            continue
        if id(p) not in read or not p.requires_grad:
            raise ValueError(f"{name}: {torch_name} is trained in the trace but by no optimizer "
                             f"({'requires_grad=False' if id(p) in read else 'in no group'}): add it, or trace it with "
                             "requires_grad=False")
        descriptor = read[id(p)][0]
        if not descriptor.transform.entrywise and (param.group_dims or not param.in_dims):
            raise ValueError(f"{name}: {torch_name} is stepped as one matrix by {descriptor.name}, but the engine "
                             f"derives {engine} as {'a stack of members' if param.group_dims else 'a vector'}, whose "
                             "executed step is not that matrix's")
        if held.setdefault(engine, read[id(p)]) != read[id(p)]:
            (own, own_bases), (other, other_bases) = read[id(p)], held[engine]
            mine, theirs = (own.name, other.name) if own != other else (f"base values {own_bases}", other_bases)
            raise ValueError(f"{name}: {torch_name} reads {mine} where another parameter the engine derives as {engine} "
                             f"(a stacked block, a tied weight) reads {theirs}")
    bases = {}
    for key in BASES:
        values = {engine: own[key] for engine, (_, own) in held.items() if key in own}
        if values:
            bases[key] = next(iter(values.values())) if len(set(values.values())) == 1 else values
    chosen = {engine: descriptor for engine, (descriptor, _) in held.items()}
    if all(d == descriptors[0] for d in descriptors):
        return Reading(descriptors[0], bases)
    rules = []
    for descriptor in dict.fromkeys(chosen.values()):
        names = frozenset(engine for engine, own in chosen.items() if own == descriptor)
        rules.append((lambda param, geometry, names=names: param.name in names, descriptor, None))
    rules.append((lambda param, geometry: not param.trainable, descriptors[0], None))     # frozen: takes no step
    return Reading(Assignment(rules, " + ".join(f"{kind.__name__.lower()}" for kind in dict.fromkeys(kinds)) + " groups"),
                   bases)
