"""The engine descriptor a `torch.optim` optimizer's update is (`read_optimizer`): each stock class's step as a
composition of the calculus's transforms, read off its param groups' settings, or a refusal naming what no transform
rule expresses. A torch optimizer exposes its update only through its class (Adam and NAdam share every setting's
name), so each class maps to a reader of its settings; a subclass, whose step may differ, is refused. Settings that
change only how the step is computed (``foreach``, ``fused``, ``capturable``, ``differentiable``) are not read."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .calculus import Assignment, Chain, Elementwise, Identity, MemoryClass, Momentum, Optimizer, SecondMoment
from .frontend import Traced
from .update_norms import PostSecondMoment

# each group's base values, as `Traced.param_groups` takes them, by the group setting holding each; SGD's and RMSprop's
# torch groups hold no betas: SGD's momentum is its beta1 (`_bases`), a momentum-free reading's base betas the caller's
BASES = {"base_lr": "lr", "base_eps": "eps", "base_weight_decay": "weight_decay", "base_betas": "betas"}
# a scheduler overwrites a group's lr with its step's value and keeps the tuned one: OneCycleLR's peak max_lr, else
# initial_lr (CyclicLR's is its base_lr; its peak is held on the scheduler alone)
TUNED_LR = ("max_lr", "initial_lr", "lr")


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
    return Chain(transform, gradient_coupled_l2=True, coupled_decay=decay) if decay else Chain(transform, decoupled_decay=False)


def _plain_sgd() -> Identity:
    # no momentum buffer: no beta read, no memory for a clock to scale
    return Identity(memory_class=MemoryClass.FIXED, form=None)


def _sgd(group: dict) -> Chain:
    if not group["momentum"]:
        return _coupled(_plain_sgd(), group["weight_decay"])     # torch reads no dampening either
    if group["dampening"]:
        raise ValueError(f"dampening={group['dampening']}: torch.optim.SGD scales every gradient after the first by 1 - "
                         "dampening, which no `Momentum` form executes")
    form = Momentum.NESTEROV if group["nesterov"] else Momentum.HEAVY_BALL
    return _coupled(Identity(form=form), group["weight_decay"])


def _adam(group: dict) -> Chain:
    if "decoupled_weight_decay" not in group:
        raise ValueError("the group holds no decoupled_weight_decay (this torch's Adam predates it), so whether its "
                         "weight_decay is coupled is not read: use a newer torch")
    step = Elementwise(amsgrad=group["amsgrad"])
    if group["decoupled_weight_decay"]:
        return Chain(step, decoupled_decay=bool(group["weight_decay"]))
    return _coupled(step, group["weight_decay"])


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


READERS = {torch.optim.SGD: _sgd, torch.optim.Adam: _adam, torch.optim.AdamW: _adamw, torch.optim.ASGD: _asgd,
           torch.optim.RMSprop: _rmsprop}
_REFUSALS = {
    "NAdam": "its step is degree 0 (mu_t in [beta1 / 2, beta1] scales a bias-corrected Nesterov EMA over sqrt(V_hat) "
        "by an O(1) factor; mu_t's approach to beta1 is a fixed transient of 1 / (momentum_decay ln(1/0.96)) steps, "
        "~6100 at the default, not on the horizon clock), so its width exponents would be Adam's, but no transform "
        "executes the step-indexed mu_t and the correction by the product of the mu's, so no conformance case would "
        "check the reading",
    "RAdam": "its first steps (rho_t <= 5, a fixed count of about five) are un-rectified momentum steps lr m_hat of "
        "gradient degree 1, later ones r_t-rectified Adam steps (degree 0, r_t in (0, 1] rising to 1 over the second "
        "moment's window): the engine's step-one readings (first-step certificates, onset) read one degree for every "
        "step, and no transform's step one has another degree than its steady step",
    "Adamax": "it divides by u = max(beta2 u, |g| + eps), degree 0 and bounded (|m_t| <= (1 - beta1) / (1 - beta1 / "
        "beta2) u_t for beta1 < beta2, since u_t >= beta2^k |g_{t-k}|), so its width exponents would be Adam's with "
        "eps tracking g; no claim proves that bound for a running-max denominator (`step_bound` and "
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
    "LBFGS": "it is a quasi-Newton method with line search over all parameters at once (a closure, curvature "
        "pairs): not a per-parameter first-order transform",
    "Muon": "its Newton-Schulz runs in bfloat16 and divides by max(||M||_F, eps), a comparison with a fixed constant, "
        "so its map is not homogeneous and its spectrum is not the shipped float32 quintic's (||M||_F + eps) that "
        "`newton_schulz` claims rest on. Its adjust_lr_fn alone is derivable: an lr factor of exponent max(0, "
        "fan_out - fan_in) / 2 ('original'), (fan_out - fan_in) / 2 ('spectral_unclamped') or max(fan_in, fan_out) "
        "/ 2 ('match_rms_adamw', `UnitRMS` by shape at 0.2), which the group lr's exponent would subtract from the "
        "derived one",
    "Adafactor": "its beta2_t = 1 - t^beta2_decay is a step-indexed schedule and its lr is relative to "
        "max(eps2, RMS(theta)): the calculus's Adafactor (`update_norms.ADAFACTOR`) runs a fixed "
        "beta2 and an absolute lr",
}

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
    group = {**group, "lr": next(group[key] for key in TUNED_LR if key in group)}
    bases = {key: _base(setting, group[setting]) for key, setting in BASES.items() if setting in group}
    if momentum is not None:
        beta1 = float(group["momentum"]) or momentum
        bases["base_betas"] = (beta1, beta1)
    return bases


def read_optimizer(optimizer: torch.optim.Optimizer, traced: Traced, model: torch.nn.Module) -> Reading:
    """``optimizer``'s update on ``model``, the module ``traced`` traced, as the engine reads it (`Reading`): each
    parameter's descriptor and base values (lr, eps, betas, weight decay) its own group's. Groups reading different
    descriptors (Nesterov on some, coupled L2 on some) give an `Assignment` by the trace's engine names. Raises
    ValueError naming why a class or a setting is refused, a parameter the trace trains and ``optimizer`` does not,
    a parameter it trains and the trace does not (frozen or unread there, or a wrapper's prefixed name), or an engine
    name (a stacked block, a tied weight) two groups read differently."""
    kind = type(optimizer)
    name = f"torch.optim.{kind.__name__}"
    if kind in REFUSED:
        raise ValueError(f"{name}: {REFUSED[kind]}")
    if kind not in READERS:
        raise ValueError(f"{kind.__qualname__}: not a stock torch.optim class the engine reads (a subclass's step may "
                         f"differ from its base's; read: {sorted(c.__name__ for c in READERS)})")
    descriptors = []
    for index, group in enumerate(optimizer.param_groups):
        if not group["lr"] > 0:
            raise ValueError(f"{name} group {index}: a nonpositive lr has no training-step law; freeze the "
                             "parameters if they never move")
        if group["maximize"]:
            raise ValueError(f"{name} group {index}: maximize=True ascends the traced loss, which the derivation "
                             "descends: trace the negated objective")
        try:
            descriptors.append(READERS[kind](group))
        except ValueError as refusal:
            raise ValueError(f"{name} group {index}: {refusal}") from None
    momentum = next((float(g["momentum"]) for g in optimizer.param_groups if g.get("momentum")), None)
    read = {id(p): (descriptor, _bases(group, momentum))
            for group, descriptor in zip(optimizer.param_groups, descriptors) for p in group["params"]}
    named = list(model.named_parameters(remove_duplicate=False))
    if not read.keys() <= {id(p) for _, p in named}:
        raise ValueError(f"{name}: a parameter of its groups is not one of model's")
    held: dict[str, tuple[Optimizer, dict]] = {}
    for torch_name, p in named:
        engine = traced.engine_name(torch_name)
        param = traced.graph.params.get(engine)
        if param is None or not param.trainable:
            if id(p) in read and p.requires_grad:
                raise ValueError(f"{name}: {torch_name} is trained by this optimizer but not in the trace (frozen or "
                                 "never read there, or model is a wrapper such as torch.compile's or DataParallel's: "
                                 "pass the module inside it)")
            continue
        if id(p) not in read or not p.requires_grad:
            raise ValueError(f"{name}: {torch_name} is trained in the trace but not by this optimizer "
                             f"({'requires_grad=False' if id(p) in read else 'in no group'}): add it, or trace it with "
                             "requires_grad=False")
        if held.setdefault(engine, read[id(p)]) != read[id(p)]:
            (own, own_bases), (other, other_bases) = read[id(p)], held[engine]
            mine, theirs = (own.name, other.name) if own != other else (f"base values {own_bases}", other_bases)
            raise ValueError(f"{name}: {torch_name} reads {mine} where another parameter the engine derives as {engine} "
                             f"(a stacked block, a tied weight) reads {theirs}")
    for engine, param in traced.graph.params.items():
        if param.trainable and engine not in held:
            raise ValueError(f"{name}: the trace trains {engine}, which no parameter of model is")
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
    return Reading(Assignment(rules, f"{kind.__name__.lower()} groups"), bases)
